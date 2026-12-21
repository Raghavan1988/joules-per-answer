"""
kernel/w8a16.py — PURPOSE
=========================
Step 6c: the candidate kernel from kernel/PROPOSAL.md. A Triton W8A16 GEMM for decode:

    y[M, N] = x[M, K] @ (W_fp8[N, K] * scale[N])^T          x, y bf16; W FP8 e4m3; scale fp32, one per output column

Design (PROPOSAL §6):
  * weights are streamed once, contiguous along K, so the loads are coalesced; FP8 -> bf16 in registers;
  * bf16 activations (no activation quantization kernel), fp32 accumulation on bf16 tensor cores (tl.dot, M padded
    to 16 rows);
  * split-K: SPLIT_K programs share one output tile, so every SM has many independent weight loads in flight even
    when N / BLOCK_N alone would leave SMs idle. Partial sums go to an fp32 buffer and a second small kernel reduces
    them in a FIXED order (deterministic: no atomics, so greedy decoding stays reproducible);
  * one scale per output column. Per-tensor scales, and vLLM's per-shard scales for fused qkv / gate_up layers, are
    expanded to this form once at load time (expand_scale).

`plan_launch()` is pure Python so the launch maths can be unit-tested without a GPU (tests/test_w8a16_plan.py).
GPU checks: `python -m kernel.check_w8a16` (correctness) and `python -m kernel.bench_w8a16` (time/energy vs Marlin).
"""
from __future__ import annotations

from dataclasses import dataclass

BLOCK_M = 16          # tensor-core minimum; decode M (1..16) is padded up to it by masking


@dataclass(frozen=True)
class Launch:
    block_n: int
    block_k: int
    split_k: int
    k_per_split: int      # multiple of block_k; the last split may run past K and is masked
    grid_n: int
    grid_m: int
    block_m: int = BLOCK_M
    path: str = "tc"          # "tc": tensor cores, M padded to 16 rows; "cc": CUDA cores, no padding (small M)
    num_warps: int = 4

    @property
    def programs(self) -> int:
        return self.grid_n * self.split_k * self.grid_m


def plan_launch(m: int, n: int, k: int, *, block_n: int = 32, block_k: int = 256, split_k: int | None = None,
                n_sms: int = 76, target_waves: int = 4, path: str = "tc", block_m: int | None = None,
                num_warps: int = 4) -> Launch:
    """
    Choose the grid. Default split_k: enough programs for ~`target_waves` programs per SM (76 SMs on the RTX 4090
    Laptop), but never so many splits that a split has less than one block of K. All values are tunable; the
    microbenchmark tunes them on the discovery shapes only (kernel/HELDOUT.md).
    """
    if min(m, n, k) <= 0:
        raise ValueError(f"empty GEMM: m={m} n={n} k={k}")
    if block_k <= 0 or block_n <= 0 or block_k & (block_k - 1) or block_n & (block_n - 1):
        raise ValueError("block sizes must be powers of two")
    if path not in ("tc", "cc"):
        raise ValueError(f"unknown path {path!r}")
    if block_m is None:
        block_m = BLOCK_M if path == "tc" else min(8, 1 << (m - 1).bit_length())
    if path == "tc" and block_m != BLOCK_M:
        raise ValueError("the tensor-core path needs block_m = 16")
    if path == "cc" and block_m * block_n * block_k > 16384:
        raise ValueError("cc tile too large for registers (block_m * block_n * block_k > 16384)")
    grid_n = -(-n // block_n)
    grid_m = -(-m // block_m)
    k_blocks = -(-k // block_k)
    if split_k is None:
        want = max(1, (n_sms * target_waves) // (grid_n * grid_m))
        split_k = min(want, k_blocks)
    split_k = max(1, min(split_k, k_blocks))
    k_per_split = -(-k_blocks // split_k) * block_k
    split_k = -(-k // k_per_split)            # drop splits that would start past K
    return Launch(block_n, block_k, split_k, k_per_split, grid_n, grid_m, block_m, path, num_warps)


def expand_scale(scale, n: int, logical_widths: list[int] | None = None):
    """Per-tensor (1 value), per-shard (one per logical width) or per-channel (n values) -> fp32 vector of length n."""
    import torch

    s = scale.detach().reshape(-1).float()
    if s.numel() == n:
        return s.contiguous()
    if s.numel() == 1:
        return s.expand(n).contiguous()
    if logical_widths and s.numel() == len(logical_widths) and sum(logical_widths) == n:
        return torch.repeat_interleave(s, torch.tensor(logical_widths, device=s.device)).contiguous()
    raise ValueError(f"cannot expand {s.numel()} scales to {n} columns (logical_widths={logical_widths})")


# =====================================================================================================================
# Triton kernels (imported lazily so the planning code above works without a GPU)
# =====================================================================================================================
_KERNELS = None


def _kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    import triton
    import triton.language as tl

    @triton.jit
    def w8a16_partial(x_ptr, w_ptr, scale_ptr, out_ptr, part_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                      K_PER_SPLIT, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                      SPLIT_K: tl.constexpr):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        k_begin = pid_k * K_PER_SPLIT
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(k_begin, k_begin + K_PER_SPLIT, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
        if SPLIT_K == 1:
            s = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)
            y = (acc * s[None, :]).to(tl.bfloat16)
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], y,
                     mask=m_mask[:, None] & n_mask[None, :])
        else:
            p = part_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :]
            tl.store(p, acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def w8a16_partial_cc(x_ptr, w_ptr, scale_ptr, out_ptr, part_ptr, M, N, K, stride_xm, stride_wn, stride_om,
                         K_PER_SPLIT, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         SPLIT_K: tl.constexpr):
        # CUDA-core variant for small M: no padding to 16 rows. Products accumulate elementwise in fp32 and are
        # reduced over K once at the end, so the inner loop has no cross-lane reductions.
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_m = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N
        k_begin = pid_k * K_PER_SPLIT
        acc3 = tl.zeros((BLOCK_M, BLOCK_N, BLOCK_K), dtype=tl.float32)
        for k0 in range(k_begin, k_begin + K_PER_SPLIT, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                        mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                        mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            acc3 += x[:, None, :] * w[None, :, :]
        acc = tl.sum(acc3, axis=2)
        if SPLIT_K == 1:
            s = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)
            y = (acc * s[None, :]).to(tl.bfloat16)
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], y,
                     mask=m_mask[:, None] & n_mask[None, :])
        else:
            p = part_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :]
            tl.store(p, acc, mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def w8a16_reduce(part_ptr, scale_ptr, out_ptr, M, N, stride_om, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M * N
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):          # fixed order -> deterministic
            acc += tl.load(part_ptr + s * M * N + offs, mask=mask, other=0.0)
        n = offs % N
        m = offs // N
        acc = acc * tl.load(scale_ptr + n, mask=mask, other=0.0)
        tl.store(out_ptr + m * stride_om + n, acc.to(tl.bfloat16), mask=mask)

    _KERNELS = (w8a16_partial, w8a16_reduce, w8a16_partial_cc)
    return _KERNELS


def w8a16_gemm(x, w, scale, *, launch: Launch | None = None, out=None, workspace=None, **plan_kw):
    """
    x: bf16 [M, K] (row stride may be > K); w: float8_e4m3fn [N, K] contiguous; scale: fp32 [N] (see expand_scale).
    `workspace` (fp32, >= split_k*M*N) can be passed so the call allocates nothing, as CUDA-graph capture prefers.
    """
    import torch

    partial_tc, reduce_k, partial_cc = _kernels()
    m, k = x.shape
    n = w.shape[0]
    if w.shape[1] != k or w.stride(1) != 1 or x.stride(1) != 1:
        raise ValueError(f"shape/stride mismatch: x {tuple(x.shape)} w {tuple(w.shape)}")
    if x.dtype != torch.bfloat16 or w.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32 or scale.numel() != n:
        raise ValueError(f"dtype mismatch: x {x.dtype} w {w.dtype} scale {scale.dtype}[{scale.numel()}]")
    lp = launch or plan_launch(m, n, k, **plan_kw)
    out = out if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if lp.split_k > 1:
        need = lp.split_k * m * n
        if workspace is None or workspace.numel() < need:
            workspace = torch.empty(need, dtype=torch.float32, device=x.device)
    else:
        workspace = out                                   # unused by the kernel when SPLIT_K == 1
    partial_k = partial_tc if lp.path == "tc" else partial_cc
    partial_k[(lp.grid_n, lp.split_k, lp.grid_m)](
        x, w, scale, out, workspace, m, n, k, x.stride(0), w.stride(0), out.stride(0), lp.k_per_split,
        BLOCK_M=lp.block_m, BLOCK_N=lp.block_n, BLOCK_K=lp.block_k, SPLIT_K=lp.split_k, num_warps=lp.num_warps)
    if lp.split_k > 1:
        block = 1024
        reduce_k[(-(-m * n // block),)](workspace, scale, out, m, n, out.stride(0), SPLIT_K=lp.split_k, BLOCK=block)
    return out
