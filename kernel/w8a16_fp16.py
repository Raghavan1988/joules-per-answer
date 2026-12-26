"""
kernel/w8a16_fp16.py — PURPOSE
==============================
FP16 weight path for the W8A16 GEMM (worklog 2026-12-26). Same maths, storage, tile and FP32 accumulator as the tensor-core
path of kernel/w8a16.py, but the weights stop at FP16. Ada converts FP8 e4m3 -> FP16 in one instruction; reaching BF16 takes a
detour through FP32 that more than doubles the conversion work in the hot loop. Every e4m3 value is exact in FP16.

Variants:
  t1           BF16 weights as today, with the simplified bounds checks used below (control: isolates the number format)
  fp16         FP16 weights; activations converted BF16 -> FP16 once per call by a separate small copy
  fp16-inline  FP16 weights; activations converted inside the kernel, so no extra launch

FP16 tops out at 65,504, so activations must be in range: kernel/act_range.py measured at most 8,512 on the primary trace.
"""
from __future__ import annotations

from kernel.w8a16 import Launch, _kernels

VARIANTS = ("t1", "fp16", "fp16-inline")
_PARTIAL = None


def _partial():
    global _PARTIAL
    if _PARTIAL is not None:
        return _PARTIAL
    import triton
    import triton.language as tl

    @triton.jit
    def w8a16_fmt(x_ptr, w_ptr, scale_ptr, out_ptr, part_ptr, M, N, K, stride_xm, stride_wn, stride_om, K_PER_SPLIT,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
                  FP16: tl.constexpr, MASK_K: tl.constexpr, MASK_N: tl.constexpr):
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
            x_mask = m_mask[:, None]
            if MASK_K:
                x_mask = x_mask & (offs_k < K)[None, :]
            x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :], mask=x_mask, other=0.0)
            w_at = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
            if MASK_K or MASK_N:
                w = tl.load(w_at, mask=n_mask[:, None] & (offs_k < K)[None, :], other=0.0)
            else:
                w = tl.load(w_at)
            if FP16:
                acc += tl.dot(x.to(tl.float16), tl.trans(w.to(tl.float16)))
            else:
                acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
        if SPLIT_K == 1:
            s = tl.load(scale_ptr + offs_n, mask=n_mask, other=0.0)
            tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], (acc * s[None, :]).to(tl.bfloat16),
                     mask=m_mask[:, None] & n_mask[None, :])
        else:
            tl.store(part_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc,
                     mask=m_mask[:, None] & n_mask[None, :])

    _PARTIAL = w8a16_fmt
    return _PARTIAL


def needs_mask(n: int, k: int, lp: Launch) -> tuple[bool, bool]:
    """(K, N) bounds checks are needed only if the grid runs past the matrix. Pure Python, unit-tested without a GPU."""
    return lp.k_per_split * lp.split_k != k, n % lp.block_n != 0


def w8a16_fmt_gemm(x, w, scale, *, launch: Launch, variant: str, out=None, workspace=None):
    """Arguments as kernel.w8a16.w8a16_gemm; `launch` must be a tensor-core launch."""
    import torch

    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if launch.path != "tc":
        raise ValueError("the FP16 weight path uses tensor cores (path='tc')")
    m, k = x.shape
    n = w.shape[0]
    if w.shape[1] != k or w.stride(1) != 1 or x.stride(1) != 1 or scale.numel() != n:
        raise ValueError(f"shape/stride mismatch: x {tuple(x.shape)} w {tuple(w.shape)} scale {scale.numel()}")
    if x.dtype != torch.bfloat16 or w.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
        raise ValueError(f"dtype mismatch: x {x.dtype} w {w.dtype} scale {scale.dtype}")
    out = out if out is not None else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if launch.split_k == 1:
        workspace = out                                   # unused by the kernel
    elif workspace is None or workspace.numel() < launch.split_k * m * n:
        workspace = torch.empty(launch.split_k * m * n, dtype=torch.float32, device=x.device)
    if variant == "fp16":
        x = x.to(torch.float16)
    mask_k, mask_n = needs_mask(n, k, launch)
    _partial()[(launch.grid_n, launch.split_k, launch.grid_m)](
        x, w, scale, out, workspace, m, n, k, x.stride(0), w.stride(0), out.stride(0), launch.k_per_split,
        BLOCK_M=launch.block_m, BLOCK_N=launch.block_n, BLOCK_K=launch.block_k, SPLIT_K=launch.split_k,
        FP16=variant != "t1", MASK_K=mask_k, MASK_N=mask_n, num_warps=launch.num_warps)
    if launch.split_k > 1:
        block = 1024
        _kernels()[1][(-(-m * n // block),)](workspace, scale, out, m, n, out.stride(0), SPLIT_K=launch.split_k, BLOCK=block)
    return out
