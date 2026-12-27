"""
kernel/head.py — PURPOSE
========================
Two-Pass Cauchy-Schwarz Filter (worklog 2026-12-26): returns the token the BF16 head would pick, reading int4 weights for almost
everything.

    screen  s_i = x . Q_i          int4 weights, one FP16 scale per 128; all tokens
    bound   |x . W_i - s_i| <= sum_g (||W_ig - Q_ig|| + ROUND * scale_ig) * ||x16_g||       (Cauchy-Schwarz per 128 dimensions,
                               + (SLACK * ||x|| + ||x - x16||) * ||W_i||                    plus every rounding the screen can make)
    seed    exact score of the screen's winner, less its own rounding error -> floor: anything below it cannot be the BF16 argmax
    rescore every 16-token block whose upper bound reaches the floor, with the original BF16 weights

So the result does not depend on a top-K guess and needs no fallback: a token is skipped only if the bound rules it out. Logits
are never written. Ties after BF16 rounding go to the lowest index.

What the bound covers, term by term (kernel/check_head_adversarial.py attacks each one):
  quantization   W - Q, with Q built from the scales as stored in FP16; error norms are rounded UP into uint8.
  ROUND          rounding inside the screen. Per group, with u = 2^-24 and everything in units of scale * ||x16_g||_1:
                 16 * (4 tensor-core dots of 32 exact products, each add off by at most one ulp = 2u, |v| < 1.9375: 31 * 2 * 1.9375,
                 plus 3 adds of the partial dots: 3 * 1.9375) + 24 * (127 for the FP32 sum of x, 1 for the product) + about 20 for
                 the last subtract and multiply = about 5107 u. With ||.||_1 <= sqrt(128) ||.||_2 that is 0.0034; ROUND is 0.005.
  x - x16        the screen reads x in FP16. Values above 65504 are clamped and values below 2^-17 can lose bits; the exact
                 difference enters the bound, so such rows are rescored more widely instead of being scored wrongly.
  SLACK          FP32 summation of an exact score (K u in the worst case, whatever the order) and of the screen's group terms: 3 K u.
  floor          the seed and the rescore add the same K products in different orders, so each can be K u * ||x|| * ||w|| away from the
                 true score and they can round to different BF16 values. The seed therefore gives up SLACK * ||x|| * ||w_seed|| before it
                 rounds: its floor is never above what the rescore will find. (Without this, a head whose weights are exact in int4
                 lost 5 ties in 1.5 million rows: worklog 2026-12-26, seed_floor_probe.)
  BOUND_UP       the bound's dot product runs on tensor cores in TF32, which keeps 11 significant bits of each operand: a norm
                 changes by less than 2^-10 of its value, whether TF32 truncates or rounds. The uint8 error norms are exact and
                 every term is >= 0, so the sum is at least (1 - 2^-10) of the true one, minus at most 32 ulps for the 32 FP32
                 additions. 1 / (1 - 2^-10) = 1.00098; BOUND_UP is 1.003. (An IEEE FP32 dot needs no factor but runs without
                 tensor cores: +111 us per call, headbench-20261226-134030.)
A NaN compares as "cannot rule out", so a block is skipped only on a true `ub < floor`. Rows with NaN or infinite scores have no
defined answer: they get a valid token id and do not disturb the other rows. pack() refuses weights it cannot bound (NaN, infinite,
or too large for an FP16 scale).

int4 unpacking: nibble u = q + 8 is OR-ed into FP16 mantissa bits, giving v = 1 + u/16 without an int -> float conversion. Then
q = 16 v - 24, so  x . q = 16 (x . v) - 24 sum(x),  and sum(x) per group is computed once per row.

`pack()` is pure PyTorch and runs on the CPU too (tests/test_head.py).
"""
from __future__ import annotations

from dataclasses import dataclass

GROUP = 128                       # weights per scale, and dimensions per bound term
SUB = 16                          # tokens per rescore block
ROUND = 0.005                     # rounding inside the screen, as a multiple of scale * ||x_g|| per group (derivation above)
BOUND_UP = 1.003                  # the TF32 dot of the bound can lose up to 2^-10 of it (derivation above)
SEED_BLOCK = 4096                 # tiles per row the seed kernel can hold (N <= SEED_BLOCK * block_n)


def slack(k: int) -> float:
    """SLACK: FP32 summation error of the exact scores over K dimensions, as a multiple of ||w|| ||x|| (derivation above)."""
    return 3 * k * 2.0**-24


@dataclass
class Head:
    w: object                     # [N, K]        bf16, the original weights
    q: object                     # [T, G, BN, 32] int16, four nibbles each: element j of a group holds k = j, j+32, j+64, j+96
    s: object                     # [T, G, BN]     fp16 scale. T tiles of BN tokens; tile-major order means each loop step of the
                                  #                screen reads one contiguous block instead of BN scattered pieces
    e: object                     # [N, 32]       uint8 error norms per group; column G holds ||w|| (rounded up)
    e_unit: object                # [32]          fp32 value of one uint8 step per column


def pack(w, block_n: int = 64) -> Head:
    import torch

    n, k = w.shape
    g = k // GROUP
    if k % GROUP or g >= 32:
        raise ValueError(f"K = {k} must be a multiple of {GROUP} with fewer than 32 groups")
    if n % SUB or block_n % SUB:
        raise ValueError(f"N = {n} and block_n = {block_n} must be multiples of {SUB}")
    qs, ss, es = [], [], []
    for part in w.split(16384):                                       # keeps the FP32 temporaries small
        f = part.float().reshape(-1, g, GROUP)
        peak = f.abs().amax(-1, keepdim=True).clamp_min(1e-6)
        best_q, best_s, best_e = None, None, None
        for clip in (1.0, 0.9, 0.8, 0.7, 0.6):
            s = (peak * clip / 7).to(torch.float16).float()
            q = (f / s).round().clamp(-7, 7)
            e = (q * s - f).square().sum(-1, keepdim=True)
            if best_q is None:
                best_q, best_s, best_e = q, s, e
            else:
                better = e < best_e
                best_q, best_s, best_e = torch.where(better, q, best_q), torch.where(better, s, best_s), torch.minimum(e, best_e)
        u = (best_q + 8).to(torch.int32).reshape(-1, g, 4, 32)
        word = u[:, :, 0] | u[:, :, 1] << 4 | u[:, :, 2] << 8 | u[:, :, 3] << 12
        qs.append(torch.where(word > 32767, word - 65536, word).to(torch.int16).reshape(-1, g, 32))
        ss.append(best_s[..., 0].to(torch.float16))
        es.append(torch.cat([best_e[..., 0].sqrt() * 1.0001 + ROUND * best_s[..., 0], f.flatten(1).norm(dim=1, keepdim=True) * 1.01], 1))
    e = torch.cat(es)
    if not torch.isfinite(e).all():
        raise ValueError("weights that are NaN, infinite or too large for an FP16 scale (|w| > 458,000) cannot be bounded")
    unit = (e.amax(0) / 255).clamp_min(1e-30)
    e8 = (e / unit).ceil().clamp(0, 255).to(torch.uint8)
    cols, rows = 32 - e8.shape[1], -n % block_n                       # pad to 32 columns, and to whole tiles
    F = torch.nn.functional.pad
    q = F(torch.cat(qs), (0, 0, 0, 0, 0, rows)).reshape(-1, block_n, g, 32).transpose(1, 2).contiguous()
    sc = F(torch.cat(ss), (0, 0, 0, rows)).reshape(-1, block_n, g).transpose(1, 2).contiguous()
    return Head(w, q, sc, F(e8, (0, cols, 0, rows)), F(unit, (0, cols)))


def unpack(h: Head):
    """Dequantized weights in FP32 (tests only)."""
    import torch

    n, k = h.w.shape
    g = k // GROUP
    word = h.q.to(torch.int32).transpose(1, 2).reshape(-1, g, 1, 32)[:n] & 0xFFFF
    s = h.s.float().transpose(1, 2).reshape(-1, g, 1)[:n]
    u = torch.cat([(word >> (4 * p)) & 15 for p in range(4)], 2)
    return ((u - 8).float().reshape(n, g, GROUP) * s).reshape(n, k)


_K = None


def _kernels():
    global _K
    if _K is not None:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def head_prep(x_ptr, unit_ptr, x16_ptr, sum_ptr, norm_ptr, sx, K, G: tl.constexpr, GROUP: tl.constexpr, SLACK: tl.constexpr):
        # one program per row: FP16 activations (clamped to FP16's range), their sum per group, and their norm per group in
        # units of the uint8 error norms. The last column carries the FP32 slack and whatever the FP16 copy lost: ||x - x16||.
        m = tl.program_id(0)
        total = 0.0
        lost = 0.0
        for g in range(G):
            offs = g * GROUP + tl.arange(0, GROUP)
            f = tl.load(x_ptr + m * sx + offs).to(tl.float32)
            x16 = tl.clamp(f, -65504.0, 65504.0).to(tl.float16)
            tl.store(x16_ptr + m * K + offs, x16)
            c = x16.to(tl.float32)
            d = f - c
            lost += tl.sum(d * d, axis=0)
            total += tl.sum(f * f, axis=0)
            tl.store(sum_ptr + m * G + g, tl.sum(c, axis=0))
            tl.store(norm_ptr + m * 32 + g, tl.sqrt(tl.sum(c * c, axis=0)) * 1.0001 * tl.load(unit_ptr + g))
        # + TINY inside the roots: squares below 1e-38 underflow, so a sum of them can read as zero
        tl.store(norm_ptr + m * 32 + G, (tl.sqrt(total + 1.0e-30) * SLACK + tl.sqrt(lost + 1.0e-30) * 1.0001) * tl.load(unit_ptr + G))
        for g in range(G + 1, 32):
            tl.store(norm_ptr + m * 32 + g, 0.0)

    @triton.jit
    def head_screen(x16_ptr, sum_ptr, norm_ptr, q_ptr, s_ptr, e_ptr, top_ptr, idx_ptr, ub_ptr, M, N, K, TILES, SUBS,
                    G: tl.constexpr, BN: tl.constexpr, SUB: tl.constexpr, GROUP: tl.constexpr, BOUND_UP: tl.constexpr):
        pn = tl.program_id(0)
        pm = tl.program_id(1)
        rows = pm * 16 + tl.arange(0, 16)
        mm = rows < M
        toks = pn * BN + tl.arange(0, BN)
        nm = toks < N
        c = tl.arange(0, 32)
        acc = tl.zeros((16, BN), dtype=tl.float32)
        for g in range(G):
            word = tl.load(q_ptr + (pn * G + g) * (BN * 32) + tl.arange(0, BN)[:, None] * 32 + c[None, :])
            s = tl.load(s_ptr + (pn * G + g) * BN + tl.arange(0, BN)).to(tl.float32)
            xs = tl.load(sum_ptr + rows * G + g, mask=mm, other=0.0)
            base = x16_ptr + rows[:, None] * K + g * GROUP + c[None, :]
            v0 = (((word << 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part = tl.dot(tl.load(base, mask=mm[:, None], other=0.0), tl.trans(v0))
            v1 = (((word << 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 32, mask=mm[:, None], other=0.0), tl.trans(v1))
            v2 = (((word >> 2) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 64, mask=mm[:, None], other=0.0), tl.trans(v2))
            v3 = (((word >> 6) & 0x3C0) | 0x3C00).to(tl.float16, bitcast=True)
            part += tl.dot(tl.load(base + 96, mask=mm[:, None], other=0.0), tl.trans(v3))
            acc += (16.0 * part - 24.0 * xs[:, None]) * s[None, :]
        xn = tl.load(norm_ptr + rows[:, None] * 32 + c[None, :], mask=mm[:, None], other=0.0)
        en = tl.load(e_ptr + toks[:, None] * 32 + c[None, :]).to(tl.float32)
        bound = tl.dot(xn, tl.trans(en), input_precision="tf32") * BOUND_UP          # TF32 drops 13 bits of each norm: BOUND_UP
        acc = tl.where(nm[None, :], acc, float("-inf"))
        tl.store(top_ptr + rows * TILES + pn, tl.max(acc, axis=1), mask=mm)
        tl.store(idx_ptr + rows * TILES + pn, pn * BN + tl.argmax(acc, axis=1), mask=mm)
        ub = tl.max(tl.reshape(acc + bound, (16, BN // SUB, SUB)), axis=2)
        subs = pn * (BN // SUB) + tl.arange(0, BN // SUB)
        tl.store(ub_ptr + rows[:, None] * SUBS + subs[None, :], ub, mask=mm[:, None] & (subs < SUBS)[None, :])

    @triton.jit
    def head_seed(x_ptr, w_ptr, norm_ptr, e_ptr, top_ptr, idx_ptr, floor_ptr, sx, TILES, N, K: tl.constexpr, G: tl.constexpr,
                  BLOCK: tl.constexpr, BK: tl.constexpr, FLOOR_SLACK: tl.constexpr):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        t = tl.minimum(tl.argmax(tl.load(top_ptr + m * TILES + offs, mask=offs < TILES, other=float("-inf")), axis=0), TILES - 1)
        tok = tl.minimum(tl.load(idx_ptr + m * TILES + t), N - 1).to(tl.int64)       # the clamps only matter if the screen saw NaN
        score = 0.0
        for k0 in range(0, K, BK):                                        # BK divides K: nothing is read past the row
            ks = k0 + tl.arange(0, BK)
            score += tl.sum(tl.load(x_ptr + m * sx + ks).to(tl.float32) * tl.load(w_ptr + tok * K + ks).to(tl.float32), axis=0)
        # the rescore adds the same products in another order: give up SLACK * ||x|| * ||w|| so that r is never above its result
        delta = tl.load(norm_ptr + m * 32 + G) * tl.load(e_ptr + tok * 32 + G).to(tl.float32) * FLOOR_SLACK
        r = (score - delta).to(tl.bfloat16).to(tl.float32)
        tl.store(floor_ptr + m, r - tl.maximum(tl.abs(r) * 0.00390625, 1.0e-40))   # minus at least half a BF16 step

    @triton.jit
    def head_rescore(x_ptr, w_ptr, ub_ptr, floor_ptr, best_ptr, tok_ptr, cnt_ptr, sx, SUBS, CHUNKS, K: tl.constexpr,
                     CHUNK: tl.constexpr, SUB: tl.constexpr, BK: tl.constexpr):
        m = tl.program_id(0)
        c = tl.program_id(1)
        subs = c * CHUNK + tl.arange(0, CHUNK)
        # skipped only if PROVABLY below the floor: a NaN bound or floor compares false and the block is rescored
        below = tl.load(ub_ptr + m * SUBS + subs, mask=subs < SUBS, other=0.0) < tl.load(floor_ptr + m)
        hit = tl.where(below, 0, 1) * (subs < SUBS).to(tl.int32)
        count = tl.sum(hit, axis=0)
        best = float("-inf")
        tok = 2147483647
        for _ in range(count):
            j = tl.argmax(hit, axis=0)
            hit = tl.where(tl.arange(0, CHUNK) == j, 0, hit)
            first = (c * CHUNK + j) * SUB
            rows = first.to(tl.int64) + tl.arange(0, SUB)
            score = tl.zeros((SUB,), dtype=tl.float32)
            for k0 in range(0, K, BK):
                ks = k0 + tl.arange(0, BK)
                x = tl.load(x_ptr + m * sx + ks).to(tl.float32)
                score += tl.sum(x[None, :] * tl.load(w_ptr + rows[:, None] * K + ks[None, :]).to(tl.float32), axis=1)
            r = score.to(tl.bfloat16).to(tl.float32)
            top = tl.max(r, axis=0)
            at = tl.min(tl.where(r == top, first + tl.arange(0, SUB), 2147483647), axis=0)
            tok = tl.where(top > best, at, tl.where(top == best, tl.minimum(at, tok), tok))
            best = tl.maximum(best, top)
        tl.store(best_ptr + m * CHUNKS + c, best)
        tl.store(tok_ptr + m * CHUNKS + c, tok)
        tl.store(cnt_ptr + m * CHUNKS + c, count)

    @triton.jit
    def head_pick(best_ptr, tok_ptr, out_ptr, score_ptr, CHUNKS, N, BLOCK: tl.constexpr):
        m = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        b = tl.load(best_ptr + m * CHUNKS + offs, mask=offs < CHUNKS, other=float("-inf"))
        t = tl.load(tok_ptr + m * CHUNKS + offs, mask=offs < CHUNKS, other=2147483647)
        top = tl.max(b, axis=0)
        out = tl.min(tl.where(b == top, t, 2147483647), axis=0)
        tl.store(out_ptr + m, tl.where(out < N, out, 0))                  # NaN scores: still a valid id
        tl.store(score_ptr + m, top)

    _K = (head_prep, head_screen, head_seed, head_rescore, head_pick)
    return _K


class TwoPassCauchySchwarzFilter:
    """Reusable buffers + the five launches. `block_n` (64 or 128) and `chunk` are the only tunables."""

    def __init__(self, w, max_m: int = 16, block_n: int = 64, chunk: int = 32, num_warps: int = 4):
        import torch

        self.h = pack(w, block_n)
        self.n, self.k = w.shape
        self.g = self.k // GROUP
        self.slack, self.floor_slack = slack(self.k), 1.0                 # floor_slack = 0 is a mutant of the adversarial suite
        self.block_n, self.chunk, self.num_warps, self.max_m = block_n, chunk, num_warps, max_m
        self.tiles, self.subs = -(-self.n // block_n), self.n // SUB
        self.chunks = -(-self.subs // chunk)
        if self.tiles > SEED_BLOCK:
            raise ValueError("too many tiles for the seed kernel")
        # the exact dots walk K in steps that divide it (512 and 256 for K = 2560), so they never read past a row
        self.seed_bk = next(b for b in (512, 256, 128) if self.k % b == 0)
        self.rescore_bk = next(b for b in (256, 128) if self.k % b == 0)
        f = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=w.device)        # noqa: E731
        self.x16, self.sum, self.norm = f(max_m, self.k, t=torch.float16), f(max_m, self.g), f(max_m, 32)
        self.top, self.idx = f(max_m, self.tiles), f(max_m, self.tiles, t=torch.int32)
        self.ub, self.floor = f(max_m, self.subs), f(max_m)
        self.best, self.tok, self.cnt = f(max_m, self.chunks), f(max_m, self.chunks, t=torch.int32), f(max_m, self.chunks, t=torch.int32)
        self.out, self.score = f(max_m, t=torch.int32), f(max_m)

    @property
    def bytes_read(self) -> int:
        """Screening weights, scales and bounds per call (rescoring comes on top)."""
        return sum(t.numel() * t.element_size() for t in (self.h.q, self.h.s, self.h.e))

    def __call__(self, x, prune: bool = True):
        """
        x: bf16 [M, K]. Returns int32 [M] token ids (a view of an internal buffer) ; self.score holds the BF16 scores.
        prune=False rescores every block with the same arithmetic: the reference the tests compare against.
        """
        import torch

        m, k = x.shape
        if k != self.k or m > self.max_m or x.stride(1) != 1 or x.dtype != torch.bfloat16:
            raise ValueError(f"x {tuple(x.shape)} {x.dtype} does not fit this head (bf16, K {self.k}, max M {self.max_m})")
        if m == 0:
            return self.out[:0]
        prep, screen, seed, rescore, pick = _kernels()
        h, g, sx = self.h, self.g, x.stride(0)
        prep[(m,)](x, h.e_unit, self.x16, self.sum, self.norm, sx, k, G=g, GROUP=GROUP, SLACK=self.slack)
        screen[(self.tiles, -(-m // 16))](self.x16, self.sum, self.norm, h.q, h.s, h.e, self.top, self.idx, self.ub, m, self.n, k,
                                         self.tiles, self.subs, G=g, BN=self.block_n, SUB=SUB, GROUP=GROUP, BOUND_UP=BOUND_UP,
                                         num_warps=self.num_warps)
        seed[(m,)](x, h.w, self.norm, h.e, self.top, self.idx, self.floor, sx, self.tiles, self.n, K=k, G=g, BLOCK=SEED_BLOCK,
                   BK=self.seed_bk, FLOOR_SLACK=self.floor_slack)
        if not prune:
            self.floor[:m] = float("-inf")
        rescore[(m, self.chunks)](x, h.w, self.ub, self.floor, self.best, self.tok, self.cnt, sx, self.subs, self.chunks, K=k,
                                 CHUNK=self.chunk, SUB=SUB, BK=self.rescore_bk)
        block = 1 << (self.chunks - 1).bit_length()
        pick[(m,)](self.best, self.tok, self.out, self.score, self.chunks, self.n, BLOCK=block)
        return self.out[:m]
