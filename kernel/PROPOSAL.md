# Kernel proposal (Step 6a) — DRAFT

Status: **draft, 2026-12-19.** No kernel code until this is final. Config B is not settled yet: FP8 at 600/750 MHz
is running, then 3 repeats. Sections marked **TBD(B)** get filled from those runs. Every number below names its
run_id or profile, and comes from `worklog.md` → `results/*.jsonl`. "Modelled" marks numbers computed from the
Qwen3-4B config rather than measured.

## 1. Summary

**Target: the per-layer FP8 weight GEMM at decode batch sizes (≈1–9), when the graphics clock is low.**
At 900 MHz, vLLM's FP8 CUTLASS linears fall from 81% to 54% of the measured DRAM read peak. A W8A16 Triton GEMM that
stays memory-bound at low clock (FP8 weights dequantized in registers, bf16 activations, no activation-quant
kernel) would give back step time. That time is spent on an even lower clock, at the **same** latency budget.

The energy saving comes from the lower clock, not from speed: the energy window is fixed by the trace schedule, and the
GPU is busy for about 99% of it (§3.3).

## 2. The path that actually runs

| | Config A (stock) | Config B candidate (FP8 @ 900 MHz) |
|---|---|---|
| Linears (144) | CUTLASS bf16 wmma + cuBLAS gemv | `CutlassFP8ScaledMMLinearKernel`, W8A8, per-tensor scales |
| Activation quant | — | fused amax/scale kernel before each FP8 GEMM |
| lm_head, embedding | bf16 | bf16 (vLLM does not quantize them) |
| Attention | FlashAttention 2 split-KV + `reshape_and_cache` | same |
| Execution | CUDA graphs (decode) | CUDA graphs (decode) |

Source: the server logs and the nsys profiles `profile-stock-20261210-222509` and `profile-fp8-20261210-222940`.
vLLM 0.35.0. `ncu` is unavailable (performance counters are restricted to root), so bandwidth = modelled bytes ÷
nsys kernel time, compared against the measured read peak of 561.3 GB/s (`kernel/bw_peak.py`).

## 3. Where time goes

### 3.1 Share of GPU kernel time

| Category | A, default clock | FP8, default clock |
|---|---|---|
| Weight GEMMs | 90.0% | 71.8% (per-layer) + 12.8% (lm_head) |
| Attention | 6.2% | 8.0% |
| Activation quant | — | 4.1% |
| Norms / copies / other | ~3.6% | rest |

These are shares of time. Time share is not energy share, and this proposal does not assume it is (§5).

### 3.2 Per decode step, and what the clock does

| | bf16 default | bf16 900 | FP8 default | FP8 900 |
|---|---|---|---|---|
| Kernel time per step | 17.01 ms | 24.92 ms | 11.07 ms | 17.43 ms |
| Weight-GEMM time per step | 15.31 ms | 21.24 ms | 9.36 ms | 13.80 ms |
| Per-layer GEMM bandwidth (% of read peak) | 94% | 67% | 81% | **54%** |
| lm_head bandwidth | – | – | 98% | 76% |
| Mean running batch | 5.9 | 8.6 | 4.0 | 6.2 |

Modelled bytes per step: 8.04 GB (bf16), 4.41 GB (FP8 linears + bf16 lm_head). KV is ~3% of bytes on this trace.

### 3.3 Why speed alone saves nothing here

At 1.5 req/s, kernels occupy 59.0–59.5 s of each 60 s profiled window, at both bf16 and FP8. Faster steps finish
requests sooner, but there is nearly always a request in flight, so the GPU keeps stepping. Whole-run energy ≈ mean
power × a ~142 s window set by the schedule. The clock sweep shows this directly: at a fixed model, J/correct tracks
mean power (FP8: 74.5 W @ 900 → 57.7 J/correct; 109.2 W @ 1800 → 83.0).

## 4. Candidates screened

| Candidate | Modelled share of step time it could remove | Decision |
|---|---|---|
| FP8-KV attention | ≤ ~4% (attention is 6–8%; KV is ~3% of bytes). vLLM already has FP8-KV paths, and FP8-KV at default clock showed no energy change (16,018 vs 16,049 J). | Reject: too small, already exists |
| bf16 GEMM, faster | ≤ ~6% at default clock (already 94% of peak) | Reject: config B uses FP8 |
| FP8 lm_head | ~6% at default clock, with a logit-accuracy risk | Reject for now; possible later ablation |
| Fused norms / gate-up + SiLU | norms 2.1%, activation 0.4% | Reject: too small |
| **FP8 weight GEMM (W8A16) that stays memory-bound at low clock** | at 900 MHz: linears 11.99 → ~7.2 ms/step at 90% of peak (modelled), plus ~0.9 ms from dropping activation quant | **Pick** |

## 5. What vLLM already does, and the remaining gap

- vLLM on sm_89 runs FP8 linears as CUTLASS W8A8: it quantizes activations per step (a separate kernel), then runs a
  scaled-mm. At default clock this reaches 81% of peak, close to well-tuned. **The gap shows up at low clock**: 54% at
  900 MHz. The SM side (issue rate, dequant/scale math, tile setup) becomes the limit.
- **Checked 2026-12-19 (vLLM 0.35.0 source):** vLLM already ships a weight-only FP8 GEMM, `MarlinFP8ScaledMMLinearKernel`
  (W8A16, needs sm ≥ 75). It is in the CUDA FP8 kernel list after CUTLASS, so auto-selection picks CUTLASS on sm_89.
  `--linear-backend marlin` forces it (other values include `triton` and `humming`). This is an existing feature,
  so **it belongs in config B's search, not in C**. Next: screen FP8 + `--linear-backend marlin` at 900 MHz, and run an nsys
  profile. If Marlin holds ≥ 85% of peak at low clock, this proposal loses most of its point. Then the target becomes
  whatever Marlin leaves, or the "explained limit" outcome in plan.md.
- Integration hook confirmed: `vllm/model_executor/kernels/linear/__init__.py` has a function that appends a kernel class to
  the per-platform FP8 kernel list (`kernel_type == "fp8"`).
- Remaining difference to test: a decode-shaped kernel (M ≤ 16, split-K over the long dimension, many CTAs in flight
  per SM, weights streamed once, dequant in registers) that needs fewer SM cycles per byte than the general CUTLASS tile.

## 6. Design (first version; one operation)

- Triton kernel, `y = x @ dequant(W_fp8)ᵀ`, with x bf16 [M, K], M ∈ {1..16}, and per-tensor (later per-channel) weight scale.
- Split-K with an fp32 reduction. Block sizes tuned per (N, K) of Qwen3-4B's four linear shapes (qkv, o, gate_up,
  down) on the discovery set only.
- Reuses vLLM's existing FP8 weights unchanged (same checkpoint bytes), so quality should match the FP8 path to within
  rounding. The activations are not quantized, so it is slightly *more* precise than W8A8.
- Integration: a custom linear method registered through vLLM's plugin/quantization hook, replacing
  `CutlassFP8ScaledMMLinearKernel` for the 144 linears only. The kernel must be captured inside the decode CUDA graphs:
  verify in nsys that the Triton kernel appears in graph replays and the CUTLASS kernels do not.
- No change to frozen flags. C = B's command line + the plugin.

## 7. Bound on the end-to-end benefit

- Step time at the B clock (modelled, FP8 @ 900): 17.43 → ~11.6 ms if the linears reach ~90% of peak and activation
  quant is gone. That is about FP8 @ default-clock speed, at 900 MHz.
- That latency slack is then spent on a lower clock, keeping C's p95 ≤ B's p95 (or within the same judge cap).
- **TBD(B):** the energy bound is `1 − P(clock_C)/P(clock_B)` at matched latency. Known points: FP8 900 MHz 74.5 W,
  1200 MHz 82.5 W. The power at 600/750 MHz comes from the sweep now running. If B ends up at 600–750 MHz, the room
  below it may be small, or the clock floor may bind. If so, say it.
- Upper limit for planning: the clock sweep shows ~8% J/correct per 300 MHz step at the low end (FP8: 63.1 → 57.7, 1200 → 900).
- Integration cost: about 2–3 days (kernel + tests + plugin + graph capture check) of the ~6 working days to 24 Dec.

## 8. Falsifiable predictions

1. **Isolated:** at 900 MHz and M ∈ {1, 4, 8}, the Triton W8A16 GEMM reaches ≥ 80% of the read peak on all four Qwen3-4B
   shapes, while vLLM's CUTLASS FP8 reaches ≤ 60%. At default clock the two are within 10% of each other.
   *Rejected if* the Triton kernel is also ≤ 65% at 900 MHz, i.e. the low-clock limit is not about the tile design.
2. **Clock dependence:** the Triton kernel's advantage over CUTLASS grows as the clock falls (1800 → 1200 → 900 → 600).
   *Rejected if* the gap is flat or shrinks.
3. **End to end:** C, at the lowest clock where its p95 is ≤ B's p95, has J/correct below the **range** of B's 3 repeats,
   with the judge passing. *Rejected if* C at B's own clock does not cut step time by ≥ 20%, or C's best passing
   point is inside B's range.

## 9. Validation plan (from plan.md 5b)

1. Correctness against vLLM's FP8 op and a bf16 reference: the 4 real shapes × M ∈ {1..16}, plus edge cases (M = 1,
   K not a multiple of the block, zero/large scales). Tolerance: max-abs relative error vs the bf16 reference no worse
   than CUTLASS FP8's own error + 1e-3.
2. Isolated microbenchmark: time and energy (10 Hz power over ≥ 10 s loops) at 4 clocks.
3. Integration check under CUDA graphs (nsys).
4. A/B/C on the primary trace, C with B's flags unchanged, 3 repeats interleaved with B.
5. Ablations: (i) the kernel at B's clock (speed only), (ii) the kernel + lower clock, (iii) with/without activation quant
   (W8A8 Triton variant), to separate the two sources.
6. Held-out sets (Step 6b): need user approval before building them.

## 10. Open items before this is final

- [ ] FP8 @ 600/750 MHz results (running), then B's 3 repeats.
- [ ] Re-profile B if B's clock ≠ 900 MHz.
- [x] Marlin W8A16 FP8 exists and is forced by `--linear-backend marlin` (§5). [ ] Screen + profile it at 900 MHz.
- [x] Kernel-registration hook exists in 0.35.0 (§5).
