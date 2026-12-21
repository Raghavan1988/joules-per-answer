# Kernel proposal (Step 6a)

Status: **final for review, 2026-12-19.** No kernel code until the user accepts it. Every measured number names its
run_id or profile and comes from `worklog.md` → `results/*.jsonl` / `results/profile.jsonl`. "Modelled" marks numbers
computed from the Qwen3-4B config plus measured kernel times, not measured directly.

## 1. Summary

- **Operation:** the 144 per-layer FP8 weight GEMMs at decode batch sizes (1–10), at a low graphics clock.
- **Gap:** at B's clock (660 MHz), vLLM's Marlin W8A16 GEMMs reach only **53% of the measured DRAM read peak**. They take
  12.15 ms of an 18.25 ms decode step.
- **Kernel:** a Triton W8A16 decode GEMM: FP8 weights converted to bf16 in registers, bf16 activations, a split-K layout
  shaped for M ≤ 16. It must stay near peak bandwidth at low clock **without drawing more power at the same clock**.
- **How it saves energy:** not through speed. The energy window is fixed by the trace schedule, and the GPU is busy
  ~99% of it (§3.3). Faster steps only save energy if they are spent on a lower clock at the same latency budget, or if
  they lower power at the same clock.
- **Expected size:** modest. Below ~900 MHz, each 100 MHz is worth only ~2–4 W. The realistic room beyond B is
  **~3–6% J/correct** (§7).

## 2. Configs, and the path that actually runs

| | A (stock, frozen baseline) | **B (decided 2026-12-19)** |
|---|---|---|
| Flags | baseline command | `--quantization fp8 --linear-backend marlin`, clock locked at 650 MHz (driver 660) |
| Linears (144) | CUTLASS bf16 wmma + cuBLAS gemv | `MarlinFP8ScaledMMLinearKernel`, W8A16, per-tensor weight scale |
| Activation quant | none | none (log: "runs … activations as unquantized") |
| lm_head, embedding | bf16 | bf16 (CUTLASS bf16 wmma for lm_head) |
| Attention | FlashAttention 2 split-KV + `reshape_and_cache_flash` | same |
| Execution | CUDA graphs (FULL_AND_PIECEWISE) | same |
| J/correct (3 repeats) | 90.2, range [89.9, 90.7] | **56.11, range [55.09, 56.67], −37.8%** |

B's repeats: `marlin-clk650-20261219-215914-c36fa1`, `-220559-`, `-221336-` (3/3 PASS, p95 8.66–8.83 s, cap 9.18 s).
FP8 CUTLASS @ 750 MHz tied on mean (56.14) but failed latency in 2 of 3 repeats, so it was rejected.

Method: Nsight Systems kernel times plus modelled bytes. `ncu` is unavailable (GPU performance counters are restricted
to root). Bandwidth = modelled bytes ÷ measured kernel time, against a measured read peak of 561.3 GB/s (`kernel/bw_peak.py`).
vLLM 0.35.0.

## 3. Where time goes

### 3.1 Share of GPU kernel time

| Category | A @ default | FP8 CUTLASS @ default | **B: Marlin @ 660** |
|---|---|---|---|
| Per-layer weight GEMMs | 90.0% (all GEMMs) | 71.8% | **66.2%** |
| lm_head (bf16) | (included above) | 12.8% | 10.4% |
| Attention | 6.2% | 8.0% | **14.4%** |
| Activation quant | – | 4.1% | – |
| Norms | 2.1% | – | 4.8% |
| Copies / activation / other | ~1.6% | rest | 3.4% |

These are shares of time. Time share is not energy share, and this proposal does not assume it is.
Profiles: `profile-stock-20261210-222509`, `profile-fp8-20261210-222940`, `profile-marlin-clk650-20261219-222109`.

### 3.2 Per decode step

| | bf16 default | bf16 900 | FP8 CUTLASS default | FP8 CUTLASS 900 | **B: Marlin 660** |
|---|---|---|---|---|---|
| Kernel time per step | 17.01 ms | 24.92 ms | 11.07 ms | 17.43 ms | **18.25 ms** |
| Weight-GEMM time per step | 15.31 ms | 21.24 ms | 9.36 ms | 13.80 ms | **14.10 ms** |
| Per-layer GEMM bandwidth | 94% | 67% | 81% | 54% | **53%** |
| lm_head bandwidth | – | – | 98% | 76% | 71% |
| Mean running batch | 5.9 | 8.6 | 4.0 | 6.2 | 6.5 |

Modelled bytes per step at B: 4.41 GB (per-layer linears 3.64 GB FP8 + lm_head 0.78 GB bf16). KV is ~3% of bytes.

### 3.3 Why speed alone saves nothing here

- At 1.5 req/s, kernels occupy 59.0–59.5 s of every 60 s profiled window, for bf16, CUTLASS FP8 and Marlin alike.
- Whole-run energy ≈ mean power × a ~142 s window set by the arrival schedule.
- The FP8 clock sweep shows J/correct tracking mean power: 66.9 W @ 600 → 51.9; 72.4 W @ 750 → 55.5; 74.5 W @ 900 → 57.7;
  109.2 W @ 1800 → 83.0.
- **Marlin vs CUTLASS** shows the catch. Marlin is ~0.7 s faster at p95 at the same clock, but it drew the same power at
  750 MHz (72.4 W both) and more at 900 MHz (77.3 vs 74.5 W). It saved energy only by passing latency at 660 MHz, where
  CUTLASS failed.

## 4. Candidates screened

| Candidate | What it could remove at B (modelled) | Decision |
|---|---|---|
| **Per-layer W8A16 GEMM that stays near peak at low clock** | 12.15 → ~7.2 ms/step at 90% of peak: **−4.9 ms, ~27% of step time** | **Pick** |
| Attention (FA2 split-KV) at low clock | 14.4% of time, ~2.6 ms/step; KV is only ~3% of bytes, so the loss is compute/latency-bound, not bytes | Second target; not now |
| FP8-KV attention | ≤ ~4%; FP8-KV at default clock showed no energy change (16,018 vs 16,049 J) | Reject |
| FP8 lm_head | 0.78 → 0.39 GB/step, ~0.8 ms at B; logit-accuracy risk | Optional later ablation |
| Fused norms / SiLU | norms 4.8% (already Inductor-fused Triton), activation 0.8% | Reject: small, already fused |
| bf16 GEMM, faster | B does not use bf16 | Reject |

## 5. What vLLM already does, and the remaining gap

- **CUTLASS W8A8** (the default for FP8 on sm_89): converts activations to FP8 with a separate kernel each step, then
  runs FP8 tensor cores. 81% of peak at default clock, 54% at 900 MHz.
- **Marlin W8A16** (`--linear-backend marlin`, already in B): no activation conversion; converts FP8 weights to bf16
  in registers; tuned for small M. It is faster than CUTLASS at low clock, but its per-layer GEMMs still reach only
  **53% of peak at 660 MHz**. Its speed edge comes from dropping activation conversion, not from better bandwidth.
- **The remaining gap:** at low clock, neither kernel issues memory loads fast enough to saturate DRAM. The SMs are the
  bottleneck: address math, weight conversion, tile setup and reduction cost too many cycles per byte. The bet is that a kernel
  shaped for this case (M ≤ 16, wide split-K so every SM has many independent loads in flight, minimal conversion math,
  one pass over the weights) needs fewer SM cycles per byte.
- **Integration hook (checked in the 0.35.0 source):** `vllm/model_executor/kernels/linear/__init__.py` can append a
  kernel class to the CUDA FP8 kernel list. `--linear-backend` already selects among registered kernels.

## 6. Design (one operation)

- Triton kernel `y = x @ dequant(W_fp8)ᵀ`: x bf16 [M, K], M ∈ 1..16, FP8 e4m3 weights, per-tensor scale (the scale is applied once per output, not per element).
- Weights are streamed once with wide vector loads. Split-K gives ≥ 2–4 CTAs per SM on each of the four shapes (qkv 2560×6144,
  o 4096×2560, gate_up 2560×19456, down 9728×2560; to be confirmed from the loaded model). The reduction is in fp32.
- Weight conversion: FP8 → bf16 in registers with the cheapest exact conversion available on sm_89.
- Block sizes are tuned per shape on the **discovery set only** (§9). Optional: tune for measured energy instead of time.
- Same weight bytes as B's FP8 weights. Activations stay bf16, so precision matches Marlin W8A16.
- **Integration:** a kernel class registered with vLLM's FP8 kernel list at server start, through a vLLM plugin. It
  replaces Marlin for the 144 linears only. It must run inside the decode CUDA graphs; nsys must show it in graph replays and
  no Marlin kernels.

## 7. Bound on the end-to-end benefit

**Mechanism (modelled):** at 660 MHz, step time goes 18.25 → ~13.3 ms if the per-layer GEMMs reach 90% of peak. That is
the speed CUTLASS FP8 had at roughly 1200 MHz (p95 5.63 s there), so the latency cap (9.18 s) should then bind at a
clock well below 660 MHz.

**Energy (measured power points, FP8):** 600 MHz 66.9 W; 660 MHz 70.5–71.4 W (B repeats); 750 MHz 72.4 W.

| Where C ends up passing latency | Power vs B (~71 W) | Expected J/correct saving vs B |
|---|---|---|
| 600 MHz | 66.9 W | ~5–6% |
| ~500 MHz | unmeasured; extrapolated ~62–64 W | ~10% (needs measuring) |
| same clock as B (660) | same or higher | ~0 (Marlin's lesson) |

- About 65 W at 600 MHz does not scale with the graphics clock (memory, caches, display), so savings shrink quickly below that.
- **Realistic expectation: 3–6% beyond B.** That is enough to fall below B's range (needs < 55.09 J/correct) only if
  the kernel lets the run pass latency at ≤ ~600 MHz and does not raise power there.
- **Integration cost:** about 2–3 days (kernel, tests, plugin, graph-capture check) of the ~5 working days to 24 Dec.

### 7.1 Conflict with plan.md that needs a decision

plan.md defines **C = B's settings unchanged + kernel** as the headline (`1 − E_C/E_B`), and says "any joint retuning
after adding the kernel is reported separately". Under §3.3, C at B's own clock is expected to save **~0**: the kernel's
benefit only appears once the clock is lowered, and that is a settings change.

Proposed reporting, which keeps plan.md's rule:
- **C (headline, per plan.md):** B's flags and 660 MHz + kernel. Expected ≈ 0, possibly slightly negative or positive.
  Reported as is.
- **C\* (retuned, reported separately):** the kernel at the lowest clock that passes the judge, found on the discovery set.
  This is where the bet is tested.
- **Fair-comparison control:** B itself was already tuned to its lowest passing clock, so C\* vs B compares two configs
  each at its own best clock.

**Decided by the user, 2026-12-19, before any kernel result: report both C (headline) and C\* (separately).**

## 8. Falsifiable predictions

1. **Isolated GEMM (microbenchmark):** at 660 MHz and M ∈ {1, 4, 8, 16}, the Triton kernel reaches ≥ 75% of the read peak
   on all four shapes, while Marlin reaches ≤ 60%. *Rejected if* the Triton kernel is also ≤ 60% at 660 MHz, i.e. the
   low-clock limit is not fixable by tile design.
2. **Clock dependence:** the Triton kernel's bandwidth advantage over Marlin grows as the clock falls (1800 → 1200 → 900 → 660 → 500).
   *Rejected if* the gap is flat or shrinks.
3. **Power at the same clock:** at 660 MHz, isolated GEMM loops of the Triton kernel draw no more than +2 W over Marlin per
   unit time, and ≥ 25% less energy per GEMM. *Rejected if* power rises in proportion to the speed-up (the Marlin pattern).
4. **End to end (C\*):** C\* passes the judge 3/3 at a clock ≤ 600 MHz with J/correct below B's range (< 55.09).
   *Rejected if* C at 660 MHz does not cut step time by ≥ 20% (nsys), or C\*'s best passing point is inside B's range.
5. **Headline C (B's clock):** |1 − E_C/E_B| ≤ 2%. *Surprising if* C saves more than 2% at B's clock; that would mean the
   faster kernel lowers power at a fixed clock.

## 9. Validation plan (plan.md 5b and 5c)

**Discovery set:** the primary trace (`trace/trace_r1.5.jsonl`) and the profiled decode shapes (M 1–10, the 4 linear shapes).
**Held-out sets (Step 6b, need user approval before building):** held-out GSM8K questions, held-out shapes (M 11–16, other K/N),
and the secondary arrival pattern (3 req/s).

1. **Correctness:** compare with Marlin's output and with a bf16 reference (dequantized weights × bf16 activations)
   on the 4 shapes × M ∈ 1..16, plus edge cases: M = 1, K not a multiple of the block, tiny and large scales. Tolerance:
   relative max-abs error vs the bf16 reference ≤ Marlin's own error + 1e-3.
2. **Isolated microbenchmark:** time, bandwidth and energy (10 Hz power over ≥ 10 s loops) at 1800, 1200, 900, 660, 500 MHz, vs Marlin.
3. **Integration:** nsys shows the kernel in CUDA-graph replays and no Marlin kernels; one short trace run produces the same
   accuracy band.
4. **A/B/C:** C (B's clock) and C\* (lowest passing clock), each 3 repeats interleaved with B, frozen judge, raw evidence committed.
5. **Ablations:** (i) kernel at B's clock (speed only); (ii) kernel at lower clocks (the clock curve); (iii) split-K on/off
   and block size, to show which change gives the bandwidth.
6. **Where it holds:** vary the clock (curve above), batch (held-out shapes) and arrival rate (secondary trace).

## 10. Open items

- [x] Config B decided: FP8 Marlin @ 650 MHz, 56.11 J/correct, range [55.09, 56.67].
- [x] B profiled at its clock (`profile-marlin-clk650-20261219-222109`).
- [x] Marlin W8A16 checked; it is in B, not C.
- [x] Kernel-registration hook exists in vLLM 0.35.0.
- [x] User decision on §7.1: report both C and C\* (2026-12-19).
- [x] User approved building the held-out sets (2026-12-19).
- [ ] Confirm the four linear shapes from the loaded model before writing the microbenchmark.

## 11. Outcome of the first microbenchmark and the follow-up (2026-12-20)

- `kernelbench-20261220-140307`: the time-tuned Triton kernel is ~10% faster than Marlin at ≤ 900 MHz, but uses
  **+4 to +10% energy per GEMM** (+8 to +20 W while running). Predictions 1 and 3 are rejected; 2 holds weakly.
- The user chose one bounded energy-first iteration: a small-batch CUDA-core path (no 16-row padding) and energy-tuned tiles.
  **Kill criterion (fixed before the run):** at 660 MHz, no shape ≥ 3% below Marlin's energy per call (mean over
  M = 1, 4, 8, 10) → stop and report null. Integrate only if the layer sum is also ≥ 3% below Marlin.

