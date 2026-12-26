# Can we spend fewer instructions unpacking FP8 weights?

**Kernel engineering proposal, 26 December 2026.** This is a new experiment for consideration. The [original W8A16 stop decision](../worklog.md) stands. No implementation, GPU run or change to the original experiment is implied.

## Start with one line

In [w8a16.py](../kernel/w8a16.py#L124), each tile converts compressed weights before feeding the tensor cores.

```python
acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)))
```

A cached Ada build matching the gate/up tensor-core tile emits FP8 → FP16 → FP32 → BF16 for that cast. The final machine code also contains unpack, conversion and pack instructions before the matrix multiply. This gives us a specific hypothesis to test. The instruction sequence alone cannot explain a wattage difference.

The [deciding benchmark](../results/kernel_bench.jsonl), run `kernelbench-20261225-223359`, gives the following starting point at 660 MHz for the gate/up projection at M=8, the most frequent full graph size in the [B profile](graphs.csv).

| Implementation | CUDA time | Loop power | Energy per call |
|---|---:|---:|---:|
| Marlin | 138.0 µs | 82.8 W | 11.44 mJ |
| Existing tensor-core Triton | 132.9 µs | 92.7 W | 12.33 mJ |

Time and power were collected in separate loops. Use fresh paired measurements for decisions. Across the four measured sizes gate/up accounts for roughly three quarters of the net excess energy in the four-projection sum. Its selected tile already uses split-K of one, so optimizing the separate reduction cannot fix this case.

## Proposed experiment

**Prediction.** Moving part of the FP8 conversion into one-time weight preparation will reduce the conversion work in the inner loop. If that work is a material source of the power gap, watts should fall at comparable call time. If instructions fall but energy stays flat, report that finding.

Keep the same FP8 E4M3FN values, BF16 activations, FP32 accumulator, two logical shard scales, output dtype and clock. The input is M × 2560 and the weight matrix is 19456 × 2560. Start with the recorded 16 × 64 × 128 tile, four warps, no split-K. Leave other operators alone.

| Variant | One change to examine | What it tests |
|---|---|---|
| T0 | Rebuild current Triton with exact launch settings | Reproducibility |
| T1 | Specialize K and N, remove only provably unnecessary bounds checks, retain the M mask | Indexing and predicate overhead |
| T2 | Keep T1 and unpack packed bytes in registers with integer operations and a compensating scale | Conversion overhead |
| T3, only if warranted | Reorder the same bytes at load time to match the tensor-core operand layout | Shuffles, memory access and register pressure |
| Reference | vLLM Marlin with the same input values | Production comparison |

First build T2 as a small conversion test. Explore placing the sign, exponent and mantissa bits into BF16 lanes and compensating the exponent offset in the scale. [vLLM’s Marlin FP8 preparation](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/utils/marlin_utils_fp8/) already uses exponent compensation. Credit that technique. The engineering question is whether your Triton implementation can close the measured gap on this shape. Inspect the emitted code before considering inline PTX.

## What to prove

1. **Correctness.** Check all 256 FP8 byte patterns against a trusted decode after restoring the scale. Include signed zeros, subnormal values, extremes and explicit handling of NaNs. Very small intermediate values may be lost during multiplication or accumulation, even if unpacking alone works. Test actual tensor-core outputs against the existing reference and Marlin using the exact launches, distinct gate/up scales, cancellation, graph replay and representative activations. Preserve the original tolerance and H3 holdout.
2. **Mechanism.** Compare disassembly of the same steady-state loop per tile, register count, spills, vector loads, conversions and matrix instructions. A shorter instruction listing alone is insufficient. Check whether the optimized kernel just moved the work elsewhere.
3. **Energy.** Measure Marlin against itself first. Use the same rotating cold weights and input data, pre-roll under load, alternate implementation order, and repeat independent 20–30 s blocks. Archive actual window boundaries, completed calls, field timestamps, temperature, observed clocks and exact compiled binaries. Compare joules per call, watts and latency. Report one-time packing time and memory separately.
4. **Decision.** A useful learning result is a verified reduction in instructions with an explanation of its measured impact. A competitive result requires a repeatable advantage over Marlin outside measurement variation at comparable speed. A gate/up-only win must save roughly 6.45% there to reduce the historical four-projection sum by 3%, assuming all other projections stay on Marlin. This is a model based on equal weighting of M=1,4,8,10. It does not predict a 3% serving improvement. Respect the existing stop rule and agree on a new proposal before any integration.
5. **Portfolio.** Show the original source line, the generated GPU instructions before and after, one correctness table, and a plot of power versus latency including Marlin. Only claim lower J/correct after verified graph execution and interleaved, judge-passing B/C serving runs.

## Local evidence

The local cache file below matches the tile, output type, source location and architecture. The benchmark did not archive a binary hash, so exact identity with the timed binary is unverified. The cache is machine-local and may be evicted.

```bash
base="$HOME/.triton/cache/4QDH6ULG6HNSO76EMC4H2TBONVWKIIQ2ZR5CEDCK5WQGKZCGRHQA/w8a16_partial"
sha256sum "$base.cubin"
grep -E 'cvt.rn.f16x2.e4m3x2|cvt.f32.f16|cvt.rn.bf16.f32' "$base.ptx"
cuobjdump -res-usage "$base.cubin"
cuobjdump -sass "$base.cubin" | grep -E 'F2FP|HADD2.F32|HMMA'
```

Inspected cubin SHA-256 `4b28fe57e8e92a12c45066057b21415522fcbf06a554dcc12e64049cc177dfc4`. The disassembly includes `F2FP.F16.E4M3.UNPACK_B`, `HADD2.F32`, `F2FP.BF16.F32.PACK_AB` and `HMMA.16816.F32.BF16`.
