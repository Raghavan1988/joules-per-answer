# Held-out sets (Step 6b), declared 2026-12-19, before any kernel result

Approved by the user on 2026-12-19. Nothing here changes after a kernel result is seen. The kernel's block sizes, split-K
and clock (C\*) are chosen on the **discovery set** only. The held-out sets are run once the implementation and C\*'s clock
are fixed.

## Discovery set (used for tuning)

- Primary trace `trace/trace_r1.5.jsonl` (200 GSM8K test questions, seed 0, 1.5 req/s).
- Decode shapes from the B profile: M = 1–10 rows, the four Qwen3-4B linear shapes (qkv, o, gate_up, down).
- Clocks 1800, 1200, 900, 660 and 500 MHz for the microbenchmark.

## Held-out sets

| Set | What | File / definition |
|---|---|---|
| H1 questions | 200 GSM8K test questions **disjoint** from the primary 200 (seed 1 for the questions); **same** arrival schedule as the primary (arrival seed 0, 1.5 req/s), so only the questions change | `trace/heldout_r1.5.jsonl` (+ `.meta.json`; dataset revision `740312add88f…`) |
| H2 arrival pattern | the existing secondary trace: the primary's questions at 3 req/s | `trace/trace.jsonl` |
| H3 shapes | microbenchmark only: M = 11–16 on the four linear shapes, plus M = 1–16 on lm_head-like K = 2560, N = 151,936 (not used in serving; a shape-generalisation check) | defined here |

## How they are judged

- **H1 and H2:** fresh **A (stock) × 3** and **B × 3** on each trace, then C and C\* × 3, interleaved. Each config is compared
  with that trace's own A, using the same rules as the frozen judge (accuracy ≥ A − 1 pt, p95 ≤ 1.25 × A, tokens ≥ 95% of A,
  energy scope and integrity). Reported: `1 − E_C/E_B`, `1 − E_C*/E_B`, and whether C\* still passes latency at its
  discovery-chosen clock. **A failing C\* on held-out is reported as a failure, not retuned.**
- **H3:** numerical correctness (same tolerance as PROPOSAL §9.1) and bandwidth vs Marlin at 660 MHz. No thresholds are
  changed after the run.

## Open issue: the frozen judge

After the freeze, the judge loads only the primary baseline run_ids from `judge/experiment.json`, so it cannot currently
judge H1 or H2 against their own baselines. Changing `judge/` needs the user's approval (AGENTS.md hard rule 1). See
the worklog entry of 2026-12-19.
