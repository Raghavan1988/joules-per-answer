"""
kernel/head_screen.py — PURPOSE
===============================
Feasibility of a screened output head (worklog 2026-12-26): score all tokens with low-bit weights, keep the top K, re-score those
with the original BF16 weights. Two questions, on real hidden states from the primary questions and B's archived answers:
  * recall: is every token that ties for the best BF16 score inside the low-bit top K?
  * bound: how often can an error bound PROVE it, so no fallback to the full head is needed?
        exact_i <= screen_i + sum_g ||W_ig - Q_ig|| * ||x_g||        (Cauchy-Schwarz per group of hidden dimensions)
No kernel is run and nothing is timed. Never touches the held-out questions.

    python -m kernel.head_screen --out <file.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
KS = (1, 8, 32, 64, 256, 1024)
BOUND_GROUPS = (2560, 128, 32)


def quant_int(w, bits: int, group: int):
    """Symmetric integer quantization, one scale per `group` weights, best of a few clip ratios by squared error."""
    top = 2 ** (bits - 1) - 1
    g = w.reshape(w.shape[0], -1, group)
    peak = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best, err = None, None
    for clip in (1.0, 0.9, 0.8, 0.7, 0.6):
        s = peak * clip / top
        q = (g / s).round().clamp(-top, top) * s
        e = (q - g).square().sum(-1, keepdim=True)
        best, err = (q, e) if best is None else (torch.where(e < err, q, best), torch.minimum(e, err))
    return best.reshape(w.shape)


def quant_fp8(w):
    s = w.abs().max() / 448.0
    return (w / s).to(torch.float8_e4m3fn).float() * s


FORMATS = {"int4 per row": (lambda w: quant_int(w, 4, 2560), 0.5), "int4 per 128": (lambda w: quant_int(w, 4, 128), 0.5 + 2 / 128),
           "int4 per 32": (lambda w: quant_int(w, 4, 32), 0.5 + 2 / 32), "int8 per row": (lambda w: quant_int(w, 8, 2560), 1.0),
           "FP8 per tensor": (quant_fp8, 1.0)}


def hidden_states():
    """Final hidden state at every position that predicts an answer token, the token B produced there, and the head."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rec = next(r for r in map(json.loads, (REPO / "results/b_repeats.jsonl").read_text().splitlines()) if "marlin" in r["run_id"])
    answers = {o["id"]: o["text"] for o in map(json.loads, (REPO / rec["outputs_path"]).read_text().splitlines())}
    trace = [json.loads(x) for x in (REPO / "trace/trace_r1.5.jsonl").read_text().splitlines()]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    hs, nxt = [], []
    for item in trace:
        prompt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        n = len(tok(prompt).input_ids)
        ids = tok(prompt + answers[item["id"]], return_tensors="pt").input_ids.cuda()
        h = model.model(ids).last_hidden_state[0]
        hs.append(h[n - 1:-1])
        nxt.append(ids[0, n:])
    w = model.lm_head.weight.detach().clone()
    return torch.cat(hs), torch.cat(nxt), w, rec["run_id"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from harness.gpu import gpu_lock

    with gpu_lock(), torch.inference_mode():
        h, nxt, w, src = hidden_states()
        torch.cuda.empty_cache()
        x, w = h.float(), w.float()
        T, B = len(x), 256
        # exact scores, rounded to BF16 as the real head returns them; `floor` = lowest FP32 score that still rounds to the winner
        best, floor, tied, agree = [], [], [], 0
        for i in range(0, T, B):
            y = x[i:i + B] @ w.t()
            r = y.to(torch.bfloat16).float()
            mx = r.amax(1, keepdim=True)
            t = r == mx
            tied.append(t.nonzero() + torch.tensor([i, 0], device="cuda"))
            floor.append(torch.where(t, y, torch.inf).amin(1))
            agree += int((y.argmax(1) == nxt[i:i + B]).sum())
        floor, tied = torch.cat(floor), torch.cat(tied)
        n_tied = torch.bincount(tied[:, 0], minlength=T)
        print(f"positions {T}  answers from {src}  argmax equals B's token {agree / T:.2%}  BF16 ties for first {(n_tied > 1).float().mean():.2%} "
              f"(largest tie {n_tied.max().item()})")
        rows = []
        for name, (quant, bpw) in FORMATS.items():
            q = quant(w)
            err = w - q
            norms = {g: err.reshape(len(w), -1, g).norm(dim=-1) for g in BOUND_GROUPS}
            worst = torch.zeros(T, dtype=torch.long, device="cuda")             # rank of the worst-placed tied winner
            need = {g: torch.zeros(T, dtype=torch.long, device="cuda") for g in BOUND_GROUPS}
            broken = 0
            for i in range(0, T, B):
                xb = x[i:i + B]
                s = xb @ q.t()
                sel = tied[(tied[:, 0] >= i) & (tied[:, 0] < i + B)]
                r, c = sel[:, 0] - i, sel[:, 1]
                rank = torch.cat([(s[r[j:j + B]] >= s[r[j:j + B], c[j:j + B]][:, None]).sum(1) for j in range(0, len(r), B)])
                worst.scatter_reduce_(0, sel[:, 0], rank, "amax")
                for g in BOUND_GROUPS:
                    ub = s + xb.reshape(len(xb), -1, g).norm(dim=-1) @ norms[g].t()
                    need[g][i:i + B] = (ub >= floor[i:i + B, None]).sum(1)        # tokens the bound cannot rule out
                    broken += int((ub[r, c] < floor[sel[:, 0]] - 1e-3).sum())      # must be 0: a true winner ruled out
            row = {"format": name, "gb_read": w.numel() * bpw / 1e9, "bound_violations": broken, "worst_rank": worst.max().item(),
                   "miss": {k: int((worst > k).sum()) for k in KS},
                   "unproven": {g: {k: (need[g] > k).float().mean().item() for k in KS} for g in BOUND_GROUPS},
                   "median_candidates": {g: need[g].median().item() for g in BOUND_GROUPS}}
            rows.append(row)
            print(f"\n{name:<15} reads {row['gb_read']:.2f} GB (BF16 0.78)  worst winner rank {row['worst_rank']}  bound violations {broken}")
            print("   missed positions   " + "  ".join(f"K={k}: {v}" for k, v in row["miss"].items()))
            for g in BOUND_GROUPS:
                print(f"   unproven, bound per {g:<5}" + "  ".join(f"K={k}: {v:.1%}" for k, v in row["unproven"][g].items())
                      + f"   median candidates {row['median_candidates'][g]}")
        Path(a.out).write_text(json.dumps({"positions": T, "answers_from": src, "tie_rate": (n_tied > 1).float().mean().item(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
