"""
kernel/act_range.py — PURPOSE
=============================
Gate 0 of the FP16 experiment (worklog 2026-12-26): are the inputs of Qwen3-4B's 144 per-layer linears small enough for FP16?

Replays the primary questions together with config B's own archived answers through the bf16 model (teacher forcing, one
forward pass per question) and records, for the input of every qkv / o / gate_up / down linear, the largest |x| and how much
of the input would be lost below FP16's range. Prompt and answer positions are reported separately, because decode only sees
answer positions. Never touches the held-out questions. Saves real gate_up inputs for the correctness check.

    python -m kernel.act_range --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
FP16_MAX, FP16_MIN_NORMAL, FP16_MIN = 65504.0, 2.0**-14, 2.0**-24
KINDS = {"q_proj": "qkv", "o_proj": "o", "gate_proj": "gate_up", "down_proj": "down"}   # vLLM's fused names


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from harness.gpu import gpu_lock

    rec = next(r for r in map(json.loads, (REPO / "results/b_repeats.jsonl").read_text().splitlines())
               if "marlin" in r["run_id"])
    answers = {o["id"]: o["text"] for o in map(json.loads, (REPO / rec["outputs_path"]).read_text().splitlines())}
    trace = [json.loads(x) for x in (REPO / "trace/trace_r1.5.jsonl").read_text().splitlines()][:a.limit]
    with gpu_lock(), torch.inference_mode():
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        stats, keep, cur = {}, [], {}

        def hook(layer, kind):
            def f(_mod, args):
                x = args[0][0].float().abs()
                for part, y in (("prompt", x[:cur["n"]]), ("answer", x[cur["n"]:])):
                    s = stats.setdefault((kind, part), {"max": 0.0, "layer": -1, "n": 0, "over": 0, "sub": 0, "lost": 0})
                    mx = y.max().item()
                    if mx > s["max"]:
                        s["max"], s["layer"] = mx, layer
                    s["n"] += y.numel()
                    s["over"] += int((y > FP16_MAX).sum())
                    s["sub"] += int(((y > 0) & (y < FP16_MIN_NORMAL)).sum())
                    s["lost"] += int(((y > 0) & (y < FP16_MIN)).sum())
                if kind == "gate_up" and layer in (0, 6, 17, 35) and cur["i"] < 10:
                    keep.append((layer, args[0][0, -1].clone().cpu()))
            return f

        found = 0
        for name, mod in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in KINDS:
                mod.register_forward_pre_hook(hook(int(name.split(".")[2]), KINDS[leaf]))
                found += 1
        assert found == 144, found
        for i, item in enumerate(trace):
            prompt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n = len(tok(prompt).input_ids)
            ids = tok(prompt + answers[item["id"]], return_tensors="pt").input_ids.cuda()
            cur.update(i=i, n=n)
            model.model(ids)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({layer: torch.stack([x for l2, x in keep if l2 == layer]) for layer in (0, 6, 17, 35)}, out / "gate_up_inputs.pt")
    rows = [{"linear": k, "part": part, **s, "headroom": FP16_MAX / s["max"]} for (k, part), s in stats.items()]
    (out / "act_range.json").write_text(json.dumps({"answers_from": rec["run_id"], "questions": len(trace), "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['linear']:<8} {r['part']:<7} max |x| {r['max']:>10.2f} (layer {r['layer']:>2})  headroom {r['headroom']:>8.1f}x  "
              f"over {r['over']}  subnormal {r['sub'] / r['n']:.3%}  lost {r['lost'] / r['n']:.4%}  n {r['n']:.2e}")
    print("GATE 0", "PASS" if max(r["max"] for r in rows) < FP16_MAX / 4 else "FAIL")


if __name__ == "__main__":
    main()
