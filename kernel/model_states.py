"""
kernel/model_states.py — PURPOSE
================================
Hidden states and output-head weights of another model, in the format kernel/check_head.py and kernel/bench_head.py read (--cache).
The answers come from that model's own harness run, so the states are the ones it produces on this workload.

    python -m kernel.model_states --results results/side_qwen3-1.7b.jsonl --out <states.pt>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="JSONL of harness runs; the first ok run is used")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from harness.gpu import gpu_lock

    rec = next(r for r in map(json.loads, Path(a.results).read_text().splitlines()) if r["status"] == "ok")
    name = rec["config"]["model"]
    answers = {o["id"]: o["text"] for o in map(json.loads, (REPO / rec["outputs_path"]).read_text().splitlines())}
    trace = [json.loads(x) for x in (REPO / rec["trace_path"]).read_text().splitlines()]
    with gpu_lock(), torch.inference_mode():
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
        hs = []
        for item in trace:
            prompt = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n = len(tok(prompt).input_ids)
            ids = tok(prompt + answers[item["id"]], return_tensors="pt").input_ids.cuda()
            hs.append(model.model(ids).last_hidden_state[0][n - 1:-1])
        h, w = torch.cat(hs), model.lm_head.weight.detach()
        torch.save({"h": h.cpu(), "w": w.cpu().clone(), "src": f"{name} {rec['run_id']}"}, a.out)
        print(f"{name}: {tuple(h.shape)} states, head {tuple(w.shape)} {w.dtype}, answers from {rec['run_id']}")


if __name__ == "__main__":
    main()
