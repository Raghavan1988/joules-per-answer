"""
kernel/step_timer/step_timer_plugin.py — PURPOSE
================================================
Times every step of vLLM's GPU model runner from inside the serving process. Used by kernel/step_time.py; does nothing unless
STEP_TIMER=<file.jsonl> is set. It works the same with or without our output head, so B and C carry the same (tiny) overhead.

Each step puts one CUDA event in the GPU's queue when it starts and one when its token has been chosen. Nothing waits for them:
they are read later, in blocks. One line per step:
  n, tokens    requests and tokens scheduled in this step (n = tokens = 8 is a pure decode step at batch 8)
  period_ms    end of the previous step -> end of this one, on the GPU's own clock: the full step, any idle gap included
  span_ms      start -> end of this step on the GPU
  t            host clock (time.monotonic) when the step was submitted
  after_flush  this step follows a read-out of the events, so its period includes that work: leave it out
"""
from __future__ import annotations

import json
import os

FLUSH = 250                                            # steps between read-outs


def register() -> None:
    path = os.environ.get("STEP_TIMER")
    if not path:
        return
    import time

    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_step_timer", False):
        return
    GPUModelRunner._step_timer = True
    execute_model, sample_tokens = GPUModelRunner.execute_model, GPUModelRunner.sample_tokens
    s = {"cur": None, "prev_end": None, "rows": [], "flushed": False}

    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def timed_execute(self, scheduler_output, *args, **kwargs):
        n = len(scheduler_output.num_scheduled_tokens)
        s["cur"] = (n, int(scheduler_output.total_num_scheduled_tokens), time.monotonic(), event()) if n else None
        return execute_model(self, scheduler_output, *args, **kwargs)

    def timed_sample(self, *args, **kwargs):
        out = sample_tokens(self, *args, **kwargs)
        if s["cur"] is None:
            return out
        end = event()
        s["rows"].append((*s["cur"], end, s["prev_end"], s["flushed"]))
        s["cur"], s["prev_end"], s["flushed"] = None, end, False
        if len(s["rows"]) >= FLUSH:
            end.synchronize()
            with open(path, "a") as f:
                for n, tokens, t, start, stop, prev, after in s["rows"]:
                    f.write(json.dumps({"n": n, "tokens": tokens, "t": t, "span_ms": start.elapsed_time(stop),
                                        "period_ms": prev.elapsed_time(stop) if prev else None, "after_flush": after}) + "\n")
            s["rows"], s["flushed"] = [], True
        return out

    GPUModelRunner.execute_model, GPUModelRunner.sample_tokens = timed_execute, timed_sample
