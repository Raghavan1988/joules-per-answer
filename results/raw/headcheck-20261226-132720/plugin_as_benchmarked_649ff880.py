"""
kernel/vllm_plugin/certified_head_plugin.py — PURPOSE
=====================================================
Runs kernel/head.py inside vLLM 0.35.0 (config C) through vLLM's own plugin mechanism; no vLLM file is edited. vLLM finds the plugin
when this folder is on PYTHONPATH (the .dist-info folder declares the entry point), and it does nothing unless CERTIFIED_HEAD=1.
harness/run.py sets both for `--head certified`.

Only the last step of decoding changes: hidden states -> token. It is used when every request in the batch is plain greedy: temperature 0
and no logprobs, penalties, grammar, masks, speculation or sharding. Any other batch takes vLLM's normal path, untouched.

CERTIFIED_HEAD_STATS=<file.json>   how many steps used the kernel and how many fell back (proof that it really ran)
CERTIFIED_HEAD_VERIFY=1            also run vLLM's own head on every step and count different tokens (never for energy runs)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MAX_M = 64
EVERY = 200                       # steps between writes of the stats file


def eligible(runner, batch, grammar) -> bool:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s = runner.sampler
    if (grammar is not None or runner.batch_sharder is not None or runner.masked_token_ids is not None or type(s) is not Sampler
            or batch.num_reqs == 0 or batch.num_draft_tokens != 0 or batch.logits_indices.shape[0] != batch.num_reqs
            or batch.num_reqs > MAX_M or s.trace_replay_state is not None or s.compute_nans or s.return_sampling_mask):
        return False
    idx = batch.idx_mapping_np
    return bool((s.sampling_states.temperature.np[idx] == 0.0).all() and not s.needs_logits_processing[idx].any()
                and s.get_logprobs_dims(idx) is None)


def register() -> None:
    if os.environ.get("CERTIFIED_HEAD") != "1":
        return
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    import torch
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from kernel.head import CertifiedHead

    if getattr(GPUModelRunner, "_certified_head", False):
        return
    GPUModelRunner._certified_head = True
    log = init_logger("vllm.certified_head")
    verify = os.environ.get("CERTIFIED_HEAD_VERIFY") == "1"
    stats_path = os.environ.get("CERTIFIED_HEAD_STATS")
    load_model, sample = GPUModelRunner.load_model, GPUModelRunner.sample

    def patched_load(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        w = self.model.lm_head.weight
        proc = self.model.logits_processor
        if w.dtype != torch.bfloat16 or w.shape[0] != self.vocab_size or proc.scale != 1.0 or proc.soft_cap is not None:
            raise RuntimeError(f"certified head: unsupported lm_head {tuple(w.shape)} {w.dtype}")
        with torch.inference_mode():
            self._head = CertifiedHead(w.data, max_m=MAX_M)
            for m in range(1, 18):                                  # compile every launch variant before serving
                self._head(torch.ones(m, w.shape[1], dtype=torch.bfloat16, device=w.device))
        self._head_stats = {"certified_steps": 0, "certified_rows": 0, "fallback_steps": 0, "verify": verify, "verify_mismatches": None}
        self._head_cases = []
        self._head_bad = torch.zeros((), dtype=torch.int64, device=w.device)
        log.info("certified head active: screen reads %.3f GB per step instead of %.3f GB", self._head.bytes_read / 1e9, w.numel() * 2 / 1e9)
        return out

    def patched_sample(self, hidden_states, input_batch, grammar_output):
        st = self._head_stats
        if not eligible(self, input_batch, grammar_output):
            st["fallback_steps"] += 1
            if verify:
                idx = input_batch.idx_mapping_np
                log.info("certified head fallback: reqs %s, logits %s, temperature %s, processing %s", input_batch.num_reqs,
                         tuple(input_batch.logits_indices.shape), self.sampler.sampling_states.temperature.np[idx][:4],
                         self.sampler.needs_logits_processing[idx][:4])
            return sample(self, hidden_states, input_batch, grammar_output)
        tokens = self._head(hidden_states[input_batch.logits_indices]).to(torch.int64)     # a copy: the buffer is reused next step
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.req_states.prefill_len.gpu)
        st["certified_steps"] += 1
        st["certified_rows"] += int(input_batch.num_reqs)
        if verify:
            ref = sample(self, hidden_states, input_batch, grammar_output)[0].sampled_token_ids[:, 0]
            wrong = (ref != tokens).nonzero()[:, 0].tolist()
            self._head_bad += len(wrong)
            if wrong and stats_path:
                x = hidden_states[input_batch.logits_indices]
                logits = self.model.compute_logits(x)
                for i in wrong:                                      # everything needed to replay the case offline
                    self._head_cases.append({"m": len(x), "row": i, "x": x.cpu(), "ref": int(ref[i]), "ours": int(tokens[i]),
                                             "ref_logits": (float(logits[i, ref[i]]), float(logits[i, tokens[i]]))})
                torch.save(self._head_cases, Path(stats_path).with_name("mismatches.pt"))
        if stats_path and (st["certified_steps"] + st["fallback_steps"]) % EVERY == 0:
            if verify:
                st["verify_mismatches"] = int(self._head_bad)
            Path(stats_path).write_text(json.dumps(st) + "\n")
        out = SamplerOutput(sampled_token_ids=tokens.view(-1, 1), logprobs_tensors=None, num_nans=None, num_sampled=num_sampled,
                            num_rejected=num_rejected, sampling_mask_tensors=None)
        return out, num_sampled, num_rejected

    GPUModelRunner.load_model, GPUModelRunner.sample = patched_load, patched_sample
