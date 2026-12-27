"""
kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py — PURPOSE
=====================================================
Runs kernel/head.py inside vLLM 0.35.0 (config C) through vLLM's own plugin mechanism; no vLLM file is edited. vLLM finds the plugin
when this folder is on PYTHONPATH (the .dist-info folder declares the entry point), and it does nothing unless TWO_PASS_CAUCHY_SCHWARZ=1.
harness/run.py sets both for `--head two-pass-cauchy-schwarz`.

Only the last step of decoding changes: hidden states -> token. It is used when every request in the batch is plain greedy: temperature 0
and no logprobs, penalties, grammar, masks, speculation or sharding. Any other batch takes vLLM's normal path, untouched.

It refuses to start (an error, not a silent fallback) on another vLLM version, with LoRA, or on an output head it cannot bound. If vLLM
replaces the weights while serving (reload or weight transfer), the packed copy is stale: the head switches off and vLLM's own path runs.

TWO_PASS_CAUCHY_SCHWARZ_STATS=<file.json>   how many steps used the kernel and how many fell back (proof that it really ran)
TWO_PASS_CAUCHY_SCHWARZ_VERIFY=1            also run vLLM's own head on every step and count different tokens (never for energy runs)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VLLM = "0.35.0"                   # the plugin replaces two methods of an internal class: checked against this version only
MAX_M = 64
EVERY = 200                       # steps between writes of the stats file


def eligible(runner, hidden_states, batch, grammar) -> bool:
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    s, head = runner.sampler, runner._head
    if head is None or hidden_states.dtype != head.h.w.dtype or hidden_states.shape[-1] != head.k:
        return False
    if (grammar is not None or runner.batch_sharder is not None or runner.masked_token_ids is not None or type(s) is not Sampler
            or batch.num_reqs == 0 or batch.num_draft_tokens != 0 or batch.logits_indices.shape[0] != batch.num_reqs
            or batch.num_reqs > MAX_M or s.trace_replay_state is not None or s.compute_nans or s.return_sampling_mask):
        return False
    idx = batch.idx_mapping_np
    return bool((s.sampling_states.temperature.np[idx] == 0.0).all() and not s.needs_logits_processing[idx].any()
                and s.get_logprobs_dims(idx) is None)


def register() -> None:
    if os.environ.get("TWO_PASS_CAUCHY_SCHWARZ") != "1":
        return
    if str(REPO) not in sys.path:
        sys.path.append(str(REPO))
    import torch
    import vllm
    from vllm.logger import init_logger
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    from kernel.head import TwoPassCauchySchwarzFilter

    if vllm.__version__.split("+")[0] != VLLM:
        raise RuntimeError(f"Two-Pass Cauchy-Schwarz Filter: written for vLLM {VLLM}, found {vllm.__version__}. Unset TWO_PASS_CAUCHY_SCHWARZ to serve without it")
    if getattr(GPUModelRunner, "_two_pass_cauchy_schwarz", False):
        return
    GPUModelRunner._two_pass_cauchy_schwarz = True
    log = init_logger("vllm.two_pass_cauchy_schwarz")
    verify = os.environ.get("TWO_PASS_CAUCHY_SCHWARZ_VERIFY") == "1"
    stats_path = os.environ.get("TWO_PASS_CAUCHY_SCHWARZ_STATS")
    load_model, sample, replaced = GPUModelRunner.load_model, GPUModelRunner.sample, GPUModelRunner.on_target_weights_replaced

    def patched_load(self, *args, **kwargs):
        out = load_model(self, *args, **kwargs)
        w = self.model.lm_head.weight
        proc = self.model.logits_processor
        if (self.lora_config is not None or getattr(self.model.lm_head, "bias", None) is not None or w.dtype != torch.bfloat16
                or w.shape[0] != self.vocab_size or proc.scale != 1.0 or proc.soft_cap is not None):
            raise RuntimeError(f"Two-Pass Cauchy-Schwarz Filter: unsupported lm_head {tuple(w.shape)} {w.dtype} (or LoRA, a bias, scaled logits)")
        with torch.inference_mode():
            self._head = TwoPassCauchySchwarzFilter(w.data, max_m=MAX_M)
            for m in range(1, 18):                                  # compile every launch variant before serving
                self._head(torch.ones(m, w.shape[1], dtype=torch.bfloat16, device=w.device))
        self._head_stats = {"filter_steps": 0, "filter_rows": 0, "fallback_steps": 0, "verify": verify, "verify_mismatches": None}
        self._head_cases = []
        self._head_bad = torch.zeros((), dtype=torch.int64, device=w.device)
        log.info("Two-Pass Cauchy-Schwarz Filter active: screen reads %.3f GB per step instead of %.3f GB", self._head.bytes_read / 1e9, w.numel() * 2 / 1e9)
        return out

    def patched_replaced(self):
        if self._head is not None:
            log.warning("Two-Pass Cauchy-Schwarz Filter switched off: the model's weights were replaced, its packed copy is stale")
            self._head = None
        return replaced(self)

    def patched_sample(self, hidden_states, input_batch, grammar_output):
        st = self._head_stats
        if not eligible(self, hidden_states, input_batch, grammar_output):
            st["fallback_steps"] += 1
            if verify:
                idx = input_batch.idx_mapping_np
                log.info("Two-Pass Cauchy-Schwarz Filter fallback: reqs %s, logits %s, temperature %s, processing %s", input_batch.num_reqs,
                         tuple(input_batch.logits_indices.shape), self.sampler.sampling_states.temperature.np[idx][:4],
                         self.sampler.needs_logits_processing[idx][:4])
            return sample(self, hidden_states, input_batch, grammar_output)
        tokens = self._head(hidden_states[input_batch.logits_indices]).to(torch.int64)     # a copy: the buffer is reused next step
        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(input_batch.num_reqs), input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.req_states.prefill_len.gpu)
        st["filter_steps"] += 1
        st["filter_rows"] += int(input_batch.num_reqs)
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
        if stats_path and (st["filter_steps"] + st["fallback_steps"]) % EVERY == 0:
            if verify:
                st["verify_mismatches"] = int(self._head_bad)
            Path(stats_path).write_text(json.dumps(st) + "\n")
        out = SamplerOutput(sampled_token_ids=tokens.view(-1, 1), logprobs_tensors=None, num_nans=None, num_sampled=num_sampled,
                            num_rejected=num_rejected, sampling_mask_tensors=None)
        return out, num_sampled, num_rejected

    GPUModelRunner._head = None                                         # until load_model has packed one
    GPUModelRunner.load_model, GPUModelRunner.sample = patched_load, patched_sample
    GPUModelRunner.on_target_weights_replaced = patched_replaced
