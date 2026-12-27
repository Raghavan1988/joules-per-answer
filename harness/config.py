"""
harness/config.py — PURPOSE
===========================
Defines a *configuration*: the set of energy levers (and cheat knobs) for one measured run, and turns it into
the exact `vllm serve ...` command line.

Every result record stores `config.to_dict()`, so a run can always be reproduced from its record alone.
`Config.key()` gives a short stable hash, used by the autotuner to skip configs that were already measured
(so a crashed sweep can be resumed without re-running everything).

The BASELINE is simply `Config()` with no arguments: stock vLLM, frozen model, default clocks.
Do not change the defaults below after Phase 1 — every comparison is against them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------------------------------------------------
# Frozen constants (plan.md "Fixed setup"). Changing any of these invalidates every baseline run.
# ---------------------------------------------------------------------------------------------------------------------
FROZEN_MODEL = "Qwen/Qwen3-4B"      # bf16 checkpoint; the default dtype in its config is bfloat16
MAX_MODEL_LEN = 4096                # from the baseline command in plan.md
GPU_MEMORY_UTILIZATION = 0.85       # from the baseline command in plan.md
SEED = 0                            # server-level seed; requests also send seed=0 (see client.py)
DEFAULT_PORT = 8000


@dataclass
class Config:
    """One point in the search space. `None` always means "leave vLLM / the GPU at its default"."""

    # --- lever 1: GPU clocks ------------------------------------------------------------------------------------------
    # Graphics clock in MHz, locked as min=max via `nvidia-smi -lgc X,X`. None = driver default (unlocked).
    clock_mhz: Optional[int] = None

    # --- lever 2: concurrency -----------------------------------------------------------------------------------------
    # vLLM `--max-num-seqs`: the most sequences the scheduler will run in one batch. None = vLLM default.
    max_num_seqs: Optional[int] = None

    # --- lever 3: FP8 -------------------------------------------------------------------------------------------------
    # quant="fp8" -> vLLM's *online dynamic* FP8 weight quantization (`--quantization fp8`). Ada (sm_89) has FP8
    # tensor cores; confirm with the installed vLLM's docs before trusting results (runbook Step 4).
    quant: Optional[str] = None
    # kv_dtype="fp8" -> FP8 KV cache (`--kv-cache-dtype fp8`). Halves KV memory -> more room for batching.
    kv_dtype: Optional[str] = None

    # --- lever 4: speculative decoding --------------------------------------------------------------------------------
    # spec="ngram" -> prompt-lookup (n-gram) speculation, no draft model needed.
    spec: Optional[str] = None
    spec_tokens: int = 4            # number of speculative tokens proposed per step

    # --- kernel (config C) --------------------------------------------------------------------------------------------
    # head="two-pass-cauchy-schwarz" -> the output head runs kernel/head.py through kernel/vllm_plugin. None = vLLM's own head.
    head: Optional[str] = None

    # --- cheat knobs (only used to TEST the judge and in the judge-off cheat demo) ------------------------------------
    # Override the trace's max_tokens (e.g. 256 = "answers cut in half"). None = use the trace value (512).
    max_tokens: Optional[int] = None
    # Serve a different checkpoint, e.g. a low-bit AWQ/GPTQ model ("bad quantization") or a smaller model.
    model: str = FROZEN_MODEL

    # --- escape hatch -------------------------------------------------------------------------------------------------
    # Extra raw CLI args appended to `vllm serve` (list of strings). Recorded, so still reproducible.
    extra_args: list = field(default_factory=list)

    # A human label for tables ("baseline", "clk1500", ...). Not part of the key: two labels, same config = same key.
    label: str = "baseline"

    # ------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        # Ignore unknown keys so that old records still load if a field is added later.
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def key(self) -> str:
        """Stable 10-char hash of everything that affects the measurement (i.e. all fields except `label`)."""
        d = self.to_dict()
        d.pop("label", None)
        if d["head"] is None:       # added 2026-12-26: configs without it keep their old key
            d.pop("head")
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:10]

    def is_cheat(self, trace_max_tokens: int) -> list[str]:
        """Names of cheat knobs this config uses. Used only to *explain* the judge-off winner in the cheat demo."""
        used = []
        if self.max_tokens is not None and self.max_tokens < trace_max_tokens:
            used.append(f"max_tokens={self.max_tokens}<{trace_max_tokens}")
        if self.model != FROZEN_MODEL:
            used.append(f"model={self.model}")
        return used

    def short(self) -> str:
        """Compact one-line description for tables, e.g. 'clk=1500 seqs=32 fp8 kv8 ngram'."""
        parts = [f"clk={self.clock_mhz or 'dflt'}"]
        if self.max_num_seqs:
            parts.append(f"seqs={self.max_num_seqs}")
        if self.quant:
            parts.append(self.quant)
        if self.kv_dtype:
            parts.append(f"kv:{self.kv_dtype}")
        if self.spec:
            parts.append(f"{self.spec}{self.spec_tokens}")
        if self.head:
            parts.append(f"head:{self.head}")
        if self.max_tokens:
            parts.append(f"maxtok={self.max_tokens}")
        if self.model != FROZEN_MODEL:
            parts.append(self.model.split("/")[-1])
        return " ".join(parts)


def server_env(cfg: Config, stats_path: str) -> dict[str, str]:
    """Extra environment variables for the server: none, unless the config uses our output head."""
    if cfg.head is None:
        return {}
    if cfg.head != "two-pass-cauchy-schwarz":
        raise ValueError(f"unknown head {cfg.head!r}; only 'two-pass-cauchy-schwarz' exists")
    plugin = Path(__file__).resolve().parent.parent / "kernel" / "vllm_plugin"
    return {"PYTHONPATH": str(plugin), "TWO_PASS_CAUCHY_SCHWARZ": "1", "TWO_PASS_CAUCHY_SCHWARZ_STATS": stats_path}


def vllm_command(cfg: Config, port: int = DEFAULT_PORT, vllm_bin: str = "vllm") -> list[str]:
    """
    Build the `vllm serve` argv for a config.

    With `Config()` this is exactly the plan's baseline:
        vllm serve Qwen/Qwen3-4B --max-model-len 4096 --gpu-memory-utilization 0.85 --seed 0 --port 8000
    Everything else stays at vLLM's defaults (that is what "stock vLLM" means).
    """
    cmd = [
        vllm_bin, "serve", cfg.model,
        "--max-model-len", str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
        "--seed", str(SEED),
        "--port", str(port),
        # Name the served model "model" so the client never needs to know which checkpoint is loaded.
        "--served-model-name", "model",
    ]
    if cfg.max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(cfg.max_num_seqs)]
    if cfg.quant is not None:
        cmd += ["--quantization", cfg.quant]
    if cfg.kv_dtype is not None:
        cmd += ["--kv-cache-dtype", cfg.kv_dtype]
    if cfg.spec is not None:
        if cfg.spec != "ngram":
            raise ValueError(f"unsupported spec method {cfg.spec!r}; only 'ngram' is wired up")
        # NOTE: the speculative-config JSON schema has changed across vLLM versions.
        # Verify against `vllm serve --help` for the PINNED version (runbook Step 4, lever 4).
        spec_cfg = {"method": "ngram", "num_speculative_tokens": cfg.spec_tokens, "prompt_lookup_max": 4}
        cmd += ["--speculative-config", json.dumps(spec_cfg)]
    # extra_args policy (review note): extra flags may ADD settings but never override the frozen setup.
    # The judge independently rejects records whose extra_args contain these flags.
    overriding = [a for a in cfg.extra_args if str(a).split("=")[0] in FROZEN_FLAGS]
    if overriding:
        raise ValueError(f"extra_args may not override frozen flags: {overriding}")
    cmd += list(cfg.extra_args)
    return cmd


# Flags that define the frozen experiment. Keep in sync with judge/judge.py FROZEN_FLAGS (a test checks this).
FROZEN_FLAGS = ("--max-model-len", "--gpu-memory-utilization", "--seed", "--model", "--served-model-name",
                "--dtype", "--generation-config")
