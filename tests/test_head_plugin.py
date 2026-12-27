"""CPU-only checks of the vLLM plugin's guards (kernel/vllm_plugin/two_pass_cauchy_schwarz_plugin.py), with a stand-in for vLLM."""
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")          # CI has no torch

PLUGIN = Path(__file__).resolve().parent.parent / "kernel" / "vllm_plugin" / "two_pass_cauchy_schwarz_plugin.py"


def fake_vllm(monkeypatch, version):
    """Just enough of vLLM 0.35.0 for register(): the modules it imports and the three methods it replaces."""
    calls = []

    class GPUModelRunner:
        def load_model(self):
            calls.append("load")

        def sample(self, hidden_states, batch, grammar):
            calls.append("sample")
            return "vllm's own path"

        def on_target_weights_replaced(self):
            calls.append("replaced")

    names = ["vllm", "vllm.logger", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.gpu", "vllm.v1.worker.gpu.input_batch",
             "vllm.v1.worker.gpu.model_runner", "vllm.v1.worker.gpu.sample", "vllm.v1.worker.gpu.sample.output",
             "vllm.v1.worker.gpu.sample.sampler"]
    mods = {n: types.ModuleType(n) for n in names}
    mods["vllm"].__version__ = version
    mods["vllm.logger"].init_logger = logging.getLogger
    mods["vllm.v1.worker.gpu.input_batch"].get_num_sampled_and_rejected = None
    mods["vllm.v1.worker.gpu.model_runner"].GPUModelRunner = GPUModelRunner
    mods["vllm.v1.worker.gpu.sample.output"].SamplerOutput = None
    mods["vllm.v1.worker.gpu.sample.sampler"].Sampler = type("Sampler", (), {})
    for n, m in mods.items():
        monkeypatch.setitem(sys.modules, n, m)
    monkeypatch.setenv("TWO_PASS_CAUCHY_SCHWARZ", "1")
    monkeypatch.delenv("TWO_PASS_CAUCHY_SCHWARZ_VERIFY", raising=False)
    monkeypatch.delenv("TWO_PASS_CAUCHY_SCHWARZ_STATS", raising=False)
    spec = importlib.util.spec_from_file_location("two_pass_cauchy_schwarz_plugin_under_test", PLUGIN)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    return plugin, GPUModelRunner, calls


def runner_with_head(cls, k=256):
    r = cls()
    r.sampler = None
    r._head = types.SimpleNamespace(k=k, h=types.SimpleNamespace(w=torch.zeros(16, k, dtype=torch.bfloat16)))
    r._head_stats = {"filter_steps": 0, "filter_rows": 0, "fallback_steps": 0}
    return r


def test_another_vllm_version_is_refused_and_left_untouched(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.36.0")
    before = cls.sample
    with pytest.raises(RuntimeError, match="0.36.0"):
        plugin.register()
    assert cls.sample is before


def test_does_nothing_unless_switched_on(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.36.0")
    monkeypatch.delenv("TWO_PASS_CAUCHY_SCHWARZ")
    before = cls.sample
    plugin.register()
    assert cls.sample is before


def test_replaced_weights_switch_the_head_off(monkeypatch):
    plugin, cls, calls = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = runner_with_head(cls)
    r.on_target_weights_replaced()
    assert r._head is None and calls == ["replaced"]
    assert r.sample(torch.zeros(1, 256, dtype=torch.bfloat16), None, None) == "vllm's own path"
    assert r._head_stats["fallback_steps"] == 1


@pytest.mark.parametrize("hidden", [torch.zeros(1, 256, dtype=torch.float16), torch.zeros(1, 128, dtype=torch.bfloat16)])
def test_unexpected_hidden_states_take_vllms_path(monkeypatch, hidden):
    plugin, cls, calls = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = runner_with_head(cls)
    assert r.sample(hidden, None, None) == "vllm's own path"
    assert calls == ["sample"] and r._head_stats["fallback_steps"] == 1


def test_lora_is_refused(monkeypatch):
    plugin, cls, _ = fake_vllm(monkeypatch, "0.35.0")
    plugin.register()
    r = cls()
    r.lora_config, r.vocab_size = object(), 16
    r.model = types.SimpleNamespace(lm_head=types.SimpleNamespace(weight=torch.zeros(16, 256, dtype=torch.bfloat16)),
                                    logits_processor=types.SimpleNamespace(scale=1.0, soft_cap=None))
    with pytest.raises(RuntimeError, match="LoRA"):
        r.load_model()
