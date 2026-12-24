"""
tests/test_analyze_profile.py — PURPOSE
=======================================
The kernel proposal rests on kernel/analyze_profile.py: which category each GPU kernel is counted in, and the modelled
weight bytes per decode step. Rule order matters (the first match wins), so real kernel names from the committed
profiles are pinned here. CPU-only; needs neither a GPU nor the downloaded model.
"""
import json
from pathlib import Path

import pytest

from kernel import analyze_profile as ap

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("name,category", [
    ("void marlin::Marlin<(long)1125899906909960, (long)2814749767172868>", "weight GEMM"),
    ("void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_1", "weight GEMM"),
    ("void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<(int)128>", "attention"),
    ("void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16>", "attention"),
    # Contains "rotary" and "split" too, but the norm rule comes first.
    ("triton_per_fused_rms_norm_rotary_embedding_split_with_sizes_view_3", "norm"),
    ("void at::native::elementwise_kernel<(int)128, (int)4>", "copy/elementwise"),
    ("something_unknown", "other"),
])
def test_categorize(name, category):
    assert ap.categorize(name) == category


@pytest.fixture
def no_model_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ap.Path, "home", lambda: tmp_path)


def test_modelled_bytes_without_the_model_cache(no_model_cache):
    bf16, fp8 = ap.qwen3_4b_bytes(), ap.qwen3_4b_bytes(linear_bytes=1.0)
    assert bf16["weight_bytes_per_step"] / 1e9 == pytest.approx(8.04, abs=0.01)     # values quoted in worklog.md
    assert fp8["weight_bytes_per_step"] / 1e9 == pytest.approx(4.41, abs=0.01)
    assert bf16["weight_bytes_by_matrix"]["lm_head"] == fp8["weight_bytes_by_matrix"]["lm_head"]    # stays bf16
    assert bf16["kv_bytes_per_token"] == 144 * 1024


def test_explicit_config_is_used(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({**ap.QWEN3_4B_CONFIG, "num_hidden_layers": 1}))
    assert ap.qwen3_4b_bytes(str(cfg))["layers"] == 1


def test_committed_profile_reproduces_the_logged_numbers(no_model_cache, capsys):
    raw = REPO / "results/raw/profile-marlin-clk650-20261219-222109"
    ap.main([str(raw), "--linear-bytes", "1", "--peak-gbs", "561.3"])
    out = capsys.readouterr().out
    assert "18.25 ms, of which weight GEMMs 14.10 ms" in out
    assert "299 GB/s = 53% of peak" in out
