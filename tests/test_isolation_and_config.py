"""
tests/test_isolation_and_config.py — PURPOSE
============================================
Guards the project's structural rules and the small pure helpers:

  * JUDGE ISOLATION: nothing in tune/ or harness/ imports judge/, and judge.py imports ONLY the standard library
    (positively checked against sys.stdlib_module_names). Checked by parsing the source with `ast`, so a comment or
    string mentioning "judge" does not count.
  * The rules the judge duplicates on purpose (prompt digest, frozen vLLM flags) match harness/.
  * FROZEN JUDGE: if judge/judge.sha256 exists, judge.py must still match it.
  * The baseline Config() produces exactly plan.md's baseline `vllm serve` command.
  * Config keys are stable and ignore the label.
  * Poisson arrivals are deterministic for a seed and have about the right mean rate.
  * The client payload turns thinking OFF, uses temperature 0 and seed 0, and honours the max_tokens override.
  * percentile() matches the standard linear-interpolation definition.
"""
import ast
import importlib.util
from pathlib import Path

import pytest

from harness.client import build_payload
from harness.config import Config, vllm_command
from harness.run import percentile

REPO = Path(__file__).resolve().parent.parent


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level > 0:
            mods.add("<relative>")
    return mods


@pytest.mark.parametrize("pkg", ["tune", "harness"])
def test_tuner_and_harness_never_import_judge(pkg):
    for f in (REPO / pkg).glob("*.py"):
        assert "judge" not in imported_modules(f), f"{f} imports judge"


def test_judge_imports_only_stdlib():
    import sys
    mods = imported_modules(REPO / "judge" / "judge.py") - {"__future__"}
    assert mods <= set(sys.stdlib_module_names), mods - set(sys.stdlib_module_names)


def test_judge_copies_of_shared_rules_agree():
    import judge.judge as J
    from harness import client, config
    msgs = [{"role": "user", "content": "héllo 1,234"}, {"role": "assistant", "content": "x"}]
    assert J.messages_digest(msgs) == client.messages_digest(msgs)
    assert J.FROZEN_FLAGS == config.FROZEN_FLAGS


def test_extra_args_cannot_override_frozen_flags():
    with pytest.raises(ValueError):
        vllm_command(Config(extra_args=["--max-model-len", "512"]))
    with pytest.raises(ValueError):
        vllm_command(Config(extra_args=["--seed=1"]))
    assert "--enforce-eager" in vllm_command(Config(extra_args=["--enforce-eager"]))


def test_judge_hash_if_frozen():
    import judge.judge as J
    if not J.HASH_FILE.exists():
        pytest.skip("judge not frozen yet (expected before the Phase 2 gate)")
    assert J.frozen_status() == "frozen, hash OK"


def test_baseline_command_matches_plan():
    cmd = vllm_command(Config(), vllm_bin="vllm")
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-4B"]
    s = " ".join(cmd)
    assert "--max-model-len 4096" in s and "--gpu-memory-utilization 0.85" in s
    for lever_flag in ["--max-num-seqs", "--quantization", "--kv-cache-dtype", "--speculative-config"]:
        assert lever_flag not in s, "baseline must be stock vLLM"


def test_lever_flags_appear():
    s = " ".join(vllm_command(Config(max_num_seqs=16, quant="fp8", kv_dtype="fp8", spec="ngram")))
    assert "--max-num-seqs 16" in s and "--quantization fp8" in s and "--kv-cache-dtype fp8" in s
    assert '"method": "ngram"' in s


def test_config_key_stable_and_label_independent():
    a = Config(clock_mhz=1500, label="x")
    b = Config(clock_mhz=1500, label="y")
    assert a.key() == b.key()
    assert a.key() != Config(clock_mhz=1800).key()
    assert Config.from_dict(a.to_dict()) == a


def test_is_cheat():
    assert Config().is_cheat(512) == []
    assert len(Config(max_tokens=256, model="other/model").is_cheat(512)) == 2


def _load_make_trace():
    # trace/ is not a package (the name would shadow Python's stdlib `trace` module), so load it by path.
    spec = importlib.util.spec_from_file_location("make_trace", REPO / "trace" / "make_trace.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_poisson_arrivals_deterministic_and_rate():
    mt = _load_make_trace()
    a = mt.poisson_arrivals(2000, 3.0, seed=0)
    assert a == mt.poisson_arrivals(2000, 3.0, seed=0)
    assert a != mt.poisson_arrivals(2000, 3.0, seed=1)
    assert all(x < y for x, y in zip(a, a[1:]))
    assert 2000 / a[-1] == pytest.approx(3.0, rel=0.08)


def test_payload_thinking_off_and_override():
    item = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 512}
    p = build_payload(item, None)
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    assert p["temperature"] == 0.0 and p["seed"] == 0 and p["max_tokens"] == 512
    assert "ignore_eos" not in p
    assert build_payload(item, 256)["max_tokens"] == 256
    assert build_payload({**item, "ignore_eos": True}, None)["ignore_eos"] is True


def test_percentile():
    v = list(range(1, 101))  # 1..100
    assert percentile(v, 50) == pytest.approx(50.5)
    assert percentile(v, 95) == pytest.approx(95.05)
    assert percentile([7.0], 95) == 7.0


def test_head_lever_keeps_old_config_keys_and_only_sets_env_when_used():
    from harness.config import Config, server_env

    b = Config(clock_mhz=650, quant="fp8", extra_args=["--linear-backend", "marlin"])
    assert b.key() == "c36fa1" or b.key().startswith("c36fa1")          # config B's key in results/b_repeats.jsonl
    c = Config(clock_mhz=650, quant="fp8", extra_args=["--linear-backend", "marlin"], head="two-pass-cauchy-schwarz")
    assert c.key() != b.key()
    assert server_env(b, "x") == {}
    env = server_env(c, "stats.json")
    assert env["TWO_PASS_CAUCHY_SCHWARZ"] == "1" and env["TWO_PASS_CAUCHY_SCHWARZ_STATS"] == "stats.json" and "TWO_PASS_CAUCHY_SCHWARZ_VERIFY" not in env


def test_vllm_can_find_the_plugin():
    import sys
    from importlib.metadata import distributions
    from pathlib import Path

    folder = str(Path(__file__).resolve().parent.parent / "kernel" / "vllm_plugin")
    eps = [e for d in distributions(path=[folder]) for e in d.entry_points]
    assert [(e.group, e.name) for e in eps] == [("vllm.general_plugins", "two_pass_cauchy_schwarz")]
    sys.path.insert(0, folder)
    try:
        eps[0].load()()                                                  # does nothing without TWO_PASS_CAUCHY_SCHWARZ=1
    finally:
        sys.path.remove(folder)
