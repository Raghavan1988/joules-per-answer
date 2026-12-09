"""
harness — everything needed to MEASURE one configuration.

    config.py       what a "configuration" is, and how it becomes a `vllm serve` command line
    grading.py      deterministic GSM8K answer checker (number extraction + comparison)
    energy.py       NVML energy counter + 10 Hz power/clock/temperature sampler + integration maths
    gpu.py          privileged GPU controls (clock lock/reset via `sudo -n nvidia-smi`) and safety checks
    client.py       replays the request trace against the server on its Poisson schedule
    run.py          the orchestrator: start server -> warm up -> cool down -> measure -> write record
    cheat_records.py  builds the "busy-time energy only" cheat record used to test the judge

Nothing in this package decides whether a configuration is *good*. That is the judge's job (judge/judge.py),
which deliberately imports nothing from here.
"""
