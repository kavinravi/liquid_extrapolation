"""Simulate the launch commands only. No device discovery or real fits."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "scenario",
    [
        "wrong-host",
        "other-card",
        "busy",
        "unknown",
        "ready",
        "failed",
        "volume",
        "exposure",
        "cadence",
        "displacements",
        "exchange",
        "interference",
        "feature",
        "curved",
        "interactions",
        "signed",
        "surfaces",
        "plants",
        "transients",
        "scheduling",
        "responses",
        "retrofits",
        "settling",
        "spans",
        "probes",
        "switchpaths",
        "workload",
        "capacitance",
        "latching",
        "rings",
        "stiction",
        "cohorts",
        "regrid",
        "shares",
        "flux",
        "twins",
        "joint",
        "ranking",
        "early",
        "budgets",
        "commission",
        "dwell",
        "chains",
        "differentials",
        "curricula",
        "blends",
        "voltages",
        "contexts",
        "observables",
        "bad-module",
    ],
)
def test_launcher(tmp_path, scenario):
    commands = {
        "hostname": 'echo "${HOST}"',
        "nvidia-smi": """
if [[ $3 = --query-gpu=name ]]; then
  echo "${CARD}"
elif [[ $2 = 3 ]]; then
  if [[ $CASE == busy ]]; then echo 101; fi
  if [[ $CASE == unknown ]]; then exit 1; fi
fi""",
        "python": """
echo "$CUDA_VISIBLE_DEVICES|$@" >> calls
if [[ $CASE == failed && $CUDA_VISIBLE_DEVICES == 2 ]]; then exit 7; fi""",
    }
    for name, script in commands.items():
        path = tmp_path / name
        path.write_text("#!/bin/bash\n" + script + "\n")
        path.chmod(0o700)
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    launcher = Path(__file__).resolve().parents[1] / "scripts/ml2_sweep.sh"
    env = dict(
        PATH=str(tmp_path) + ":/usr/bin:/bin",
        HOST="local" if scenario == "wrong-host" else "fowler-lpw-ml-2",
        CASE=scenario,
        CARD="RTX 5090"
        if scenario == "other-card"
        else "NVIDIA RTX PRO 6000 Blackwell Server Edition",
    )
    plugin = scenario in (
        "volume",
        "exposure",
        "cadence",
        "displacements",
        "exchange",
        "interference",
        "feature",
        "curved",
        "interactions",
        "signed",
        "surfaces",
        "plants",
        "transients",
        "scheduling",
        "responses",
        "retrofits",
        "settling",
        "spans",
        "probes",
        "switchpaths",
        "workload",
        "capacitance",
        "latching",
        "rings",
        "stiction",
        "cohorts",
        "regrid",
        "shares",
        "flux",
        "twins",
        "joint",
        "ranking",
        "early",
        "budgets",
        "commission",
        "dwell",
        "chains",
        "differentials",
        "curricula",
        "blends",
        "voltages",
        "contexts",
        "observables",
    )
    module = scenario if plugin or scenario == "bad-module" else "research.evaluate"
    result = subprocess.run(
        ["bash", str(launcher), str(cfg), "sweeps/test", "2", module],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=12,
    )
    assert (result.returncode == 0) == (scenario == "ready" or plugin)
    log = tmp_path / "calls"
    if scenario not in ("ready", "failed") and not plugin:
        assert not log.exists()
        return
    calls = log.read_text().splitlines()
    assert len(calls) == 6 and calls[0].startswith(f"|-m {module} plan ")
    assert calls[-1] == f"|-m {module} report sweeps/test"
    for i in range(4):
        assert (
            f"{i}|-u -m {module} run {cfg} --out sweeps/test --device cuda "
            f"--shard {i} --shards 4 --minutes 2 --resume"
        ) in calls
