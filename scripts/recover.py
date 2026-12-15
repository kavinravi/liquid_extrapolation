"""Separate diagnostic reruns of the structured failures. Keep the original grid intact."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from extension import structured
from extension.run import trial
from scripts.continue_grid import numerical
from scripts.study_audit import verify_data, verify_log, verify_sources
from src.pilot import ROOT
from study.run import configure, file_hash, resource_check, utc, write_json

standard_clip = torch.nn.utils.clip_grad_norm_


@torch.no_grad()
def clip(parameters, max_norm, *, error_if_nonfinite, recovered, step):
    """Preserve PyTorch's arithmetic on every step where it succeeds."""
    params = list(parameters)
    try:
        return standard_clip(params, max_norm, error_if_nonfinite=error_if_nonfinite)
    except RuntimeError as error:
        if not numerical(str(error)):
            raise
        grads = [p.grad for p in params if p.grad is not None]
        norm = torch.cat([g.flatten().double() for g in grads]).norm()
        if not norm.isfinite():
            raise
        recovered.append((step, float(norm)))
        scale = min(1.0, max_norm / (float(norm) + 1e-6))
        for g in grads:
            g.mul_(scale)
        return norm


def recover(work, failure):
    r = json.loads(failure.read_text())
    assert numerical(r["error"])
    verify_sources(r["hashes"], ROOT / "configs/structured.json")
    original = work / "runs/structured"
    targets = verify_data(original, r["data"], {})
    prefix = work / "replays" / r["key"] / r["arm"]
    report = json.loads((prefix / "diagnostic.json").read_text())
    assert report["failure"] == file_hash(failure)
    assert report["driver"] == file_hash(ROOT / "scripts/replay_failure.py")
    assert report["gpu"] == os.environ["CUDA_VISIBLE_DEVICES"] == r["device"]["gpu_index"]
    for name, sha in report["files"].items():
        assert file_hash(prefix / name) == sha
    folder = work / "recovery" / r["key"] / r["arm"]
    batches = {}
    for name, data in r["data"].items():
        with np.load(original / "data" / (data["key"] + ".npz")) as f:
            batches[name] = torch.from_numpy(f["x"]), torch.from_numpy(f["y"])
    resource_check("cuda", work)
    recovered = []
    count = 0

    def patched(*args, **kwargs):
        nonlocal count
        count += 1
        return clip(*args, **kwargs, step=count, recovered=recovered)

    start = utc()
    with patch("torch.nn.utils.clip_grad_norm_", patched):
        stats = trial(structured, r["config"], r["arm"], batches, "cuda", folder)
    assert count == r["config"]["steps"]
    step = report["step"]
    assert recovered[0][0] == step
    assert math.isclose(recovered[0][1], float(report["grad_norm_double_sum"]), rel_tol=1e-11)
    with np.load(prefix / "prefix.npz") as before, np.load(folder / "training.npz") as after:
        np.testing.assert_array_equal(before["token_loss"], after["token_loss"][:step])
        for key in ("grad_norm", "lr"):
            np.testing.assert_array_equal(before[key], after[key][: step - 1])
        assert after["lr"][step - 1] == before["failed_lr"]
    verify_log(folder, stats | {"config": r["config"]})
    with np.load(folder / "predictions.npz") as f:
        assert set(f.files) == set(targets)
        assert all(np.isfinite(f[k]).all() for k in f.files)
        assert structured.summarize(dict(f), targets) == stats["metrics"]
    for name, sha in stats["files"].items():
        assert file_hash(folder / name) == sha
    write_json(
        folder / "record.json",
        stats
        | dict(
            start=start,
            end=utc(),
            replay=report,
            recovered=recovered,
            driver=file_hash(Path(__file__)),
            key=r["key"],
            arm=r["arm"],
            replay_sha256=file_hash(prefix / "diagnostic.json"),
        ),
    )
    print(r["key"], r["arm"], len(recovered), stats["metrics"]["x8"]["rmse"], flush=True)


def run(work, audit):
    t = time.monotonic()
    failures = sorted((work / "runs/structured").rglob("error.json"))
    assert len(failures) == 6
    rows = []
    for f in failures:
        r = json.loads(f.read_text())
        if audit:
            folder = work / "recovery" / r["key"] / r["arm"]
            row = json.loads((folder / "record.json").read_text())
            assert row["replay"]["failure"] == file_hash(f)
            assert row["driver"] == file_hash(Path(__file__))
            for name, sha in row["files"].items():
                assert file_hash(folder / name) == sha
            rows.append(row | {"record_sha256": file_hash(folder / "record.json")})
        elif r["device"]["gpu_index"] == os.environ["CUDA_VISIBLE_DEVICES"]:
            recover(work, f)
    if audit:
        assert not (work / "recovery.json").exists()
        write_json(work / "recovery.json", rows)
    print("DONE", time.monotonic() - t)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--audit", action="store_true")
    configure()
    run(**vars(p.parse_args()))
