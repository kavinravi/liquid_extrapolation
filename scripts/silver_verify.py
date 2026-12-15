"""Check the full-stream NARX result using a separate regression and scalar feedback loop."""

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from silverbox.evaluate import STARTS, PERIOD, TRAIN, archive
from src.pilot import ROOT
from study.run import file_hash, write_json


def fit(record):
    blocks = np.stack([record[i : i + PERIOD] for i in STARTS])
    u = ((blocks[:, :, 0] - 0.006) / 0.022).astype(np.float32).astype(float)
    y = (blocks[:, :, 1] / 0.055).astype(np.float32).astype(float)
    design = [u[:, i : i + PERIOD - 7] for i in range(8)]
    past = [y[:, i : i + PERIOD - 7] for i in range(7)]
    features = design + past + [p**3 for p in past] + [np.ones_like(past[0])]
    x = np.stack(features, -1).reshape(-1, 23)
    target = y[:, 7:].reshape(-1)
    # Ridge as extra observations, avoiding the original normal equations.
    penalty = math.sqrt((x * x).sum() / 23 * 1e-6)
    coef, _, rank, _ = np.linalg.lstsq(
        np.vstack([x, penalty * np.eye(23)[:-1]]), np.r_[target, np.zeros(22)], rcond=None
    )
    if rank != 23 or len(x) != 49110:
        raise ValueError("Unexpected reference design")
    return coef


def forecast(u, coef):
    drives = [0.0] * 7
    outputs = [0.0] * 7
    for v in ((u - 0.006) / 0.022).astype(np.float32).tolist():
        drives.append(v)
        past = outputs[-7:]
        x = drives[-8:] + past + [z**3 for z in past] + [1.0]
        outputs.append(math.sumprod(coef, x))
    return np.array(outputs[7:]) * 0.055


def main():
    public = ROOT / "results/sweeps/silver_official"
    raw = ROOT / "results/local/silver_official/raw"
    record = archive(os.environ["SILVERBOX_ZIP"])
    assert 40575 <= TRAIN.start and TRAIN.stop <= 105712
    assert all(TRAIN.start <= i and i + PERIOD <= TRAIN.stop for i in STARTS)
    manifest = json.loads((public / "manifest.json").read_text())
    for key in ("references", "measurements", "narx-fixed"):
        assert manifest["files"][f"raw/{key}.npz"] == file_hash(raw / f"{key}.npz")
    coef = fit(record)
    with np.load(raw / "references.npz") as f:
        delta = float(np.max(np.abs(coef - f["narx_coef"])))
        np.testing.assert_allclose(coef, f["narx_coef"], atol=1e-8, rtol=0)
    errors, diffs = {}, {}
    with np.load(raw / "narx-fixed.npz") as saved, np.load(raw / "measurements.npz") as data:
        for k, z in (("arrow", record[100:40575]), ("multisine", record[105712:127400])):
            np.testing.assert_array_equal(data[k], z)
            pred = forecast(z[:, 0], coef.tolist())
            diffs[k] = float(np.max(np.abs(pred - saved[k + "_0"][0] * 0.055)))
            np.testing.assert_allclose(pred, saved[k + "_0"][0] * 0.055, atol=1e-8, rtol=0)
            errors[k] = (pred - z[:, 1])[50:]
    errors["prefix"], errors["tail"] = errors["arrow"][:31950], errors["arrow"][31950:]
    values = {k: float(np.linalg.norm(v) / math.sqrt(len(v))) for k, v in errors.items()}
    with (public / "scores.csv").open() as f:
        expected = {
            r["split"]: float(r["volts"])
            for r in csv.DictReader(f)
            if r["model"] == "narx" and r["length"] == "0"
        }
    assert values.keys() == expected.keys() and len(errors["tail"]) == 8475
    assert all(abs(values[k] - expected[k]) < 1e-9 for k in values)
    result = dict(
        coeff_max_abs=delta,
        forecast_max_abs_volts=diffs,
        rmse_volts=values,
        source=file_hash(Path(__file__)),
        scores=file_hash(public / "scores.csv"),
    )
    print(result)
    write_json(public / "independent.json", result)


if __name__ == "__main__":
    main()
