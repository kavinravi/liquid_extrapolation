"""Verify archived circuit data, all predictions and both reference fits against the source ZIP."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from extension import measured
from scripts.validation import read_validation, scores, refits
from study.run import configure, file_hash
from src.pilot import ROOT


def audit(base):
    src = os.environ["PARWH_ZIP"]
    bank, corr = read_validation(src)
    folder = base / "validation"
    report = json.loads((folder / "validation.json").read_text())
    assert report["dataset"] == measured.SHA and corr == report["train_max_correlation"] < 0.99
    for p, sha in report["hashes"].items():
        assert file_hash(ROOT / p) == sha
    sources, jobs = refits(base)
    assert sources == report["sources"]
    assert set(bank) == set(report["inputs"])
    for k, info in report["inputs"].items():
        path = folder / "data" / (info["key"] + ".npz")
        assert file_hash(path) == info["sha256"]
        with np.load(path) as f:
            for name, value in zip(("x", "y"), bank[k], strict=True):
                np.testing.assert_array_equal(f[name], value.numpy())
    for r in report["models"]:
        raw = folder / r["raw"]
        assert raw.name == f"{r['arm']}_{r['seed']}.npz" and file_hash(raw) == r["sha256"]
        record, _ = jobs.pop((r["arm"], r["seed"]))
        assert r["weights"] == record["files"]["weights.pt"]
        with np.load(raw) as f:
            assert set(f.files) == set(bank)
            tail = {k: v[:, measured.WARM :] for k, v in f.items()}
            assert scores(tail, bank) == r["metrics"]
    assert not jobs
    assert file_hash(folder / "fir.npz") == report["fir"]
    with np.load(folder / "fir.npz") as f:
        for d in (1, 3):
            key = f"degree_{d}"
            w = measured.reference_fit(measured.load_arrays(src), d)
            np.testing.assert_array_equal(w.numpy(), f[key + "_weights"])
            tail = {}
            for k, batch in bank.items():
                x, _ = measured.regressors(batch)
                tail[k] = (measured.features(x, d) @ w).reshape(-1, measured.WARM, 1).numpy()
                np.testing.assert_array_equal(tail[k], f[key + "_" + k])
            assert scores(tail, bank) == report["references"][key]
    print("Verified 128 validation models and two FIR references across six measurements")
    print(file_hash(folder / "validation.json"), file_hash(Path(__file__)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    configure()
    audit(p.parse_args().base)
