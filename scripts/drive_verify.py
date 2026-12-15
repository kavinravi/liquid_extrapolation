"""Independent indexing, measurement-format, virtual-prefix and metric check for CED."""

import csv
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import lsim

from ced import SHA, installed
from harness import build_model
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def recorded():
    archive = Path(os.environ["CED_ZIP"])
    assert file_hash(archive) == SHA
    signals = []
    with ZipFile(archive) as z:
        for base, suffixes in [("DATAPRBS", ["1", "2", "3"]), ("DATAUNIF", ["11", "12"])]:
            data = loadmat(z.open(base + ".MAT"))
            values = list(csv.DictReader(io.TextIOWrapper(z.open(base + ".csv"))))
            assert len(values) == 500
            for n in suffixes:
                for name in ("u" + n, "z" + n):
                    a = data[name].ravel()
                    b = np.array([float(r[name]) for r in values])
                    np.testing.assert_allclose(a, b, rtol=5.01e-5, atol=1e-10)
                signals.append([data["u" + n].ravel(), data["z" + n].ravel()])
    return np.array(signals, dtype=float).transpose(1, 0, 2)


def recalc(probes, rule, magnitude):
    def f(x):
        return np.abs(x) if magnitude else x

    if rule == "coarse":
        return f(probes[:, 10:-1, 2])
    if rule in ("left", "right"):
        return np.repeat(f(probes[:, 10:, 1 + int(rule == "right")]), 4, axis=1)
    position, method = rule.split("_")
    n = {"linear": 2, "quadratic": 3, "cubic": 4, "centered": 4}[method]
    start = int(method != "centered")
    basis = np.vander(np.arange(start - 1, start - 1 + n), increasing=True)
    ys = probes[:, 10:, start : start + n].reshape(-1, n)
    coeff = np.linalg.solve(basis, (ys if position == "signed" else f(ys)).T)
    pred = (np.vander(np.arange(1, 5) * 0.2, N=n, increasing=True) @ coeff).T.reshape(5, -1)
    return f(pred) if position == "signed" else pred


def exact(u, p):
    gain, r, b, w = p
    den = np.convolve([1, r], [1, 2 * b, b * b + w * w])
    out = []
    for x in u:
        _, y, _ = lsim(
            ([gain * r * (b * b + w * w)], den),
            np.r_[x[350:], 0.0],
            np.arange(151) / 5,
            interp=False,
        )
        out.append([abs(y[i - 350]) for i in range(401, 500) if i % 5])
    return np.asarray(out)


@torch.inference_mode()
def run():
    configure()
    root, meta, records, prev = load_resumed("drive_dev")
    assert not prev
    folder = root.parent / "drive_forecast/raw"
    scores = root.parent / "drive_scores"
    source = scores / "scores.csv"
    proofs = json.loads((scores / "manifest.json").read_text())
    assert proofs["files"]["scores.csv"] == file_hash(source)
    u, y = recorded()
    with np.load(folder / "inputs.npz") as data:
        np.testing.assert_array_equal(u[:, 350:], data["voltage"])
        np.testing.assert_array_equal(y[:, 5:341:5].astype(np.float32), data["y_dev"])
    with np.load(folder / "fitting.npz") as data:
        physical = exact(u, data["physical"])
    x = torch.tensor(u[:, 350::5], dtype=torch.float32)
    x = torch.stack([x * 0.5, torch.ones_like(x) * 0.1], -1)
    diff = 0.0
    cfg = meta["config"]
    for key, record in records.items():
        task, seed, arm = key.split("/")
        net = build_model(task, cfg["models"][arm], cfg["training"]["width"]).eval()
        weights = root / "trials" / key / f"attempt-{record['attempt']:03}" / "weights.pt"
        net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        with np.load(folder / (seed + "-" + arm + ".npz")) as z:
            probed = z["probes"]
        for i in range(10, 30):
            held = torch.cat([x[:, :i], x[:, i, None].repeat(1, 3, 1)], 1)
            signed = net.signed(held)[:, -5:, 0].numpy()
            np.testing.assert_allclose(signed, probed[:, i], atol=1e-5, rtol=1e-5)
            diff = max(diff, float(np.abs(signed - probed[:, i]).max()))
    groups = {
        "uniform": [3, 4],
        "binary": [0, 1, 2],
        **{k: [i] for i, k in enumerate(["1", "2", "3", "11", "12"])},
    }
    checks = set()
    max_err = 0.0
    current = None
    with source.open() as f:
        for r in csv.DictReader(f):
            k = r["file"]
            if k != current:
                with np.load(folder / (k + ".npz")) as store:
                    pred = {}
                    for rule in store.files:
                        if rule == "probes":
                            continue
                        positive = r["model"] not in (
                            "mean",
                            "linear",
                            "gru_linear",
                            "liquid_linear",
                        )
                        result = (
                            physical if rule == "exact" else recalc(store["probes"], rule, positive)
                        )
                        np.testing.assert_allclose(result, store[rule].reshape(5, -1), atol=1e-10)
                        pred[rule] = result
                current = k
            group = groups[r["group"]]
            indices = [
                j - (r["shift"] == "earlier")
                for j in range(401, 500)
                if (j % 5 == 0) == (r["shift"] == "coarse")
            ]
            error = pred[r["rule"]][group] - y[group][:, indices]
            assert error.size == int(r["n"])
            max_err = max(
                max_err, abs(float(np.linalg.norm(error) / np.sqrt(error.size)) - float(r["rmse"]))
            )
            checks.add((k, r["rule"], r["shift"], r["group"]))
    assert len(checks) == 20006 and max_err < 1e-10
    report = dict(
        inputs=file_hash(source),
        source=file_hash(Path(__file__)),
        scores=len(checks),
        models=len(records),
        prefixes=len(records) * 20,
        max_prefix_abs=diff,
        max_rmse_abs=max_err,
    )
    write_json(ROOT / "results/sweeps/drive_scores/independent.json", report)
    print(report)


if __name__ == "__main__":
    with installed():
        run()
