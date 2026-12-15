"""Independently rescore close frequencies that lose digits when subtracting integrated powers."""

import csv
import json

import numpy as np

from harness.storage import require
from phase import OMEGA, SLOPE
from scripts.compare import write_csv
from scripts.read_precision import release
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def close_error(u, v, s, t):
    """Integrate position difference squared on [t,2t] for small changes of angular speed."""
    u, v, s, t = np.broadcast_arrays(u, v, s, t)
    a = s * (OMEGA + SLOPE * u**2)
    b = s * (OMEGA + SLOPE * v**2)
    d = (u - v) * (u + v)
    phase = s * SLOPE * d
    z = -u * np.expm1(1j * a)
    diff = -(u - v) * np.expm1(1j * a) - v * np.exp(1j * b) * np.expm1(1j * phase)
    gap = (
        t
        * SLOPE
        * (2 * d * (1 - np.cos(a)) + 4 * v**2 * np.sin(0.5 * (a + b)) * np.sin(0.5 * phase))
    )
    require(np.all(abs(gap) < 0.0021), "Use direct integration outside the local expansion")
    # Factor the second carrier and expand exp(i * gap * x) - 1, x in [1,2].
    coef = [diff]
    term = z
    for k in range(1, 7):
        term = term * (1j * gap / k)
        coef.append(term)
    freq = 2j * t * release(v, s)[1]
    lo, hi = np.exp(freq), np.exp(2 * freq)
    moment = 0
    result = np.zeros_like(t, dtype=float)
    for k in range(13):
        moment = (2**k * hi - lo - k * moment) / freq
        mass = (2 ** (k + 1) - 1) / (k + 1)
        for j in range(max(0, k - 6), min(6, k) + 1):
            result += 0.5 * (coef[j] * (mass * coef[k - j].conj() + moment * coef[k - j])).real
    require(np.all(result >= 0), "Negative integrated power")
    return result


def run():
    root = ROOT / "results/local/read_optimization/raw"
    parent = OUT / "read_optimization"
    manifest = json.loads((parent / "manifest.json").read_text())

    def open_checked(name):
        file = root / name
        require(file_hash(file) == manifest["files"]["raw/" + name], "Incorrect source")
        return np.load(file, allow_pickle=False)

    source = parent / "scores.csv"
    require(file_hash(source) == manifest["files"]["scores.csv"], "Changed results")
    with source.open() as h:
        rows = list(csv.DictReader(h))
    dest = OUT / "read_rescore"
    raw = ROOT / "results/local/read_rescore/raw"
    raw.mkdir(parents=True)
    files, summary = {}, []
    with open_checked("data.npz") as dataset:
        inputs = {k: dataset[k] for k in ("test_s", "seed", "lam", "start")}
    for i in range(len(inputs["seed"])):
        s = inputs["test_s"][i]
        arrays = {}
        with open_checked(str(i) + ".npz") as d:
            u = d["u"]
            times = d["times"]
            for k in d["checkpoints"]:
                prefix = str(k) + "_read_"
                v = d[prefix + "command"]
                original = d[prefix + "mse"]
                gap = abs(d[prefix + "frequency"] - d["f"])
                select = times[:, None] * gap < 0.002
                row, col = np.where(select)
                result = original.copy()
                if len(row):
                    result[row, col] = close_error(u[col], v[col], s[col], times[row])
                    # Rounding the original frequency perturbs the waveform by order T times epsilon.
                    scale = 1 + times[:, None] * np.sqrt(result)
                    require(
                        (abs(result - original) <= 96 * np.finfo(float).eps * scale).all(),
                        "Excessive disagreement",
                    )
                arrays[prefix + "mse"] = result
                arrays[prefix + "mask"] = select
                for j, t in enumerate(times):
                    r = rows[len(summary)]
                    require(
                        int(r["seed"]) == inputs["seed"][i]
                        and r["start"] == inputs["start"][i]
                        and float(r["lam"]) == inputs["lam"][i]
                        and int(r["steps"]) == k
                        and int(r["time"]) == t,
                        "Mismatched sample",
                    )
                    old = original[j].mean() ** 0.5
                    new = result[j].mean() ** 0.5
                    require(
                        abs(old - float(r["read"])) < 1e-14 and (old < 0.1) == (new < 0.1),
                        "Threshold changed",
                    )
                    summary.append(
                        dict(
                            **{p: r[p] for p in ("seed", "lam", "start", "steps", "time")},
                            old=old,
                            refined=new,
                            updates=select[j].sum(),
                            maximum_mse_change=abs(result[j] - original[j]).max(),
                        )
                    )
        file = raw / f"{i}.npz"
        with file.open("xb") as h:
            np.savez_compressed(h, **arrays)
        files["raw/" + file.name] = file_hash(file)
    require(len(summary) == len(rows), "Missing samples")
    dest.mkdir()
    write_csv(dest / "scores.csv", summary)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/read_rescore.py",
            "scripts/read_precision.py",
            "phase/__init__.py",
            "results/sweeps/read_optimization/manifest.json",
        )
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))
    print(
        len(summary),
        sum(int(r["updates"]) for r in summary),
        max(r["maximum_mse_change"] for r in summary),
    )


if __name__ == "__main__":
    run()
