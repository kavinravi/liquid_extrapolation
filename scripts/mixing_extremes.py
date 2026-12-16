"""Check every identified outlier of uncertainty-weighted forecast precision."""

import argparse
import csv
import json
from pathlib import Path

import mpmath as mp
import numpy as np

from harness.storage import require
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

NAME = "mixing_extremes"
PARENTS = {
    "mixing_active_replication": 0,
    "mixing_grid_replication": 1,
    "mixing_jitter_replication": 83,
}


def reference(k, uv, offset, cov, dps):
    """Propagate both lifts with the same physical commands, including the phase Jacobian."""
    with mp.workdps(dps):

        def real(x):
            return mp.mpf(float(x))

        x = [mp.mpf(0), mp.mpf(0)]
        y = x.copy()
        jac = [[0] * 4 for _ in x]
        for action, (w, z) in zip(k, uv, strict=True):
            kind = int(action)
            i = kind // 2
            j = 1 - i
            w, z = real(w), real(z)
            u = w * mp.sin(x[i]) + z * mp.cos(x[i])
            v = w * mp.cos(x[i]) - z * mp.sin(x[i])
            a = y[i] + offset[kind]
            rate = u * mp.cos(a) - v * mp.sin(a)
            x[j] += w
            y[j] += u * mp.sin(a) + v * mp.cos(a)
            for p in range(4):
                jac[j][p] += rate * (jac[i][p] + (p == kind))
        mse = 0
        for j in (0, 1):
            g = jac[j]
            variance = sum(g[i] * real(cov[i, p]) * g[p] for i in range(4) for p in range(4))
            b = mp.exp(-variance / 2)
            mse += ((1 - b) ** 2 + 4 * b * mp.sin((x[j] - y[j]) / 2) ** 2) / 2
        return float(mse)


def outliers(name, sources):
    count = 0
    paths = sorted((OUT / name).glob("*/scores.csv"))
    require(len(paths) == 64, "Wrong parent draws")
    for path in paths:
        meta = path.parent / "manifest.json"
        sources.append(meta)
        files = json.loads(meta.read_text())["files"]
        require(file_hash(path) == files["scores.csv"], "Changed scores")
        with path.open() as f:
            rows = [r for r in csv.DictReader(f) if r["head"] == "soft" and int(r["large_gap"])]
        if not rows:
            continue
        root = ROOT / "results/local" / name / path.parent.name / "raw"

        def read(file):
            require(file_hash(root / file) == files["raw/" + file], "Changed parent array")
            return np.load(root / file)

        with read("data.npz") as data:
            kinds, draws, true = data["kind"], data["wd"], data["parameters"]
        for r in rows:
            t = int(r["length"])
            key = "_".join(r[q] for q in ("labels", "cap", "policy"))
            with read(key + ".npz") as f:
                v, cov = f["theta"], f["covariance"]
                low, high = f[f"check_soft_{t}"], f[f"soft_{t}"]
            ix = np.flatnonzero(abs(high - low) > 0.001)
            require(len(ix) == int(r["large_gap"]), "Missing discrepancies")
            count += len(ix)
            for idx in ix:
                k, uv = kinds[:t, idx], draws[:t, idx]
                rounded = np.angle(np.exp(1j * (v - true))).tolist()
                with mp.workdps(110):
                    exact = [
                        mp.mpf(float(x)) - mp.mpf(float(y)) for x, y in zip(v, true, strict=True)
                    ]
                a = reference(k, uv, rounded, cov, 80)
                b = reference(k, uv, rounded, cov, 110)
                c = reference(k, uv, exact, cov, 110)
                require(a == b, "Unresolved reference")
                yield (
                    dict(
                        study=name,
                        seed=r["seed"],
                        experiment=key,
                        length=t,
                        word=idx,
                        double=low[idx],
                        extended=high[idx],
                        mp80=a,
                        mp110=b,
                        exact_input=c,
                        err_double=abs(low[idx] - b),
                        err_extended=abs(high[idx] - b),
                        err_offset=abs(c - b),
                    ),
                    dict(k=k, uv=uv, true=true, theta=v, covariance=cov, rounded=np.array(rounded)),
                )
    require(count == PARENTS[name], "Unexpected number of tests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    archive = Archive(NAME, args.replay)
    sources = [Path(__file__), ROOT / f"notes/{NAME}.md"]
    records = []
    for name in PARENTS:
        for row, inputs in outliers(name, sources):
            archive.save(f"word_{len(records)}", **inputs)
            records.append(row)
        print(name, len(records), flush=True)
    archive.finish(dict(outliers=records), sources, mpmath=mp.__version__)
