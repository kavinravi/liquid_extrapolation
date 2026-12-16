"""Reconstruct the largest numerical discrepancies in adaptive calibration on two precision grids."""

import argparse
from decimal import Decimal, ROUND_FLOOR, localcontext
import json
from pathlib import Path
from time import perf_counter

import mpmath as mp
import numpy as np

from harness.storage import require
from scripts import curves_active as study
from scripts.endpoint_study import Archive
from scripts.mixing_active_summary import tables
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

NAME = "curves_active_precision"
FULL = NAME + "_replication"
TOL = 1e-5


def decimal(x):
    return Decimal.from_float(float(x))


def reference(x, axes, table, times, precision):
    """Compute the normalised interpolant from four cardinal weights before contraction."""
    with localcontext() as ctx, mp.workdps(precision + 8):
        ctx.prec = precision
        size = table.shape[1]
        pace = Decimal(size) / Decimal(str(2 * mp.pi))
        z = list(map(decimal, x[0, :2]))
        j = x[-1, 11:13].argmax()
        phase = mp.mpf(float(x[-1, 13]))
        for t, line in enumerate(x[: max(times)], 1):
            k = line[2:6].argmax()
            i = axes[k]
            index = z[i] * pace
            node = int(index.to_integral_value(rounding=ROUND_FLOOR))
            r = index - node
            q = 1 - r
            # Twice the scalar spline weights. The scale cancels under normalization.
            weights = -r * q * q, 2 - 5 * r * r + 3 * r**3, r + 4 * r * r - 3 * r**3, -r * r * q
            v = table[k, [(node + d) % size for d in (-1, 0, 1, 2)]]
            vector = [sum(w * a for w, a in zip(weights, column, strict=True)) for column in v.T]
            norm = sum(a * a for a in vector).sqrt()
            require(norm > 0 and line[14] == 1, "Invalid direction or duration")
            z[1 - i] += sum(u * decimal(a) for u, a in zip(vector, line[6:11], strict=True)) / norm
            if t in times:
                yield t, float(mp.sqrt(2) * mp.cos(mp.mpf(str(z[j])) + phase))


def audit(source, seed):
    folder = OUT / source / str(seed)
    manifest = folder / "manifest.json"
    meta = json.loads(manifest.read_text())
    require(meta["seed"] == seed and meta["cases"] == study.CASES, "Source mismatch")
    local = ROOT / "results/local" / source / str(seed) / "raw"

    def read(key):
        key += ".npz"
        require(file_hash(local / key) == meta["files"]["raw/" + key], "Changed parent")
        return np.load(local / key)

    with read("inputs") as bank:
        x = bank["words"]
    scores = {}
    for row in tables(folder, meta, "scores"):
        name = "_".join(row[k] for k in ("law", "budget", "nodes", "policy", "cap"))
        scores[name, int(row["t"])] = float(row["max_gap"])
    require(len(scores) == 1368, "Missing parent scores")
    convert = np.frompyfunc(decimal, 1, 1)
    for name in sorted({key[0] for key in scores}):
        pairs = {}
        use = {}
        with read(name) as model:
            for t in study.LENGTHS:
                a, b = model[f"double_{t}"], model[f"pred_{t}"]
                diff = abs(a - b)
                require(diff.max() == scores[name, t], "Different parent arithmetic")
                selected = diff > TOL
                selected[np.argmax(diff)] = True
                for i in np.flatnonzero(selected):
                    pairs[i, t] = a[i], b[i]
                    use.setdefault(i, set()).add(t)
            axes = model["axes"]
            table = convert(model["states"][-1])
        for i, times in use.items():
            low = dict(reference(x[i], axes, table, times, 65))
            for t, result in reference(x[i], axes, table, times, 105):
                require(result == low[t], "Unresolved reference")
                a, b = pairs[i, t]
                yield dict(
                    seed=seed,
                    model=name,
                    t=t,
                    word=i,
                    double=a,
                    extended=b,
                    d65=low[t],
                    d105=result,
                    disputed=int(abs(a - b) > TOL),
                    err_double=abs(result - a),
                    err_extended=abs(result - b),
                )


def run(seed, replay):
    start = perf_counter()
    name, parent = (NAME, study.NAME) if seed == study.PILOT else (FULL, study.FULL)
    archive = Archive(f"{name}/{seed}", replay)
    rows = list(audit(parent, seed))
    files = [
        Path(__file__),
        Path(study.__file__),
        ROOT / f"notes/{NAME}.md",
        OUT / parent / str(seed) / "manifest.json",
    ]
    archive.finish(dict(checks=rows), files, seed=seed, mpmath=mp.__version__)
    print(
        seed,
        len(rows),
        sum(r["disputed"] for r in rows),
        max(r["err_extended"] for r in rows),
        round(perf_counter() - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    pilot = args.worker is None
    name = NAME if pilot else FULL
    if not args.replay:
        (OUT / name).mkdir(exist_ok=True)
    for s in (study.PILOT,) if pilot else study.SEEDS[args.worker :: 4]:
        run(s, args.replay)
