"""Verify numerical forecasts for the held-out Static PsRP 1 recording grids."""

import argparse
import csv
import os

import numpy as np

from harness.storage import require
from regrid import static, windows
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from scripts.voltage_controls import forecasts, fit
from voltages import examples, records, scores


def main(record):
    report = OUT / "regrid_controls.csv"
    dest = OUT / "private" / "regrid"
    if record:
        require(not report.exists(), "Keep prior summary")
        dest.mkdir()
    templates, groups = records()
    weights = fit(templates, groups["train"])
    ids, v, unit, cuts = static(os.environ["STATIC_PULSE"])
    bank = windows(v, unit, cuts)
    bank["novel"] = examples(templates, groups["novel"], "novel")
    results = []
    first = {}
    for grid, (x, y) in bank.items():
        cell = (
            ids.repeat(len(cuts)) if grid != "novel" else groups["novel"][0].repeat(4)
        )
        arrays = {"truth": y.numpy(), "cell": cell}
        for i, (model, p, q, pred) in enumerate(forecasts(x, weights)):
            if i not in (0, 1, 16):
                continue
            require(
                (model, p, q)
                == {0: ("persist", 0, 0), 1: ("jump", 0, 0), 16: ("refit", 0.001, 0.1)}[
                    i
                ]
                and np.isfinite(pred).all(),
                "Changed reference",
            )
            series = arrays[model] = pred[..., None]
            row = scores(series, arrays["truth"], cell)
            if grid == "uniform":
                first[model] = series
            elif grid != "novel":
                row.update(
                    {
                        "drift_" + k: z
                        for k, z in scores(series, first[model], cell).items()
                        if k == "rmse" or k.startswith("cell")
                    }
                )
            results.append(dict(grid=grid, model=model, **row))
            if i == 16:
                break
        if grid == "uniform":
            arrays.update({f"weight_{k}_{p}": w for (k, p), w in weights.items()})
        path = dest / (grid + ".npz")
        if record:
            with path.open("xb") as f:
                np.savez(f, **arrays)
        else:
            with np.load(path, allow_pickle=False) as saved:
                require(set(arrays) == set(saved), "Missing controls")
                for name, z in arrays.items():
                    np.testing.assert_array_equal(z, saved[name])
    require(len(results) == 18, "Unmatched control coverage")
    if record:
        write_csv(report, results)
    else:
        with report.open() as f:
            stored = list(csv.DictReader(f))
        for a, b in zip(stored, results, strict=True):
            require(
                set(k for k, s in a.items() if s) == set(b)
                and all(a[k] == str(z) for k, z in b.items()),
                "Changed control summary",
            )
    print("Verified", len(results), "control rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    main(p.parse_args().record)
