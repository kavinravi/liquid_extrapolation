"""Evaluate fitted numerical references and two simple actions on matched histories."""

import argparse

import numpy as np

from harness.storage import require
from scripts import history_probe as probe
from scripts import response_filters, second_order
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.history_transfer import BLOCKS
from scripts.sweep_audit import OUT, LOCAL, load, sources

REFERENCES = ("filters", "quadratic", "equation")
HEURISTICS = ("trend", "last")


def controls(case, coef, params):
    x, y, w = (case[k] for k in ("x", "truth", "weights"))
    flat = x.reshape(-1, *x.shape[-2:])
    filters = response_filters.predict(coef, flat, 1)[:, -1].reshape(*y.shape, 2)
    predictions = dict(
        filters=filters[..., 0],
        quadratic=filters[..., 1],
        equation=second_order.predict(flat, params)[:, -1].reshape(y.shape),
    )
    now = x[:, :, 0, 0, -1, 0]
    level = now[:, :, None, None]
    choices = dict(
        trend=(x[:, :, :1, :, -2, 0] > level).astype(int),
        last=(x[:, :, :1, :, -2, 1] < level).astype(int),
    )
    records = []
    for q, grid in enumerate(probe.GRIDS):
        for model, values in predictions.items():
            records.append(
                dict(
                    grid=grid, model=model, **probe.measure(y[q], w, now[q], values[q])
                )
            )
        for model, best in choices.items():
            records.append(
                dict(grid=grid, model=model, **probe.actions(y[q], w, now[q], best[q]))
            )
    return records, predictions | choices


def main(record):
    dest = LOCAL / "history_controls"
    if record:
        dest.mkdir()
    scores = []
    for study, seeds in BLOCKS.items():
        for hashes in load(OUT / f"{study}_references.json").values():
            sources(hashes)
        for task in probe.TASKS:
            for s in seeds:
                with np.load(
                    LOCAL / f"{study}_filters" / f"{task}_{s}.npz", allow_pickle=False
                ) as f:
                    coef = f["coefficients"]
                with np.load(
                    LOCAL / f"{study}_second_order" / f"{task}_{s}.npz",
                    allow_pickle=False,
                ) as f:
                    params = f["fit2"]
                arrays = {}
                for tail in (0, 1):
                    case = probe.pairs(task.split("_")[1], s, tail)
                    summary, p = controls(case, coef, params)
                    scores.extend(
                        dict(task=task, seed=s, tail=tail, **r) for r in summary
                    )
                    arrays.update({f"{k}_{tail}": v for k, v in (case | p).items()})
                path = dest / f"{task}_{s}.npz"
                if record:
                    with path.open("xb") as f:
                        np.savez(f, **arrays)
                else:
                    with np.load(path, allow_pickle=False) as saved:
                        require(set(saved) == set(arrays), "Wrong controls")
                        for k, v in arrays.items():
                            np.testing.assert_array_equal(v, saved[k], strict=True)
    table = OUT / "history_controls.csv"
    require(len(scores) == 2560, "Wrong reference count")
    if record:
        require(not table.exists(), "Controls already recorded")
        write_csv(table, scores)
    fields = dict.fromkeys(k for r in scores for k in r)
    require(
        [r for _, r in rows(table)]
        == [{k: str(r.get(k, "")) for k in fields} for r in scores],
        "Changed references",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    main(parser.parse_args().record)
