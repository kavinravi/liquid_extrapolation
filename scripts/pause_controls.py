"""Previously fitted command-only regressions and equations for the pause study."""

import argparse
import numpy as np

from scripts.history_controls import REFERENCES
from scripts import response_filters, second_order
from scripts.pause_transfer import (
    BLOCKS,
    COUNTS,
    TASKS,
    problems,
    raw_record,
    scores,
    views,
    write,
)
from scripts.sweep_audit import LOCAL, OUT, load, sources


def forecast(a, coef, params):
    # These controls integrate known commands, so no later reading enters their state.
    x = a["query"]
    h = a["history"]
    before = np.broadcast_to(h[None, :, None, None], (*x.shape[:-1], *h.shape[-2:]))
    z = np.concatenate((before, x[..., None, :]), axis=-2).reshape(-1, 9, x.shape[-1])
    filters = response_filters.predict(coef, z, 1)[:, -1].reshape(*x.shape[:-1], 2)
    return dict(
        filters=filters[..., 0],
        quadratic=filters[..., 1],
        equation=second_order.predict(z, params)[:, -1].reshape(x.shape[:-1]),
    )


def main(record):
    folder = LOCAL / "pause_controls"
    if record:
        folder.mkdir()
    table = []
    for study, seeds in BLOCKS.items():
        for hashes in load(OUT / f"{study}_references.json").values():
            sources(hashes)
        for task in TASKS:
            for s in seeds:
                file = f"{task}_{s}.npz"
                with np.load(
                    LOCAL / f"{study}_filters" / file, allow_pickle=False
                ) as f:
                    coef = f["coefficients"]
                with np.load(
                    LOCAL / f"{study}_second_order" / file, allow_pickle=False
                ) as f:
                    params = f["fit2"]
                data = {}
                for k in COUNTS:
                    a = problems(task.split("_")[1], s, k)
                    pred = forecast(a, coef, params)
                    for m in REFERENCES:
                        info = dict(task=task, seed=s, model=m, passed=1)
                        for view in views(k):
                            p = pred[m][:, :, 1:] if view == "missing" else pred[m]
                            table.extend(info | r for r in scores(a, k, view, p))
                    data.update({f"{k}_{key}": v for key, v in (a | pred).items()})
                raw_record(folder / file, data, record)
            print(study, task, len(table), flush=True)
    write(OUT / "pause_controls.csv", table, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    main(p.parse_args().record)
