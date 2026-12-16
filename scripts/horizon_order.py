"""Diagnostic after seeing deadline failures. Give each Transformer the true direction of response."""

from statistics import fmean

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.horizon_contrasts import collect
from scripts.horizon_scores import BLOCKS, MODELS, TASKS, VIEWS, score
from scripts.sweep_audit import LOCAL, OUT, load, sources


def check_order(p, y, original):
    difference = p[..., 1] - p[..., 0]
    require((difference != 0).all(), "Cannot sort tied response")
    q = np.sort(p, axis=-1)
    ordered = score(q, y)
    # With known direction, only the midpoint of the predictions matters.
    delta = np.abs(q.mean(-1).clip(-1, 1) - y.mean(-1).clip(-1, 1)) / 2
    raw = np.where(difference > 0, delta, 1 - delta)
    for h, g in enumerate(("ordinary", "longer")):
        np.testing.assert_allclose(
            [original[g], ordered[g]],
            [raw[h].mean(), delta[h].mean()],
            rtol=0,
            atol=3e-14,
        )
    return dict(
        inverted_short=np.mean(difference[0] < 0),
        inverted_long=np.mean(difference[1] < 0),
        original=original["either"],
        **ordered,
    )


def main():
    for refs in load(OUT / "horizon_references.json").values():
        sources(refs)
    for refs in load(OUT / "pause_references.json").values():
        sources(refs)
    data = collect()
    rows = []
    for study, seeds in BLOCKS.items():
        with np.load(OUT / f"private/horizon_{study[-1]}.npz", allow_pickle=False) as f:
            pred = f["prediction"]
        for i, task in enumerate(TASKS):
            for j, s in enumerate(seeds):
                with np.load(
                    LOCAL / f"pause_controls/{task}_{s}.npz", allow_pickle=False
                ) as raw:
                    for k, v in enumerate(VIEWS):
                        y = raw[v[:2] + "truth"][:, :, 1]
                        for z, m in enumerate(MODELS):
                            r = check_order(pred[i, j, k, z], y, data[task, s, v, m])
                            rows.append(dict(task=task, seed=s, model=m, view=v, **r))
    require(len(rows) == 3072, "Wrong panel")
    write_csv(OUT / "horizon_order.csv", rows)
    for m in MODELS:
        wins = 0
        for task in TASKS:
            for v in VIEWS:
                group = [
                    r
                    for r in rows
                    if (r["model"], r["task"], r["view"]) == (m, task, v)
                ]
                require(len(group) == 32, "Missing draw")
                wins += all(
                    fmean(r[k] - r["mass"] * c for r in group) < 0
                    for k, c in (("either", 1), ("average", 0.5))
                )
        print(m, wins)


if __name__ == "__main__":
    main()
