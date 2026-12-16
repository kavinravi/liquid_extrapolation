"""Split fixed-range regret into requests inside and outside the attainable range."""

from itertools import product

import numpy as np

from harness.storage import require
from scripts.compare import write_csv
from scripts.request_contrasts import collect, GRIDS, SEEDS, TASKS
from scripts.request_scores import risk, ARMS, MODELS
from scripts.sweep_audit import LOCAL, OUT, load, sources


def regions(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    require(
        y.shape == p.shape
        and y.ndim == 2
        and y.shape[1] == 6
        and len(y)
        and np.isfinite(y).all()
        and np.isfinite(p).all(),
        "Invalid action set",
    )
    low, high = y.min(1, keepdims=True), y.max(1, keepdims=True)
    span = high - low
    require((span > 0).all(), "Flat action set")
    a, b = np.clip(low, -0.3, 0.3), np.clip(high, -0.3, 0.3)
    width = b - a
    # A zero length piece contributes zero regardless of the interval used for risk.
    right = np.where(width > 0, b, a + 1)
    inside = (risk(y, p, a, right) - risk(y, y, a, right)) * (width / span)[:, 0] / 0.6
    total = (risk(y, p, -0.3, 0.3) - risk(y, y, -0.3, 0.3)) / span[:, 0]
    outside = total - inside
    weight = width[:, 0] / 0.6
    require(
        (inside >= -1e-10).all()
        and (inside <= weight + 1e-10).all()
        and (outside >= -1e-10).all()
        and (outside <= 1 - weight + 1e-10).all(),
        "Inconsistent regret contributions",
    )
    return dict(
        inside_mass=weight.mean(),
        inside=np.maximum(0, inside).mean(),
        outside=np.maximum(0, outside).mean(),
    )


def main():
    for hashes in load(OUT / "request_references.json").values():
        sources(hashes)
    scores = collect()
    out = []
    for letter in "ab":
        with np.load(
            OUT / "private" / f"request_{letter}.npz", allow_pickle=False
        ) as source:
            pred, y, seeds = source["prediction"], source["actual"], source["seeds"]
        expected = SEEDS[:16] if letter == "a" else SEEDS[16:]
        require(tuple(seeds) == expected, "Unexpected endpoint seeds")
        for (i, t), (j, s) in product(enumerate(TASKS), enumerate(expected)):
            other = t.replace("_visible", "_hidden")
            with np.load(
                LOCAL / f"schedule_confirm_{letter}_filters" / f"{other}_{s}.npz",
                allow_pickle=False,
            ) as filters:
                for q, g in enumerate(GRIDS):
                    forecasts = dict(zip(MODELS, pred[i, j, :, q], strict=True))
                    raw = filters["choose_" + g][:, -1, :].T
                    forecasts.update(
                        zip(ARMS, raw.reshape(len(ARMS), 128, 6), strict=True)
                    )
                    for m, p in forecasts.items():
                        parts = regions(y[i, j, q], p)
                        fixed = scores[t, m, s]["fixed_" + g]
                        require(
                            abs(fixed - parts["inside"] - parts["outside"]) < 1e-10,
                            "Fixed-range mismatch",
                        )
                        out.append(
                            dict(task=t, model=m, seed=s, grid=g, fixed=fixed, **parts)
                        )
    require(len(out) == 6400, "Incomplete tables")
    write_csv(OUT / "request_regions.csv", out)


if __name__ == "__main__":
    main()
