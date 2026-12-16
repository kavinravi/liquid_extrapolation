"""Integrate excess tracking error exactly between consecutive action boundaries."""

from itertools import product
from pathlib import Path
import json

import numpy as np
import torch

from harness.plan import digest
from harness.storage import require
from scheduling import decisions, schedules
from scripts import request_endpoints as end
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import DECISIONS
from scripts.request_endpoints import GRIDS, MODELS, TASKS
from scripts.response_filters import ARMS
from scripts.sweep_audit import OUT, LOCAL
from study.run import file_hash

METHODS = MODELS + ARMS


def risk(y, p, lo, hi):
    """Mean absolute tracking loss over the entire interval. Last axis indexes orders."""
    order = np.argsort(p, axis=-1, kind="stable")
    levels = np.take_along_axis(p, order, -1)
    y = np.take_along_axis(y, order, -1)
    # Assign every cell of an equal-prediction group to its first original action.
    distinct = np.diff(levels, axis=-1, prepend=-np.inf) > 0
    first = np.maximum.accumulate(
        np.where(distinct, np.arange(p.shape[-1]), 0), axis=-1
    )
    y = np.take_along_axis(y, first, -1)
    left, right = np.broadcast_arrays(lo, hi, y[..., :1])[:2]
    boundaries = np.clip((levels[..., 1:] + levels[..., :-1]) / 2, left, right)
    edges = np.concatenate((left, boundaries, right), -1)
    a, b = edges[..., :-1] - y, edges[..., 1:] - y
    return ((b * abs(b) - a * abs(a)) / 2).sum(-1) / (right - left)[..., 0]


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    require(
        y.shape == p.shape
        and y.ndim == 2
        and y.shape[1] == 6
        and len(y) > 0
        and np.isfinite(y).all()
        and np.isfinite(p).all(),
        "Invalid forecasts",
    )
    lo, hi = y.min(1, keepdims=True), y.max(1, keepdims=True)
    span = hi - lo
    require(np.all(span > 0), "Flat action set")
    offset = (p - y).mean(1, keepdims=True)

    def regret(z, a, b):
        loss = (risk(y, z, a, b) - risk(y, y, a, b)) / span[:, 0]
        require(
            loss.min() > -1e-10 and loss.max() < 1 + 1e-10, "Invalid integrated loss"
        )
        return np.clip(loss, 0, 1).mean()

    i, j = np.triu_indices(6, k=1)
    rank = np.sign(y[:, i] - y[:, j]) * np.sign(p[:, i] - p[:, j])
    total = np.mean(((p - y) / span) ** 2)
    shift = np.mean((offset / span) ** 2)
    center = np.mean(((p - y - offset) / span) ** 2)
    require(
        np.isclose(total, shift + center, rtol=1e-12, atol=1e-14),
        "Changed decomposition",
    )
    return dict(
        within=regret(p, lo, hi),
        fixed=regret(p, -0.3, 0.3),
        centered=regret(p - offset, lo, hi),
        disagreement=(1 - rank).mean() / 2,
        rmse=np.sqrt(total),
        offset=np.sqrt(shift),
        residual=np.sqrt(center),
    )


def cohort(letter):
    name = "schedule_confirm_" + letter
    src = OUT / name
    manifest = json.loads((src / "plan.json").read_text())
    cfg = manifest["config"]
    expected = sorted(
        r["trial"] for (_, m, _), r in rows(src / "report/trials.csv") if m in MODELS
    )
    trials = {key: r for key, r in rows(src / "fits.csv")}
    filters = {key: r for key, r in rows(src / "filters.csv")}
    file = OUT / "private" / f"request_{letter}.npz"
    with np.load(file, allow_pickle=False) as data:
        require(
            data["study"].item() == manifest["identity"]
            and data["trials"].item() == digest(expected)
            and data["source"].item() == file_hash(Path(end.__file__))
            and data["seeds"].tolist() == cfg["seeds"]
            and tuple(cfg["tasks"]) == TASKS
            and len(expected) == 1280,
            "Wrong endpoint package",
        )
        pred, y = data["prediction"], data["actual"]
        require(
            pred.shape == (10, 16, 8, 2, 128, 6)
            and y.shape == (10, 16, 2, 128, 6)
            and pred.dtype == y.dtype == np.float32,
            "Changed predictions",
        )
    for (i, t), (j, s) in product(enumerate(TASKS), enumerate(cfg["seeds"])):
        _, law, view = t.split("_")
        other = t.replace("_visible", "_hidden")
        bank = schedules(law, view, s, 128)
        with np.load(
            LOCAL / f"{name}_filters" / f"{other}_{s}.npz", allow_pickle=False
        ) as saved:
            for q, g in enumerate(GRIDS):
                x, actual = bank[g]
                truth = y[i, j, q]
                np.testing.assert_array_equal(
                    actual[:, -1, 0].numpy().reshape(128, 6), truth
                )
                probe = x.numpy()[:6, 8:, -2 - int(law == "exchange")]
                forecasts = {
                    m: v for m, v in zip(MODELS, pred[i, j, :, q], strict=True)
                }
                extra = saved["choose_" + g][:, -1, :].T
                forecasts.update(
                    {m: v.reshape(128, 6) for m, v in zip(ARMS, extra, strict=True)}
                )
                for m, p in forecasts.items():
                    original = filters[other, m, s] if m in ARMS else trials[t, m, s]
                    check = decisions(torch.from_numpy(p), torch.from_numpy(truth))
                    for k in DECISIONS:
                        field = f"choose_{g}_{k}" if m in ARMS else f"{k}_{g}"
                        require(
                            abs(check[k] - float(original[field])) < 1e-10,
                            "Action summary mismatch",
                        )
                    yield (
                        dict(
                            task=t,
                            model=m,
                            seed=s,
                            grid=g,
                            passed=int(original["passed"]),
                            regret=check["regret"],
                            **score(truth, p),
                        ),
                        None,
                    )
                for k, command in enumerate(probe):
                    yield (
                        None,
                        dict(
                            task=t,
                            seed=s,
                            grid=g,
                            order=k,
                            u1=command[0].item(),
                            u2=command[1].item(),
                            u3=command[2].item(),
                            truth=truth[0, k].item(),
                            **{key: v[0, k].item() for key, v in forecasts.items()},
                        ),
                    )


def main():
    tests, examples = [], []
    for letter in ("a", "b"):
        for row, example in cohort(letter):
            if row is not None:
                tests.append(row)
            else:
                examples.append(example)
    require(len(tests) == 6400 and len(examples) == 3840, "Incomplete endpoint tables")
    write_csv(OUT / "request_scores.csv", tests)
    write_csv(OUT / "request_examples.csv", examples)
    print(len(tests), "original metrics reproduced", len(examples), "worked endpoints")


if __name__ == "__main__":
    main()
