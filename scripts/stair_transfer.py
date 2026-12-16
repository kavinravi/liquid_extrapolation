"""Rank two anonymous responses to the same reference step from four seconds of history."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from harness.storage import require
from scripts import frozen
from scripts.commission_controls import features
from study.run import file_hash

ARCHIVE = "e31b41da2376d885774891606d346b26926d93db8483d9d7ac6bfcc23e24128e"
FIXED = (
    "blind",
    "initial",
    "last",
    "median",
    "last_valid",
    "trend",
    "settle",
    "filters",
    "pool",
    "linear",
    "absolute",
    "neighbor",
)
PANELS = ("all", "clean", "flagged")
OMIT = (
    "none",
    *(f"valve{i}" for i in range(10, 101, 10)),
    *(f"rise{i}" for i in range(55, 91, 5)),
)
SOURCES = (
    "stair_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)
END = np.array([8, 12, 16])
TOL = 1e-8


def windows(time, request, level, flag):
    require(
        np.array_equal(time, np.arange(30600))
        and np.array_equal(request, np.repeat(np.arange(10, 91, 5), 1800))
        and level.shape == flag.shape == time.shape
        and np.all((level >= 0) & (level <= 100))
        and np.isin(flag, [0, 1]).all(),
        "Unrecognized recording",
    )
    start = np.arange(1800, 30600, 1800)
    i = start[:, None] + np.arange(17)
    return level[i] - request[start, None], flag[i].any(1)


def recordings(data):
    require(file_hash(data) == ARCHIVE, "Wrong data release")
    levels, flags = [], []
    with ZipFile(data) as z:
        for opening in range(10, 101, 10):
            for group in ("Baseline", "PassiveOutflow"):
                with z.open(f"Dataset/{group}/{group}_{opening}pct.csv") as f:
                    header = f.readline().decode("utf-8-sig").strip().split(",")
                    fields = ("Time_s", "Setpoint_pct", "Level_pct", "Sensor_Dropout")
                    samples = np.loadtxt(
                        f, delimiter=",", usecols=[header.index(k) for k in fields]
                    )
                    y, flag = windows(*samples.T)
                    levels.append(y)
                    flags.append(flag)
    levels = np.reshape(levels, (10, 2, 16, 17)).swapaxes(1, 2)
    mask = np.reshape(flags, (10, 2, 16)).any(1)[:, 8:]
    require(mask.sum() == 50, "Changed missing readings")
    return levels[:, :8], levels[:, 8:, :, :5], levels[:, 8:, :, END], mask


def local_controls(early, history):
    """Each opening is unseen. Supervised examples also come from earlier rises."""
    pred = {k: [] for k in ("linear", "absolute", "neighbor")}
    for i, h in enumerate(history):
        train = np.delete(early, i, axis=0).reshape(-1, 17)
        x, z = train[:, :5] / 5, h / 5
        y = train[:, END]
        center = x.mean(0)
        a = x - center
        coef = np.linalg.solve(a.T @ a + 0.1 * np.eye(5), a.T)
        for name, target in (("linear", y), ("absolute", abs(y))):
            p = target.mean(0) + (z - center) @ (coef @ target)
            pred[name].append(abs(p) if name == "linear" else np.maximum(0, p))
        dist = ((z[..., None, :] - x) ** 2).sum(-1)
        near = np.argsort(dist, kind="stable")[..., :5]
        pred["neighbor"].append(abs(y)[near].mean(-2))
    return {k: np.stack(v) for k, v in pred.items()}


def controls(early, h):
    last = h[..., -1:]
    slope = h @ np.arange(-2, 3) / 10
    target = np.arange(55, 91, 5)[None, :, None, None]
    valid = np.where(h + target > 0, np.arange(5), -1).max(-1, keepdims=True)
    latest = np.take_along_axis(h, valid, axis=-1)
    out = dict(
        blind=np.zeros_like(last),
        initial=h[..., :1],
        last=last,
        median=np.median(h[..., 2:], -1, keepdims=True),
        last_valid=latest,
        trend=last + slope[..., None] * (END - 4),
        settle=last * np.exp(-(END - 4) / 3),
    )
    out.update(local_controls(early, h))
    return {k: np.broadcast_to(abs(v), (*h.shape[:-1], 3)) for k, v in out.items()}


def maps(net, split):
    n = 16 if split else 7
    x = np.zeros((2, n, 3))
    x[0, :, 0] = 1
    x[:, :, 2] = 0.25
    if not split:
        x[:, 4:, 2] = 1
    if net is None:
        bases = {
            k: features(x, k == "pool").transpose(0, 2, 1) for k in ("filters", "pool")
        }
    else:
        bases = {"net": net.features(torch.from_numpy(x)).numpy()}
    for k, v in bases.items():
        delta = v[0] - v[1]
        a = delta[:4]
        b = delta[END - 1] if split else delta[4:]
        m = (
            b
            @ a.T
            @ np.linalg.solve(a @ a.T + 0.001 * a.shape[1] * np.eye(4), np.eye(4))
        )
        yield k, m


def predictions(early, h, net):
    out = (
        {}
        if net is not None
        else {k: np.stack([v, v]) for k, v in controls(early, h).items()}
    )
    initial = h[..., :1]
    change = h[..., 1:] - initial
    for split in (False, True):
        for key, matrix in maps(net, split):
            out.setdefault(key, []).append(abs(initial + change @ matrix.T))
    require(set(out) == (set(FIXED) if net is None else {"net"}), "Missing predictions")
    return {k: np.asarray(v) for k, v in out.items()}


def losses(pred, truth):
    require(
        pred.shape == (2, *truth.shape)
        and np.isfinite(pred).all()
        and np.all(pred >= 0)
        and np.isfinite(truth).all(),
        "Invalid forecasts",
    )

    def gap(d):
        diff = d[..., 0, :] - d[..., 1, :]
        return np.where(abs(diff) <= TOL, 0, diff)

    y = abs(truth)
    true, choice = gap(y), gap(pred)
    error = (1 - np.sign(true) * np.sign(choice)) / 2
    return dict(
        error=error[0].mean(-1),
        regret=(error[0] * abs(true)).mean(-1),
        rmse=((pred[0] - y) ** 2).mean((-2, -1)),
        split=error[1].mean(-1),
        t8=error[0, ..., 0],
        t12=error[0, ..., 1],
        t16=error[0, ..., 2],
        truth_tie=(true == 0).mean(-1),
        pred_tie=(choice[0] == 0).mean(-1),
        baseline_closer=(true < 0).mean(-1),
    )


def summarize(pred, truth, flagged):
    values = losses(pred, truth)
    i, j = np.indices((10, 8))
    keep = np.stack(
        [
            np.ones_like(flagged),
            *(i != v for v in range(10)),
            *(j != v for v in range(8)),
        ]
    )
    table = np.stack(list(values.values())).reshape(len(values), -1)
    for panel, selected in zip(
        PANELS, (np.ones_like(flagged), ~flagged, flagged), strict=True
    ):
        w = (keep & selected).reshape(len(OMIT), -1)
        counts = w.sum(-1)
        require(np.all(counts > 0), "Empty panel")
        mean = w @ table.T / counts[:, None]
        mean[:, list(values).index("rmse")] **= 0.5
        for omit, count, row in zip(OMIT, counts, mean, strict=True):
            yield dict(
                panel=panel,
                omit=omit,
                pairs=count,
                **dict(zip(values, row, strict=True)),
            )


def evaluate(data, net):
    early, h, truth, flagged = data
    pred = predictions(early, h, net)
    scores = [
        dict(control=k, **r)
        for k, v in pred.items()
        for r in summarize(v, truth, flagged)
    ]
    if net is None:
        pred.update(history=h, truth=truth, flagged=flagged, calibration=early)
    return scores, pred


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    data = recordings(args.data)
    src = [Path(__file__).with_name(k + ".py") for k in SOURCES]
    frozen.run(
        args.study,
        args.output,
        args.record,
        src,
        lambda _seed, net: evaluate(data, net),
    )


if __name__ == "__main__":
    main()
