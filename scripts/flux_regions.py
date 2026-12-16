"""Define history groups with excitation alone. Screen only the 3C92 pilot responses."""

import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from flux.data import ordinary, read, sample
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.field_effects import MATERIALS
from scripts.field_summary import GROUPS, weights
from scripts.flux_summary import PRIVATE, OUT, checks
from study.run import file_hash

RULES = {
    "outward": ("dense", "path_lag_both", "path_swiglu"),
    "slow": ("dense", "path_lag_both", "path_blind_swiglu"),
    "short": ("fast", "path_lag_both", "path_blind_swiglu"),
    "narrow": ("fast", "path_ridge_positive", "path_ridge_linear"),
}
ROOT = Path(__file__).resolve().parents[1]
ROSTER = tuple(json.loads((ROOT / "configs/flux_confirm_d.json").read_text())["models"])


def history(b, dt):
    require(
        b.shape == (len(dt), 9) and np.all(dt > 0) and np.isfinite(b).all(),
        "Wrong past",
    )
    a = b[:, -1]
    db = np.diff(b, axis=1)
    total = abs(db).sum(1)
    net = b[:, -1] - b[:, 0]
    span = np.ptp(b, axis=1)
    denom = np.where(total > 0, total, 1)
    return dict(
        start=abs(a),
        time=dt,
        travel=total,
        range=span,
        speed=total / (2 * dt),
        delta=abs(net),
        direct=abs(net) / denom,
        last=abs(db[:, -1]) / dt * 4,
        position=abs(a) / (span + 1e-9),
        outward=abs(a) - abs(b[:, 0]),
        recover=abs(b).max(1) - abs(a),
        curve=abs(np.diff(db, axis=1)).sum(1) / denom,
    )


def masks(f):
    return dict(
        outward=f["outward"] >= 0.015,
        slow=f["speed"] <= np.median(f["speed"]),
        short=f["travel"] <= np.quantile(f["travel"], 0.25),
        narrow=f["range"] <= np.quantile(f["range"], 0.25),
    )


def labels(material):
    data = read(material, responses=False)
    require(data.h is None, "Unexpected material response")
    w = ordinary(data, "dense")
    b = sample(data.b, w.row, w.start[:, None] + np.arange(-8, 1) * w.d[:, None] / 4)
    return w.row, history(b, w.d)


def partition():
    p = OUT / "flux_groups.csv"
    require(file_hash(p) == GROUPS, "Group file changed")
    with p.open() as f:
        rowlist = list(csv.DictReader(f))
    for m in MATERIALS:
        data = [r for r in rowlist if r["material"] == m]
        ids, features = labels(m)
        require(np.array_equal(ids, [int(r["row"]) for r in data]), "Window mismatch")
        tag = masks(features)
        for i, r in enumerate(data):
            yield dict(
                material=m,
                row=r["row"],
                group=r["group"],
                separate=r["separate"],
                **{k: int(y[i]) for k, y in tag.items()},
            )


def bins(rows, rule, split):
    high = np.array([int(r[rule]) for r in rows])
    require(np.isin(high, [0, 1]).all() and split in (0, 1), "Bad group")
    high = high.astype(bool)

    def weight(mask):
        if split:
            mask = mask & np.array([bool(int(r["separate"])) for r in rows])
        require(mask.any(), "No valid waveform in group")
        if not split:
            return mask / mask.sum()
        return weights(
            [int(r["group"]) if ok else None for ok, r in zip(mask, rows, strict=True)]
        )

    return high, weight(high), weight(~high), weight(np.ones(len(rows), bool))


def pilots():
    store = {"dense": {}, "fast": {}}
    for study, folder, prefix in (
        ("flux_pilot_high", "flux_pilot_export", ""),
        ("flux_field", "flux_field_export", "path_"),
    ):
        base = OUT / study
        plan = json.loads((base / "plan.json").read_text())
        cfg = plan["config"]
        require(cfg["seeds"] == list(range(131167, 131171)), "Changed draws")
        table = dict(rows(base / "report/trials.csv"))
        p = checks(PRIVATE / folder / study, cfg, plan["identity"], table)
        with np.load(p, allow_pickle=False) as saved:
            for band, data in store.items():
                x = saved[f"flux_{band}_3c92_coarse_mse"]
                require(x.shape == (4, 32, 120) and (x > 0).all(), "Wrong pilot bank")
                for j, m in enumerate(cfg["models"]):
                    data[prefix + m] = x[:, j]
    return {k: {m: a[m] for m in ROSTER} for k, a in store.items()}


def screen(f, perf):
    pairs = (
        ("liquid", "swiglu"),
        ("path_lag_both", "path_swiglu"),
        ("path_lag", "path_affine"),
        ("path_positive", "path_linear"),
        ("path_ridge_positive", "path_ridge_linear"),
        ("path_ridge_positive", "path_ridge_swiglu"),
        ("path_lag_both", "path_blind_swiglu"),
        ("path_ridge_static", "linear"),
    )
    for band, p in perf.items():
        best = min(np.mean(x) for x in p.values())
        for (k, v), q in product(f.items(), (0.25, 0.5, 0.75)):
            cut = np.quantile(v, q)
            high = v > cut
            meta = dict(
                band=band, feature=k, quantile=q, cut=cut, n_high=int(high.sum())
            )
            if not (high.any() and (~high).any()):
                yield dict(**meta, kind="empty")
                continue
            lo, hi = [min(p, key=lambda m: p[m][:, z].mean()) for z in (~high, high)]
            policy = np.where(high, p[hi], p[lo]).mean()
            yield dict(
                **meta,
                kind="selection",
                lower=lo,
                higher=hi,
                overall=1 - np.sqrt(policy / best),
            )
            for m, c in pairs:
                a, b = p[m], p[c]
                low, up = [
                    0.5 * np.log(b[:, z].mean(1) / a[:, z].mean(1)).mean()
                    for z in (~high, high)
                ]
                yield dict(
                    **meta,
                    kind="comparison",
                    model=m,
                    control=c,
                    low_gain=1 - np.exp(-low),
                    high_gain=1 - np.exp(-up),
                    difference=up - low,
                )
        for rule, (name, m, c) in RULES.items():
            if name != band:
                continue
            take = masks(f)[rule]
            a, b = p[m], p[c]
            for s in range(len(a)):

                def gain(mask):
                    return 1 - np.sqrt(a[s, mask].mean() / b[s, mask].mean())

                yield dict(
                    band=band,
                    feature=rule,
                    kind="candidate",
                    model=m,
                    control=c,
                    seed=131167 + s,
                    selected=int(take.sum()),
                    gain=gain(take),
                    other=gain(~take),
                )


if __name__ == "__main__":
    part = list(partition())
    require(len(part) == 381, "Changed number of held waveforms")
    for m in MATERIALS:
        panel = [r for r in part if r["material"] == m]
        for rule in RULES:
            for split in (0, 1):
                _, a, b, _ = bins(panel, rule, split)
                print(m, rule, split, int((a > 0).sum()), int((b > 0).sum()))
    write_csv(OUT / "flux_history.csv", part)
    write_csv(OUT / "flux_history_pilot.csv", list(screen(labels("3C92")[1], pilots())))
