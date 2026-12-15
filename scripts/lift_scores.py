"""Witnesses, information bounds and calibration for the hidden-coordinate experiment."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from harness import build_model
from harness.storage import open_bank
from lifting import N, TASK, XS, YS, installed, spline
from scripts.alias_scores import rms
from scripts.compare import effect, holm, write_csv
from scripts.resumed_study import load_resumed
from scripts.root_floor import VALUES
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

OUTDIR = ROOT / "results/local/lift_scores"
TESTS = [(name, "mean") for name in ("stable", "loose", "gru", "liquid", "swiglu")] + [
    ("mean", "probe")
]


def check_map(slopes, stable):
    """All knots of H, of the target, and all preimages of H knots including saturation."""
    if len(slopes) != N or min(slopes) < 0 or max(slopes) > (1 if stable else 2):
        raise ValueError("Invalid spline")
    knots = np.linspace(0, 1, N + 1)
    heights = np.r_[0, slopes.cumsum() / N]

    def half(x):
        return np.minimum(1, np.interp(x, knots, heights))

    if heights[-1] > 1:
        cuts = np.r_[knots, np.interp(1, heights, knots)]
    else:
        cuts = knots
    points = np.unique(np.r_[cuts, XS, np.interp(cuts, heights, knots)])
    ends = np.array([0, 15 / 16, 1.0])
    adaptive = np.r_[ends, half(ends), half(half(ends[1:]))]
    grid = np.linspace(0, 1, 4097)
    empirical = np.unique(np.r_[points, adaptive, grid])
    a = half(empirical)
    b = half(a)
    err = b - np.interp(empirical, XS, YS)

    def peak(indices):
        return abs(err[np.searchsorted(empirical, indices)]).max()

    if stable:
        if peak(adaptive) < 1 / 192 - 1e-10 or peak(grid) < 163 / 32768 - 1e-10:
            raise ArithmeticError("Violation of the uniform floor")
    if peak(points) + 1e-10 < abs(err).max():
        raise ArithmeticError("Missed composition breakpoint")
    current = torch.from_numpy(empirical)
    mask = torch.zeros_like(current, dtype=torch.bool)
    for ref in (a, b):
        current = spline(torch.from_numpy(slopes), mask, current)
        np.testing.assert_allclose(current.numpy(), ref, atol=1e-12, rtol=1e-12)
    return dict(
        grid=peak(grid),
        probes=peak(adaptive),
        uniform=peak(points),
        maximizing=points[abs(err[np.searchsorted(empirical, points)]).argmax()],
        slope=max(slopes),
    ), dict(points=points, adaptive=adaptive, x=empirical, first=a, second=b, error=err)


def lookup(x, y):
    """Read only the first labelled transition of each training sequence."""
    initial, command = x[:, 0, 0].double().numpy(), x[:, 0, 1].bool().numpy()
    value = y[:, 0, 0].double().numpy()
    a, b = np.where(command, 1 - initial, initial), np.where(command, 1 - value, value)
    support, inverse, count = np.unique(a, return_inverse=True, return_counts=True)
    return support, np.bincount(inverse, weights=b) / count


def paths(x, xp, yp, scalar=False):
    a = b = x[:, 0, 0].double().numpy()
    history = []
    for u in x[:, :, 1].bool().numpy().T:
        c = np.where(u, 1 - np.interp(1 - b, xp, yp), np.interp(b, xp, yp))
        a, b = c, c if scalar else a
        history.append(np.stack((a, b), -1))
    return np.stack(history, 1)


def paired_scores(p, q, a, b, aware):
    if p.shape != a.shape or q.shape != a.shape or b.shape != a.shape:
        raise ValueError("Unmatched forecast shape")
    ea, eb = rms(p - a), rms(q - b)
    joint = np.hypot(ea, eb) / np.sqrt(2)
    floor = rms((a - b) / 2)
    if not aware:
        np.testing.assert_array_equal(p, q)
        np.testing.assert_allclose(
            joint, np.hypot(floor, rms(p - (a + b) / 2)), atol=1e-12, rtol=1e-12
        )
    return dict(a=ea, b=eb, joint=joint, floor=floor, informed=aware, n=a.size)


def calibration():
    values = np.array([np.interp(1.0, XS, YS), 1.0])
    readings = values[None, :] + np.array([-0.125, 0.0, 0.125])[:, None]
    selected = (readings > (1 + 61 / 192) / 2).astype(int)
    if not (selected == [0, 1]).all():
        raise ArithmeticError("Probe did not resolve both worlds")
    return readings, selected


def decision_table(rows, seeds):
    data = {(r["seed"], r["method"], r["part"]): r for r in rows}
    if len(data) != len(rows) or len(seeds) != 12 or len(set(seeds)) != 12:
        raise ValueError("Unexpected fit inventory")
    tests, pairs = [], []
    for base, candidate in TESTS:
        info = dict(model=candidate, control=base)
        group = []
        for seed in seeds:
            pair = dict(**info, seed=seed, qualified=True)
            for split in ("switch", "hold_odd", "long"):
                x, y = data[seed, base, split], data[seed, candidate, split]
                pair[split] = x["joint"] - y["joint"]
                pair["qualified"] &= x["qualified"] and y["qualified"]
                if split == "switch":
                    pair.update(baseline=x["joint"], candidate=y["joint"])
            group.append(pair)
        pairs.extend(group)
        test = dict(
            **info,
            **effect([r["switch"] for r in group]),
            qualified=sum(r["qualified"] for r in group),
        )
        for key in ("hold_odd", "long", "baseline", "candidate"):
            test[key] = fmean(r[key] for r in group)
        if test["qualified"] < 12:
            test["p"] = 1.0
        tests.append(test)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and min(r["hold_odd"], r["long"]) >= 0
            and r["candidate"] <= 0.9 * r["baseline"]
        )
    return tests, pairs


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["part"]].append(r)
    return [
        dict(
            method=m,
            part=part,
            qualified=sum(r["qualified"] for r in group),
            **{key: fmean(r[key] for r in group) for key in ("joint", "a", "b", "floor")},
        )
        for (m, part), group in groups.items()
    ]


def analyze(path=OUT / "lift_scores"):
    with (path / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["qualified"] = r["qualified"] == "True"
        for k in ("joint", "a", "b", "floor"):
            r[k] = float(r[k])
    tests, pairs = decision_table(rows, sorted({r["seed"] for r in rows}, key=int))
    write_csv(path / "summary.csv", aggregate(rows))
    write_csv(path / "contrasts.csv", tests)
    write_csv(path / "pairs.csv", pairs)
    print(len(rows), "scores,", sum(t["passes"] for t in tests), "of 6 comparisons passed")


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed("lifting")
    cfg = meta["config"]
    replay = OUT / "lifting/replay.json"
    check = json.loads(replay.read_text())["records"]
    if (
        previous
        or len(records) != 72
        or len(check) != 72
        or any(r["study"] != meta["identity"] or r["max_abs"] or not r["checks"] for r in check)
    ):
        raise ValueError("Need exact original study and replay")
    raw = OUTDIR / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    scores, bounds = [], []
    readings, selected = calibration()
    first, second = selected[1]
    for seed in cfg["seeds"]:
        start = f"lifting/{seed}/"
        data = records[start + "lift"]["data"]
        bank = open_bank(root, data)
        save = {}
        xp, yp = lookup(*bank["train"])
        save.update(xp=xp, yp=yp, readings=readings, selected=selected)
        val_x, val_y = bank["id"]
        target = val_y[..., 0].double().numpy()
        init = val_x.repeat_interleave(2, dim=1)
        reference = np.array(VALUES, dtype=float) / 16
        for key, xx, yy, scalar in (
            ("lookup_id", xp, yp, False),
            ("exact_id", XS, reference, True),
        ):
            save[key] = paths(init, xx, yy, scalar)[:, 1::2, 0]
        lookup_ok = rms(save["lookup_id"] - target) < 0.5 * rms(target)
        scalar_ok = rms(save["exact_id"] - target) < 0.5 * rms(target)
        forecasts = defaultdict(dict)
        for m, spec in cfg["models"].items():
            rec = records[start + m]
            if rec["data"] != data:
                raise ValueError("Unmatched case banks")
            d = root / "trials" / rec["key"] / "attempt-001"
            if m in ("lift", "stable", "loose"):
                net = build_model(TASK, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(d / "weights.pt", weights_only=True, map_location="cpu")
                )
                if m != "lift":
                    slopes = net.weights.clamp(0, 1 if m == "stable" else 2).double().numpy()
                    result, details = check_map(slopes, m == "stable")
                    bounds.append(dict(model=m, seed=seed, **result))
                    save.update({m + "_" + k: v for k, v in details.items()})
            with np.load(d / "predictions.npz") as fit:
                for part in ("hold", "switch", "long"):
                    x = bank[part + "_a"][0]
                    assert torch.equal(x, bank[part + "_b"][0])
                    p = fit[part + "_a"][..., 0].astype(float)
                    np.testing.assert_array_equal(p, fit[part + "_b"][..., 0])
                    if m != "lift":
                        forecasts[part][m] = p, p, rec["id_ok"]
                        continue
                    coords = (
                        torch.cat([net.coordinates(b) for b in x.split(cfg["eval_batch"])])
                        .double()
                        .numpy()
                    )
                    np.testing.assert_array_equal(coords[..., 0], p)
                    a, b = coords[..., 0], coords[..., 1]
                    forecasts[part].update(lift_a=(a, a, rec["id_ok"]), lift_b=(b, b, rec["id_ok"]))
                    for key, ab in (("", coords), ("lookup_", paths(x, xp, yp))):
                        h, g = ab[..., 0], ab[..., 1]
                        mean = (h + g) / 2
                        valid = rec["id_ok"] if not key else lookup_ok
                        forecasts[part][key + "mean"] = mean, mean, valid
                        forecasts[part][key + "probe"] = ab[..., first], ab[..., second], valid
                        save[key + part] = ab
                    scalar = paths(x, XS, reference, True)[..., 0]
                    forecasts[part]["exact_scalar"] = scalar, scalar, scalar_ok
        for part, models in forecasts.items():
            a, b = (bank[part + "_" + s][1][..., 0].double().numpy() for s in ("a", "b"))
            for name, (p, q, qualified) in models.items():
                for suffix, index in (
                    [("", slice(None)), ("_odd", slice(0, None, 2)), ("_even", slice(1, None, 2))]
                    if part == "hold"
                    else [("", slice(None))]
                ):
                    stats = paired_scores(
                        p[:, index], q[:, index], a[:, index], b[:, index], name.endswith("probe")
                    )
                    scores.append(
                        dict(
                            seed=seed, method=name, part=part + suffix, qualified=qualified, **stats
                        )
                    )
        np.savez_compressed(raw / f"{seed}.npz", **save)
    write_csv(OUTDIR / "scores.csv", scores)
    write_csv(OUTDIR / "bounds.csv", bounds)
    sources = (Path(__file__), ROOT / "scripts/resumed_study.py", ROOT / "scripts/alias_scores.py")
    write_json(
        OUTDIR / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(replay),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={
                str(p.relative_to(OUTDIR)): file_hash(p)
                for p in sorted(OUTDIR.rglob("*"))
                if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
