"""Certify, refute or leave open the four-command experiments emitted by each teacher."""

import argparse
from collections import defaultdict
from itertools import product
from functools import cache
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from harness.plan import digest
from harness.storage import require
from probes import CHANNELS, TICKS, observations, simulate
from scripts.check_curve import BASE, DEN, NOISE, RES, SPANS, projection
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.four_bounds import decision, grid
from scripts.gain_probe import up
from scripts.held_summary import read, save
from scripts.probe_curve import UNITS, experiment, extend, readout
from scripts.sweep_summary import OUT
from study.run import file_hash

NAME = "probe_pilot"
GRIDS = ("one", "eight")
SOURCES = ("teacher", "measured")
ID = ("task", "model", "seed", "source", "grid")
COMMANDS = ("u1", "u2", "u3", "u4")
WEIGHTS = ("intercept", "w1", "w2", "w3", "w4")
SOLUTION = (*COMMANDS, "threshold", *WEIGHTS)
FIELDS = {
    (g, k): g + "_" + k for g in ("id", "four", *GRIDS) for k in ("rmse", "maximum")
}
FIELDS.update({(g, k): g + "_" + k for g in GRIDS for k in ("late", "last")})


@cache
def uncertainty():
    _, lo, hi = grid()
    return [int(x) for x in (hi - lo).max(1)]


@cache
def gate(u, threshold):
    """The step coefficients of the terminal reading are the reversed input jumps."""
    require(
        len(u) == 4
        and all(type(x) is int and abs(x) <= 1000 for x in u)
        and type(threshold) is int,
        "Invalid measurement program",
    )
    _, lo, hi = grid()
    jump = [v - w for v, w in zip(u, (0, *u[:-1]), strict=True)]
    c = [x * UNITS for x in jump[::-1]]
    left, right, rad = projection(c, lo[:4], hi[:4], 0, SPANS)
    cut = threshold * 1000 * RES
    # Enclosures at the extremal vertices also give necessary inequalities.
    width = sum(abs(x) * d for x, d in zip(c, uncertainty()[:4], strict=True))
    margin = min(left - rad - cut, cut - up(right - left + 2 * rad, 2)) - NOISE
    positive = left + width - NOISE <= cut
    difference = right - left - 2 * width + 2 * NOISE > 2 * cut
    require(not (margin > 0 and (positive or difference)), "Inconsistent gain check")
    return jump, dict(
        gain_margin=margin / DEN,
        gain="pass" if margin > 0 else "fail" if positive or difference else "open",
        miss_positive=int(positive),
        miss_difference=int(difference),
    )


def bound(u, threshold, weights):
    """The endpoint bound is conditional on the correct bit, even for failed probes."""
    jump, status = gate(tuple(u), threshold)
    _, lo, hi = grid()
    require(
        len(weights) == 5 and all(type(x) is int for x in weights), "Invalid weights"
    )
    b, *w = weights
    c = [sum(a * x for a, x in zip(w[i:], jump)) for i in range(4)] + [-BASE]
    left, right, rad = projection(c, lo, hi, 1000 * b, [*SPANS, 2400])
    vertex = max(-left, right)
    width = sum(abs(x) * d for x, d in zip(c, uncertainty(), strict=True))
    noise = 5 * RES * sum(map(abs, w))
    lower = max(0, vertex - width) + noise
    upper = vertex + rad + noise
    forecast = decision(lower, upper)
    gain = status["gain"]
    # If the decision is wrong, the ideal-bit error isn't a bound for that rule.
    return dict(
        **status,
        lower=lower / DEN,
        upper=upper / DEN,
        conditional=forecast,
        noise=noise / DEN,
        rates=rad / DEN,
        result=forecast if gain == "pass" else "gain_" + gain,
    )


def design(steps, target):
    u, cut, v = experiment(steps)
    w = readout(v, target)
    return dict(zip(SOLUTION, (*u, cut, *w), strict=True))


def rebuild(row):
    if row["error"]:
        return dict(result="unavailable")
    return bound(
        [int(row[k]) for k in COMMANDS],
        int(row["threshold"]),
        [int(row[k]) for k in WEIGHTS],
    )


def references(task, seed):
    return observations(task, seed)[1][-1].T


def classical(task, seed):
    z = references(task, seed)
    try:
        h = extend(z, [*SPANS, 2400])
    except ValueError as err:
        return dict(error=str(err))
    return dict(error="", **design(h[:, :4], h[:, -1]))


def cases(task, model, seed, row):
    require(
        row.shape == (6, CHANNELS) and np.isfinite(row).all(),
        "Bad endpoint predictions",
    )
    for source in SOURCES:
        h = row[:4].T.astype(float)
        if source == "measured":
            h[:, :3] = references(task, seed)
        for g, y in zip(GRIDS, row[4:], strict=True):
            yield dict(
                task=task,
                model=model,
                seed=seed,
                source=source,
                grid=g,
                error="",
                **design(h, y.astype(float)),
            )


def load_export(prefix, selected=()):
    root = OUT / NAME
    meta = json.loads((root / "plan.json").read_text())
    study = meta.pop("identity")
    loc = OUT / "private" / (prefix + "_export")
    info = json.loads((loc / (NAME + ".json")).read_text())
    trials = {
        f"{t}/{s}/{m}": r["trial"] for (t, m, s), r in rows(root / "report/trials.csv")
    }
    cfg = meta["config"]
    keys = [
        f"{t}/{s}/{m}" for t, s, m in product(cfg["tasks"], cfg["seeds"], cfg["models"])
    ]
    require(len(trials) == len(keys) and set(keys) == set(trials), "Missing trial")
    if selected:
        keys = [k for k in keys if k in selected]
        require(set(keys) == set(selected), "Absent selected trial")
    p = loc / (NAME + ".npy")
    require(
        study == digest(meta) == info["study"]
        and len(keys) == info["count"]
        and info["keys"] == (keys if selected else [])
        and info["trials"] == digest({k: trials[k] for k in keys})
        and info["source"] == file_hash(Path(__file__).with_name("probe_export.py"))
        and info["file"] == file_hash(p),
        "Mismatched reference teacher export",
    )
    data = np.load(p, allow_pickle=False)
    shape = (
        (len(keys), 2, len(TICKS), CHANNELS) if selected else (len(keys), 6, CHANNELS)
    )
    require(
        data.shape == shape and data.dtype == np.float32 and np.isfinite(data).all(),
        "Invalid output tensor",
    )
    return dict(zip(keys, data, strict=True))


def fit_rows(cfg, fits):
    data = load_export(NAME)
    final = simulate(np.ones((1, 1)), np.array([[2.4]]))[0, 0]
    for t, s in product(cfg["tasks"], cfg["seeds"]):
        yield dict(
            task=t,
            model="prony",
            seed=s,
            source="measured",
            grid="formula",
            **classical(t, s),
        )
        for m in cfg["models"]:
            z = data[f"{t}/{s}/{m}"]
            for g, y in zip(GRIDS, z[4:], strict=True):
                rmse = float(np.mean((final.astype("f").astype(float) - y) ** 2) ** 0.5)
                require(
                    abs(rmse - fits[t, m, s][g + "_last"]) < 1e-7,
                    "Endpoint labels disagree",
                )
            yield from cases(t, m, s, z)


def summary(scored):
    groups = defaultdict(list)
    for r in scored:
        groups[r["task"], r["model"], r["source"], r["grid"]].append(r)
    for (t, m, h, g), block in groups.items():
        results = [x["result"] for x in block]
        usable = [r for r in block if "upper" in r]
        yield dict(
            task=t,
            model=m,
            source=h,
            grid=g,
            n=len(block),
            **{
                k: results.count(k)
                for k in (
                    "pass",
                    "fail",
                    "open",
                    "gain_fail",
                    "gain_open",
                    "unavailable",
                )
            },
            ideal_pass=sum(r["conditional"] == "pass" for r in usable),
            lower=fmean(r["lower"] for r in usable) if usable else None,
            upper=fmean(r["upper"] for r in usable) if usable else None,
        )


def main(compact):
    cfg, fits = read(NAME, FIELDS)
    save(NAME, cfg, fits)
    p = OUT / "probe_designs.csv"
    if not compact:
        write_csv(p, list(fit_rows(cfg, fits)))
    scored = []
    expected = {(t, m, s, h, g) for t, m, s in fits for h, g in product(SOURCES, GRIDS)}
    expected.update(
        (t, "prony", s, "measured", "formula")
        for t, s in product(cfg["tasks"], cfg["seeds"])
    )
    for (t, m, s), r in rows(p):
        key = t, m, s, r["source"], r["grid"]
        require(
            key in expected and (not r["error"] or m == "prony"),
            "Unexpected or duplicate case",
        )
        expected.remove(key)
        scored.append(dict(zip(ID, key, strict=True)) | rebuild(r))
    require(not expected, "Missing designs")
    means = list(summary(scored))
    write_csv(OUT / "probe_decisions.csv", scored)
    write_csv(OUT / "probe_means.csv", means)
    success = {
        f"{r['task']}/{r['seed']}/{r['model']}"
        for r in scored
        if r["result"] == "pass" and r["model"] != "prony"
    }
    print(len(scored), "cases", len(success), "trained models requiring a curve check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    main(parser.parse_args().compact)
