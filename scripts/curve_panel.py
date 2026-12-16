"""Check every physical reference fit and any trained teacher meeting the endpoint gate."""

import argparse
import csv
from collections import defaultdict
import json
from itertools import product

import numpy as np

from harness.storage import require
from probes import CHANNELS, TICKS
from scripts.check_curve import BASE, DEN, RES, SPANS, STEP, projection, target_grid, up
from scripts.compare import write_csv
from scripts.four_bounds import decision
from scripts.probe_bounds import (
    COMMANDS,
    WEIGHTS,
    NAME,
    ID,
    gate,
    load_export,
    references,
)
from scripts.probe_curve import TIMES, experiment, readout
from scripts.probe_physical import chosen, response
from scripts.sweep_summary import OUT


def read(file):
    with (OUT / ("probe_" + file + ".csv")).open() as f:
        return list(csv.DictReader(f))


def fit_curve(h, targets, row):
    require(
        h.shape == (CHANNELS, 4) and targets.shape == (CHANNELS, len(TIMES)),
        "Incomplete curves",
    )
    u, threshold, v = experiment(h)
    w = [readout(v, y) for y in targets.T]
    require(
        [*u, threshold, *w[-1]]
        == [int(row[k]) for k in (*COMMANDS, "threshold", *WEIGHTS)],
        "Different endpoint forecast",
    )
    return dict(commands=u, threshold=threshold, weights=w)


def physical():
    trials = defaultdict(dict)
    for r in read("rates"):
        d = trials[r["task"], r["box"], int(r["seed"])]
        key = int(r["channel"]), int(r["order"])
        require(key not in d, "Duplicate pole fit")
        d[key] = [float(r[k]) for k in ("mse", "a", "b", "iterations")]
    items = []
    for row in read("physical"):
        key = row["task"], row["box"], int(row["seed"])
        rates = trials.pop(key)
        require(len(rates) == 2 * CHANNELS, "Missing pole fit")
        params = np.array([rates[x] for x in product(range(CHANNELS), (1, 2))]).reshape(
            CHANNELS, 2, 4
        )
        _, a, b, _ = chosen(params).T
        h = response(np.array([*SPANS, *TIMES]) / 1000, a[:, None], b[:, None])
        items.append(
            dict(zip(("task", "model", "seed"), key, strict=True))
            | fit_curve(h[:, :4], h[:, 4:], row)
        )
    require(len(items) == 20 and not trials, "Changed reference layout")
    return items


def selected():
    return [
        r for r in read("decisions") if r["result"] == "pass" and r["model"] != "prony"
    ]


def trained():
    valid = selected()
    if not valid:
        return []

    def key(r):
        return f"{r['task']}/{r['seed']}/{r['model']}"

    curves = load_export("probe_curves", {key(r) for r in valid})
    data = load_export(NAME)
    designs = {tuple(r[k] for k in ID): r for r in read("designs")}
    results = []
    for r in valid:
        head = data[key(r)]
        h = head[:4].T.astype(float)
        if r["source"] == "measured":
            h[:, :3] = references(r["task"], int(r["seed"]))
        q = curves[key(r)][int(r["grid"] == "eight")]
        require(
            np.array_equal(q[-1], head[4 + int(r["grid"] == "eight")]),
            "Unmatched trajectory",
        )
        y = np.vstack([np.zeros(CHANNELS), q[[TICKS.index(t) for t in TIMES[1:]]]]).T
        design = designs[tuple(r[k] for k in ID)]
        results.append({k: r[k] for k in ID} | fit_curve(h, y, design))
    return results


def curvature(a, b):
    """The direct and cascade step curvatures are bounded by min(36,6/t)."""
    return up(DEN * min(36 * max(a, 1), 6000) * (b - a) ** 2, 8 * 1000**2 * max(a, 1))


def enclose(models):
    # Half the original rate spacing gives a quarter of its curvature penalty.
    require(STEP == 20, "Wrong reference resolution")
    rates = [(a, b) for a in range(400, 6001, 10) for b in (0, *range(1000, 3601, 10))]
    base = np.array([target_grid(rates, t) for t in SPANS])
    lo, hi = np.empty((2, 5, len(rates)), dtype=np.int64)
    lo[:4], hi[:4] = base[:, 0], base[:, 1]
    jumps = []
    for m in models:
        jump, check = gate(tuple(m["commands"]), m["threshold"])
        require(
            check["gain"] == "pass"
            and len(m["weights"]) == len(TIMES)
            and m["weights"][0] == [0] * 5,
            "Invalid curve",
        )
        jumps.append(jump)
    result = [[] for _ in models]
    for j, t in enumerate(TIMES):
        lo[-1], hi[-1] = target_grid(rates, t)
        digits = [int(x) for x in (hi - lo).max(1)]
        temporal = curvature(TIMES[j - 1], t) if j else 0
        for k, (m, jump, cert) in enumerate(zip(models, jumps, result, strict=True)):
            b, *w = m["weights"][j]
            require(
                len(w) == 4 and all(type(z) is int for z in [b, *w]),
                "Invalid coefficients",
            )
            c = [sum(a * x for a, x in zip(w[i:], jump)) for i in range(4)] + [-BASE]
            left, right, rad = projection(c, lo, hi, b * 1000, [*SPANS, t])
            radius = up(rad, 4)
            vertex = max(-left, right)
            width = sum(abs(x) * d for x, d in zip(c, digits, strict=True))
            noise = 5 * RES * sum(map(abs, w))
            low = max(0, vertex - width) + noise
            high = vertex + radius + noise
            upper = max(high, cert[-1]["knot"] if j else high) + temporal
            cert.append(
                dict(
                    index=k,
                    tick=t,
                    lower=low,
                    knot=high,
                    temporal=temporal,
                    upper=upper,
                )
            )
    return result


def verify(label, models):
    if not models:
        print(label, "no successful endpoints")
        return
    certs = enclose(models)
    summary = []
    for i, (m, cert) in enumerate(zip(models, certs, strict=True)):
        lower = max(r["lower"] for r in cert)
        upper = max(r["upper"] for r in cert)
        end = cert[-1]
        summary.append(
            dict(
                index=i,
                **{k: m[k] for k in ID if k in m},
                end_low=end["lower"] / DEN,
                end_high=end["knot"] / DEN,
                endpoint=decision(end["lower"], end["knot"]),
                lower=lower / DEN,
                upper=upper / DEN,
                curve=decision(lower, upper),
            )
        )
    write_csv(
        OUT / f"probe_{label}_intervals.csv", [x for block in certs for x in block]
    )
    write_csv(OUT / f"probe_{label}_curves.csv", summary)
    print(
        label,
        len(models),
        "curves",
        sum(r["curve"] == "pass" for r in summary),
        "passed",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=("physical", "trained"))
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    dest = OUT / f"probe_{a.label}_rules.json"
    if not a.compact:
        results = physical() if a.label == "physical" else trained()
        dest.write_text(json.dumps(results, indent=2) + "\n")
    verify(a.label, json.loads(dest.read_text()))
