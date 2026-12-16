"""Certify quantized affine forecasters on a continuum of sensor mixtures."""

import argparse
from collections import defaultdict
from functools import cache
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.context_controls import candidates
from scripts.exposure_contrasts import rows
from scripts.four_extract import PROGRAM, SETS, methods
from scripts.gain_probe import SCALE, proof as wiring, step, up
from scripts.hold_filters import ridge
from scripts.sweep_summary import OUT
from scripts.transient_bound import BIAS, COMMANDS, TIMES, UNITS, WEIGHTS
from study.run import file_hash

RES = 10**8
DEN = 1000 * UNITS * RES
STEP = 20
THRESHOLD = DEN // 20


@cache
def grid():
    # Reserve room for signed 64-bit products. Each response is in [0,1].
    rate = [
        (a, b) for a in range(400, 6001, STEP) for b in (0, *range(1000, 3601, STEP))
    ]
    v = np.array([[step(a, b, t, 40) for t in TIMES] for a, b in rate], dtype=np.int64)
    scale = SCALE // RES
    require(len(rate) == 37092 and scale * RES == SCALE, "Wrong grid")
    lo = v[:, :, 0] // scale
    hi = -((-v[:, :, 1]) // scale)
    require(
        (lo >= 0).all() and (lo <= hi).all() and (hi <= RES).all(), "Invalid enclosures"
    )
    return rate, lo.T.copy(), hi.T.copy()


def jumps(weights):
    d = [x - y for x, y in zip(COMMANDS, (0, *COMMANDS[:-1]), strict=True)]
    return [sum(m * a for m, a in zip(weights[i:], d)) for i in range(4)] + [
        -1000 * UNITS
    ]


def decision(lo, hi):
    require(0 <= lo <= hi, "Bad error bounds")
    if hi < THRESHOLD:
        return "pass"
    return "fail" if lo >= THRESHOLD else "open"


def certify(inputs):
    """A positive device already attains the worst error after gain correction."""
    rate, low, high = grid()
    for start in range(0, len(inputs), 32):
        block = inputs[start : start + 32]
        terms = []
        for b, *w in block:
            require(
                len(w) == 4 and all(type(z) is int for z in (b, *w)),
                "Expected five integers",
            )
            c = jumps(w)
            require(
                RES * (abs(1000 * b) + sum(map(abs, c))) < 2**63,
                "Reduce grid precision before multiplying",
            )
            terms.append(c)
        cols = np.array(terms, dtype=np.int64)
        pos, neg = cols.clip(min=0), cols.clip(max=0)
        lows = pos @ low + neg @ high
        highs = pos @ high + neg @ low
        for (b, *w), c, left, right in zip(block, terms, lows, highs, strict=True):
            bias = b * 1000 * RES
            noise = 5 * sum(map(abs, w)) * RES
            curve = sum(abs(i) * t**2 for i, t in zip(c, TIMES, strict=True))
            interpolation = up(RES * 2 * STEP**2 * curve, 8 * 1000**2 * 40**2)
            near_max, near_min = int(left.argmax()), int(right.argmin())
            pos_worst = int(left[near_max]) + bias
            neg_worst = -int(right[near_min]) - bias
            x, y = rate[near_max if pos_worst >= neg_worst else near_min]
            lower = max(0, pos_worst, neg_worst) + noise
            upper = (
                max(int(right.max()) + bias, -int(left.min()) - bias)
                + noise
                + interpolation
            )
            # Without correcting the intercept, two arbitrary devices can attain
            # opposite residual extremes. The offset then remains on the difference.
            uncorrected_lower = max(
                lower, abs(bias) + (pos_worst + neg_worst) // 2 + noise
            )
            uncorrected_upper = max(
                upper,
                abs(bias)
                + up(int(right.max()) - int(left.min()), 2)
                + noise
                + interpolation,
            )
            yield dict(
                lower=lower / DEN,
                upper=upper / DEN,
                decision=decision(lower, upper),
                noise=noise / DEN,
                interpolation=interpolation / DEN,
                witness_a=x / 1000,
                witness_b=y / 1000,
                sign=1 if pos_worst >= neg_worst else -1,
                uncorrected_lower=uncorrected_lower / DEN,
                uncorrected_upper=uncorrected_upper / DEN,
                uncorrected=decision(uncorrected_lower, uncorrected_upper),
            )


def quantize(raw):
    p = np.asarray(raw, dtype=float)
    require(p.shape == (5,) and np.isfinite(p).all(), "Invalid predictions")
    coefficients = np.r_[p[0], p[1:] - p[0]]
    w = [round(float(v) * UNITS) for v in coefficients]
    # Every noiseless prefix is bounded by 1, including each half difference.
    rounding = float(
        np.abs(coefficients - np.array(w) / UNITS) @ np.array([1] + [1.005] * 4)
    )
    require(rounding < 0.000026, "Excessive rounding")
    return w, rounding


def controls():
    yield "gain_alone", [UNITS, 0, 0, 0, 0], 0.0
    yield "designed", [BIAS, *WEIGHTS], 0.0
    require(tuple(round(v * 1000) for v in PROGRAM) == COMMANDS, "Different inputs")
    prefix = np.array([[[u, 0, 0.325] for u in PROGRAM]])
    query = np.array([[[1.0, 0.0, 2.4]]])
    p = candidates("dictionary", prefix)
    q = candidates("dictionary", query)[0, :, 0]
    history = np.vstack((np.zeros(4), np.eye(4)))
    for unit, label in ((False, "ridge"), (True, "unit")):
        for name, reg in (("", 1e-3), ("_noise", 0.005**2)):
            w = ridge(np.repeat(p, 5, 0), history, reg, unit)
            yield label + name, *quantize(w @ q)


def load(panel):
    dest = OUT / ("four_" + panel)
    script = file_hash(Path(__file__).with_name("four_extract.py"))
    all_rows = []
    for name in SETS[panel]:
        root = OUT / name
        plan = json.loads((root / "plan.json").read_text())
        cfg = plan["config"]
        source = plan.pop("identity")
        info = json.loads((dest / (name + ".json")).read_text())
        table = dest / (name + ".csv")
        require(
            info["source"] == source == digest(plan)
            and info["script"] == script
            and info["table"] == file_hash(table),
            "Source or table mismatch",
        )
        trials = {
            k: r for k, r in rows(root / "report/trials.csv") if k[1] in methods(cfg)
        }
        require(
            len(trials)
            == len(cfg["seeds"]) * len(cfg["tasks"]) * len(methods(cfg))
            == info["count"],
            "Missing networks",
        )
        seen = set()
        for key, r in rows(table):
            previous = trials[key]
            slot = (key, r["grid"], int(r["mode"]))
            require(
                slot not in seen
                and slot[1] in ("one", "eight")
                and slot[2] in (0, 1)
                and source == r["study_id"] == previous["study_id"]
                and r["trial"] == previous["trial"]
                and previous["status"] == "ok"
                and previous["attempt"] == "1"
                and int(previous["updates"]) == 2048,
                "Different network or repeated forecast",
            )
            seen.add(slot)
            coeff, rounding = quantize([r["p" + str(j)] for j in range(5)])
            all_rows.append(
                (
                    dict(
                        source=name,
                        task=key[0],
                        model=key[1],
                        seed=key[2],
                        grid=slot[1],
                        mode=slot[2],
                        trial=r["trial"],
                    ),
                    coeff,
                    rounding,
                )
            )
        require(len(seen) == 4 * len(trials), "Missing query or mode")
    require(
        len(all_rows) == {"originals": 5120, "limits": 2752}[panel],
        "Wrong number of readouts",
    )
    for label, weights, err in controls():
        for m in range(2):
            all_rows.append(
                (
                    dict(
                        source="control",
                        task="filters",
                        model=label,
                        seed=-1,
                        grid="one",
                        mode=m,
                        trial="",
                    ),
                    weights,
                    err,
                )
            )
    return all_rows


def paired(table):
    groups = defaultdict(list)
    for r in table:
        groups[tuple(r[k] for k in ("task", "model", "grid", "seed"))].append(r)
    for (t, m, g, s), rs in groups.items():
        require(len(rs) == 2 and {r["mode"] for r in rs} == {0, 1}, "Unmatched modes")
        result = dict(task=t, model=m, grid=g, seed=s)
        for p in ("", "uncorrected_"):
            for k in ("lower", "upper"):
                result[p + k] = max(r[p + k] for r in rs)
            status = {r["uncorrected" if p else "decision"] for r in rs}
            result[p + "decision"] = (
                "fail"
                if "fail" in status
                else ("pass" if status == {"pass"} else "open")
            )
        yield result


def process(panel):
    gain = wiring()
    require(
        gain["threshold"] == 9 * SCALE // 100 and gain["noise"] == SCALE // 200,
        "Invalid gain rule",
    )
    models = load(panel)
    detail = []
    for (tag, w, rounding), bounds in zip(
        models, certify([x[1] for x in models]), strict=True
    ):
        detail.append(
            dict(
                **tag,
                **dict(zip(("bias", "w1", "w2", "w3", "w4"), w, strict=True)),
                rounding=rounding,
                **bounds,
            )
        )
    groups = defaultdict(list)
    pairs = list(paired(detail))
    for pair in pairs:
        groups[pair["task"], pair["model"], pair["grid"]].append(pair)
    summary = []
    for (t, m, g), rs in groups.items():
        summary.append(
            dict(
                task=t,
                model=m,
                grid=g,
                n=len(rs),
                passed=sum(x["decision"] == "pass" for x in rs),
                open=sum(x["decision"] == "open" for x in rs),
                uncorrected_passed=sum(x["uncorrected_decision"] == "pass" for x in rs),
                mean_lower=fmean(r["lower"] for r in rs),
                mean_upper=fmean(r["upper"] for r in rs),
                best_upper=min(r["upper"] for r in rs),
                worst_lower=max(r["lower"] for r in rs),
            )
        )
    dest = OUT / ("four_" + panel)
    for name, records in (
        ("forecasts", detail),
        ("paired", pairs),
        ("summary", summary),
    ):
        write_csv(dest / (name + ".csv"), records)
    print(
        panel,
        len(detail),
        len(pairs),
        len(summary),
        "neural",
        sum(r["passed"] for r in summary if r["task"] != "filters"),
        "open",
        sum(r["open"] for r in summary),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=SETS)
    process(parser.parse_args().panel)
