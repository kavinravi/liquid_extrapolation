"""One fixed comparison family for the four held magnetic materials."""

import argparse
import csv
from itertools import combinations
import math
from statistics import fmean

import numpy as np

from flux import NAMES
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.field_effects import MATERIALS
from scripts.field_summary import summarize
from scripts.flux_controls import CONTROLS
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

COHORTS = dict(
    zip(
        ["flux_confirm_a", "flux_confirm_b", "flux_confirm_c", "flux_confirm_d"],
        [141469, 142160, 142232, 143681],
        strict=True,
    )
)
BANDS = ("dense", "fast")
TASKS = [t for t, (_, m) in NAMES.items() if m in MATERIALS]
SEEDS = [s for first in COHORTS.values() for s in range(first, first + 6)]
RMS = (
    "coarse_rmse",
    "separate_rmse",
    "loop_terminal",
    "separate_terminal",
    "coarse_linear_rmse",
    "coarse_measured_rmse",
)
RISK = ("sign_error", "separate_wrong", "balanced")
METRICS = RMS + RISK
FIXED = tuple("control_" + k for k in CONTROLS) + (
    "basis_positive",
    "basis_linear",
    "basis_opposed",
)


def numerical():
    refs = {}

    def add(m, r):
        key = r["task"], m
        require(key not in refs, "Repeated reference")
        refs[key] = {k: float(r[k]) for k in (*METRICS, "passed")}

    with (OUT / "flux_control_decisions.csv").open() as f:
        for r in csv.DictReader(f):
            if r["model"] in CONTROLS:
                add("control_" + r["model"], r)
    with (OUT / "flux_profiles.csv").open() as f:
        for r in csv.DictReader(f):
            if float(r["ticks"]) == 32 and float(r["penalty"]) == 0.0001:
                r["loop_terminal"] = float(r["terminal_am"]) / float(r["scale"])
                add("basis_" + r["feedback"], r)
    require(
        set(refs) == {(t, k) for t in TASKS for k in FIXED}, "Changed numerical models"
    )
    return refs


def panel(compact):
    roster = None
    fits = {}
    for name, first in COHORTS.items():
        cfg, d = summarize(name, compact, name + "_export", "flux_controls")
        if roster is None:
            roster = cfg["models"]
        require(
            cfg["tasks"] == TASKS
            and cfg["models"] == roster
            and cfg["seeds"] == list(range(first, first + 6))
            and cfg["training"]["learning_rate"] == 0.003
            and cfg["training"]["steps"] == 1024
            and cfg["training"]["batch_size"] == 64
            and len(roster) == 24,
            "Wrong magnetic cohort",
        )
        fits.update(d)
    require(
        len(fits) == len(TASKS) * len(SEEDS) * 24
        and not set(roster).intersection(FIXED),
        "Missing magnetic fits",
    )
    base = numerical()
    values, eligible = {}, {}
    averages = []
    for name in (*roster, *FIXED):
        a = np.empty((2, 4, 24, len(METRICS)))
        quality = np.empty((2, 4, 24))
        for t in TASKS:
            band, m = NAMES[t]
            i, j = BANDS.index(band), MATERIALS.index(m)
            rows = (
                [fits[t, name, s] for s in SEEDS]
                if name in roster
                else [base[t, name]] * 24
            )
            a[i, j] = [[r[k] for k in METRICS] for r in rows]
            quality[i, j] = [r["passed"] for r in rows]
            averages.append(
                dict(
                    task=t,
                    model=name,
                    draws=(24 if name in roster else 1),
                    passed=sum(
                        r["passed"] for r in rows[: 24 if name in roster else 1]
                    ),
                    **{k: fmean(r[k] for r in rows) for k in METRICS},
                )
            )
        require(np.isin(quality, [0, 1]).all(), "Bad validation flags")
        # Persistence and the two fixed extrapolations always give a benchmark.
        if name in ("control_persist", "control_slope", "control_tangent"):
            quality.fill(1)
        values[name] = a
        eligible[name] = quality.astype(bool).all(1)
    write_csv(OUT / "flux_means.csv", averages)
    return values, eligible


def transform(x):
    require(
        x.shape == (2, 4, 24, len(METRICS))
        and np.isfinite(x).all()
        and (x[..., : len(RMS)] > 0).all()
        and (x[..., len(RMS) :] >= 0).all()
        and (x[..., len(RMS) :] <= 1).all(),
        "Invalid magnetic panel",
    )
    z = x.copy()
    z[..., : len(RMS)] = np.log(z[..., : len(RMS)])
    return z


def paired(a, b, passed):
    """Take Fast minus Dense within material and seed, before averaging."""
    gains = b - a
    for band, x, eligible in (
        ("dense", gains[0], passed[0]),
        ("fast", gains[1], passed[1]),
        ("difference", gains[1] - gains[0], passed.all(0)),
    ):
        for i, metric in enumerate(METRICS):
            d = x[:, :, i]
            means = d.mean(1)
            leave = (means.sum() - means) / 3
            yield dict(
                band=band,
                metric=metric,
                **statistics(d.mean(0), int(eligible.sum())),
                **dict(zip(MATERIALS, means, strict=True)),
                min_omit=leave.min(),
                max_omit=leave.max(),
            )


def decide(row):
    s = 1 if row["benefit"] > 0 else -1
    threshold = -math.log(0.9) if row["metric"] in RMS else 0.05
    omit = row["min_omit"] if s == 1 else -row["max_omit"]
    votes = row["wins"] if s == 1 else 24 - row["wins"] - row["ties"]
    ci = row["low"] if s == 1 else -row["high"]
    if (
        row["qualified"] == 24
        and row["p_holm"] <= 0.05
        and votes > 12
        and ci > 0
        and abs(row["benefit"]) >= threshold
        and omit >= threshold
        and all(s * row[m] > 0 for m in MATERIALS)
    ):
        return s
    return 0


def contrasts(values, passed):
    require(
        set(values) == set(passed)
        and set(FIXED) <= set(values)
        and len(values) == 36
        and all(x.shape == (2, 24) and x.dtype == bool for x in passed.values()),
        "Changed magnetic comparison roster",
    )
    transformed = {k: transform(v) for k, v in values.items()}
    out = []
    for a, b in combinations(values, 2):
        if a in FIXED and b in FIXED:
            continue
        for r in paired(transformed[a], transformed[b], passed[a] & passed[b]):
            out.append(dict(model=a, control=b, **r))
    require(len(out) == 15228, "Wrong magnetic family size")
    holm(out)
    for r in out:
        r["direction"] = decide(r)
        r["reduction"] = (
            -math.expm1(-r["benefit"]) if r["metric"] in RMS else r["benefit"]
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    results = contrasts(*panel(parser.parse_args().compact))
    write_csv(OUT / "flux_contrasts.csv", results)
    print(
        len(results), "decisions,", sum(abs(r["direction"]) for r in results), "passed"
    )
