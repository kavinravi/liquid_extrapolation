"""Test locations and model choices frozen using only the nine past excitation samples."""

import argparse
from collections import defaultdict
import csv
from itertools import product
import math

import numpy as np

from flux import NAMES
from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.flux_contrasts import (
    COHORTS,
    SEEDS,
    TASKS,
    MATERIALS,
    decide,
    numerical,
    statistics,
)
from scripts.flux_regions import ROSTER, RULES, bins
from scripts.flux_summary import checks, OUT, PRIVATE
from scripts.sweep_audit import load
from study.run import file_hash

PANEL = "106e5e102df6aff405d424f4e4f1b90c54ffa9c2ff253f680f75900e89f22df7"
REFERENCES = ("control_bank", "control_adapt", "control_boost", "basis_positive")
METHODS = (*ROSTER, *REFERENCES)
SCORES = OUT / "flux_history_scores.csv"


def measured():
    """Align and validate all per-trajectory errors against the original scores."""
    values = defaultdict(list)
    fit = {}
    for name, first in COHORTS.items():
        root = OUT / name
        plan = load(root / "plan.json")
        cfg = plan["config"]
        require(
            tuple(cfg["models"]) == ROSTER
            and cfg["tasks"] == TASKS
            and cfg["seeds"] == list(range(first, first + 6)),
            "Changed fit layout",
        )
        ids = dict(rows(root / "report/trials.csv"))
        path = checks(PRIVATE / (name + "_export") / name, cfg, plan["identity"], ids)
        table = dict(rows(root / "fits.csv"))
        require(table.keys() == ids.keys(), "Missing fits")
        with np.load(path, allow_pickle=False) as z:
            for t in TASKS:
                v = z[t + "_coarse_mse"]
                require(v.shape[:2] == (6, len(ROSTER)), "Unexpected error table")
                for j, m in enumerate(ROSTER):
                    values[t, m].append(v[:, j])
        fit.update(table)
    fixed = numerical()
    profiles = {r["task"]: r for r in load(OUT / "flux_profiles.json")["trials"]}
    for t in TASKS:
        path = PRIVATE / (t + "_controls.npz")
        basis = PRIVATE / (t + "_profiles.npz")
        require(
            file_hash(path) == profiles[t]["source"]
            and file_hash(basis) == profiles[t]["answers"],
            "Numerical reference changed",
        )
        with (
            np.load(path, allow_pickle=False) as v,
            np.load(basis, allow_pickle=False) as z,
        ):
            y = v["coarse_target"][..., 0].astype(float)
            for m in REFERENCES:
                q = (
                    z["coarse_32_positive"][..., 0]
                    if m == "basis_positive"
                    else v["coarse_" + m.removeprefix("control_")]
                )
                require(q.shape == y.shape, "Wrong numerical grid")
                err = np.mean((q.astype(float) - y) ** 2, axis=1)
                values[t, m] = [np.repeat(err[None], len(SEEDS), axis=0)]
                for s in SEEDS:
                    fit[t, m, s] = fixed[t, m]
    return {key: np.vstack(a) for key, a in values.items()}, fit


def scores(inputs, fit, groups):
    for rule, (band, chosen, other) in RULES.items():
        for split, m in product((0, 1), MATERIALS):
            t = f"flux_{band}_{m.lower()}"
            require(NAMES[t] == (band, m), "Different material")
            g = [r for r in groups if r["material"] == m]
            select, inside, outside, whole = bins(g, rule, split)
            policy = np.where(select, inputs[t, chosen], inputs[t, other])
            key = "separate_rmse" if split else "coarse_rmse"
            for model in METHODS:
                errors = inputs[t, model]
                require(
                    errors.shape == (len(SEEDS), len(g))
                    and np.all(errors >= 0)
                    and np.isfinite(errors).all(),
                    "Bad trajectory errors",
                )
                for i, s in enumerate(SEEDS):
                    rec = fit[t, model, s]
                    x = errors[i]
                    base = math.sqrt(whole @ x)
                    require(
                        math.isclose(
                            base, float(rec[key]), rel_tol=1e-10, abs_tol=1e-10
                        ),
                        "Aggregate does not reproduce the held-out score",
                    )
                    yield dict(
                        rule=rule,
                        separate=split,
                        material=m,
                        model=model,
                        seed=s,
                        passed=int(rec["passed"]),
                        inside=math.sqrt(inside @ x),
                        outside=math.sqrt(outside @ x),
                        overall=base,
                        policy=math.sqrt(whole @ policy[i])
                        if model == chosen
                        else None,
                    )


def paired(table):
    """Keep the decision paired within training draw first, averaging materials last."""
    blocks = {}
    for r in table:
        key = r["rule"], int(r["separate"]), r["material"], r["model"], int(r["seed"])
        require(
            key not in blocks and int(r["passed"]) in (0, 1),
            "Duplicate or invalid recording",
        )
        blocks[key] = r
    require(
        len(blocks) == len(RULES) * 2 * len(MATERIALS) * len(METHODS) * len(SEEDS),
        "Missing score",
    )
    out = []
    for rule, (band, a, b) in RULES.items():
        for split in (0, 1):

            def data(m, k):
                x = np.array(
                    [
                        [float(blocks[rule, split, t, m, s][k]) for s in SEEDS]
                        for t in MATERIALS
                    ]
                )
                if k == "passed":
                    return x.astype(bool).all(0)
                require((x > 0).all() and np.isfinite(x).all(), "Bad RMSE")
                return np.log(x)

            first = data(a, "passed")
            both = first & data(b, "passed")
            for c in METHODS:
                ok = data(c, "passed")
                effects = dict(policy=data(c, "overall") - data(a, "policy"))
                if c != a:
                    for tag in ("inside", "outside"):
                        effects[tag] = data(c, tag) - data(a, tag)
                    effects["difference"] = effects["inside"] - effects["outside"]
                for k, v in effects.items():
                    qualified = ok & (both if k == "policy" else first)
                    means = v.mean(1)
                    omitted = (means.sum() - means) / 3
                    out.append(
                        dict(
                            rule=rule,
                            band=band,
                            separate=split,
                            model=a,
                            otherwise=b,
                            control=c,
                            metric=k,
                            **statistics(v.mean(0), int(qualified.sum())),
                            **dict(zip(MATERIALS, means, strict=True)),
                            min_omit=omitted.min(),
                            max_omit=omitted.max(),
                        )
                    )
    require(len(out) == 872, "Changed history family")
    holm(out)
    for r in out:
        r["reduction"] = -math.expm1(-r["benefit"])
        r["direction"] = decide(r | dict(metric="coarse_rmse"))
    return out


def verdicts(data):
    ix = {
        (r["rule"], r["control"], r["metric"], r["separate"]): r["direction"]
        for r in data
    }
    for key, (band, a, b) in RULES.items():

        def wins(c, k, sign=1):
            return all(ix[key, c, k, i] == sign for i in (0, 1))

        selected = wins(b, "inside")
        local = selected and wins(b, "difference")
        yield dict(
            rule=key,
            band=band,
            model=a,
            otherwise=b,
            selected=int(selected),
            localized=int(local),
            reversal=int(local and wins(b, "outside", -1)),
            choose=int(wins(a, "policy") and wins(b, "policy")),
            matched_ffn=int(
                wins(
                    "path_ridge_swiglu" if key == "narrow" else "path_swiglu", "inside"
                )
            ),
            inside_wins=sum(wins(c, "inside") for c in METHODS if c != a),
            policy_wins=sum(wins(c, "policy") for c in METHODS),
        )


def main(compact):
    mask = OUT / "flux_history.csv"
    require(
        file_hash(mask) == PANEL and (OUT / "flux_contrasts.csv").is_file(),
        "Complete the primary panel first",
    )
    if not compact:
        with mask.open() as f:
            groups = list(csv.DictReader(f))
        write_csv(SCORES, list(scores(*measured(), groups)))
    with SCORES.open() as f:
        effects = paired(csv.DictReader(f))
    write_csv(OUT / "flux_history_effects.csv", effects)
    decisions = list(verdicts(effects))
    write_csv(OUT / "flux_history_decisions.csv", decisions)
    print(
        len(effects), "contrasts", sum(abs(r["direction"]) for r in effects), "passed"
    )
    for row in decisions:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compact", action="store_true")
    main(p.parse_args().compact)
