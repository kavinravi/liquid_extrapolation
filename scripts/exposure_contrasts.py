"""Separate preplanned families for constant and variable training durations."""

import argparse
import csv
import json
from collections import defaultdict
from statistics import fmean

from exposure import LAWS
from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT, index
from study.run import file_hash

SPLITS = ("id", "twice", "four", "held", "slow", "long", "persistent", "order")


def comparisons():
    base = ("token_swiglu", "token_gru", "token_liquid", "hybrid_diag")
    cells = ("hybrid_feedback", "hybrid_end")
    for law in LAWS:
        task = "exposure_" + law
        for m in (*base, *cells):
            yield task, "fixed_" + m, m
        for m in (*base, "hybrid_pair", "hybrid_end"):
            yield task, "hybrid_feedback", m
            if m != "token_swiglu":
                yield task, "fixed_hybrid_feedback", "fixed_" + m
        for view in (
            "linear_diag",
            "linear_reflect",
            "norm_feedback",
            "event_feedback",
            "local_feedback",
        ):
            yield task, "linear_feedback", view
        for m in ("direct_diag", "direct_reflect"):
            yield task, "direct_feedback", m


def variable_pairs():
    from cadence import PLANTS

    for law in PLANTS:
        task = "cadence_" + law
        for cell in ("diag", "feedback"):
            yield task, "fixed_" + cell, "hybrid_" + cell
        yield task, "hybrid_feedback", "hybrid_diag"
        for cell in ("swiglu", "gru", "liquid"):
            yield task, "fixed_feedback", "token_" + cell
        for view in ("fixed_", "local_"):
            for rival in ("diag", "pair", "riccati", "hinge", "reflect"):
                if view == "fixed_" and rival == "reflect":
                    continue
                yield task, view + "feedback", view + rival
                if rival in ("diag", "riccati") or (view == "local_" and rival == "pair"):
                    yield task, view + "hinge", view + rival


def compute(data, seeds, variable=False):
    require(len(seeds) == len(set(seeds)) == 16, "Invalid training panel")
    tests, pairs = [], []
    for task, model, control in (variable_pairs if variable else comparisons)():
        tags = dict(task=task, model=model, control=control)
        group = []
        for s in seeds:
            a, b = (data[task, m, s] for m in (model, control))
            p, q = float(a["four"]), float(b["four"])
            group.append(
                dict(
                    **tags,
                    seed=s,
                    candidate=p,
                    baseline=q,
                    benefit=q - p,
                    mild=float(b["twice"]) - float(a["twice"]),
                    candidate_id=a["id_ok"] == "True",
                    control_id=b["id_ok"] == "True",
                    first=a["attempt"] == b["attempt"] == "1",
                )
            )
        pairs.extend(group)
        stats = effect([r["benefit"] for r in group])
        stats["qualified"] = sum(
            r["candidate_id"] and r["control_id"] and r["first"] for r in group
        )
        stats["raw_p"] = stats["p"]
        if stats["qualified"] < 16:
            stats["p"] = 1.0
        for key in ("candidate", "baseline", "mild"):
            stats[key] = fmean(r[key] for r in group)
        tests.append(tags | stats)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 16
            and r["benefit"] >= max(0.001, 0.1 * r["baseline"])
            and r["mild"] >= 0
            and r["low"] > 0
            and r["p_holm"] < 0.05
        )
    return tests, pairs


def rows(path):
    with path.open() as f:
        for r in csv.DictReader(f):
            yield (r["task"], r["model"], int(r["seed"])), r


def load(folder, study):
    details = json.loads((folder / "manifest.json").read_text())
    path = folder / "scores.csv"
    require(
        study == details["study"] and file_hash(path) == details["files"]["scores.csv"],
        "Different study or score export",
    )
    yield from rows(path)


def assemble(trials, scores, embeddings):
    data = {}
    for key, row in scores:
        require(
            key not in data
            and all(row[k] == trials[key][k] for k in ("trial", "id_ok", "attempt"))
            and abs(float(row["four"]) - float(trials[key]["primary"])) < 1e-12,
            "Mismatched parent",
        )
        arm = key[1]
        if arm in ("direct_diag", "local_diag"):
            require(abs(float(row["contrast"])) < 1e-5, "Commuting identity failed")
        if arm.startswith(("direct_", "local_", "linear_")) and arm != "direct_end":
            require(0 <= float(row["drift"]) < 1e-5, "Inconsistent mean under subdivision")
        data[key] = row
    require(data.keys() == trials.keys(), "Missing trial")
    if embeddings is None:
        return data
    delta = defaultdict(dict)
    for key, r in embeddings:
        alpha, split = int(r["alpha"]), r["split"]
        require(
            key[1].startswith(("token_", "hybrid_"))
            and data[key]["trial"] == r["trial"]
            and (alpha, split) not in delta[key],
            "Wrong checkpoint or duplicate",
        )
        delta[key][alpha, split] = float(r["rmse"])
        if alpha == 1 or split in ("id", "long", "persistent"):
            require(
                float(r["half_gap"]) == 0
                and abs(float(data[key][split]) - float(r["rmse"])) < 1e-12,
                "Changed prediction",
            )
    for (task, m, s), row in trials.items():
        if m.startswith(("token_", "hybrid_")):
            e = delta[task, m, s]
            require(
                e.keys() == {(i, k) for i in (1, 0, -1, 2) for k in SPLITS}, "Missing intervention"
            )
            data[task, "fixed_" + m, s] = row | {k: e[0, k] for k in SPLITS}
    return data


def analyze(variable=False):
    study = "cadence_replication" if variable else "exposure_replication"
    report = OUT / study / "report"
    check = index(report)
    expected = 1536 if variable else 2304
    require(check["replayed"] == expected and check["max_abs"] == 0, "Incomplete replay")
    folder = OUT / (study + "_scores")
    data = assemble(
        dict(rows(report / "trials.csv")),
        load(folder, check["id"]),
        None if variable else load(OUT / "embedding_replication", check["id"]),
    )
    seeds = json.loads((report / "study.json").read_text())["config"]["seeds"]
    tests, pairs = compute(data, seeds, variable)
    require(len(tests) == (120 if variable else 96), "Different comparison family")
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "pairs.csv", pairs)
    print(sum(t["passes"] for t in tests), "passes in", len(tests), "tests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variable", action="store_true")
    analyze(p.parse_args().variable)
