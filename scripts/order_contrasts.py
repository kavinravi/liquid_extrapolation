"""Aggregate the four systems within each seed before comparing continuations."""

import csv
import json
import math
from collections import defaultdict
from statistics import fmean, median

from orders import CASES
from scripts.compare import effect, holm, write_csv
from scripts.order_scores import STUDY
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        for n in (r["order"], "all"):
            groups[r["noise"], n, r["model"], r["shift"]].append(r)
    out = []
    for (noise, n, model, k), g in groups.items():
        values = [float(r["rmse"] or "inf") for r in g]
        out.append(
            dict(
                noise=noise,
                order=n,
                model=model,
                shift=k,
                n=len(g),
                qualified=sum(r["qualified"] == "True" for r in g),
                finite=sum(math.isfinite(e) for e in values),
                unusable=sum(r["unusable"] == "True" for r in g),
                median=median(values),
                maximum=max(values),
                mean=fmean(values),
                capped=fmean(float(r["capped"]) for r in g),
                correct_dim=sum(r["kept"] == r["order"] for r in g) if g[0]["kept"] else None,
            )
        )
    return out


def contrasts(rows, seeds, restarts):
    table = {(r["task"], int(r["seed"]), r["model"], r["shift"]): r for r in rows}
    if len(table) != len(rows) or len(set(seeds)) != 12 or len(seeds) != 12:
        raise ValueError("Missing seed or duplicate result")
    results, pairs = [], []
    for shift, model, controls in (
        ("inside", "cut10", ("full", "two")),
        ("half", "phase", ("cut10", "slow", "continuous")),
    ):
        family = []
        for noise in (0.0, 0.01):
            tasks = [k for k, (_, s) in CASES.items() if s == noise]
            for base in controls:
                spec = dict(noise=noise, shift=shift, model=model, baseline=base)
                group = []
                for seed in seeds:

                    def get(arm, k):
                        return [table[task, seed, arm, k] for task in tasks]

                    def avg(arm, k):
                        return fmean(float(r["capped"]) for r in get(arm, k))

                    def qualified(arm):
                        return sum(r["qualified"] == "True" for r in get(arm, "id"))

                    source = ("rank8", "continuous") if base == "continuous" else ("rank8",)
                    a, b = avg(base, shift), avg(model, shift)
                    group.append(
                        dict(
                            **spec,
                            seed=seed,
                            control=a,
                            candidate=b,
                            benefit=a - b,
                            mixed=avg(base, "mixed") - avg(model, "mixed"),
                            candidate_ok=qualified(model),
                            control_ok=qualified(base),
                            restarted=any(
                                f"{t}/{seed}/{s}" in restarts for t in tasks for s in source
                            ),
                        )
                    )
                pairs.extend(group)
                family.append(
                    dict(
                        **spec,
                        **effect([r["benefit"] for r in group]),
                        **{
                            k: fmean(r[k] for r in group) for k in ("control", "candidate", "mixed")
                        },
                        **{
                            k: sum(r[k] for r in group)
                            for k in ("candidate_ok", "control_ok", "restarted")
                        },
                    )
                )
        holm(family)
        for r in family:
            r["passes"] = bool(
                r["low"] > 0
                and r["p_holm"] < 0.05
                and r["mixed"] >= 0
                and r["benefit"] >= 0.10 * r["control"]
                and not r["restarted"]
                and r["candidate_ok"] == 48
                and r["control_ok"] == 48
            )
        results.extend(family)
    return results, pairs


def run():
    out = OUT / (STUDY + "_scores")
    meta = json.loads((out / "manifest.json").read_text())
    report = OUT / STUDY / "report"
    summary = index(report)
    if (
        meta["study"] != summary["id"]
        or summary["complete"] != summary["replayed"]
        or summary["planned"] != 576
    ):
        raise ValueError("Invalid study identity or replay")
    for path, sha in meta["sources"].items():
        if file_hash(ROOT / path) != sha:
            raise ValueError("Changed source")
    if file_hash(out / "scores.csv") != meta["files"]["scores.csv"]:
        raise ValueError("Changed input")
    cfg = json.loads((report / "study.json").read_text())["config"]
    with (out / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 11424:
        raise ValueError("Incomplete scores")
    results, pairs = contrasts(rows, cfg["seeds"], {r["key"] for r in meta["interrupted"]})
    assert len(pairs) == 120 and len(results) == 10
    write_csv(out / "summary.csv", summarize(rows))
    write_csv(out / "pairs.csv", pairs)
    write_csv(out / "contrasts.csv", results)
    print(len(rows), "bank scores,", sum(r["passes"] for r in results), "of 10 comparisons passed")


if __name__ == "__main__":
    run()
