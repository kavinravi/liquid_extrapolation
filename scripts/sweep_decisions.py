"""Apply each protocol's ID, magnitude and mild-shift checks to the paired harness results."""

import argparse
import csv
import json
import math
from collections import defaultdict
from statistics import fmean

from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index

GRIDS = (
    "hybrid_sweep",
    "hybrid_cpu",
    "placement_sweep",
    "placement_cpu",
    "clock_sweep",
    "clock_replication",
    "action_sweep",
    "vote_replication",
)


def criteria(r, base, mild, accuracy):
    threshold = 0.05 if accuracy else 0.10 * base
    passed = (
        r["all_id"] == "True"
        and r["inference_ready"] == "True"
        and r["family_complete"] == "True"
        and r["retried"] == "False"
        and float(r["benefit"]) >= threshold
        and mild >= 0
        and float(r["low"]) > 0
        and float(r["p_holm"]) < 0.05
    )
    return dict(threshold=threshold, mild_benefit=mild, passes=passed)


def decisions(folder):
    report = folder / "report"
    check = index(report)
    cfg = json.loads((report / "study.json").read_text())["config"]
    n = len(cfg["seeds"])
    expected = 16 if folder.name in ("clock_replication", "vote_replication") else 12
    if folder.name == "vote_replication" and check["failed"]:
        if n != 16 or check["replayed"] + check["failures_reproduced"] != check["planned"]:
            raise ValueError("Every planned fit needs replay evidence")
        with (report / "paired.csv").open() as f:
            paired = list(csv.DictReader(f))
        if len(paired) != 128 or any(
            r["family_complete"] != "False" or r["inference_ready"] != "False" for r in paired
        ):
            raise ValueError("Expected an incomplete family")
        return [dict(**r, passes=False) for r in paired]
    if check["replayed"] != check["planned"] or n != expected:
        raise ValueError(f"Expected every planned {expected}-seed replay")

    def rows(table):
        with (report / (table + ".csv")).open() as f:
            yield from csv.DictReader(f)

    means = {(r["task"], r["model"]): float(r["mean"]) for r in rows("summary")}
    values = defaultdict(list)
    for r in rows("metrics"):
        t = r["task"]
        mild = {
            "register": ("gap1", "final"),
            "switching": ("dt1", "rollout"),
            "pendulum": ("k1", "rollout"),
        }.get(t, ("act96", "final") if "_probe_" in t else ("x3", "rmse"))
        if (r["split"], r["metric"]) == mild:
            values[t, r["model"]].append(float(r["value"]))
    if set(values) != set(means) or any(len(v) != n for v in values.values()):
        raise ValueError("Missing mild-shift series")
    result = []
    for r in rows("paired"):
        t, m, b = r["task"], r["model"], r["baseline"]
        accuracy = t == "register" or "_probe_" in t
        sign = 1 if accuracy else -1
        base, score = means[t, b], means[t, m]
        mild = sign * (fmean(values[t, m]) - fmean(values[t, b]))
        if b != cfg["baseline"] or not math.isclose(
            float(r["benefit"]), sign * (score - base), abs_tol=1e-12
        ):
            raise ValueError("Different paired score")
        result.append(dict(**r, candidate=score, control=base, **criteria(r, base, mild, accuracy)))
    if len(result) != len(cfg["tasks"]) * (len(cfg["models"]) - 1):
        raise ValueError("Incomplete family")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", nargs="+", choices=GRIDS)
    for run in cli.parse_args().runs:
        result = decisions(OUT / run)
        write_csv(OUT / run / "decisions.csv", result)
        print(run, sum(r["passes"] for r in result), "passes in", len(result), "comparisons")
