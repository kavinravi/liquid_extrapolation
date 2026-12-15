"""The 24 planned conditional transport comparisons."""

import csv
import json
from statistics import fmean

from harness.storage import require
from scripts.compare import effect, holm, write_csv
from scripts.sweep_summary import OUT, index
from study.run import file_hash
from volume import LAWS


def comparisons():
    for law in LAWS:
        for m, b in [
            ("point_liquid", "point_gru"),
            ("liquid", "gru"),
            ("liquid", "affine"),
            ("liquid", "swiglu"),
            ("point_liquid", "liquid"),
            (law, "adaptive"),
            (law, "abs" if law == "cubic" else "cubic"),
            (law, "end"),
        ]:
            yield "volume_" + law, "clock_" + m, "clock_" + b


def compute(data, seeds):
    require(len(seeds) == len(set(seeds)) == 12, "Invalid pairing")
    tests, pairs = [], []
    for task, model, control in comparisons():
        tags = dict(task=task, model=model, control=control)
        group = []
        for s in seeds:
            obs = [data[task, m, s, k] for m in (model, control) for k in ("four", "twice")]
            p, q, a, b = [float(r["conditional"]) for r in obs]
            qualified = all(r["id_ok"] == "True" and r["attempt"] == "1" for r in obs)
            group.append(
                dict(
                    **tags,
                    seed=s,
                    candidate=p,
                    baseline=a,
                    benefit=a - p,
                    mild=b - q,
                    qualified=qualified,
                )
            )
        pairs.extend(group)
        stat = effect([r["benefit"] for r in group])
        stat["qualified"] = sum(r["qualified"] for r in group)
        if stat["qualified"] != 12:
            stat["p"] = 1.0
        for k in ("candidate", "baseline", "mild"):
            stat[k] = fmean(r[k] for r in group)
        tests.append(dict(**tags, **stat))
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["benefit"] >= max(0.01, 0.1 * r["baseline"])
            and r["mild"] >= 0
            and r["low"] > 0
            and r["p_holm"] < 0.05
        )
    return tests, pairs


def analyze():
    study = OUT / "volume_replication"
    folder = OUT / "volume_replication_scores"
    details = json.loads((folder / "manifest.json").read_text())
    check = index(study / "report")
    require(
        check["id"] == details["study"] and check["replayed"] == 612 and check["max_abs"] == 0,
        "Check replay",
    )
    require(file_hash(folder / "scores.csv") == details["files"]["scores.csv"], "Scores changed")
    with (folder / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    data = {(r["task"], r["model"], int(r["seed"]), r["split"]): r for r in rows}
    require(len(data) == len(rows) == 3 * 24 * 12 * 9, "Unexpected score count")
    with (study / "report/trials.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["task"], row["model"], int(row["seed"])
            for k in ("four", "twice"):
                got = data[*key, k]
                require(
                    all(got[s] == row[s] for s in ("id_ok", "attempt")), "Different qualification"
                )
            require(
                abs(float(data[*key, "four"]["rmse"]) - float(row["primary"])) < 1e-10,
                "Different predictions",
            )
    tests, pairs = compute(data, details["seeds"])
    write_csv(folder / "contrasts.csv", tests)
    write_csv(folder / "pairs.csv", pairs)
    print(sum(r["passes"] for r in tests), "of", len(tests), "comparisons passed")


if __name__ == "__main__":
    analyze()
