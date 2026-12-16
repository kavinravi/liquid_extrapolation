"""Build one portable command-choice figure from checked examples and mean losses."""

import csv
import json
import math
from pathlib import Path
from itertools import product, permutations

from harness.storage import require
from scripts.request_scores import TASKS, METHODS, GRIDS
from scripts.schedule_contrasts import SEEDS
from scripts.sweep_summary import OUT

LABELS = (
    "SwiGLU",
    "GRU",
    "Power GRU",
    "Affine",
    "Timed feedback",
    "Fixed-clock feedback",
    "Low-rank feedback",
    "Two-stage graft",
    "Linear filters",
    "Quadratic filters",
)


def payload(examples, means):
    labels = dict(zip(METHODS, LABELS, strict=True))
    d = {}
    for row in examples:
        key = row["task"], row["grid"], int(row["seed"]), int(row["order"])
        require(key not in d, "Duplicate example")
        d[key] = [float(row[k]) for k in ("u1", "u2", "u3", "truth", *METHODS)]
    require(set(d) == set(product(TASKS, GRIDS, SEEDS, range(6))), "Incomplete example")
    ref = {}
    for row in means:
        key = row["task"], row["model"]
        require(key not in ref and int(row["n"]) == 32, "Bad summary")
        ref[key] = {g: [float(row["within_" + g]), int(row["passed"])] for g in GRIDS}
        require(
            all(
                0 <= mean <= 1 and 0 <= passed <= 32
                for mean, passed in ref[key].values()
            ),
            "Invalid comparison",
        )
    require(set(ref) == set(product(TASKS, METHODS)), "Missing averages")
    series = []
    for t, g in product(TASKS, GRIDS):
        matrix = []
        for s in SEEDS:
            x = [d[t, g, s, i] for i in range(6)]
            levels = x[0][:3]
            require(
                levels[0] < levels[1] < levels[2]
                and [tuple(a[:3]) for a in x] == list(permutations(levels))
                and len({a[3] for a in x}) > 1
                and all(math.isfinite(v) for a in x for v in a),
                "Not six valid orders",
            )
            matrix.append([levels, *[a[3:] for a in x]])
        series.append(dict(means=[ref[t, m][g] for m in METHODS], cases=matrix))
    return dict(
        tasks=[t.removeprefix("schedule_").replace("_", " · ").title() for t in TASKS],
        seeds=SEEDS,
        models=list(labels.values()),
        series=series,
    )


def build(data, output):
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__PAYLOAD__") == 1, "Missing figure data")
    source = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    output.write_text(template.replace("__PAYLOAD__", source))


def main():
    with (
        (OUT / "request_examples.csv").open() as ex,
        (OUT / "request_means.csv").open() as means,
    ):
        data = payload(csv.DictReader(ex), csv.DictReader(means))
    build(data, OUT / "requests.html")


if __name__ == "__main__":
    main()
