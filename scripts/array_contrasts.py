"""Changes in forecast error on fixed recorded events, paired by training seed."""

import csv
import math
from itertools import product
from statistics import fmean

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.held_summary import ARRAY_GRIDS, read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT
from transients.record import RECORDS

SEEDS = tuple(range(230834, 230858))
CELLS = (
    "swiglu",
    "swi_decay",
    "swi_liquid",
    "gru",
    "power",
    "affine",
    "liquid",
    "liquid_const",
    "cfc",
    "low_rank",
    "two_stage_both",
    "constant_both",
)
TYPES = ("rollout", "plain", "elapsed", "known")
SCORES = ARRAY_GRIDS + ("margin", "grid", "terminal_longer")
PAIRS = [
    ("liquid", k)
    for k in (
        "swiglu",
        "gru",
        "power",
        "affine",
        "liquid_const",
        "cfc",
        "low_rank",
        "two_stage_both",
    )
] + [
    ("power", "gru"),
    ("two_stage_both", "swiglu"),
    ("two_stage_both", "constant_both"),
    ("swi_liquid", "swi_decay"),
    ("affine", "swiglu"),
]


def comparisons():
    for (a, b), f, k in product(PAIRS, TYPES, SCORES):
        yield a + "_" + f, b + "_" + f, k
    for m, (a, b), k in product(
        CELLS,
        (
            ("plain", "rollout"),
            ("elapsed", "plain"),
            ("known", "elapsed"),
            ("known", "plain"),
        ),
        SCORES,
    ):
        yield m + "_" + a, m + "_" + b, k
    for m, f in product(CELLS, TYPES):
        yield m + "_" + f, "radial", "longer"


def omissions(n, rmse, groups):
    """Chronological group sizes follow tensor_split, including the longer first groups."""
    require(
        len(groups) == 8 and n >= 8 and all(0 <= x < math.inf for x in groups),
        "Bad groups",
    )
    sizes = [n // 8 + int(j < n % 8) for j in range(8)]
    squares = [k * x * x for k, x in zip(sizes, groups, strict=True)]
    total = math.fsum(squares)
    require(
        math.isclose(rmse, math.sqrt(total / n), rel_tol=1e-9),
        "Groups do not recover full score",
    )
    return [
        math.sqrt(max(0, total - v) / (n - k))
        for v, k in zip(squares, sizes, strict=True)
    ]


def baselines():
    out = {}
    with (OUT / "array_response_test.csv").open() as stream:
        for row in csv.DictReader(stream):
            if not row["test"]:
                continue
            mix, m = row["mix"], row["model"]
            require(
                (mix, m) not in out
                and (
                    (
                        m == "radial"
                        and row["selected"] == "1"
                        and float(row["ridge"]) == 1e-4
                    )
                    or (m == "persist" and row["index"] == "0")
                ),
                "Baseline changed",
            )
            score = float(row["test"])
            deleted = omissions(
                RECORDS[mix][2][2], score, [float(row[f"group{i}"]) for i in range(8)]
            )
            out[mix, m] = dict(
                longer=score,
                passed=1,
                **{f"drop_longer_{j}": v for j, v in enumerate(deleted)},
            )
    require(
        out.keys() == set(product(RECORDS, ("radial", "persist"))), "Missing baselines"
    )
    return out


def collect(name, reference):
    rollout = name == "array_eval"
    fields = {(k, "event"): k for k in ARRAY_GRIDS}
    for k in ARRAY_GRIDS:
        fields[k, "terminal"] = "terminal_" + k
        fields[k, "rollout" if rollout else "rmse"] = "full_" + k
        if rollout:
            fields[k, "one"] = "one_" + k
        for i in range(8):
            fields[k, f"group{i}"] = f"{k}_{i}"
    cfg, data = read(name, fields)
    require(tuple(cfg["seeds"]) == SEEDS, "Wrong training draws")
    for (task, _, _), r in data.items():
        mix = task.split("_")[1]
        for k in ARRAY_GRIDS:
            n, v, s = RECORDS[mix][2]
            deleted = omissions(
                v if k == "id" else s, r[k], [r[k + "_" + str(i)] for i in range(8)]
            )
            if k in ("longer", "regular"):
                r.update({f"drop_{k}_{i}": x for i, x in enumerate(deleted)})
        r["margin"] = r["longer"] - r["regular"]
        r["grid"] = r["uneven"] - r["equal"]
        for i in range(8):
            r[f"drop_margin_{i}"] = r[f"drop_longer_{i}"] - r[f"drop_regular_{i}"]
        for m in ("persist", "radial"):
            r["gain_" + m] = reference[mix, m]["longer"] - r["longer"]
    save(name, cfg, data)
    return {
        (task.split("_")[1], m + ("_rollout" if rollout else ""), s): r
        for (task, m, s), r in data.items()
    }


def contrast(mix, model, control, metric, data):
    pairs = [(data[mix, model, s], data[mix, control, s]) for s in SEEDS]
    stats = statistics(
        [b[metric] - a[metric] for a, b in pairs],
        sum(a["passed"] and b["passed"] for a, b in pairs),
    )
    row = dict(
        mix=mix,
        model=model,
        control=control,
        metric=metric,
        target=fmean(a[metric] for a, b in pairs),
        reference=fmean(b[metric] for a, b in pairs),
        **stats,
    )
    if metric in ("longer", "margin"):
        gaps = [
            fmean(b[k] - a[k] for a, b in pairs)
            for k in (f"drop_{metric}_{i}" for i in range(8))
        ]
        row.update(min_omit=min(gaps), max_omit=max(gaps))
    return row


def decision(r):
    if r["qualified"] != r["n"] or r["p_holm"] > 0.05:
        return 0
    sign = 1 if r["benefit"] > 0 else -1
    worse = r["reference"] if sign > 0 else r["target"]
    hits = r["wins"] if sign > 0 else r["n"] - r["wins"] - r["ties"]
    if hits <= r["n"] / 2 or abs(r["benefit"]) < max(0.01, 0.1 * abs(worse)):
        return 0
    if (r["low"] if sign > 0 else -r["high"]) <= 0:
        return 0
    if "min_omit" in r and (r["min_omit"] if sign > 0 else -r["max_omit"]) <= 0:
        return 0
    return sign


def main():
    ref = baselines()
    cases = collect("array_eval", ref) | collect("response_eval", ref)
    roster = [m + "_" + f for m, f in product(CELLS, TYPES)]
    require(cases.keys() == set(product(RECORDS, roster, SEEDS)), "Wrong neural panel")
    for mix, s in product(RECORDS, SEEDS):
        cases[mix, "radial", s] = ref[mix, "radial"]
    grid = list(comparisons())
    require(len(grid) == len(set(grid)) == 948, "Unexpected family")
    table = [contrast(mix, *key, cases) for mix, key in product(RECORDS, grid)]
    holm(table)
    for r in table:
        r["direction"] = decision(r)
    write_csv(OUT / "array_contrasts.csv", table)
    print(
        len(table),
        "contrasts,",
        sum(abs(r["direction"]) for r in table),
        "qualified decisions",
    )


if __name__ == "__main__":
    main()
