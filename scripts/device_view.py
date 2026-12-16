"""Build the offline device comparison from the registered paired tests."""

import csv
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import median

from harness.storage import require
from scripts.sweep_summary import OUT
from scripts.tank_maps import eligible

SYSTEMS = ("exchange", "valve", "lag", "direct", "chain", "delay", "difference")
# Each row uses the primary measurement and its named companion comparisons.
SECTIONS = (
    ("commission", SYSTEMS, ("longer_rmse", "delta_rmse"), "longer_floor"),
    ("commission", SYSTEMS, ("longer_regret", "delta_regret"), "longer_blind"),
    (
        "sensing",
        SYSTEMS,
        ("long_error", "delta_error", "long_loss", "delta_loss"),
        "floor",
    ),
    (
        "crossover",
        ("direct", "cascade", "deep", "transport"),
        ("two_long", "two_delta", "two_avg_flip"),
        "chance",
    ),
    ("tank", ("",), ("hold",), "persist"),
    ("rig", ("thermal", "low", "medium", "high"), ("hold",), "persist"),
    ("stair", ("all",), ("error", "regret"), "blind"),
)
LABELS = {
    "ridge_two_stage_both": "Two stages · both blocks",
    "ridge_liquid": "Liquid feedback",
    "ridge_swiglu": "Ordinary SwiGLU",
    "ridge_gru": "GRU",
    "ridge_power": "Timed GRU",
    "ridge_affine": "Affine",
    "ridge_low_rank": "Low-rank feedback",
    "ridge_liquid_const": "Fixed-clock feedback",
    "ridge_cfc": "CfC",
    "ridge_standalone_gru": "Standalone GRU",
    "ridge_standalone_liquid": "Standalone feedback",
    "elapsed": "Elapsed time input",
    "relative": "Relative time bias",
    "mass_command": "Attention · command rate",
    "mass_learned": "Attention · learned rate",
    "index_lag": "Index · exact lag",
    "index_warp": "Index · nonlinear rate",
}
for key, label in (
    ("lag", "exact lag"),
    ("end", "endpoint lag"),
    ("warp", "nonlinear rate"),
    ("frozen", "frozen rate"),
    ("affine", "affine"),
):
    for suffix, location in (("", "last"), ("_both", "both")):
        LABELS["clock_" + key + suffix] = f"Timed attention · {label} · {location}"
FIXED = {"filters": "180 filters", "pool": "392 physical responses"}


def rows(name, table):
    with (OUT / f"{name}_{table}").open() as stream:
        for r in csv.DictReader(stream):
            yield r.get("panel", r.get("task", "")), r


def pack(r, flip):
    """Always present benefit as the comparison mean minus the selected mean."""
    n, wins, ties, passed, direction = (
        int(r[k]) for k in ("n", "wins", "ties", "qualified", "direction")
    )
    low, high, p = (float(r[k]) for k in ("low", "high", "p_holm"))
    require(
        n == 32
        and min(wins, ties, passed) >= 0
        and max(wins + ties, passed) <= n
        and direction in (-1, 0, 1)
        and 0 <= p <= 1
        and low <= high,
        "Invalid paired result",
    )
    if flip:
        wins, direction, low, high = n - wins - ties, -direction, -high, -low
    return [
        direction,
        wins,
        ties,
        passed,
        float(f"{p:.6g}"),
        float(f"{low:.7g}"),
        float(f"{high:.7g}"),
    ]


def section(name, panels, metrics, ref, methods, pairs):
    means = {(t, r["model"]): r for t, r in rows(name, "means.csv")}
    fields = {(t, k): {} for t in panels for k in metrics}
    refs = {}
    recorded = ref in ("blind", "persist")
    for t, r in rows(name, "contrasts.csv"):
        k, a, b = r["metric"], r["model"], r["control"]
        if (
            t in panels
            and k == metrics[0]
            and a in methods
            and (
                b == "bound"
                or (a == b and r.get("ref") == ref)
                or (recorded and b == ref)
            )
        ):
            expected = means[t, ref][k] if recorded else means[t, a][ref]
            require(
                (t, a) not in refs
                and math.isclose(float(r["reference"]), float(expected), abs_tol=1e-12)
                and math.isclose(
                    float(r["target"]), float(means[t, a][k]), abs_tol=1e-12
                ),
                "Invalid reference test",
            )
            refs[t, a] = pack(r, False)
        if (
            (t, k) not in fields
            or a not in methods
            or b not in methods
            or a == b
            or r.get("ref", k) != k
        ):
            continue
        if a in FIXED and b in FIXED:
            continue
        flip = methods.index(a) > methods.index(b)
        key = (b, a) if flip else (a, b)
        values = fields[t, k]
        require(
            key not in values
            and all(
                math.isclose(
                    float(means[t, m][k]), float(r[x]), abs_tol=1e-12, rel_tol=1e-12
                )
                for m, x in ((a, "target"), (b, "reference"))
            ),
            "Changed means or repeated pair",
        )
        values[key] = pack(r, flip)

    result = []
    for t in panels:
        if recorded:
            baseline = {float(means[t, ref][metrics[0]])}
        else:
            baseline = {float(means[t, m][ref]) for m in methods}
        require(
            len(baseline) == 1
            and all(
                ((t, m) in refs) == (not recorded or m not in FIXED) for m in methods
            )
            and all(fields[t, k].keys() == pairs.keys() for k in metrics),
            "Missing pair or changed common reference",
        )
        result.append(
            dict(
                panel=t,
                base=baseline.pop(),
                references=[refs.get((t, m)) for m in methods],
                means=[[float(means[t, m][k]) for m in methods] for k in metrics],
                checks=[[fields[t, k][p] for p in pairs] for k in metrics],
            )
        )
    return result


def costs():
    fits = {m: {} for m in LABELS}
    for cohort in ("commission_a", "commission_b"):
        with (OUT / cohort / "report/trials.csv").open() as stream:
            for r in csv.DictReader(stream):
                m, s = r["model"], int(r["seed"])
                if m in fits:
                    require(
                        r["status"] == "ok"
                        and r["device"] == "cuda"
                        and s not in fits[m],
                        "Missing or duplicate cost",
                    )
                    fits[m][s] = r
    result = {}
    for m, by_seed in fits.items():
        group = by_seed.values()
        params = {int(r["params"]) for r in group}
        require(
            len(params) == 1
            and len(group) == 32
            and by_seed.keys() == fits["ridge_swiglu"].keys(),
            "Unmatched model trials",
        )
        result[m] = [
            params.pop(),
            median(float(r["ms"]) for r in group),
            math.fsum(float(r["total_s"]) for r in group) / 60,
        ]
    return result


def main():
    models = json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())[
        "models"
    ]
    require(sorted(LABELS) == eligible(models), "Changed device models")
    names = LABELS | FIXED
    pairs = {p: i for i, p in enumerate(combinations(names, 2)) if p[0] not in FIXED}
    data = [section(*s, list(names), pairs) for s in SECTIONS]
    require(sum(map(len, data)) == 31 and len(pairs) == 405, "Changed coverage")
    info = dict(
        names=names,
        fixed=list(FIXED),
        pairs=[list(p) for p in pairs],
        data=data,
        costs=costs(),
    )
    payload = json.dumps(
        info, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("%%DEVICES%%") == 1, "Missing device placeholder")
    (OUT / "devices.html").write_text(template.replace("%%DEVICES%%", payload))
    print("Verified", len(pairs), "pairs on", sum(map(len, data)), "rows")


if __name__ == "__main__":
    main()
