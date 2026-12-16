"""All model pairs on the same unseen devices. Errors are in millivolts."""

import argparse
import csv
import math
from itertools import combinations, product
from statistics import fmean

import numpy as np

from harness.storage import require
from scripts.compare import holm, write_csv
from scripts.held_summary import read, save
from scripts.orbit_contrasts import statistics
from scripts.sweep_summary import OUT

SEEDS = tuple(range(82547, 82571))
GRIDS = ("ordinary", "coarse", "novel", "divided")
DELTAS = {
    "spacing": ("coarse", "ordinary"),
    "transfer": ("novel", "coarse"),
    "resolution": ("novel", "divided"),
}
METRICS = GRIDS + tuple(DELTAS)
TYPES = (5, 3, 7, 9)
CELLS = [f"cell{i:02d}" for i in range(sum(TYPES))]


def panel(name, calibration):
    grids = ("id",) if calibration else ("id",) + GRIDS
    fields = {}
    for k in grids:
        fields[k, "rmse"] = k
        for s in [
            "zero",
            "terminal",
            "pooled",
            "persistence",
            *CELLS[: 12 if k == "id" else 24],
        ]:
            fields[k, s] = k + "_" + s
    cfg, rows = read(name, fields)
    seeds = tuple(range(81003, 81007)) if calibration else SEEDS
    tasks = ["pulse_cal" if calibration else "pulse_transfer"]
    require(
        cfg["tasks"] == tasks
        and tuple(cfg["seeds"]) == seeds
        and len(cfg["models"]) == 36,
        "Incorrect voltage panel",
    )
    for row in rows.values():
        for k in grids:
            actual = fmean(row[k + "_" + c] for c in CELLS[: 12 if k == "id" else 24])
            require(
                math.isclose(actual, row[k], rel_tol=1e-10), "Wrong device weighting"
            )
        require(row["passed"] == int(row["id"] < 0.5 * row["id_zero"]), "Wrong gate")
        if not calibration:
            for metric, (a, b) in DELTAS.items():
                row[metric] = row[a] - row[b]
    save(name, cfg, rows)
    return cfg, rows


def selection():
    configs = []
    profiles = []
    for level, rate in (("low", 0.001), ("high", 0.003)):
        name = "pulse_cal_" + level
        cfg, d = panel(name, True)
        configs.append(cfg)
        require(cfg["training"]["learning_rate"] == rate, "Wrong rate")
        profiles.append(
            dict(
                name=name,
                rate=rate,
                passed=sum(r["passed"] for r in d.values()),
                rmse=fmean(r["id"] for r in d.values()),
            )
        )
    require(configs[0]["models"] == configs[1]["models"], "Changed arms")
    choice = min(range(2), key=lambda j: profiles[j]["rmse"])
    for j, r in enumerate(profiles):
        r["selected"] = int(j == choice)
    write_csv(OUT / "voltage_calibration.csv", profiles)
    print(profiles)
    return configs[choice]


def reference():
    with (OUT / "voltage_controls_test.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 128
        and {(r["grid"], int(r["index"])) for r in rows}
        == set(product(GRIDS, range(32))),
        "Missing numerical controls",
    )
    tensor = []
    for i in (0, 16):
        block = []
        for k in GRIDS:
            row = next(r for r in rows if r["grid"] == k and int(r["index"]) == i)
            require(
                (i == 0 and row["model"] == "persist" and row["chosen"] == "0")
                or (
                    i == 16
                    and row["chosen"] == "1"
                    and row["model"] == "refit"
                    and float(row["ridge"]) == 0.001
                    and float(row["local"]) == 0.1
                ),
                "Changed control",
            )
            d = np.asarray([float(row[c]) for c in CELLS])
            require(
                np.isfinite(d).all()
                and (d >= 0).all()
                and math.isclose(d.mean(), float(row["rmse"]), rel_tol=1e-10),
                "Invalid reference",
            )
            block.append(d)
        tensor.append(np.stack(block))
    require((tensor[0] > 0).all(), "Nonpositive persistence")
    return tensor


def outcomes(values):
    # Final dimensions are grid, then device. Compute differences within device.
    m = dict(zip(GRIDS, np.moveaxis(values, -2, 0), strict=True))
    m.update({name: m[a] - m[b] for name, (a, b) in DELTAS.items()})
    return np.stack(list(m.values()), -2)


def robust(gains):
    require(gains.shape == (24,) and np.isfinite(gains).all(), "Invalid device gains")
    omit = (gains.sum() - gains) / 23
    blocks = np.split(gains, np.cumsum(TYPES)[:-1])
    removed = [(gains.sum() - v.sum()) / (24 - len(v)) for v in blocks]
    return dict(
        devices=int((gains > 0).sum()),
        losses=int((gains < 0).sum()),
        min_omit=omit.min(),
        max_omit=omit.max(),
        min_type=min(removed),
        max_type=max(removed),
        **dict(zip(CELLS, gains, strict=True)),
    )


def decide(r):
    if r["qualified"] != 24 or r["p_holm"] > 0.05:
        return 0
    plus = r["benefit"] > 0
    sign = 1 if plus else -1
    need = max(2.0, 0.1 * abs(r["reference" if plus else "target"]))
    votes = r["wins"] if plus else 24 - r["wins"] - r["ties"]
    devices = r["devices" if plus else "losses"]
    edges = (
        ("low", "min_omit", "min_type") if plus else ("high", "max_omit", "max_type")
    )
    if (
        votes <= 12
        or devices < 16
        or abs(r["benefit"]) < need
        or any(sign * r[k] <= 0 for k in (*edges, "normalized"))
    ):
        return 0
    return sign


def contrasts(errors, passed, persistence):
    require(
        len(errors) == 37
        and set(errors) == set(passed)
        and persistence.shape == (4, 24)
        and (persistence > 0).all(),
        "Missing comparison",
    )
    z = {m: outcomes(v) for m, v in errors.items()}
    scaled = {m: outcomes(v / persistence).mean((0, 2)) for m, v in errors.items()}
    avg = {m: v.mean(-1) for m, v in z.items()}
    by_device = {m: v.mean(0) for m, v in z.items()}
    table = []
    for a, b in combinations(errors, 2):
        qualified = int(np.sum(passed[a] & passed[b]))
        for j, k in enumerate(METRICS):
            target, ref = avg[a][:, j], avg[b][:, j]
            table.append(
                dict(
                    model=a,
                    control=b,
                    metric=k,
                    target=target.mean(),
                    reference=ref.mean(),
                    **statistics(ref - target, qualified),
                    normalized=scaled[b][j] - scaled[a][j],
                    **robust(by_device[b][j] - by_device[a][j]),
                )
            )
    require(len(table) == 4662, "Changed family")
    holm(table)
    for r in table:
        r["direction"] = decide(r)
    return table


def main():
    chosen = selection()
    cfg, rows = panel("pulse_transfer", False)
    require(
        cfg["models"] == chosen["models"] and cfg["training"] == chosen["training"],
        "Unexpected parameters",
    )
    errors, passed = {}, {}
    for m in cfg["models"]:
        group = [rows["pulse_transfer", m, s] for s in SEEDS]
        passed[m] = np.array([r["passed"] for r in group], bool)
        errors[m] = np.array(
            [[[r[k + "_" + c] for c in CELLS] for k in GRIDS] for r in group]
        )
    base, fixed = reference()
    errors["refit"] = np.broadcast_to(fixed, (24, 4, 24))
    passed["refit"] = np.ones(24, bool)
    table = contrasts(errors, passed, base)
    write_csv(OUT / "voltage_contrasts.csv", table)
    print(
        len(table),
        "contrasts,",
        sum(abs(r["direction"]) for r in table),
        "qualified decisions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", action="store_true")
    if p.parse_args().calibration:
        selection()
    else:
        main()
