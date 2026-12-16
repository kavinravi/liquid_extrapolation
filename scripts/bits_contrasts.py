"""Compare one-bit policies against exact finite-record limits on known programs."""

import argparse
import csv
from hashlib import sha256
from itertools import combinations, product
import json

import numpy as np

from differentials import EDGES
from harness.storage import require
from scripts import frozen
from scripts.bits_data import export, measured
from scripts.bits_transfer import FIXED, GRIDS, HISTORY, SOURCES
from scripts.compare import write_csv, holm
from scripts.one_bit import minimum
from scripts.sweep_summary import OUT
from scripts.tank_contrasts import SEEDS, compare, direction
from scripts.tank_transfer import LOCAL
from scripts.voltage_contrasts import TYPES

PAIR = ("error", "loss", "passive", "passive_loss")
OWN = (
    ("error", "bit"),
    ("loss", "bit_loss"),
    ("error", "passive"),
    ("loss", "passive_loss"),
    ("error", "chance"),
    ("loss", "chance"),
)
METRICS = (
    *PAIR,
    "bit",
    "bit_loss",
    "best",
    "best_loss",
    "adaptive",
    "adaptive_loss",
    "chance",
)
COMMANDS = "c732e347519507aff518373490891c549d83aa39d85894847f67142f29be1b55"


def get_rules(models, grid):
    checksum = COMMANDS
    shape = {
        "water": (2, 11, 6, 2),
        "ordinary": (2, 16, 10, 2),
        "novel": (2, 16, 10, 2),
        "rapid": (2, 1, 10, 2),
    }[grid]
    rules = {}
    for study, seeds in frozen.BLOCKS.items():
        seen = set()
        for r in frozen.verified(OUT, "bits", study, SOURCES):
            if r["grid"] != grid:
                continue
            s = int(r["seed"])
            key = s, r["model"] if s else r["control"]
            require(
                key not in seen
                and r["inputs"] == checksum
                and (
                    (r["control"] == "net" and s in seeds)
                    if s
                    else r["model"] == "reference"
                ),
                "Changed source, schedule or encoder",
            )
            seen.add(key)
            a = np.frombuffer(bytes.fromhex(r["rule"]), np.int8).reshape(shape)
            require(
                np.all((a[..., 0] >= 0) & (a[..., 0] < len(HISTORY[0])))
                and np.max(np.abs(a[..., 1].astype(int))) <= 1
                and np.all(a[1, :, :, 0] == a[1, :, :1, 0]),
                "Invalid choice or sign",
            )
            passed = int(r["passed"])
            require(
                key not in rules
                or (rules[key][0] == passed and np.array_equal(rules[key][1], a)),
                "Changed reference",
            )
            rules[key] = passed, a
        require(
            seen == set(product(seeds, models)) | set(product([0], FIXED)),
            "Missing model",
        )
    return rules


def limit_matrix(origin, unit, x, y):
    """Optimize separately given the publicly known window and even the edge."""
    bounds = np.empty((len(y), 6))
    for t, j in np.unique(np.stack((origin, unit), 1), axis=0):
        use = (origin == t) & (unit == j)
        h = x[use].astype(float)
        for i, v in enumerate((np.sign(y[use]), y[use])):
            total = np.size(v) if i == 0 else np.abs(v).sum()
            bit, _ = minimum(v, mistakes=i == 0)
            # For an observed binary comparison the decoder can keep or invert its sign.
            z = np.abs(h.T @ v)
            best = (total - z.sum(1).max()) / 2
            adaptive = (total - z.max(0).sum()) / 2
            bounds[use, i] = bit * v.shape[1]
            bounds[use, i + 2] = best / len(v)
            bounds[use, i + 4] = adaptive / len(v)
    return bounds


def folds(grid, count):
    idx = np.arange(count)
    yield idx
    if grid == "water":
        for i in idx:
            yield idx[idx != i]
    else:
        for i in idx:
            yield idx[(idx != i) & (EDGES != i)]
        for part in np.split(idx, np.cumsum(TYPES)[:-1]):
            yield np.setdiff1d(idx, part)


def evaluate(grid, raw, policies, record):
    origin, repeat, x, y = raw
    unit = origin if grid == "water" else repeat
    n = 11 if grid == "water" else 24
    require(np.array_equal(np.unique(unit), np.arange(n)), "Missing record")
    count = np.bincount(unit)

    def unit_mean(values):
        return np.bincount(unit, weights=values) / count

    def score(a, b):
        return unit_mean(a) / y.shape[1], unit_mean(b) / span

    span = unit_mean(np.abs(y).sum(1))
    require(np.min(span) > 0, "No motion")
    limits = limit_matrix(origin, unit, x, y)
    fixed = dict(chance=np.full(n, 0.5))
    for i, k in enumerate(("bit", "best", "adaptive")):
        fixed[k], fixed[k + "_loss"] = score(*limits[:, 2 * i : 2 * i + 2].T)
    folder = LOCAL / ("bits_" + grid)
    if record:
        folder.mkdir()
    frozen.save(
        folder / "inputs.npz",
        dict(origin=origin, repeat=repeat, bits=x, target=y, limits=limits),
        record,
    )
    rows = []
    signs = np.sign(y)
    for (s, model), (passed, rule) in policies.items():
        select = rule[:, origin]
        pred = select[..., 1] * x[np.arange(len(x))[:, None], select[..., 0]]
        frozen.save(folder / f"{s}_{model}.npz", dict(rule=rule, pred=pred), record)
        out = fixed.copy()
        for label, choice in zip(("error", "passive"), pred, strict=True):
            cost = (1 - choice * signs) / 2
            out[label], out["loss" if label == "error" else "passive_loss"] = score(
                cost.sum(1), (cost * np.abs(y)).sum(1)
            )
        for i, k in enumerate(("error", "loss")):
            suffix = "" if i == 0 else "_loss"
            require(
                np.all(out[k] >= out["adaptive" + suffix] - 1e-10)
                and np.all(out["passive" + suffix] >= out["best" + suffix] - 1e-10)
                and np.all(out["best" + suffix] >= out["bit" + suffix] - 1e-10)
                and np.all(out["best" + suffix] >= out["adaptive" + suffix] - 1e-10),
                "Exceeded recording oracle",
            )
        for i in range(n):
            rows.append(
                dict(
                    grid=grid,
                    seed=s,
                    model=model,
                    unit=i,
                    passed=passed,
                    **{k: out[k][i] for k in METRICS},
                )
            )
    return rows


def aggregate(scores, model, grid):
    seeds = SEEDS if model not in FIXED else [0] * len(SEEDS)
    n = 11 if grid == "water" else 24
    rows = [[scores[grid, model, s, i] for s in seeds] for i in range(n)]
    out = {}
    for k in ("passed", *METRICS):
        block = np.array([[r[k] for r in group] for group in rows])
        if k == "passed":
            require(np.all(block == block[0]), "Eligibility changed")
        out[k] = np.stack([block[keep].mean(0) for keep in folds(grid, n)])
    return out


def cases(methods):
    for a, b in combinations([*methods, *FIXED], 2):
        if a not in FIXED:
            for k in PAIR:
                yield a, b, k, k
    for a, (k, q) in product(methods, OWN):
        yield a, a, k, q


def main():
    p = argparse.ArgumentParser(description=__doc__)
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--record", action="store_true")
    phase.add_argument("--compact", action="store_true")
    args = p.parse_args()
    cfg = json.loads((OUT.parent.parent / "configs/commission_a.json").read_text())
    methods = frozen.methods(cfg["models"])
    if not args.compact:
        require(sha256(export()).hexdigest() == COMMANDS, "Changed input paths")
    rows, gates = [], {}
    for grid in GRIDS:
        rules = get_rules(methods, grid)
        gates.update({(grid, *key): v[0] for key, v in rules.items()})
        if not args.compact:
            rows.extend(evaluate(grid, measured(grid), rules, args.record))
    path = OUT / "bits_scores.csv"
    if args.record:
        require(not path.exists(), "Already recorded")
        write_csv(path, rows)
        return
    with path.open() as stream:
        if args.compact:
            from scripts.sweep_audit import load, sources

            sources(load(OUT / "bits_references.json")["public"])
            for r in csv.DictReader(stream):
                rows.append(
                    dict(
                        grid=r["grid"],
                        model=r["model"],
                        seed=int(r["seed"]),
                        unit=int(r["unit"]),
                        passed=int(r["passed"]),
                        **{k: float(r[k]) for k in METRICS},
                    )
                )
        else:
            require(
                list(csv.DictReader(stream))
                == [{k: str(v) for k, v in r.items()} for r in rows],
                "Changed scores",
            )
    for r in rows:
        require(
            r["passed"] == gates[r["grid"], r["seed"], r["model"]]
            and all(-1e-9 <= r[k] <= 1 + 1e-9 for k in METRICS),
            "Changed gate or invalid risk",
        )
    data = {(r["grid"], r["model"], r["seed"], r["unit"]): r for r in rows}
    require(
        len(data) == len(rows) == (32 * 32 + 4) * (11 + 3 * 24), "Missing measurements"
    )
    means, results = [], []
    for grid in GRIDS:
        group = {m: aggregate(data, m, grid) for m in [*methods, *FIXED]}
        for m, v in group.items():
            n = 1 if m in FIXED else len(SEEDS)
            means.append(
                dict(
                    grid=grid,
                    model=m,
                    n=n,
                    passed=int(v["passed"][0, :n].sum()),
                    **{k: v[k][0, :n].mean() for k in METRICS},
                )
            )
        results.extend(
            dict(grid=grid, **compare(group, *case)) for case in cases(methods)
        )
    require(len(results) == 10752, "Changed comparison family")
    holm(results)
    for r in results:
        r["direction"] = direction(r)
    write_csv(OUT / "bits_means.csv", means)
    write_csv(OUT / "bits_contrasts.csv", results)
    print(len(results), "tests", sum(abs(r["direction"]) for r in results), "decisions")


if __name__ == "__main__":
    main()
