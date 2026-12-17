"""Validate quartet bounds and tabulate the individual decisions before averaging."""

from math import isclose
import sys

from harness.storage import require
from scripts.held_summary import read, save
from stiction.data import PAIRED

FLOORS = ("memory_floor", "time_floor", "additive_floor")
DETAILS = ("early", "late", "bias", "contrast", *FLOORS)


def qualify(r, split):
    def get(k):
        return r[split + "_" + k]

    e = r[split]
    for lhs, rhs in [
        (2 * e**2, get("early") ** 2 + get("late") ** 2),
        (get("late") ** 2, get("bias") ** 2 + get("contrast") ** 2),
    ]:
        require(
            isclose(lhs, rhs, rel_tol=1e-8, abs_tol=1e-15),
            "Quartet decomposition failed",
        )
    best = min(map(get, FLOORS))
    r[split + "_bound"] = best
    r[split + "_margin"] = best - e
    r[split + "_cross"] = int(r["passed"] and best - e >= 1e-6)


def summarize(name):
    fields = {(k, "terminal"): k for k in ("id", "twice", "eight", *PAIRED)}
    fields.update({(k, s): k + "_" + s for k in PAIRED for s in DETAILS})
    fields.update({("id", "rmse"): "full", ("id", "zero"): "zero"})
    cfg, trials = read(name, fields)
    table = {}
    for (task, _, seed), r in trials.items():
        require(r["passed"] == (r["full"] < 0.5 * r["zero"]), "Invalid ordinary gate")
        for split in PAIRED:
            for col in FLOORS:
                key = (task, seed, split, col)
                v = r[split + "_" + col]
                require(table.setdefault(key, v) == v, "Floor changed between models")
            require(
                isclose(
                    r[split + "_early"], r["far_early"], rel_tol=5e-5, abs_tol=2e-6
                ),
                "Short cases changed",
            )
            qualify(r, split)
    return save(name, cfg, trials)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["stick_pilot"]:
        means = summarize(name)
        print(name, len(means), "model–device pairs")
        for t in dict.fromkeys(r["task"] for r in means):
            selected = min((r for r in means if r["task"] == t), key=lambda r: r["far"])
            print(
                t,
                selected["model"],
                round(selected["far"], 6),
                round(selected["far_cross"] * selected["n"]),
                "/",
                selected["n"],
            )
