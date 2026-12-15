"""Prespecified H2 family, secondary comparisons, and every seed on the fixed test bank."""

import json
import lzma
from collections import defaultdict

import numpy as np

from scripts.compare import OUT, PRIMARY, effect, holm, load, pair, row, write_csv
from scripts.heldout import STUDIES
from src.pilot import ROOT
from study.run import file_hash


def observations():
    results = json.loads(lzma.decompress((OUT / "heldout.json.xz").read_bytes()))
    for path, h in results["hashes"].items():
        assert file_hash(ROOT / path) == h
    pool = {}
    for name in STUDIES:
        assert results["training"][name] == file_hash(OUT / f"{name}.json.xz")
        for r in load(name):
            pool[name, r["key"], r["arm"]] = r
    assert len(pool) == 468
    for test in results["runs"]:
        fit = pool.pop((test["study"], test["key"], test["arm"]))
        assert test["weights"] == fit["files"]["weights.pt"]
        assert test["training_record"] == fit["record_sha256"]
        task, m = fit["config"]["task"], test["metrics"]
        metric = "final" if task == "register" else "rollout"
        assert set(m) == (
            {"h1", "h2", "dwell1", "dwell2", "h1_fine", "h2_fine"}
            if task == "switching"
            else {"h1", "h2"}
        )
        yield (
            row(fit)
            | dict(
                study=test["study"],
                h1=m["h1"][metric],
                h2=m["h2"][metric],
                native_grid_s=test["native_grid_s"],
                evaluation_s=test["total_s"],
                weights=test["weights"],
            )
            | {f"test_{s}_{k}": v for s, vals in m.items() for k, v in vals.items()}
        )
    assert not pool


def comparisons(rows):
    final = [r | dict(d1=r["h1"], d2=r["h2"]) for r in rows if r["variant"] == "long_fit"]
    results = []
    for task in PRIMARY:
        for a, b in [
            ("liquid", "swiglu"),
            ("liquid", "gru"),
            ("liquid", "affine"),
            ("cfc", "swiglu"),
        ]:
            outcome = pair(final, task, a, b)
            outcome["h1_guard"] = outcome.pop("d1_guard")
            outcome["h2_pass"] = outcome.pop("d2_pass")
            results.append(outcome)
    assert len(results) == 12 and all(r["n"] == 12 for r in results)
    holm(results)
    for r in results:
        r["confirmed"] = r["screen"] and r["low"] > 0 and r["p_holm"] < 0.05
    return results


def secondary(table):
    def values(task, arm, field="h2", variant="long_fit"):
        return np.asarray([r[field] for r in table[task, variant, arm]])

    for task, variant, arm in sorted(table):
        if variant == "no_pos":
            yield dict(
                type="remove_position",
                arm=arm,
                **effect(values(task, arm, variant=variant) - values(task, arm)),
            )
        if task != "switching":
            continue
        score = values(task, arm, variant=variant)
        fine = values(task, arm, "test_h2_fine_rollout", variant)
        yield dict(type="subdivide", arm=arm, variant=variant, **effect(score - fine))
        if variant.startswith("matched_"):
            ratio = (
                values(task, arm, "train_s", variant).mean()
                / values(task, "liquid", "train_s").mean()
            )
            yield dict(
                type="liquid_vs_extra_updates",
                arm=arm,
                time_ratio=ratio,
                matched=0.8 <= ratio <= 1.25,
                **effect(score - values(task, "liquid")),
            )
        if arm.endswith("_const"):
            yield dict(
                type="restore_direct_time",
                arm=arm,
                **effect(score - values(task, arm.removesuffix("_const"))),
            )
    for metric in ("h1", "h2", "test_dwell2_rollout", "test_h2_fine_rollout"):
        zero, rate, target, both = [
            values("switching", "split_" + name, metric, "mechanism")
            for name in ("none", "rate", "value", "both")
        ]
        for name, delta in [
            ("rate", (zero - rate + target - both) / 2),
            ("target", (zero - target + rate - both) / 2),
            ("interaction", (target - both) - (zero - rate)),
            ("both", zero - both),
        ]:
            yield dict(type="factorial_" + name, metric=metric, **effect(delta))


def build():
    rows = list(observations())
    table = defaultdict(list)
    for r in rows:
        table[r["task"], r["variant"], r["arm"]].append(r)
    means = []
    seeds = json.loads((ROOT / "configs/confirmation.json").read_text())["seeds"]
    for (task, variant, arm), group in sorted(table.items()):
        group.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in group] == seeds
        result = dict(
            task=task,
            variant=variant,
            arm=arm,
            n=len(group),
            id_fail=sum(not r["ok"] for r in group),
        )
        for k in group[0]:
            if k in ("seed", "shard", "ok") or not isinstance(group[0][k], (int, float)):
                continue
            x = np.array([r[k] for r in group])
            result[k] = x.mean()
            if k in ("id", "h1", "h2", "test_h2_fine_rollout", "test_dwell2_rollout"):
                result[k + "_sd"] = x.std(ddof=1)
        means.append(result)
    primary = comparisons(rows)
    write_csv(OUT / "heldout.csv", rows)
    write_csv(OUT / "heldout_means.csv", means)
    write_csv(OUT / "heldout_contrasts.csv", primary)
    write_csv(OUT / "heldout_secondary.csv", list(secondary(table)))
    wins = {
        task
        for task in PRIMARY
        if all(r["confirmed"] for r in primary if r["arm"] == "liquid" and r["task"] == task)
    }
    print("Feedback passed all three comparisons in", len(wins), "of 3 families", sorted(wins))


if __name__ == "__main__":
    build()
