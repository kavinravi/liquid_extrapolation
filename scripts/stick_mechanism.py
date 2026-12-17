"""Reproduce the intervention table without access to any private weights."""

import argparse
from collections import defaultdict
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.stick_intervene import EXACT, STEPPED, NAME, variants
from scripts.sweep_summary import OUT
from stiction import installed
from stiction.data import rms, summarize
from study.run import file_hash

BASE = OUT / NAME


def panels(record):
    meta = json.loads((BASE / "plan.json").read_text())
    identity = meta.pop("identity")
    trials = {f"{t}/{s}/{m}": r for (t, m, s), r in rows(BASE / "report/trials.csv")}
    cfg = meta["config"]
    dest = BASE / "interventions"
    if record:
        src = OUT / "private" / (NAME + "_export") / NAME
        for e in (".npy", ".json"):
            target = dest.with_suffix(e)
            if not target.exists():
                with target.open("xb") as f:
                    f.write(src.with_suffix(e).read_bytes())
            require(
                file_hash(target) == file_hash(src.with_suffix(e)),
                "Previously recorded other panel",
            )
    info = json.loads(dest.with_suffix(".json").read_text())
    path = dest.with_suffix(".npy")
    require(
        identity == digest(meta) == info["study"]
        and info["file"] == file_hash(path)
        and info["code"] == file_hash(Path(__file__).with_name("stick_intervene.py"))
        and digest(info["rows"]) == info["keys"],
        "Unverified intervention archive",
    )
    y = np.load(path, allow_pickle=False)
    require(
        y.shape == (len(info["rows"]), cfg["eval_size"] * 4)
        and y.dtype == np.float32
        and np.isfinite(y).all(),
        "Invalid panel",
    )
    require(
        len(info["seconds"]) == len(cfg["tasks"]) * len(cfg["seeds"])
        and min(info["seconds"]) > 0,
        "Missing processor time",
    )
    return cfg, trials, zip(info["rows"], y.astype(float), strict=True)


def measured(y, p, base, passed):
    scores = summarize({"far": p[:, None, None]}, {"far": y[:, None, None]})["far"]
    bound = min(scores[k + "_floor"] for k in ("memory", "time", "additive"))
    result = {k: scores[k] for k in ("terminal", "early", "late", "contrast", "bias")}
    long = p.reshape(4, -1)[2:]
    ref = base.reshape(4, -1)[2:]
    result.update(
        bound=bound,
        crossed=int(passed and bound - scores["terminal"] >= 1e-6),
        original_gap=rms(ref - ref[::-1]),
        to_other=rms(long - ref[::-1]),
        to_self=rms(long - ref),
    )
    return result


def means(table, keys):
    groups = defaultdict(list)
    for row in table:
        groups[tuple(row[k] for k in keys)].append(row)
    return [
        dict(zip(keys, key, strict=True))
        | dict(n=len(group))
        | {
            k: fmean(r[k] for r in group)
            for k in group[0]
            if k not in keys and k != "seed"
        }
        for key, group in groups.items()
    ]


def analyze(record=False):
    cfg, trials, panel = panels(record)
    fits = []
    states = []
    max_drift = 0.0
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        y = (
            TASKS[task]
            .batches(seed, cfg["eval_size"], case_seed=cfg["case_seed"])["far"][1][
                :, -1, 0
            ]
            .double()
            .numpy()
        )
        for rule in (*EXACT, *STEPPED):
            model = "interval_" + rule
            key = f"{task}/{seed}/{model}"
            trial = trials[key]
            item = dict(task=task, model=model, seed=seed)
            for change, position in variants(rule):
                row, p = next(panel)
                require(
                    [row[k] for k in ("key", "trial", "change", "position")]
                    == [key, trial["trial"], change, position],
                    "Unpaired intervention",
                )
                initial = change == "original"
                if initial:
                    base = p
                    drift = row["drift"]
                    require(
                        0 <= drift < 2e-4
                        and abs(rms(p - y) - float(trial["primary"])) <= drift + 1e-9,
                        "Changed original forecast",
                    )
                    max_drift = max(max_drift, drift)
                elif change.startswith("split"):
                    np.testing.assert_array_equal(p[: len(p) // 2], base[: len(p) // 2])
                passed = trial["id_ok"] == "True"
                r = measured(y, p, base, passed)
                if initial:
                    baseline = r
                fits.append(
                    item
                    | dict(change=change, position=position, passed=int(passed))
                    | r
                    | {
                        k + "_difference": r[k] - baseline[k]
                        for k in ("terminal", "early", "late", "contrast")
                    }
                )
                require(
                    set(row["states"])
                    == (
                        {"first", "last"}
                        if change == "swap" and position == "both"
                        else set()
                    ),
                    "Missing state summaries",
                )
                for block, stats in row["states"].items():
                    require(
                        all(0 <= v and math.isfinite(v) for v in stats.values()),
                        "Invalid state",
                    )
                    states.append(item | dict(block=block) | stats)
    require(next(panel, None) is None, "Extra panel")
    for part, table, keys in (
        ("intervention", fits, ["task", "model", "change", "position"]),
        ("motion", states, ["task", "model", "block"]),
    ):
        write_csv(BASE / (part + "_fits.csv"), table)
        write_csv(BASE / (part + "_means.csv"), means(table, keys))
    print(len(fits), len(states), max_drift)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--record", action="store_true")
    with installed():
        analyze(a.parse_args().record)
