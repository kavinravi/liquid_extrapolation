"""Pair fresh predictions by the actual frozen weights used on ML2."""

import json
from itertools import product
from pathlib import Path
from statistics import fmean

from blends import GRIDS, READOUTS
from folding import RULES
from harness.plan import digest
from harness.storage import require
from scripts.blend_contrasts import (
    BLOCKS,
    METRICS,
    SEEDS,
    TASKS,
    contrast,
    decision,
    hypotheses,
    verify,
)
from scripts.compare import holm, write_csv
from scripts.exposure_contrasts import rows
from scripts.fold_weights import SOURCES
from scripts.held_summary import read
from scripts.sweep_summary import OUT
from study.run import file_hash

MODELS = (*SOURCES, *RULES)
N_CHECKED = 64 * 1024 * (len(RULES) * (12 + 24) + 12)


def weights(trials, plan, receipt):
    inputs = plan["checkpoints"]
    old = {}
    for (t, m, s), r in trials:
        if m in SOURCES:
            key = f"{t}/{s}/{m}"
            require(
                key not in old
                and r["study_id"] == receipt["study"]
                and r["attempt"] == "1"
                and r["status"] == "ok",
                "Wrong source trial",
            )
            old[key] = [r["trial"], inputs[key]]
    require(
        len(old) == len({v[1] for v in old.values()}) == receipt["count"] == 448
        and digest(old) == receipt["sha256"],
        "Changed original weights",
    )
    refs = {
        f"{t}/{s}/{m}": old[f"{t}/{s}/{m if m in SOURCES else SOURCES[0]}"][1]
        for t, s, m in product(TASKS, plan["config"]["seeds"], MODELS)
    }
    require(
        refs == inputs and receipt["evaluation"] == plan["identity"],
        "Unexpected checkpoint assignment",
    )
    require(
        receipt["checked"] == N_CHECKED
        and set(receipt["maxima"]) == {"id", "equal", "exact"}
        and all(0 <= v < 0.0001 for v in receipt["maxima"].values()),
        "Folded forecasts disagree",
    )


def collect():
    receipt = json.loads((OUT / "fold_weights.json").read_text())
    require(
        receipt["source"] == file_hash(Path(__file__).with_name("fold_weights.py")),
        "Wrong weight verifier",
    )
    fields = {(g, m): g + "_" + m for g, m in product(GRIDS, METRICS)}
    fields.update(
        {(g, m): g + "_" + m for g, m in product(READOUTS, ("defect", "max_defect"))}
    )
    data = {}
    signals = {}
    for source, seeds in BLOCKS.items():
        tag = source[-1]
        name = "fold_" + tag
        cfg, d = read(name, fields)
        plan = json.loads((OUT / name / "plan.json").read_text())
        require(
            tuple(cfg["tasks"]) == TASKS
            and tuple(cfg["models"]) == MODELS
            and cfg["seeds"] == list(seeds)
            and cfg["case_seed"] == 148001
            and cfg["eval_size"] == 1024
            and all(
                cfg["models"][m]["factory"] == "folding:Folded"
                and cfg["models"][m]["kwargs"] == {"method": m}
                for m in RULES
            )
            and set(d) == set(product(TASKS, MODELS, seeds)),
            "Wrong frozen evaluation",
        )
        weights(rows(OUT / source / "report/trials.csv"), plan, receipt[tag])
        for key, times in rows(OUT / name / "report/trials.csv"):
            r = d[key]
            r["forward_flops"] = (
                int(times["forward_flops"]) if times["forward_flops"] else ""
            )
            r["eval_s"] = float(times["eval_s"])
            require(
                r["train_s"] == 0 and r["eval_s"] > 0 and r["ms"] > 0,
                "Unexpected fit or invalid timing",
            )
            verify(r, "ridge_" + key[1])
            for split, k in product(GRIDS, ("floor", "zero")):
                v = r[split + "_" + k]
                require(
                    signals.setdefault((key[0], split, k), v) == v,
                    "Unmatched device panel",
                )
        data.update(d)
    return data


def main():
    data = collect()
    table = [contrast(t, *case, data) for t, case in product(TASKS, hypotheses(MODELS))]
    require(len(table) == 7936, "Changed frozen comparisons")
    holm(table)
    for r in table:
        r["direction"] = decision(r)
    means = []
    for t, m in product(TASKS, MODELS):
        block = [data[t, m, s] for s in SEEDS]
        avg = {}
        for k in block[0]:
            if k in ("task", "model", "seed"):
                continue
            vals = [r[k] for r in block]
            if k == "forward_flops":
                require(len(set(vals)) == 1, "Changing operation counts")
                avg[k] = vals[0]
            else:
                avg[k] = (
                    sum if k == "passed" or k.endswith("_beats_bound") else fmean
                )(vals)
        means.append(dict(task=t, model=m, n=len(block), **avg))
    write_csv(OUT / "fold_fits.csv", list(data.values()))
    write_csv(OUT / "fold_means.csv", means)
    write_csv(OUT / "fold_contrasts.csv", table)
    print(len(table), sum(abs(r["direction"]) for r in table))


if __name__ == "__main__":
    main()
