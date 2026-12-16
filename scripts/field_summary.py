"""Verify trajectory and return forecasts on the magnetic pilot and waveform groups."""

import argparse
import csv
from collections import Counter
import math

import numpy as np

from flux import NAMES
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.flux_summary import PRIVATE, FIELDS, checks, detail, outcomes
from scripts.held_summary import read, save
from scripts.sweep_audit import OUT, load
from study.run import file_hash

GROUPS = "99d3597f3e127f383c366324e275fc8993eeff71d05405a7d7d1c715f2646367"


def weights(labels):
    """Drop excluded rows. Average rows per group and groups per material."""
    count = Counter(k for k in labels if k is not None)
    require(count, "Empty group panel")
    return np.array([0 if k is None else 1 / (len(count) * count[k]) for k in labels])


def separate(material):
    if material == "3C92":
        return None
    path = OUT / "flux_groups.csv"
    require(file_hash(path) == GROUPS, "Unmatched waveform groups")
    with path.open() as f:
        panel = [r for r in csv.DictReader(f) if r["material"] == material]
    idx = [int(r["row"]) for r in panel]
    require(sorted(set(idx)) == idx, "Unexpected sequence order")
    return tuple(
        weights(
            [
                int(r["group"]) if int(r["separate"]) else None
                for r in panel
                if int(r["loop"]) >= k
            ]
        )
        for k in (0, 1)
    )


def group_errors(pair, mse, p, y):
    a, b = pair
    require(
        a.shape == mse.shape and b.shape == p.shape == y.shape and (mse >= 0).all(),
        "Unmatched panel weights",
    )
    return dict(
        separate_rmse=math.sqrt(a @ mse),
        separate_terminal=math.sqrt(b @ ((p - y) ** 2)),
        separate_wrong=float(b @ ((1 - np.sign(p) * np.sign(y)) / 2)),
    )


def raw_rows(name, cfg, scores, archive, control):
    path = OUT / name
    ids = dict(rows(path / "report/trials.csv"))
    f = checks(PRIVATE / archive / name, cfg, load(path / "plan.json")["identity"], ids)
    hashes = {r["task"]: r["sha256"] for r in load(OUT / (control + ".json"))["trials"]}
    with np.load(f, allow_pickle=False) as saved:
        for t in cfg["tasks"]:
            pair = separate(NAMES[t][1])
            source = PRIVATE / (t + "_controls.npz")
            require(file_hash(source) == hashes[t], "Invalid reference labels")
            with np.load(source, allow_pickle=False) as a:
                truth, direction, _ = outcomes(a["loop_input"], a["loop_target"])
            values = {
                k.removeprefix(t + "_"): saved[k]
                for k in saved
                if k.startswith(t + "_")
            }
            for i, s in enumerate(cfg["seeds"]):
                for j, m in enumerate(cfg["models"]):
                    d = detail(values, i, j, truth, direction, scores[t, m, s])
                    if pair:
                        d.update(
                            group_errors(
                                pair,
                                values["coarse_mse"][i, j],
                                values["loop"][i, j].astype(float),
                                truth,
                            )
                        )
                    yield dict(task=t, model=m, seed=s, **d)


def summarize(name, compact, archive, control):
    cfg, scores = read(name, FIELDS)
    with (OUT / (control + ".csv")).open() as f:
        scales = {r["task"]: float(r["scale"]) for r in csv.DictReader(f)}
    target = OUT / name / "decisions.csv"
    if not compact:
        write_csv(target, list(raw_rows(name, cfg, scores, archive, control)))
    records = dict(rows(target))
    require(records.keys() == scores.keys(), "Incomplete decisions")
    for key, r in scores.items():
        s = scales[key[0]]
        d = {
            k: float(v)
            for k, v in records[key].items()
            if k not in ("task", "model", "seed")
        }
        require(
            0 < s < math.inf
            and all(0 <= v < math.inf for v in d.values())
            and d["sign_error"] == r["loop_wrong"]
            and r["passed"] == int(r["id_rmse"] < 0.5 * r["id_zero"])
            and d["agree"] + d["oppose"] <= d["events"]
            and math.isclose(d["balanced"], (d["with_error"] + d["against_error"]) / 2)
            and all(d[k + "_drift"] <= d[k + "_max"] for k in ("loop", "coarse")),
            "Invalid decision scores",
        )
        r.update(d)
        for field in (
            "id_rmse",
            "coarse_rmse",
            "coarse_linear_rmse",
            "coarse_measured_rmse",
            "coarse_short_rmse",
            "loop_terminal",
            "loop_mae",
            "coarse_drift",
            "loop_drift",
            "separate_rmse",
            "separate_terminal",
        ):
            if field in r:
                r[field + "_am"] = r[field] * s
    save(name, cfg, scores)
    print(
        name,
        len(scores),
        "verified,",
        sum(r["passed"] for r in scores.values()),
        "qualified",
    )
    return cfg, scores


def pilot(compact):
    cfg, scores = summarize(
        "flux_field", compact, "flux_field_export", "flux_pilot_controls"
    )
    require(
        cfg["tasks"] == ["flux_dense_3c92", "flux_fast_3c92"]
        and cfg["seeds"] == list(range(131167, 131171))
        and len(cfg["models"]) == 32
        and cfg["training"]["learning_rate"] == 0.003
        and all(v["events"] == 74 and v["params"] == 21856 for v in scores.values()),
        "Invalid development grid",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    pilot(parser.parse_args().compact)
