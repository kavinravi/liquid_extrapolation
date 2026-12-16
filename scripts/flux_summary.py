"""Check the magnetic pilot exports and report separate interpolation and return errors."""

import argparse
import csv
from hashlib import sha256
from itertools import product
import math
from pathlib import Path

import numpy as np

from flux import NAMES
from flux.data import META, ordinary, read
from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.flux_controls import CONTROLS
from scripts.flux_export import LOOPS
from scripts.held_summary import read as study_rows, save
from scripts.sweep_audit import OUT, load
from study.run import file_hash

PILOTS = ("flux_pilot_low", "flux_pilot_high")
TARGETS = ("id", "coarse", "coarse_linear", "coarse_measured", "coarse_short", *LOOPS)
METRICS = ("rmse", "zero", "terminal", "persistence", "mae", "wrong")
FIELDS = {(k, m): k + "_" + m for k, m in product(TARGETS, METRICS)}
PRIVATE = OUT / "private"


def outcomes(x, y):
    b, h = np.split(x[:, 0, :META].astype(float), 2, axis=1)
    direction = b[:, -1] - b[:, -5]
    end = x[:, -1, -3] - x[:, -2, -3]
    require(
        np.array_equal(x[:, -1, -3], b[:, -1])
        and (direction * end > 0).all()
        and (abs(direction) > 0.00049).all()
        and (
            np.maximum(abs(direction), abs(end))
            <= 1.101 * np.minimum(abs(direction), abs(end))
        ).all(),
        "Not matched returns",
    )
    goal = y[:, -1, 0].astype(float)
    fixed = dict(
        up=np.ones_like(goal),
        approach=direction,
        velocity=end - direction,
        field=h[:, -1],
        density=b[:, -1],
        previous=h[:, -1] - h[:, -5],
    )
    return goal, np.sign(direction), fixed


def errors(prediction, y, direction):
    require(
        prediction.shape == y.shape == direction.shape
        and np.isfinite(prediction).all(),
        "Invalid event forecast",
    )
    mistakes = (1 - np.sign(prediction) * np.sign(y)) / 2
    matches = np.sign(y) * direction
    agree, oppose = (mistakes[matches == k] for k in (1, -1))
    require(agree.size and oppose.size, "Missing direction class")
    return dict(
        events=len(y),
        agree=len(agree),
        oppose=len(oppose),
        sign_error=float(mistakes.mean()),
        with_error=float(agree.mean()),
        against_error=float(oppose.mean()),
        balanced=float((agree.mean() + oppose.mean()) / 2),
    )


def checks(folder, cfg, study, ids):
    meta = load(folder.with_suffix(".json"))
    f = folder.with_suffix(".npz")
    expected = {f"{t}/{s}/{m}": r["trial"] for (t, m, s), r in ids.items()}
    require(
        meta["source"] == file_hash(Path(__file__).with_name("flux_export.py"))
        and meta["study"] == study
        and meta["file"] == file_hash(f)
        and digest(expected) == meta["trials"]
        and meta["count"] == len(expected)
        and len(meta["schedules"]) == len(cfg["seeds"]) * len(cfg["tasks"]),
        "Wrong per-case export",
    )
    for task in cfg["tasks"]:
        band, material = NAMES[task]
        data = read(material, responses=False)
        for seed in cfg["seeds"]:
            n = cfg["training"]["steps"] * cfg["training"]["batch_size"]
            plan = ordinary(data, band, seed=seed, size=n)
            h = {k: sha256(v.tobytes()).hexdigest() for k, v in vars(plan).items()}
            require(h == meta["schedules"][f"{task}/{seed}"], "Training origins differ")
    return f


def detail(vals, i, j, truth, direction, score):
    result = {}
    for k in ("coarse", "loop"):
        mse = vals[k + "_mse"][i, j]
        require(
            math.isclose(np.sqrt(mse.mean()), score[k + "_rmse"], rel_tol=1e-10),
            "Wrong per-trace errors",
        )
        maximum, rms = vals[k + "_drift"][i, j]
        require(
            0 <= rms <= maximum and math.isfinite(maximum), "Invalid grid discrepancy"
        )
        result[k + "_max"] = float(maximum)
        result[k + "_drift"] = float(rms)
    for k in LOOPS:
        q = vals[k][i, j].astype(float)
        e = errors(q, truth, direction)
        require(
            math.isclose(
                np.sqrt(np.mean((q - truth) ** 2)),
                score[k + "_terminal"],
                rel_tol=1e-10,
            )
            and e["sign_error"] == score[k + "_wrong"],
            "Wrong return outcomes",
        )
        if k == "loop":
            result.update(e)
    return result


def from_raw(name, cfg, scores):
    path = OUT / name
    trials = dict(rows(path / "report/trials.csv"))
    receipt = load(path / "plan.json")
    f = checks(PRIVATE / "flux_pilot_export" / name, cfg, receipt["identity"], trials)
    records = []
    refs = []
    control = load(OUT / "flux_pilot_controls.json")
    with np.load(f, allow_pickle=False) as saved:
        for t in cfg["tasks"]:
            file = PRIVATE / (t + "_controls.npz")
            (entry,) = [item for item in control["trials"] if item["task"] == t]
            require(file_hash(file) == entry["sha256"], "Wrong control labels")
            with np.load(file, allow_pickle=False) as a:
                truth, direction, fixed = outcomes(a["loop_input"], a["loop_target"])
                for m, q in fixed.items():
                    for sign, label in ((1, ""), (-1, "reverse_")):
                        refs.append(
                            dict(
                                task=t,
                                rule=label + m,
                                **errors(q * sign, truth, direction),
                            )
                        )
                for m in CONTROLS:
                    refs.append(
                        dict(
                            task=t,
                            rule=m,
                            **errors(a["loop_" + m][:, -1], truth, direction),
                        )
                    )
            values = {
                k.removeprefix(t + "_"): saved[k]
                for k in saved
                if k.startswith(t + "_")
            }
            for i, s in enumerate(cfg["seeds"]):
                for j, m in enumerate(cfg["models"]):
                    d = detail(values, i, j, truth, direction, scores[t, m, s])
                    records.append(dict(task=t, model=m, seed=s, **d))
    return records, refs


def main(compact=False):
    with (OUT / "flux_pilot_controls.csv").open() as f:
        scale = {r["task"]: float(r["scale"]) for r in csv.DictReader(f)}
    prior = baseline = None
    for name, rate in zip(PILOTS, (0.001, 0.003), strict=True):
        cfg, scores = study_rows(name, FIELDS)
        require(
            cfg["tasks"] == ["flux_dense_3c92", "flux_fast_3c92"]
            and cfg["seeds"] == list(range(131167, 131171))
            and len(cfg["models"]) == 32
            and cfg["training"]["learning_rate"] == rate,
            "Wrong pilot",
        )
        if prior is not None:
            require(prior == cfg["models"], "Different models by rate")
        prior = cfg["models"]
        target = OUT / name / "decisions.csv"
        if not compact:
            data, refs = from_raw(name, cfg, scores)
            write_csv(target, data)
            require(
                baseline is None or baseline == refs, "Inconsistent reference outcomes"
            )
            baseline = refs
        detail_rows = dict(rows(target))
        require(detail_rows.keys() == scores.keys(), "Missing event scores")
        for key, r in scores.items():
            saved = detail_rows[key]
            require(
                int(saved["events"]) == 74
                and float(saved["sign_error"]) == r["loop_wrong"]
                and r["passed"] == int(r["id_rmse"] < 0.5 * r["id_zero"]),
                "Wrong outcomes",
            )
            r.update(
                {
                    k: float(v)
                    for k, v in saved.items()
                    if k not in ("task", "seed", "model")
                }
            )
            for metric in ("coarse_rmse", "id_rmse", "loop_terminal", "loop_mae"):
                r[metric + "_am"] = r[metric] * scale[key[0]]
            r["insert_effect"] = r["coarse_rmse"] - r["coarse_linear_rmse"]
            r["data_effect"] = r["coarse_linear_rmse"] - r["coarse_measured_rmse"]
            r["clock_effect"] = r["coarse_short_rmse"] - r["coarse_rmse"]
        save(name, cfg, scores)
        print(
            name,
            len(scores),
            "verified,",
            sum(r["passed"] for r in scores.values()),
            "passed",
        )
    if baseline is not None:
        write_csv(OUT / "flux_pilot_rules.csv", baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compact", action="store_true")
    main(p.parse_args().compact)
