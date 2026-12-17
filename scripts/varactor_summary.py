"""Evaluate the device decisions from an anonymous catalog, retaining every choice."""

import argparse
import csv
from itertools import product
import json

import numpy as np
import torch

from harness.plan import digest
from harness.storage import require
from scripts.charge_controls import controls
from scripts.charge_export import NAME
from scripts.charge_measure import check, limits
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.stick_mechanism import means
from scripts.sweep_summary import OUT
from scripts.varactor import CONDITIONS, COUNT, PANEL, SUPPORT, TARGET, TIMES, features
from scripts.varactor_export import SUPPORT_HASH, sources
from study.run import file_hash

BASE = OUT / "varactor"
GOALS = np.array([0.25, 0.5, 0.75, 0.9])
TARGET_HASH = "d253bedbb4996279d30e78c2515d50de7a104d557b84830eaf92633c0830e26d"


def probes(x, y):
    a = x.reshape(len(y), 2, len(TIMES), *x.shape[1:])
    return limits(
        np.moveaxis(a[:, :, PANEL], 0, 2).reshape(-1, *x.shape[1:]),
        y[:, :, PANEL].transpose(1, 2, 0).ravel(),
    )


def choose(y, pred, floors, qualified):
    n = len(y)
    require(
        y.shape == pred.shape == (n, 2, len(TIMES)) and np.isfinite(pred).all(),
        "Invalid response",
    )
    goals = np.stack([GOALS, 1 - GOALS])[:, :, None]
    risk = np.abs(y[:, :, None, :] - goals)
    predicted = np.abs(pred[:, :, None, :] - goals)
    choice = predicted.argmin(-1)
    oracle = risk.argmin(-1)
    err = np.take_along_axis(risk, choice[..., None], -1)[..., 0]
    best = risk.min(-1)
    require(np.all(err >= best), "Impossible optimum")
    diff = pred.astype(float) - y
    reverse = np.diff(pred.astype(float)) * np.array([1, -1])[:, None] < -1e-5
    res = dict(qualified=int(qualified))
    for suffix, select in [("", slice(None)), ("_up", 0), ("_down", 1)]:
        for k, v in [
            ("excess", err - best),
            ("absolute", err),
            ("optimal", best),
            ("within", err <= 0.025),
            ("agree", choice == oracle),
            ("mae", np.abs(diff)),
            ("reversed", reverse),
        ]:
            res[k + suffix] = float(np.mean(v[:, select]))
        res["rmse" + suffix] = float(np.mean(diff[:, select] ** 2) ** 0.5)
    for key, floor in zip(("single", "bank"), floors, strict=True):
        _, a = check(
            pred[:, :, PANEL].transpose(1, 2, 0).ravel(),
            y[:, :, PANEL].transpose(1, 2, 0).ravel(),
            floor,
            qualified,
        )
        for name, b in zip(
            ("up", "down", "both", "any"), [a[0], a[1], a.all(0), a.any(0)], strict=True
        ):
            res[key + "_" + name] = int(b.sum())
    return res, choice.astype(np.uint8)


def panel(record):
    if record:
        BASE.mkdir(exist_ok=True)
        source = OUT / "private" / "varactor_export" / "varactor"
        for ext in (".json", ".npy"):
            file = BASE / ("responses" + ext)
            if not file.exists():
                with file.open("xb") as f:
                    f.write(source.with_suffix(ext).read_bytes())
            require(
                file_hash(file) == file_hash(source.with_suffix(ext)),
                "Different response curves",
            )
    meta = json.loads((OUT / NAME / "plan.json").read_text())
    cfg = meta["config"]
    block = meta.pop("identity")
    info = json.loads((BASE / "responses.json").read_text())
    file = BASE / "responses.npy"
    require(
        block == digest(meta) == info["study"]
        and info["file"] == file_hash(file)
        and info["support"] == SUPPORT_HASH
        and info["sources"] == sources()
        and digest(info["rows"]) == info["keys"]
        and len(info["seconds"]) == len(cfg["seeds"])
        and min(info["seconds"]) > 0,
        "Unregistered responses",
    )
    data = np.load(file, allow_pickle=False)
    require(
        data.dtype == np.float32
        and data.shape == (len(info["rows"]), len(CONDITIONS), COUNT, 2, len(TIMES)),
        "Invalid panel",
    )
    trials = dict(rows(OUT / NAME / "report/trials.csv"))
    for (t, s, m), v, entry in zip(
        product(cfg["tasks"], cfg["seeds"], cfg["models"]),
        data,
        info["rows"],
        strict=True,
    ):
        r = trials.pop((t, m, s))
        require(
            [f"{t}/{s}/{m}", r["trial"]] == entry
            and r["status"] == "ok"
            and r["attempt"] == "1",
            "Invalid trial",
        )
        yield m, s, r["id_ok"] == "True", v
    require(not trials, "Missing curves")


def references(x):
    # All candidate pulse widths use the same calibration and identification rule.
    table = {}
    for block in x:
        for name, v in controls(torch.from_numpy(block)):
            table.setdefault(name, []).append(v.reshape(-1, 2, len(TIMES)))
    with (OUT / NAME / "controls.csv").open() as f:
        labels = {a["model"]: int(a["passed"]) for a in csv.DictReader(f)}
    require(
        table.keys() == labels.keys() and len(table) == 8, "Calibration gate missing"
    )
    for name, parts in table.items():
        yield name, -1, labels[name], np.stack(parts)


def analyze(record):
    require(
        file_hash(SUPPORT) == SUPPORT_HASH and file_hash(TARGET) == TARGET_HASH,
        "Changed data",
    )
    y = np.load(TARGET, allow_pickle=False)
    x = [features(a) for a in np.load(SUPPORT, allow_pickle=False)]
    floor = probes(x[0], y)
    require(
        np.array_equal(probes(x[1], y), floor), "Different precision changed true curve"
    )
    decisions = []
    summary = []
    for source, fits in [("neural", panel(record)), ("reference", references(x))]:
        for model, seed, gate, curves in fits:
            for condition, pred in zip(CONDITIONS, curves, strict=True):
                result, choice = choose(y, pred, floor, gate)
                summary.append(
                    dict(source=source, model=model, seed=seed, calibration=condition)
                    | result
                )
                decisions.append(choice)
    write_csv(BASE / "fits.csv", summary)
    write_csv(BASE / "means.csv", means(summary, ["source", "model", "calibration"]))
    f = BASE / "choices.npy"
    if record and not f.exists():
        with f.open("xb") as g:
            np.save(g, np.stack(decisions), allow_pickle=False)
    np.testing.assert_array_equal(
        np.load(f, allow_pickle=False), np.stack(decisions), strict=True
    )
    print(len(summary), np.stack(decisions).shape, file_hash(f))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--record", action="store_true")
    analyze(a.parse_args().record)
