"""Fit the same scalar estimator on matched sets of reordered controls."""

import csv
import json
import time
import traceback

import numpy as np
import scipy

from harness.storage import require
from passive import predict, recover
from pulses import Piecewise
from pulses.systems import H
from reversals import FIELDS, POLICIES, arrange, labels, observations, query
from scripts.compare import write_csv
from scripts.edge_check import test_case
from scripts.exposure_scores import rms
from scripts.hidden_band import sparse
from scripts.passive_scores import inputs
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash, utc, write_json

DEST = ROOT / "results/local/rearrangement"
GRIDS = (128, 1024)
TESTS = ("id", "four", "persistent")


def flux_matrix(speed, n):
    dt = np.full(len(speed), 1.0 / n)
    dt[0] = 4
    return sparse(dt * speed, 1).multiply((1 / dt)[:, None]).tocsr()


def forecast(fit, n):
    cell = Piecewise(fit["field"] / 2)
    r, avg = cell.step(np.array([-0.5]), np.array([4.0]))
    t = np.arange(1, 4 * n + 1) / n
    _, holds = cell.step(np.full_like(t, 1 + r[0]), t)
    return 1 + fit["gain"] * np.r_[-1 - 2 * avg[0], 1 - 2 * n * np.diff(t * holds, prepend=0)]


def trials(u, y, bank, law, targets, raw):
    start = time.perf_counter()
    fit = recover(u, y, H)
    raw.update(fit)
    err = abs(fit["field"] - FIELDS[law](fit["grid"]))
    scores = dict(
        fit_seconds=time.perf_counter() - start,
        gain=fit["gain"],
        field=err.max(),
        left=fit["support"][0],
        right=fit["support"][1],
    )
    for split, (x, target) in bank.items():
        prediction = raw["prediction_" + split] = predict(fit, x)
        scores[split] = rms(prediction - target)
        if split == "id":
            scores["id_ok"] = scores[split] < rms(target) / 2
    for n, target in targets.items():
        tag = str(n)
        speed = raw["speed_" + tag] = forecast(fit, n)
        error = flux_matrix(speed, n) - flux_matrix(target, n)
        sq = raw["squared_" + tag] = np.asarray(error.multiply(error).sum(1)).ravel()
        scores["tracer_" + tag] = np.sqrt(sq.mean())
        gap = abs((speed - target)[1 : 1 + n // 8].mean())
        if "first" in scores:
            require(abs(gap - scores["first"]) < 1e-9, "Changing aggregate on the query")
        scores["first"] = gap
    return scores


def evaluation(law, bank):
    examples = {}
    for split in TESTS:
        x, y = (v.numpy() for v in bank[split])
        if law == "edge":
            target = observations(x[..., [0, 0, 1]], law)
        else:
            target = y[..., 0]
        examples[split] = (x, target)
    targets = {n: query(law, n) for n in GRIDS}
    if law in ("linear", "edge"):
        for n, truth in targets.items():
            _, data = test_case(n)
            ref = "baseline_speed" if law == "linear" else "altered_speed"
            np.testing.assert_allclose(data[ref], truth, rtol=0, atol=1e-9)
    return examples, targets


def run():
    configure()
    env = environment("cpu") | dict(precision="float64", scipy=scipy.__version__)
    dest = DEST
    raw = dest / "raw"
    raw.mkdir(parents=True)
    upstream = OUT / "exposure_banks/scores.csv"
    with upstream.open() as f:
        keys = {(r["task"], int(r["seed"]), r["split"]): r["key"] for r in csv.DictReader(f)}
    seeds = sorted({v[1] for v in keys})
    require(len(seeds) == 16, "Expected 16 input banks")
    rows, test = [], {}
    for seed in seeds:
        base = None
        for law in FIELDS:
            task = "exposure_" + ("linear" if law == "edge" else law)
            bank, u, y, hashes = inputs(False, task, seed)
            for split, sha in hashes.items():
                require(keys[task, seed, split] == sha, "Mismatched source bank")
            if law not in test:
                examples, targets = test[law] = evaluation(law, bank)
                np.savez_compressed(
                    raw / f"{law}.npz",
                    **{f"speed_{n}": v for n, v in targets.items()},
                    **{
                        s + tag: a
                        for s, pair in examples.items()
                        for tag, a in zip(("_x", "_y"), pair, strict=True)
                    },
                )
            if base is None:
                base = u
            np.testing.assert_array_equal(base, u)
            for count in (1024, len(u)):
                for policy in POLICIES:
                    key = f"{seed}-{count}-{policy}"
                    x = arrange(u[:count], policy, seed)
                    if law == "linear":
                        np.savez_compressed(raw / f"commands-{key}.npz", u=x)
                    changed = x != u[:count]
                    active = changed.any(axis=1)
                    target = y[:count].copy()
                    if active.any():
                        target[active] = labels(x[active], law)
                    np.testing.assert_array_equal(target[~active], y[:count][~active])
                    row = dict(
                        seed=seed,
                        histories=count,
                        law=law,
                        policy=policy,
                        replaced=int(changed.sum()),
                        altered=int(active.sum()),
                        source=hashes["train"],
                    )
                    record = dict(y=target)
                    try:
                        scores = trials(x, target, test[law][0], law, test[law][1], record)
                        row.update(status="ok", **scores)
                    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                        row.update(status="failed", failure=repr(exc))
                        record["exception"] = traceback.format_exc()
                    np.savez_compressed(raw / f"{law}-{key}.npz", **record)
                    rows.append(row)
                    print(
                        law,
                        key,
                        row["status"],
                        row.get("tracer_1024", row.get("failure")),
                        flush=True,
                    )
        write_csv(dest / "scores.csv", rows)
    require(len(rows) == 960, "Missing scores")
    paths = [
        "notes/rearrangement_protocol.md",
        "reversals/__init__.py",
        "scripts/rearrangement.py",
        "scripts/edge_check.py",
        "scripts/hidden_band.py",
        "scripts/passive_scores.py",
        "scripts/exposure_scores.py",
        "scripts/clock_witness.py",
        "volume/__init__.py",
        "pulses/__init__.py",
        "pulses/systems.py",
        "passive/__init__.py",
        "results/sweeps/edge_check/manifest.json",
        "results/sweeps/exposure_banks/scores.csv",
    ]
    write_json(
        dest / "manifest.json",
        dict(
            environment=env,
            ended=utc(),
            study=json.loads((upstream.parent / "manifest.json").read_text())["study"],
            sources={p: file_hash(ROOT / p) for p in paths},
            files={
                str(p.relative_to(dest)): file_hash(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file()
            },
        ),
    )
    print(len(rows), "fits,", sum(r["status"] != "ok" for r in rows), "failed")


if __name__ == "__main__":
    run()
