"""Fit unknown motion laws to the exact terminal readings seen by the sequence models."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

import curves as c
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import curves_fit as fit, mixing_fit
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

PILOT = "curves_identification"
FULL = PILOT + "_replication"
SEEDS = tuple(range(61101, 61133))
DIRECT = ("first", "moment", "filtered")
FITTED = ("low", "cold", "warm", "smooth", "select")
HEADS = (*DIRECT, *FITTED, *("soft_" + m for m in FITTED))


def bank(folder, meta, panel, seed):
    task = "curves_" + panel
    cfg = meta["config"]
    record = None
    for model in cfg["models"]:
        key = f"{task}/{seed}/{model}"
        trial = read_record(folder / "trials" / key / "attempt-001/record.json")
        if record is None:
            record = trial
        require(
            trial["data"] == record["data"]
            and trial["study"] == meta["identity"]
            and trial["key"] == key
            and trial["attempt"] == 1,
            "Training bank mismatch",
        )
    data = open_bank(folder, record["data"])
    ref = TASKS[task].batches(
        seed, cfg["eval_size"], cfg["training"]["steps"] * cfg["training"]["batch_size"]
    )
    require(data.keys() == ref.keys(), "Missing condition")
    for split in ref:
        for a, b in zip(data[split], ref[split], strict=True):
            np.testing.assert_array_equal(a.numpy(), b.numpy(), strict=True)
    return {k: (x.numpy(), y[:, -1, 0].double().numpy()) for k, (x, y) in data.items()}, {
        k: v["key"] for k, v in record["data"].items()
    }


def learners(x, y):
    tic = perf_counter()
    axes, first, losses = fit.moment(x, y, 7, True)
    yield "first", axes, first, None, dict(losses=losses), perf_counter() - tic
    tic = perf_counter()
    _, moment, _ = fit.moment(x, y, 7)
    yield "moment", axes, moment, None, {}, perf_counter() - tic
    tic = perf_counter()
    filtered = fit.smooth(moment)
    yield "filtered", axes, filtered, None, {}, perf_counter() - tic
    for method, start in zip(
        FITTED[:-1], (filtered[:, :, :3], moment * 0, moment, filtered), strict=True
    ):
        tic = perf_counter()
        table, cov, arrays = fit.estimate(x, y, axes, start, c.mixing.NOISE, 12)
        yield method, axes, table, cov, arrays, perf_counter() - tic
    tic = perf_counter()
    mask = fit.select(table, cov, len(x))
    table, cov, arrays = fit.estimate(x, y, axes, table, c.mixing.NOISE, 6, mask)
    yield "select", axes, table, cov, arrays, perf_counter() - tic


def field_errors(axes, table, system):
    a = 2 * np.pi * np.arange(2048) / 2048
    errors = []
    for derivative in (False, True):
        truth = np.stack([system.field(np.full(len(a), k), a, derivative).T for k in range(4)])
        pred = table @ fit.basis(a, table.shape[-1] // 2, derivative).T
        cost = np.where(
            (axes == system.axes)[:, None, None], (pred - truth) ** 2, pred**2 + truth**2
        )
        errors.append(float(np.sqrt(cost.sum(1).mean())))
    return dict(wrong=int((axes != system.axes).sum()), field=errors[0], tangent=errors[1])


def scores(pred, truth):
    error = pred - truth

    def diff(a):
        return np.diff(a.reshape(-1, 2), axis=1)

    return dict(
        rmse=float(np.sqrt(np.mean(error**2))),
        zero=float(np.sqrt(np.mean(truth**2))),
        response=float(1 - np.mean(diff(error) ** 2) / np.mean(diff(truth) ** 2)),
    )


def assess(data, tag, axes, table, cov):
    arrays, rows = {}, []
    for k in c.SPLITS:
        x, y = data[k]

        def predict(b):
            return (
                dict(point=fit.rollout(x, axes, b))
                if cov is None
                else fit.forecast(x, axes, b, cov)
            )

        tic = perf_counter()
        direct = predict(table)
        elapsed = perf_counter() - tic
        extended = predict(table.astype(np.longdouble))
        for mode, v in extended.items():
            pred = v.astype(float)
            require(np.isfinite(pred).all() and np.isfinite(direct[mode]).all(), "Nonfinite output")
            arrays[k + "_" + mode] = pred
            arrays[k + "_" + mode + "_double"] = direct[mode]
            if mode == "variance":
                continue
            head = ("" if mode == "point" else "soft_") + tag["method"]
            rows.append(
                tag
                | dict(
                    split=k,
                    head=head,
                    eval_s=elapsed,
                    max_gap=float(abs(pred - direct[mode]).max()),
                )
                | scores(pred, y)
            )
    return rows, arrays


def run(folder, meta, seed, name, worker, replay):
    archive = Archive(f"{name}/{seed}", replay)
    estimates, rows, keys = [], [], {}
    for panel in c.PANELS:
        data, keys[panel] = bank(folder, meta, panel, seed)
        x, y = data["train"]
        system = c.system(seed, panel.split("_")[0])
        for method, axes, table, cov, arrays, elapsed in learners(x, y):
            tag = dict(seed=seed, panel=panel, method=method)
            train_pred = fit.rollout(x, axes, table)
            row = tag | dict(
                fit_s=elapsed,
                train_rmse=float(np.sqrt(np.mean((train_pred - y) ** 2))),
                coefficients=table.size if cov is None else len(arrays["active"]),
                evaluations=len(arrays.get("trace", [])),
                accepted=len(arrays.get("accepted", [])),
            )
            estimates.append(row | field_errors(axes, table, system))
            records, forecasts = assess(data, tag, axes, table, cov)
            rows.extend(records)
            if cov is not None:
                arrays["cov"] = cov
            archive.save(
                panel + "_" + method,
                axes=axes,
                table=table,
                train_pred=train_pred,
                **arrays,
                **forecasts,
            )
        print(seed, panel, len(rows), flush=True)
    require(len(rows) == len(c.PANELS) * len(c.SPLITS) * len(HEADS), "Missing scores")
    sources = [Path(m.__file__) for m in (c, c.mixing, fit, mixing_fit)]
    sources.extend(
        [
            Path(__file__),
            OUT / name / f"environment_{worker}.json",
            OUT / folder.name / "plan.json",
            ROOT / f"notes/{PILOT}.md",
        ]
    )
    if name == FULL:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(
        dict(estimates=estimates, scores=rows),
        sources,
        study=meta["identity"],
        seed=seed,
        keys=keys,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else FULL
    folder = LOCAL / ("curves_pilot" if pilot else "curves_replication")
    meta = read_manifest(folder)
    require(meta == json.loads((OUT / folder.name / "plan.json").read_text()), "Plan mismatch")
    worker = args.worker or 0
    seeds = (61092,) if pilot else SEEDS[worker::4]
    if not args.replay:
        (OUT / name).mkdir(exist_ok=True)
        with (OUT / name / f"environment_{worker}.json").open("x") as f:
            json.dump(
                environment("cpu")
                | dict(
                    seeds=seeds, scipy=scipy.__version__, precision=np.finfo(np.longdouble).nmant
                ),
                f,
                indent=2,
            )
    with c.installed():
        for s in seeds:
            run(folder, meta, s, name, worker, args.replay)
