"""Reproduce long-program and four-position tests from the compact calibrated responses."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from capacitance import installed
from capacitance.clock import Clock
from capacitance.data import PROBES, capacitance, profile, rms
from capacitance.models import read
from harness import TASKS
from harness.plan import digest
from harness.storage import require
from scripts.charge_controls import controls
from scripts.charge_export import NAME, endpoints, with_table
from scripts.charge_measure import limits, scores
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import read as verified, save
from scripts.stick_mechanism import means
from scripts.sweep_summary import OUT
from study.run import file_hash

BASE = OUT / NAME
SPLITS = ("id", "double", "long", "history", "swap", "pulse", "ridge", "flat")
FIELDS = {
    (k, m): k if m == "rmse" else k + "_" + m
    for k in SPLITS
    for m in ("rmse", "last", "mae", "worst", "zero")
}
FIELDS.update({("pulse", m): "pulse_" + m for m in ("up", "down")})


def evidence(record, cfg):
    dest = BASE / "interventions"
    if record:
        src = OUT / "private" / (NAME + "_export") / NAME
        for ext in (".json", ".npy"):
            target = dest.with_suffix(ext)
            if not target.exists():
                with target.open("xb") as f:
                    f.write(src.with_suffix(ext).read_bytes())
            require(
                file_hash(target) == file_hash(src.with_suffix(ext)), "Changed archive"
            )
    meta = json.loads((BASE / "plan.json").read_text())
    study = meta.pop("identity")
    info = json.loads(dest.with_suffix(".json").read_text())
    y = dest.with_suffix(".npy")
    require(
        study == digest(meta) == info["study"]
        and meta["config"] == cfg
        and info["code"] == file_hash(Path(__file__).with_name("charge_export.py"))
        and info["file"] == file_hash(y)
        and digest(info["rows"]) == info["keys"]
        and len(info["seconds"]) == len(cfg["seeds"])
        and min(info["seconds"]) > 0,
        "Incorrect measurements",
    )
    panel = np.load(y, allow_pickle=False)
    require(
        panel.dtype == np.float32
        and panel.shape[1:] == (cfg["eval_size"], 16)
        and np.isfinite(panel).all(),
        "Invalid device panel",
    )
    ids = {k: r["trial"] for k, r in rows(BASE / "report/trials.csv")}
    data = iter(panel)
    for row, (t, s, m) in zip(
        info["rows"], product(cfg["tasks"], cfg["seeds"], cfg["models"]), strict=True
    ):
        require(
            row["key"] == f"{t}/{s}/{m}" and row["trial"] == ids[t, m, s], "Wrong model"
        )
        predictions = next(data)
        has = with_table(cfg["models"][m])
        require(
            (has and 0 <= row["drift"] < 2e-4) or (not has and row["drift"] is None),
            "Bad replay",
        )
        yield (
            (t, m, s),
            predictions[:, :8],
            predictions[:, 8:],
            next(data) if has else None,
        )
    require(next(data, None) is None, "Unused rows")


def targets(bank):
    x, y = bank["pulse"]
    t = y[:, -1, 0].numpy()
    floor = limits(x, t)
    return (endpoints(bank["long"][1], "long"), t), floor


def untrained(bank, truth, floor):
    refs = {}
    for k in SPLITS:
        x, y = bank[k]
        y = y[:, PROBES:, 0].numpy()
        for m, p in controls(x):
            r = refs.setdefault(m, dict(model=m))
            r[k] = rms(p - y)
            if k in ("long", "pulse"):
                r[k + "_pred"] = p.reshape(8, -1).T if k == "pulse" else p
    zero = rms(bank["id"][1][:, PROBES:].numpy().astype(float))
    for r in refs.values():
        r["passed"] = int(r["id"] < 0.5 * zero)
        r.update(
            scores(r.pop("long_pred"), r.pop("pulse_pred"), truth, floor, r["passed"])
        )
    return list(refs.values())


@torch.inference_mode()
def variants(bank, table, pulse):
    """The responses at time zero specify the complete affine readout."""
    c = torch.from_numpy(table).double()
    require((c > 0).all().item(), "Invalid time constant")
    intercept = pulse[:, 0].astype(float)
    gain = pulse[:, 4].astype(float) - intercept
    rules = dict(
        flow=[1],
        mean=[1],
        input=[1],
        blind=[1],
        flipped=[1],
        frozen=[1, 4, 16, 64, 256],
        smooth=[1, 16, 256],
    )
    for rule, steps in rules.items():
        for n in steps:
            flipped = rule == "flipped"
            motion = Clock(16, "flow" if flipped else rule, n).double()
            preds = []
            for k, count in (("long", 1), ("pulse", 8)):
                cmd = bank[k][0][:, PROBES:].double()
                clocks = (c.flip(1) if flipped else c).repeat(count, 1)[:, None]
                value = read(clocks, cmd, motion)[:, :, 0].numpy()
                h = value if count == 1 else value.reshape(8, -1).T
                preds.append(intercept[:, None] + gain[:, None] * h)
            yield rule, n, *preds


def diagnostic(p, table):
    exact = np.stack([capacitance(v, p) for v in (np.arange(16) + 0.5) / 16], 1)
    delta = np.log(table.astype(float) / exact)
    return dict(
        log_rmse=rms(delta),
        shape_rmse=rms(delta - delta.mean(axis=1, keepdims=True)),
        direction=float(
            ((exact[:, -1] - exact[:, 0]) * (table[:, -1] - table[:, 0]) > 0).mean()
        ),
    )


def analyze(record, cfg, trials):
    require(
        len(cfg["tasks"]) == 1 and cfg["case_seed"] is not None,
        "Expected shared test devices",
    )
    bank = TASKS[cfg["tasks"][0]].batches(
        0, cfg["eval_size"], case_seed=cfg["case_seed"]
    )
    truth, floor = targets(bank)
    p = profile(np.random.default_rng([165001, cfg["case_seed"]]), cfg["eval_size"])
    ds = [
        dict(
            device=j,
            ratio=max(z) / min(z),
            direction=int(z[-1] > z[0]),
            up=floor[0, 0, j],
            down=floor[0, 1, j],
            bank_up=floor[1, 0, j],
            bank_down=floor[1, 1, j],
        )
        for j, z in enumerate(p)
    ]
    fit = []
    seen = set()
    for key, y, t, table in evidence(record, cfg):
        r = trials[key]
        require(
            key not in seen
            and r["passed"] == (r["id"] < 0.5 * r["id_zero"])
            and r["swap_zero"] == r["long_zero"],
            "Incorrect trial",
        )
        seen.add(key)
        sc = scores(y, t, truth, floor, r["passed"])
        require(
            abs(r["long"] - sc["rmse"]) < 1.0e-10
            and abs(r["pulse_up"] - sc["up"]) < 1e-10
            and abs(r["pulse_down"] - sc["down"]) < 1e-10,
            "Archived scores disagree",
        )
        r.update({k: v for k, v in sc.items() if k not in ("rmse", "up", "down")})
        spec = cfg["models"][r["model"]].get("kwargs", {})
        rule = spec.get("rule")
        if rule in ("frozen", "smooth", "mean", "input") and spec.get("steps", 1) == 1:
            require(
                not sc["single_up"] and not sc["single_down"],
                "A single rate crossed its floor",
            )
        if rule == "parallel" and spec.get("physical"):
            require(not sc["bank_any"], "A positive mixture crossed its floor")
        if table is None:
            continue
        fidelity = diagnostic(p, table)
        for change, n, long, pulse in variants(bank, table, t):
            if change == "flow":
                np.testing.assert_allclose(long, y, rtol=0, atol=2.0e-4)
                np.testing.assert_allclose(pulse, t, rtol=0, atol=2.0e-4)
            sc = scores(long, pulse, truth, floor, r["passed"])
            if change in ("frozen", "smooth", "mean", "input") and n == 1:
                require(
                    not sc["single_up"] and not sc["single_down"], "Frozen crossing"
                )
            fit.append(
                dict(
                    model=r["model"],
                    seed=r["seed"],
                    rule=change,
                    steps=n,
                    passed=r["passed"],
                )
                | fidelity
                | sc
            )
    require(seen == trials.keys(), "Missing trials")
    write_csv(BASE / "bounds.csv", ds)
    write_csv(BASE / "controls.csv", untrained(bank, truth, floor))
    write_csv(BASE / "rule_fits.csv", fit)
    write_csv(BASE / "rule_means.csv", means(fit, ["model", "rule", "steps"]))
    print(len(seen), "fits", len(fit), "interventions including the original")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    cfg, trials = verified(NAME, FIELDS)
    with installed():
        analyze(args.record, cfg, trials)
    for r in save(NAME, cfg, trials):
        print(
            r["model"],
            *(round(r[k], 5) for k in ("id", "long", "single_both", "bank_any")),
        )
