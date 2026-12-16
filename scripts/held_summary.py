"""Paired seed tables for controlled and recorded query-grid experiments."""

import csv
import json
import math
from statistics import fmean, geometric_mean

from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_audit import study, tasks
from scripts.sweep_summary import OUT, open_metrics
from src.pilot import ROOT

PLANT_GRIDS = ("id", "mild", "longer", "equal", "uneven")
ARRAY_GRIDS = ("id", "regular", "equal", "longer", "uneven", "logged")
DECISIONS = ("missed", "regret", "outside", "absolute", "span", "collisions")


def read(name, fields):
    root = OUT / name
    info = study(root)
    cfg = json.loads((root / "plan.json").read_text())["config"]
    with tasks(cfg["tasks"][0]):
        require(
            cfg == load_config(ROOT / f"configs/{name}.json"), "Unmatched experiment"
        )
    require(
        info["planned"] == info["attempts"] == info["complete"] == info["replayed"]
        and info["max_abs"] == 0,
        "Incomplete run",
    )
    trials = {}
    for key, r in rows(root / "report/trials.csv"):
        t, m, s = key
        require(r["attempt"] == "1" and r["status"] == "ok", "Unexpected repeat")
        if "checkpoint" in cfg["models"][m]:
            require(
                r["updates"] == r["tokens"] == r["labels"] == "0"
                and not float(r.get("train_s") or 0),
                "Unexpected checkpoint training",
            )
            r["train_s"] = "0"
        trials[key] = dict(
            task=t,
            model=m,
            seed=s,
            passed=int(r["id_ok"] == "True"),
            params=int(r["params"]),
            train_s=float(r["train_s"]),
            ms=float(r["ms"]),
        )
    with open_metrics(root / "report") as stream:
        for r in csv.DictReader(stream):
            key = r["task"], r["model"], int(r["seed"])
            k = fields.get((r["split"], r["metric"]))
            if k is None:
                continue
            value = float(r["value"])
            require(
                r["study_id"] == info["id"]
                and 0 <= value < math.inf
                and k not in trials[key],
                "Invalid score",
            )
            trials[key][k] = value
    for r in trials.values():
        require(all(k in r for k in fields.values()), "Missing score")
    return cfg, trials


def save(name, cfg, trials):
    means = []
    for t in cfg["tasks"]:
        for m in cfg["models"]:
            block = [trials[t, m, s] for s in cfg["seeds"]]
            means.append(
                dict(task=t, model=m, n=len(block))
                | {
                    k: (sum if k == "passed" else fmean)(r[k] for r in block)
                    for k in block[0]
                    if k not in ("task", "model", "seed")
                }
            )
    write_csv(OUT / name / "fits.csv", list(trials.values()))
    write_csv(OUT / name / "means.csv", means)
    return means


def plant(name):
    fields = {(k, "signal"): k for k in PLANT_GRIDS}
    fields.update({(k, "scale"): "scale_" + k for k in PLANT_GRIDS})
    fields["longer", "signal_one"] = "one"
    schedule = name.startswith("schedule_")
    if schedule:
        from scheduling import GRIDS

        for k in GRIDS:
            for m in DECISIONS:
                fields["choose_" + k, m] = f"{m}_{k}"
    cfg, results = read(name, fields)
    scales = {}
    for (t, _, s), r in results.items():
        for k in PLANT_GRIDS:
            b = r["scale_" + k]
            key = t.removesuffix("_visible").removesuffix("_hidden"), s, k
            require(b > 0 and scales.setdefault(key, b) == b, "Signals changed")
        for k in ("equal", "uneven"):
            require(
                math.isclose(r["scale_longer"], r["scale_" + k], rel_tol=2e-6),
                "Mismatched path",
            )
        r["margin"] = r["longer"] - r["id"]
        r["grid"] = r["uneven"] - r["equal"]
        r["ratio"] = r["longer"] / r["scale_longer"]
        if schedule:
            for k in GRIDS:
                key = (
                    t.removesuffix("_visible").removesuffix("_hidden"),
                    s,
                    "choice_" + k,
                )
                span = r["span_" + k]
                require(
                    span > 0 and scales.setdefault(key, span) == span,
                    "Choice set changed",
                )
                if k != "id":
                    require(
                        span == r["span_longer"],
                        "Decision targets differ under splitting",
                    )
            for m in ("missed", "outside", "regret"):
                require(
                    all(r[m + "_" + k] <= 1 for k in GRIDS), "Invalid decision loss"
                )
                r[m + "_margin"] = r[m + "_longer"] - r[m + "_id"]
                r[m + "_grid"] = r[m + "_uneven"] - r[m + "_equal"]
    save(name, cfg, results)
    return cfg, results


def calibrate():
    reference = None
    choices = []
    rates = []
    for tier, rate in (("low", 0.001), ("high", 0.003)):
        name = "array_cal_" + tier
        cfg, data = read(
            name,
            {("id", "event"): "id", ("id", "one"): "one", ("id", "rollout"): "rollout"},
        )
        require(
            cfg["training"].pop("learning_rate") == rate and len(data) == 160,
            "Changed grid",
        )
        if reference is None:
            reference = cfg
        require(cfg == reference, "Different calibration banks")
        save(name, cfg, data)
        gm = geometric_mean(r["id"] for r in data.values())
        rates.append(
            dict(rate=rate, pooled=gm, passed=sum(r["passed"] for r in data.values()))
        )
        choices.append((gm, rate))
    rate = min(choices)[1]
    for r in rates:
        r["selected"] = int(r["rate"] == rate)
    write_csv(OUT / "array_calibration.csv", rates)
    return rate


def curve():
    cfg, data = read(
        "response_cal",
        {
            ("id", "event"): "id",
            ("id", "rmse"): "full",
            ("id", "terminal"): "terminal",
            ("id", "zero"): "persist",
        },
    )
    require(
        len(data) == 576 and cfg["training"]["learning_rate"] == 0.003,
        "Wrong direct calibration",
    )
    require(
        all(r["passed"] == (r["full"] < 0.5 * r["persist"]) for r in data.values()),
        "Changed validation gate",
    )
    return save("response_cal", cfg, data)


if __name__ == "__main__":
    plant("plant_pilot")
    plant("schedule_pilot")
    plant("memory_pilot")
    print("Validation rate", calibrate())
    curve()
