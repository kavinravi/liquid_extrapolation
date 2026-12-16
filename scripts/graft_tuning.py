"""Choose each Transformer's optimizer from ID rollouts alone."""

import csv
import json
from statistics import fmean

from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_audit import study
from scripts.sweep_summary import OUT
from src.pilot import ROOT

RATES = {"low": 0.0006, "mid": 0.0015, "high": 0.003}


def choose(rows):
    require(len(rows) == 3 and {r["tier"] for r in rows} == RATES.keys(), "Incomplete search")
    eligible = [r for r in rows if r["qualified"] == 4]
    best = min(eligible, key=lambda r: (r["id_rmse"], RATES[r["tier"]]), default=None)
    for r in rows:
        r["selected"] = int(r is best)


def summarize():
    table = {}
    template = None
    for tier, rate in RATES.items():
        name = "graft_tune_" + tier
        folder = OUT / name
        info = study(folder)
        meta = json.loads((folder / "report/study.json").read_text())
        cfg = meta["config"]
        require(
            cfg == load_config(ROOT / "configs" / (name + ".json")) and info["max_abs"] == 0,
            "Different trial",
        )
        require(cfg["training"].pop("learning_rate") == rate, "Unexpected learning rate")
        if template is None:
            template = cfg
        require(
            cfg == template
            and len(cfg["seeds"]) == 4
            and len(cfg["models"]) == 24
            and cfg["tasks"] == ["switching"],
            "Different calibration bank",
        )
        with (folder / "report/trials.csv").open() as f:
            valid = {
                (r["model"], int(r["seed"])): r["status"] == "ok"
                and r["attempt"] == "1"
                and r["id_ok"] == "True"
                for r in csv.DictReader(f)
            }
        scores = {}
        with (folder / "report/metrics.csv").open() as f:
            for r in csv.DictReader(f):
                if (r["split"], r["metric"]) != ("id", "rollout"):
                    continue
                k = r["model"], int(r["seed"])
                v = float(r["value"])
                require(
                    r["study_id"] == info["id"]
                    and k in valid
                    and k not in scores
                    and 0 <= v < float("inf"),
                    "Bad ID score",
                )
                scores[k] = v
        for model in cfg["models"]:
            keys = [(model, seed) for seed in cfg["seeds"]]
            values = [scores[k] for k in keys if k in scores]
            qualified = sum(valid[k] and k in scores for k in keys)
            table.setdefault(model, []).append(
                dict(
                    model=model,
                    tier=tier,
                    rate=rate,
                    study=info["id"],
                    qualified=qualified,
                    id_rmse=fmean(values) if len(values) == 4 else None,
                    **{f"id_{s}": scores.get((model, s)) for s in cfg["seeds"]},
                )
            )
    for rows in table.values():
        choose(rows)
        yield from rows


if __name__ == "__main__":
    rows = list(summarize())
    write_csv(OUT / "graft_tuning.csv", rows)
    for r in rows:
        if r["selected"]:
            print(r["model"], r["tier"], r["id_rmse"])
