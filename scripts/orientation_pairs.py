"""Which interventions recovered ID, and which originally working fits broke?"""

import csv
import json

import torch

from displacements import installed
from harness import TASKS
from harness.plan import digest
from harness.runner import initialize
from harness.storage import read_record, require
from keyed import SIZE
from scripts.compare import write_csv
from scripts.sweep_audit import record
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def table(path):
    with path.open() as f:
        return {
            (int(r["seed"]), r["model"]): r for r in csv.DictReader(f) if r["task"] == "pulses_line"
        }


def equal(a, b):
    require(a["files"]["weights.pt"] == b["files"]["weights.pt"], "Different fitted weights")
    require(a["files"]["predictions.npz"] == b["files"]["predictions.npz"], "Different forecasts")


@torch.no_grad()
def run():
    configure()
    plans = {}
    scores = {}
    sources = {
        p: file_hash(ROOT / p) for p in ("scripts/orientation_pairs.py", "notes/orientation.md")
    }
    for name in ["orientation", "displacement_replication"]:
        plans[name] = json.loads((OUT / name / "plan.json").read_text())
        for ext in ("scores", "precision"):
            path = OUT / (name + "_" + ext) / "scores.csv"
            sources[str(path.relative_to(ROOT))] = file_hash(path)
            scores[name, ext] = table(path)
    cfg, old = [p["config"] for p in plans.values()]
    for field in ("training", "seeds", "case_seed", "eval_size", "eval_batch"):
        require(cfg[field] == old[field], "Unmatched training or evaluation")
    probe = torch.zeros(2, SIZE + 1, 2)
    probe[:, -1, 0] = torch.tensor([0.5, -0.5])
    probe[:, -1, 1] = 4 / 3
    records, banks, rows = {}, {}, []
    for seed in cfg["seeds"]:
        for model, spec in cfg["models"].items():
            if not model.startswith("centered_"):
                continue
            require(old["models"][model] == spec, "Different controls")
            task = TASKS["pulses_line"]
            net = initialize(task, spec, cfg["training"]["width"], seed, "cpu")
            a, b = net.net(probe)[:, -1, 0]
            base = None
            for policy in ("centered", "flip", "zero", "skip", "ml2"):
                remote = policy == "ml2"
                arm = model if remote else model.replace("centered_", policy + "_")
                name = "displacement_replication" if remote else "orientation"
                r, p = [scores[name, k][seed, arm] for k in ("scores", "precision")]
                key = f"pulses_line/{seed}/{arm}"
                group = key.rsplit("/", 1)[0]
                if not remote:
                    path = record(name, key)
                    run = read_record(path)
                    require(run["trial"] == r["trial"] and run["attempt"] == 1, "Unexpected run")
                    records[name + "/" + key] = file_hash(path)
                    require(banks.setdefault(group, run["data"]) == run["data"], "Changed bank")
                    if policy == "centered":
                        base = run
                    if policy == "flip" and a >= b:
                        equal(base, run)
                require(
                    r["trial"]
                    == p["trial"]
                    == digest([plans[name]["identity"], key, banks[group]]),
                    "Score or input mismatch",
                )
                require(r["id_ok"] == p["id_ok"], "Different ID")
                if policy == "zero":
                    require(float(p["gradient"]) == float(p["initial_slope"]) == 0, "Not zero")
                rows.append(
                    dict(
                        seed=seed,
                        layer=model.removeprefix("centered_"),
                        policy=policy,
                        probe_gap=float(a - b),
                        **{
                            k: r[k]
                            for k in (
                                "trial",
                                "id_ok",
                                "read_correct",
                                "id",
                                "third_short",
                                "third",
                                "third_long",
                                "zero_third",
                            )
                        },
                        **{
                            k: p[k] for k in ("target", "gradient", "initial_slope", "fitted_slope")
                        },
                    )
                )
    assert len(rows) == 480 and len(records) == 384 and len(banks) == 16
    dest = OUT / "orientation_pairs"
    dest.mkdir()
    write_json(dest / "paired_banks.json", dict(banks=banks, records=records))
    write_csv(dest / "scores.csv", rows)
    write_json(
        dest / "manifest.json",
        dict(
            studies={k: p["identity"] for k, p in plans.items()},
            sources=sources,
            files={p.name: file_hash(p) for p in dest.iterdir()},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
