"""Compare the fitted teacher with the bounded input and the exported affine predictor."""

import json
from pathlib import Path

import numpy as np

from aliasing import SHIFTS, installed
from harness.storage import open_bank
from scripts.alias_scores import compare, geometry, load_study
from scripts.compare import effect, holm, write_csv
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import file_hash, write_json


def paired(rows, models, seeds):
    table = {(r["model"], r["cohort"], r["seed"], r["shift"]): r for r in rows}
    if len(table) != len(rows) or len(set(models)) != 5 or len(set(seeds)) != 12:
        raise ValueError("Unexpected calibration inventory")
    tests = []
    for model in models:

        def score(arm, shift):
            return np.array([table[model, arm, s, shift]["joint"] for s in seeds])

        a, b = score("clip", "half"), score("maps", "half")
        qualified = sum(
            all(table[model, arm, s, "half"]["qualified"] for arm in ("clip", "maps"))
            for s in seeds
        )
        tests.append(
            dict(
                model=model,
                qualified=qualified,
                clipped=a.mean(),
                student=b.mean(),
                mild=(score("clip", "near") - score("maps", "near")).mean(),
                **effect(a - b),
            )
        )
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["qualified"] == 12
            and r["low"] > 0
            and r["mild"] >= 0
            and r["benefit"] >= 0.1 * r["clipped"]
            and r["p_holm"] < 0.05
        )
    return tests


def run():
    root, meta, records, previous = load_resumed("calibration")
    src, m, teachers = load_study("time_input")
    weights = json.loads((root.parent / "calibrated_weights/manifest.json").read_text())
    queries = root.parent / "clock_queries"
    previous = json.loads((queries / "manifest.json").read_text())
    if weights["study"] != m["identity"] or previous["studies"]["time_input"] != m["identity"]:
        raise ValueError("Different teachers")
    cfg = m["config"]
    scores, diagnostics = [], []
    for seed in cfg["seeds"]:
        flags, paths, truth = {}, {}, {}
        for task in cfg["tasks"]:
            world = task.split("_")[1]
            bank = open_bank(root, records[f"{task}/{seed}/clip_unit"]["data"])
            for shift in SHIFTS:
                truth[world, shift] = bank[f"{shift}_{world}"][1].numpy()
            for model in cfg["models"]:
                tag = f"{task}-{seed}-{model}"
                t = teachers[f"{task}/{seed}/{model}"]
                ref = src / "trials" / t["key"] / "attempt-001/predictions.npz"
                archive = f"raw/scaled-{tag}.npz"
                if file_hash(queries / archive) != previous["files"][archive]:
                    raise ValueError(f"Changed evidence {archive}")
                with np.load(ref) as original, np.load(queries / archive) as double:
                    for arm, h in (
                        ("clip", t["files"]["weights.pt"]),
                        ("maps", weights["files"][tag + ".pt"]),
                    ):
                        r = records[f"{task}/{seed}/{arm}_{model}"]
                        if (
                            h != meta["checkpoints"][r["key"]]
                            or r["updates"]
                            or r["data"] != {k: v for k, v in t["data"].items() if k != "train"}
                        ):
                            raise ValueError(f"Source mismatch for {r['key']}")
                        flags[model, arm] = (
                            flags.get((model, arm), True) and r["id_ok"] and t["id_ok"]
                        )
                        folder = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
                        with np.load(folder / "predictions.npz") as saved:
                            if arm == "clip":
                                for k in ("id", "id_path"):
                                    np.testing.assert_array_equal(original[k], saved[k])
                            for shift in SHIFTS:
                                v = saved[f"{shift}_low_path"]
                                np.testing.assert_array_equal(v, saved[f"{shift}_high_path"])
                                paths[world, model, arm, shift] = v
                                if arm == "maps":
                                    reference = double["self_" + shift]
                                    np.testing.assert_allclose(v, reference, rtol=1e-4, atol=2e-5)
                                    diagnostics.append(
                                        dict(
                                            task=task,
                                            seed=seed,
                                            model=model,
                                            shift=shift,
                                            max_abs=np.max(np.abs(v - reference)),
                                        )
                                    )
        for (model, arm), ok in flags.items():
            for shift in SHIFTS:
                v = geometry(
                    truth["low", shift],
                    truth["high", shift],
                    paths["low", model, arm, shift],
                    paths["high", model, arm, shift],
                )
                scores.append(
                    dict(cohort=arm, model=model, seed=seed, shift=shift, qualified=ok, **v)
                )
    summary, _ = compare(scores, primary="maps", family_size=5)
    tests = paired(scores, cfg["models"], cfg["seeds"])
    out = ROOT / "results/sweeps/calibration_scores"
    out.mkdir(exist_ok=False)
    for k, data in (
        ("scores", scores),
        ("summary", summary),
        ("contrasts", tests),
        ("precision", diagnostics),
    ):
        write_csv(out / (k + ".csv"), data)
    write_json(
        out / "manifest.json",
        dict(
            studies={"time_input": m["identity"], "calibration": meta["identity"]},
            interrupted=previous,
            files={p.name: file_hash(p) for p in out.glob("*.csv")},
            sources={
                str(p.relative_to(ROOT)): file_hash(p)
                for p in (
                    Path(__file__),
                    ROOT / "scripts/alias_scores.py",
                    ROOT / "scripts/resumed_study.py",
                )
            },
        ),
    )
    print(len(scores), "scores, max difference", max(r["max_abs"] for r in diagnostics))


if __name__ == "__main__":
    with installed():
        run()
