"""Verify paired data and fits, then measure the gap no single predictor can remove."""

import argparse
import json
from pathlib import Path

import numpy as np

import orbits
from harness import TASKS
from harness.plan import source_hashes
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def decompose(a, b, u, v):
    """a,b are physical targets. u,v are predictions on the same initial states and times."""
    require(a.shape == b.shape == u.shape == v.shape and a.shape[-1] == 2, "Unpaired displacements")
    gap, learned = (a - b) / 2, (u - v) / 2
    midpoint = np.mean(((u + v - a - b) / 2) ** 2)
    mismatch = np.mean((gap - learned) ** 2)
    mse = (np.mean((u - a) ** 2) + np.mean((v - b) ** 2)) / 2
    np.testing.assert_allclose(mse, midpoint + mismatch, rtol=1e-12, atol=1e-25)
    return dict(
        mse=mse,
        midpoint_mse=midpoint,
        mismatch_mse=mismatch,
        floor_if_shared=np.mean(gap**2),
        prediction_gap_mse=np.mean(learned**2),
        alignment=np.mean(gap * learned),
    )


def physical(x):
    return x[..., :2].astype(float) / orbits.SCALE


def verified(root, entry):
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        meta["identity"] == entry["id"] and source_hashes(cfg) == meta["sources"],
        "Unmatched source",
    )
    require(
        entry["replayed"] == entry["complete"] == entry["planned"] and entry["max_abs"] == 0,
        "Replays incomplete",
    )
    trials = {}
    for (task, model, s), row in rows(OUT / root.name / "report/trials.csv"):
        key = f"{task}/{s}/{model}"
        folder = root / "trials" / key / f"attempt-{int(row['attempt']):03d}"
        r = read_record(folder / "record.json")
        require(
            r["key"] == key
            and r["trial"] == row["trial"]
            and r["study"] == entry["id"]
            and r["status"] == "ok"
            and r["primary"] == float(row["primary"]),
            "Wrong parent",
        )
        for name in ("weights.pt", "predictions.npz"):
            require(r["files"][name] == file_hash(folder / name), "Changed fitted model or output")
        trials[task, s, model] = (r, folder)
    return cfg, trials


def systems(root, cfg, trials, s, twins):
    banks = {}
    for task in cfg["tasks"]:
        _, family, design = task.split("_")
        law, pars, order = orbits.system(s, family)
        data = [trials[task, s, m][0]["data"] for m in cfg["models"]]
        ids = data[0]
        require(all(v == ids for v in data), "Different banks within task")
        bank = open_bank(root, ids)
        if family in ("plus", "minus"):
            twins[design, family] = {k: bank[k] for k in orbits.SPLITS[1:]}
        regen = TASKS[task].batches(s, cfg["eval_size"], ids["train"]["shape"][0])
        for k in orbits.SPLITS:
            for actual, expected in zip(bank[k], regen[k], strict=True):
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())
            x = bank[k][0].numpy()
            view = x[..., :2] if k in ("train", "id") else x
            np.testing.assert_array_equal(view, banks.setdefault(k, view))
        yield dict(
            seed=s,
            task=task,
            family=family,
            design=design,
            shears=json.dumps(law.tolist(), separators=(",", ":")),
            offset=pars[0],
            beta=pars[1],
            gamma=pars[2],
            rate=pars[3],
            order=order,
            **{k: ids[k]["key"] for k in orbits.SPLITS},
        )


def compare(twins, trials, s, design, model):
    (plus, p), (minus, q) = [trials[f"orbits_{f}_{design}", s, model] for f in ("plus", "minus")]
    tags = dict(seed=s, design=design, model=model, plus=plus["trial"], minus=minus["trial"])
    shared = design == "half"
    for k in ("train", "id"):
        require((plus["data"][k] == minus["data"][k]) == shared, "Unexpected training equivalence")
    for name in ("weights.pt", "predictions.npz"):
        key = name.split(".")[0]
        tags["plus_" + key] = plus["files"][name]
        tags["minus_" + key] = minus["files"][name]
        if shared:
            require(plus["files"][name] == minus["files"][name], "A Half fit differs")
    bank1, bank2 = twins[design, "plus"], twins[design, "minus"]
    with np.load(p / "predictions.npz") as u, np.load(q / "predictions.npz") as v:
        for k in orbits.SPLITS[1:]:
            np.testing.assert_array_equal(bank1[k][0].numpy(), bank2[k][0].numpy())
            if shared:
                np.testing.assert_array_equal(u[k], v[k])
            values = decompose(
                physical(bank1[k][1].numpy()),
                physical(bank2[k][1].numpy()),
                physical(u[k]),
                physical(v[k]),
            )
            target = (plus["metrics"][k]["rmse"] ** 2 + minus["metrics"][k]["rmse"] ** 2) / 2
            np.testing.assert_allclose(values["mse"], target, rtol=1e-12, atol=1e-25)
            if shared:
                require(values["floor_if_shared"] == values["mismatch_mse"], "Wrong floor")
            yield tags | dict(split=k, shared=shared) | values


def run(name):
    configure()
    root = ROOT / "results/local" / name
    out = OUT / (name + "_scores")
    entry = index(OUT / name / "report")
    cfg, trials = verified(root, entry)
    rows, truth = [], []
    with orbits.installed():
        for s in cfg["seeds"]:
            twins = {}
            truth.extend(systems(root, cfg, trials, s, twins))
            for d in orbits.DESIGNS:
                if f"orbits_plus_{d}" in cfg["tasks"]:
                    for m in cfg["models"]:
                        rows.extend(compare(twins, trials, s, d, m))
            print(s, len(rows), flush=True)
    out.mkdir()
    paths = {"scores.csv": rows, "systems.csv": truth}
    for fn, records in paths.items():
        write_csv(out / fn, records)
    write_json(
        out / "manifest.json",
        dict(
            study=entry["id"],
            replay=file_hash(OUT / name / "replay.json"),
            sources={str(Path(__file__).relative_to(ROOT)): file_hash(Path(__file__))},
            files={k: file_hash(out / k) for k in paths},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("orbit_pilot", "orbit_integrators", "orbit_replication"))
    run(**vars(parser.parse_args()))
