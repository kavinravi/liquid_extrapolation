"""Retain rejected simulator matches and separately check smaller gain perturbations."""

import argparse
import csv
import json
from pathlib import Path

import torch

from harness.storage import open_bank, read_record
from resonance import law, simulate
from scripts.compare import write_csv
from scripts.rounding import certify
from scripts.rounding_twins import challenge, digest
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def try_smaller(x, y, params, delta):
    d, g, eta = params
    certify(x, y, params)
    while abs(delta) > 2.0**-52:
        delta /= 2
        new = d, g + delta, eta
        simulated = simulate(torch.from_numpy(x).double(), *new).float().numpy()
        row = dict(
            alternate=g + delta,
            delta=delta,
            matched=digest(simulated) == digest(y),
            certified=False,
            sha256=digest(simulated),
        )
        if row["matched"]:
            try:
                row.update(certify(x, y, new))
                row["certified"] = True
            except ArithmeticError as failure:
                row["failure"] = str(failure)
        yield row
        if row["certified"]:
            break


def run(name):
    configure()
    root = ROOT / "results/local" / name
    twins = root.parent / (name + "_twins")
    m = json.loads((twins / "manifest.json").read_text())
    table = twins / "scores.csv"
    if file_hash(table) != m["files"]["scores.csv"]:
        raise ValueError("Original table changed")
    folder = ROOT / "results/sweeps" / (name + "_recheck")
    folder.mkdir(parents=True, exist_ok=False)
    attempts, paths = [], []
    with table.open() as f:
        records = list(csv.DictReader(f))
    for r in records:
        if r["matched"] != "True" or r["certified"] == "True":
            continue
        seed = int(r["seed"])
        record = root / f"trials/kick_nonlinear/{seed}/gru/attempt-001/record.json"
        if file_hash(record) != m["training_records"][str(seed)]:
            raise ValueError("Different parent record")
        spec = read_record(record)["data"]["train"]
        x, y = [t.numpy() for t in open_bank(root, {"train": spec})["train"]]
        if digest(x) != r["train_x"] or digest(y) != r["train_y"]:
            raise ValueError("Different training pair")
        if not r.get("original_values"):
            attempts.append(dict(seed=seed, failure="Original law was not certified"))
            continue
        params = law(seed, True)
        for trial in try_smaller(x, y, params, float(r["delta"])):
            attempts.append(dict(seed=seed, **trial))
            if not trial["certified"]:
                continue
            d, _, eta = params
            cmd, q, sim = challenge(params, (d, trial["alternate"], eta))
            attempts[-1].update(
                half_gap=abs(float(q[0, -1]) - float(q[1, -1])) / 2,
                sim_half_gap=abs(float(sim[0, -1]) - float(sim[1, -1])) / 2,
            )
            for i, (u, mode, t) in enumerate(cmd):
                paths.append(
                    dict(
                        seed=seed,
                        index=i,
                        pulse=u.item(),
                        mode=int(mode),
                        duration=t.item(),
                        q_a=q[0, i].item(),
                        q_b=q[1, i].item(),
                        sim_a=sim[0, i].item(),
                        sim_b=sim[1, i].item(),
                    )
                )
    if attempts:
        write_csv(folder / "attempts.csv", attempts)
    if paths:
        write_csv(folder / "paths.csv", paths)
    sources = [
        Path(__file__),
        ROOT / "scripts/rounding.py",
        ROOT / "scripts/rounding_twins.py",
        ROOT / "notes/recheck_rounding.md",
    ]
    write_json(
        folder / "manifest.json",
        dict(
            study=m["study"],
            original=m["files"]["scores.csv"],
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={p.name: file_hash(p) for p in folder.glob("*.csv")},
        ),
    )
    print(attempts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["resonance_replication", "driven_replication"])
    run(parser.parse_args().study)
