"""Calibrated system forecasts. Compare retrieval and propagation at fixed fitted weights."""

import json
from copy import deepcopy

import numpy as np
import torch

from conditional import Basis, installed
from harness import TASKS
from harness.evaluation import predict
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import LOOKUP, SIZE, commands
from routing import Projected, sparsemax
from scripts.compare import write_csv
from scripts.conditional_reference import SPLITS, rms
from scripts.sweep_summary import OUT, index
from settings import D
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAME = "conditional_replication"
HOLDS = ("id", "mild", "joint", "third_mild", "third")


@torch.inference_mode()
def project(net):
    """Drop the c²-d² direction without changing either clean binary clock."""
    cell = net.attention.net
    require(isinstance(cell, Basis) and cell.kind == "quadratic", "Expected quadratic")
    for p in (cell.linear, cell.extra):
        p[0].add_(p[2], alpha=D**2)
        p[2].zero_()


def error(out, y):
    return rms(out[:, -1].astype(float) - y[:, -1].numpy())


@torch.inference_mode()
def propagation(net, bank, data, row, project_binary):
    cell = net.attention.net
    if not isinstance(cell, Basis) or cell.kind == "pooled":
        return
    net = deepcopy(net).double()
    cell = net.attention.net
    for split in HOLDS:
        x, y = bank[split]
        for rule in ("energy", "input", "scan", "four"):
            cell.rule = rule
            out = net(x.double()).numpy()
            data[rule + "_" + split] = out
            key = rule + "_" + split
            row[key] = error(out, y)
            if rule != "energy":
                gap = out - data["energy_" + split]
                row["gap_" + key] = rms(gap[:, -1])
                row["max_" + key] = abs(gap).max()
                if rule == "four" and not split.startswith("third"):
                    require(row["max_" + key] < 1e-10, "Four passes failed on at most four holds")
    if project_binary:
        cell.rule = "energy"
        project(net)
        for split in HOLDS:
            x, y = bank[split]
            key = "projected_" + split
            data[key] = net(x.double()).numpy()
            row[key] = error(data[key], y)
            row["gap_" + key] = rms((data[key] - data["energy_" + split])[:, -1])


@torch.inference_mode()
def retrieval(net, task, bank, batch, data, row):
    attention = net.attention
    score = attention.score.clone()
    prob = sparsemax(8 * score) if isinstance(attention, Projected) else (32 * score).softmax(-1)
    p = prob.numpy()
    data.update(score=score.numpy().copy(), prob=p)
    truth = p[np.arange(SIZE), LOOKUP]
    row.update(
        argmax=int((p.argmax(1) == LOOKUP).sum()),
        min_weight=truth.min(),
        mean_weight=truth.mean(),
        exact_keys=int((p == np.eye(SIZE)[LOOKUP]).all(1).sum()),
        weights=json.dumps(p.tolist()),
    )
    paired = {k: bank[k] for k in ("joint", "exact")}
    for k, (x, _) in paired.items():
        data["read_" + k] = attention.read(x)[:, -1, 0].numpy()
        data["correct_" + k] = commands(x.numpy())[:, -1, 0]
        row["read_error_" + k] = rms(data["read_" + k].astype(float) - data["correct_" + k])
    row["setting_error"] = rms(data["read_joint"].astype(float) - data["correct_exact"])
    try:
        attention.score.copy_(4 * torch.eye(SIZE)[torch.as_tensor(LOOKUP)])
        for k, out in predict(net, task, paired, "cpu", batch).items():
            x, y = paired[k]
            np.testing.assert_array_equal(attention.read(x)[:, -1, 0].numpy(), data["correct_" + k])
            data["forced_" + k] = out
            row["forced_" + k] = error(out, y)
    finally:
        attention.score.copy_(score)


def verify(bank, task, seed, cfg, references):
    other = TASKS[task].batches(seed, cfg["eval_size"])
    require(other.keys() == bank.keys(), "Changed bank")
    for k in bank:
        torch.testing.assert_close(bank[k], other[k], atol=0, rtol=0)
    name = f"{task}-{seed}.npz"
    path = ROOT / "results/local/conditional_reference/raw" / name
    require(file_hash(path) == references["files"]["raw/" + name], "Changed known-law targets")
    with np.load(path, allow_pickle=False) as f:
        for k in SPLITS:
            np.testing.assert_array_equal(f[k][0], bank[k][1][:, -1, 0].numpy())
        if "neutral" in bank:
            for i, k in enumerate(("joint", "neutral", "opposite")):
                np.testing.assert_array_equal(f["worlds"][i], bank[k][1][:, -1, 0].numpy())
                require(
                    torch.equal(bank["joint"][0], bank[k][0]), "Different counterfactual inputs"
                )


def run():
    configure()
    raw = ROOT / "results/local" / NAME
    base = OUT / NAME
    ref = OUT / "conditional_reference/manifest.json"
    references = json.loads(ref.read_text())
    meta, records = audit(raw)
    cfg = meta["config"]
    evidence = index(base / "report")
    require(
        meta["identity"] == evidence["id"]
        and evidence["replayed"] == evidence["complete"] == evidence["planned"] == 2304
        and evidence["max_abs"] == 0,
        "Unverified replication",
    )
    local = ROOT / "results/local/conditional_scores/raw"
    local.mkdir(parents=True)
    rows, files = [], {}
    previous = bank = None
    for r in records:
        task, s, arm = r["key"].split("/")
        seed = int(s)
        if previous != (task, seed):
            if previous is None or previous[0] != task:
                print(task, len(rows), flush=True)
            bank = open_bank(raw, {k: v for k, v in r["data"].items() if k != "train"})
            verify(bank, task, seed, cfg, references)
            previous = task, seed
        folder = raw / "trials" / r["key"] / f"attempt-{r['attempt']:03d}"
        row = dict(
            task=task,
            seed=seed,
            model=arm,
            trial=r["trial"],
            id_ok=r["id_ok"],
            attempt=r["attempt"],
        )
        with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
            for k, (_, y) in bank.items():
                row[k] = error(pred[k], y)
                row["zero_" + k] = rms(y[:, -1].numpy())
                row["bank_" + k] = r["data"][k]["key"]
            row["split_drift"] = rms(pred["split"][:, -1].astype(float) - pred["joint"][:, -1])
            if "neutral" in bank:
                for k in ("neutral", "opposite"):
                    np.testing.assert_array_equal(pred[k], pred["joint"])
        if not arm.startswith("raw_"):
            net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], seed, "cpu")
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            data = {}
            retrieval(net.eval(), TASKS[task], bank, cfg["eval_batch"], data, row)
            propagation(net, bank, data, row, arm == "quadratic")
            require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite intervention")
            path = local / (r["trial"] + ".npz")
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
            files["raw/" + path.name] = file_hash(path)
        rows.append(row)
    require(len(rows) == 2304 and len(files) == 2112, "Incomplete interventions")
    dest = OUT / "conditional_scores"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = (
        "scripts/conditional_reference.py",
        "notes/conditional_checks.md",
        "results/sweeps/conditional_reference/manifest.json",
    )
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(base / "replay.json"),
            source=file_hash(ROOT / "scripts/conditional_scores.py"),
            sources={k: file_hash(ROOT / k) for k in sources},
            files=files,
        ),
    )
    print(len(rows), "fits", len(files) - 1, "active retrievals")


if __name__ == "__main__":
    with installed():
        run()
