"""Separate command rounding, motion arithmetic and CPU/device differences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from displacements import installed
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import LOOKUP, SIZE, commands
from scripts.compare import write_csv
from scripts.displacement_scores import read_matrix, rms
from src.pilot import ROOT
from study.run import configure, file_hash, token_loss, write_json


@torch.no_grad()
def slope(net, x):
    control = torch.from_numpy(commands(x.numpy()))
    a = net.net(control)[:, SIZE, 0].double()
    control[..., 0].neg_()
    b = net.net(control)[:, SIZE, 0].double()
    u = -control[:, SIZE, 0].double()
    return ((a - b) @ u / (2 * (u @ u))).item()


def gradient(net, train, size):
    net.train()
    x, y = (v[:size] for v in train)
    loss = token_loss(net(x), y)
    (grad,) = torch.autograd.grad(loss.mean(), net.score)
    direction = torch.eye(SIZE)[LOOKUP] - 1 / SIZE
    return loss.detach().numpy(), (grad * direction).sum().item()


@torch.no_grad()
def measure(net, bank, device, reference):
    weights = net.state_dict()
    small = sum(p.numel() for p in weights.values()) < 256
    info = dict(
        fitted_slope=slope(net, bank["id"][0]),
        logits=json.dumps(net.score.tolist()),
        parameters=json.dumps({k: v.tolist() for k, v in weights.items()}) if small else "",
    )
    raw = {}
    for split in ("third", "twelve"):
        x = bank[split][0]
        raw[split + "_A"] = device[split][:, -1, 0].astype(float)
        raw[split + "_B"] = net(x)[:, -1, 0].double().numpy()
        raw[split + "_commands"] = torch.cat((net.read(x), x[..., -1:]), -1).double().numpy()
    net.double()
    p = read_matrix(net)
    info.update(effective=json.dumps(p.tolist()), target=p[np.arange(SIZE), LOOKUP].mean())
    for split in ("third", "twelve"):
        x, y = bank[split]
        raw[split + "_C"] = net.net(torch.from_numpy(raw[split + "_commands"]))[:, -1, 0].numpy()
        raw[split + "_D"] = net(x.double())[:, -1, 0].numpy()
        goal = y[:, -1, 0].double().numpy()
        for case in "ABCD":
            info[split + "_" + case] = rms(raw[split + "_" + case] - goal)
        for pair in ("AD", "AB", "BC", "CD"):
            diff = abs(raw[split + "_" + pair[0]] - raw[split + "_" + pair[1]])
            info[split + "_rms_" + pair] = rms(diff)
            info[split + "_max_" + pair] = diff.max()
            info[split + "_large_" + pair] = int((diff > 0.1).sum())
        for k, j in [
            (split + "_A", split),
            (split + "_D", "cpu_" + split),
            (split + "_max_AD", "difference_" + split),
        ]:
            require(abs(info[k] - float(reference[j])) < 1e-12, "Mismatched prior evaluation")
    return info, raw


def run(root, out):
    configure()
    prior = root.with_name(root.name + "_scores")
    reference = prior / "scores.csv"
    details = json.loads((prior / "manifest.json").read_text())
    with reference.open() as f:
        scores = {r["trial"]: r for r in csv.DictReader(f)}
    with installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(
            source_hashes(cfg) == meta["sources"] and details["study"] == meta["identity"],
            "Different study",
        )
        require(
            file_hash(reference) == details["files"]["scores.csv"] and len(scores) == len(records),
            "Mismatched source scores",
        )
        raw = out / "raw"
        raw.mkdir(parents=True)
        rows = []
        digest = None
        for r in records:
            task, seed, model = r["key"].split("/")
            require(r["status"] == "ok", "Failed fit")
            if r["data"] != digest:
                digest = r["data"]
                bank = open_bank(root, digest)
                print(task, seed, flush=True)
            trial = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            net = initialize(
                TASKS[task], cfg["models"][model], cfg["training"]["width"], int(seed), "cpu"
            )
            loss, derivative = gradient(net, bank["train"], cfg["training"]["batch_size"])
            saved = np.load(trial / "training.npy", allow_pickle=False, mmap_mode="r")[0][
                "token_loss"
            ]
            gap = abs(loss - saved).max()
            np.testing.assert_allclose(loss, saved, atol=1e-4, rtol=2e-5)
            first = slope(net.eval(), bank["id"][0])
            net.load_state_dict(
                torch.load(trial / "weights.pt", map_location="cpu", weights_only=True)
            )
            with np.load(trial / "predictions.npz", allow_pickle=False) as pred:
                info, arr = measure(net, bank, pred, scores[r["trial"]])
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    model=model,
                    trial=r["trial"],
                    id_ok=r["id_ok"],
                    initial_slope=first,
                    gradient=derivative,
                    loss_gap=gap,
                    **info,
                )
            )
            np.savez_compressed(raw / (r["trial"] + ".npz"), first_loss=loss, **arr)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            displacement_scores=file_hash(reference),
            sources={
                s: file_hash(ROOT / s)
                for s in [
                    "scripts/displacement_precision.py",
                    "scripts/displacement_scores.py",
                    "notes/displacement_precision.md",
                ]
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(rows), "validated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
