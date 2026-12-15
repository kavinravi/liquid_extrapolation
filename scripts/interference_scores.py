"""Measure state dependence of mixed-rate controllers and compare their training histories."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from interference import installed, parameters, simulate
from interference.models import motion
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

NAMES = ("state", "power", "local")


def rms(x):
    return np.sqrt(np.mean(x.astype(float) ** 2))


def reference(bank, params):
    beta, bend = params
    truth = dict(beta=beta, bend=bend)
    x = bank["train"][0].numpy()
    _, features, _ = simulate(x, params)
    require((features[:, :-1] == 0).all(), "Unexpected early rate dependence")
    truth["design"] = features[:, -1]
    for k, (x, y) in bank.items():
        if k == "train":
            continue
        expected, features, path = simulate(x.numpy(), params)
        np.testing.assert_array_equal(y[..., 0].numpy(), expected.astype(np.float32))
        np.testing.assert_allclose((abs(path) ** 2).sum(-1), 2.0, rtol=0, atol=1.0e-11)
        truth[k] = expected
        if k in ("id", "small8", "large8", "large16", "cross", "wide"):
            truth[k + "_terms"] = features
            truth[k + "_null"] = simulate(x.numpy(), (np.zeros(3), 0))[0]
            truth[k + "_foil"] = simulate(x.numpy(), (beta * [-1, 1, 1], bend))[0]
    return truth


def fingerprint(trial, state):
    trace = np.load(trial / "training.npy", allow_pickle=False)
    loss = sha256()
    for field in ("lr", "token_loss", "grad_norm", "overflow"):
        loss.update(trace[field].tobytes())
    weights = sha256()
    for name, tensor in sorted(state.items()):
        weights.update(name.encode())
        weights.update(tensor.cpu().numpy().tobytes())
    return dict(trace_sha=loss.hexdigest(), weights_sha=weights.hexdigest())


@torch.no_grad()
def measure(net, bank, truth, pred):
    beta = truth["beta"]
    row = dict(zip(("true_" + v for v in NAMES), beta, strict=True))
    row.update(bend=truth["bend"], rank=np.linalg.matrix_rank(truth["design"], tol=1.0e-10))
    arrays = {}
    for k, (x, y) in bank.items():
        if k == "train":
            continue
        target = y[:, -1, 0].double().numpy()
        value = pred[k][:, -1, 0].astype(float)
        row[k + "_zero"] = rms(target)
        row[k + "_terminal"] = rms(value - target)
        if k + "_null" not in truth:
            continue
        goal = truth[k][:, -1]
        foil = truth[k + "_foil"][:, -1]
        null = truth[k + "_null"][:, -1]
        row[k + "_baseline"] = rms(goal - null)
        row[k + "_ambiguity"] = 0.5 * rms(goal - foil)
        row[k + "_two_signs"] = np.hypot(rms(value - goal), rms(value - foil)) / np.sqrt(2)
        np.testing.assert_allclose(
            row[k + "_two_signs"] ** 2,
            row[k + "_ambiguity"] ** 2 + rms(value - (goal + foil) / 2) ** 2,
            atol=1.0e-14,
            rtol=1.0e-13,
        )
        if net.kind.startswith("plain_"):
            continue
        rates = net.rates(x.double()).contiguous()
        out = motion(x.double(), rates)[..., 0].numpy()
        row[k + "_double_gap"] = np.max(abs(out - pred[k][..., 0]))
        arrays[k + "_rates"] = rates.numpy()
        arrays[k + "_double"] = out
        for i, name in enumerate(NAMES):
            v = rates[:, -1, i].numpy()
            row[k + "_mean_" + name] = float(v.mean())
            row[k + "_error_" + name] = rms(v - beta[i])
        terms = truth[k + "_terms"]
        estimated = (terms * rates.numpy()).sum(-1)
        expected = (terms / (1 + truth["bend"] * terms**2)) @ beta
        row[k + "_rate_rmse"] = rms(estimated - expected)
        remove = rates.clone()
        remove[..., 0] = 0
        ablated = motion(x.double(), remove)[..., 0].numpy()
        arrays[k + "_ablated"] = ablated
        row[k + "_ablated"] = rms(ablated[:, -1] - goal)
        row[k + "_double"] = rms(out[:, -1] - goal)
    return row, arrays


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(source_hashes(cfg) == meta["sources"], "Changed training sources")
        require(records and all(r["status"] == "ok" for r in records), "Incomplete fits")
        raw = out / "raw"
        raw.mkdir(parents=True)
        rows = []
        prior = None
        for r in records:
            task, seed, model = r["key"].split("/")
            if (task, seed) != prior:
                prior = (task, seed)
                data = r["data"]
                bank = open_bank(root, data)
                truth = reference(bank, parameters(task.split("_")[1], int(seed)))
                np.savez_compressed(raw / f"{task}-{seed}.npz", **truth)
                print(task, seed, flush=True)
            require(r["data"] == data, "Unpaired bank")
            trial = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            net = initialize(
                TASKS[task], cfg["models"][model], cfg["training"]["width"], int(seed), "cpu"
            )
            state = torch.load(trial / "weights.pt", map_location="cpu", weights_only=True)
            net.load_state_dict(state)
            with np.load(trial / "predictions.npz", allow_pickle=False) as pred:
                score, arrays = measure(net.eval().double(), bank, truth, pred)
            require(abs(score["large8_terminal"] - r["primary"]) < 1.0e-12, "Mismatched primary")
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    model=model,
                    trial=r["trial"],
                    attempt=r["attempt"],
                    id_ok=r["id_ok"],
                    **fingerprint(trial, state),
                    **score,
                )
            )
            if arrays:
                np.savez_compressed(raw / (r["trial"] + ".npz"), **arrays)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/interference_scores.py",
                    "interference/__init__.py",
                    "interference/models.py",
                )
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(rows), "fits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
