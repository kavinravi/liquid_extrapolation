"""Endpoint errors, measurement support and frozen-command diagnostics on third displacements."""

import argparse
from pathlib import Path

import numpy as np
import torch

from displacements import coefficients, installed, simulate
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import LOOKUP, SIZE, WIDTH, commands
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def read_matrix(net):
    probe = torch.zeros(SIZE, SIZE * 2, WIDTH, dtype=torch.double)
    probe[:, :SIZE, :SIZE] = probe[:, SIZE:, :SIZE] = torch.eye(SIZE)
    probe[:, :SIZE, SIZE] = torch.eye(SIZE)
    probe[:, SIZE:, -2] = 1
    p = net.read(probe)[:, SIZE:, 0].numpy().T
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-14, rtol=0)
    return p


def replace_values(x, p):
    y = x.copy()
    keys = x[:, :SIZE, :SIZE]
    values = (keys.transpose(0, 2, 1) @ x[:, :SIZE, SIZE : SIZE + 1])[..., 0]
    values[:, LOOKUP] = values @ p.T
    y[:, :SIZE, SIZE] = (keys @ values[..., None])[..., 0]
    return y


def rms(x):
    return np.sqrt(np.mean(x**2))


def diagnose(net, bank, pred, params, training_max):
    p = read_matrix(net)
    identity = np.eye(SIZE)[LOOKUP]
    delta = np.linalg.norm(p * (1 - identity), axis=1) / np.linalg.norm(p, axis=1)
    row = dict(
        training_max=training_max,
        read_exact=int((p == identity).all(1).sum()),
        read_correct=int(
            ((p.argmax(1) == LOOKUP) & ((p == p.max(1, keepdims=True)).sum(1) == 1)).sum()
        ),
        delta_rms=rms(delta),
    )
    arrays = dict(weights=p, parameters=np.asarray(params))
    for name, (x, y) in bank.items():
        actual = pred[name][:, -1, 0].astype(float)
        goal = y[:, -1, 0].numpy().astype(float)
        row[name] = rms(actual - goal)
        row["zero_" + name] = rms(goal)
        if name not in ("one", "two", "third", "twelve"):
            continue
        truth, power = simulate(x.numpy().astype(float), params)
        np.testing.assert_array_equal(truth.astype(np.float32), y[..., 0].numpy())
        exceed = power.max(1) > training_max
        if name == "third":
            row["beyond"] = int(exceed.sum())
            for key, mask in (("outside", exceed), ("inside", ~exceed)):
                row[key] = rms((actual - goal)[mask]) if mask.any() else None
        test = x.double()
        corrected = net.net(torch.from_numpy(commands(test.numpy())))[..., 0].numpy()
        changed = replace_values(test.numpy(), p)
        np.testing.assert_allclose(
            commands(changed)[..., 0], net.read(test)[..., 0].numpy(), rtol=0, atol=1e-14
        )
        physics = simulate(changed, params)[0]
        native = net(test)[..., 0].numpy()
        for label, signal in (("true_read", corrected), ("true_motion", physics), ("cpu", native)):
            row[label + "_" + name] = rms(signal[:, -1] - goal)
            arrays[name + "_" + label] = signal
        arrays[name + "_power"] = power
        arrays[name + "_exceed"] = exceed
        arrays[name + "_truth"] = truth
        row["difference_" + name] = abs(native[:, -1] - actual).max()
    row["refinement"] = rms((pred["third_steps"][:, -1] - pred["third"][:, -1]).astype(float))
    return row, arrays


@torch.no_grad()
def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(source_hashes(cfg) == meta["sources"], "Changed training sources")
        require(all(r["status"] == "ok" for r in records), "Incomplete study")
        raw = out / "raw"
        raw.mkdir(parents=True)
        seen, rows = {}, []
        prior = None
        for r in records:
            task, seed, model = r["key"].split("/")
            if (task, seed) != prior:
                prior = task, seed
                digest = r["data"]
                bank = open_bank(root, digest)
                params = coefficients(task.removeprefix("pulses_"), int(seed))
                for split, (x, _) in bank.items():
                    key = (split, seed if split == "train" else None)
                    require(torch.equal(seen.setdefault(key, x), x), "Unpaired inputs")
                x, y = bank.pop("train")
                truth, power = simulate(x.numpy(), params)
                np.testing.assert_array_equal(truth.astype(np.float32), y[..., 0].numpy())
                maximum = power.max()
                np.savez_compressed(
                    raw / f"{task}-{seed}.npz", powers=power, parameters=np.asarray(params)
                )
                print(task, seed, flush=True)
            require(r["data"] == digest, "Unpaired fits")
            trial = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            net = initialize(
                TASKS[task], cfg["models"][model], cfg["training"]["width"], int(seed), "cpu"
            )
            net.load_state_dict(
                torch.load(trial / "weights.pt", map_location="cpu", weights_only=True)
            )
            with np.load(trial / "predictions.npz", allow_pickle=False) as pred:
                scores, arrays = diagnose(net.eval().double(), bank, pred, params, maximum)
            require(abs(scores["third"] - r["primary"]) < 1e-12, "Mismatched third endpoint")
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    model=model,
                    trial=r["trial"],
                    attempt=r["attempt"],
                    id_ok=r["id_ok"],
                    **scores,
                )
            )
            np.savez_compressed(raw / (r["trial"] + ".npz"), **arrays)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={
                p: file_hash(ROOT / p)
                for p in ("scripts/displacement_scores.py", "displacements/__init__.py")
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
