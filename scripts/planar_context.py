"""Remove history, replace the correction by its training mean or remove it entirely."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import planar
from harness import TASKS
from harness.storage import read_record, require
from planar.models import CONTEXTS, Field
from readouts import SPLITS
from scripts import planar_recovery as recovery
from scripts.planar_contrasts import PARENT, SEEDS
from scripts.readout_deploy import score
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

VERSIONS = ("full", "held", "mean", "off")
NAME = "planar_context"
SIZE = 2048


def drift(net, samples):
    """Project velocity corrections with time as the measure on training tokens."""
    cmd = samples[..., 2]
    dt = samples[..., 4:].double()
    changes = (0.1 * net.controller.path(samples).tanh()).double()
    require(all((cmd == i).any() for i in range(2)), "Missing command")
    return torch.stack(
        [(changes[cmd == i] * dt[cmd == i]).sum(0) / dt[cmd == i].sum() for i in range(2)]
    ), changes


def collapse(net, delta):
    # Keep the physical parameters exactly as trained except for the two constant vectors.
    pure = Field(None, 32, "field").to(net.base).eval()
    pure.load_state_dict(
        {k: v for k, v in net.state_dict().items() if not k.startswith("controller.")}
    )
    pure.offset.add_(delta)
    return pure


def held(controller, x):
    """For each command evaluate its corrections under the counterfactual repeated command."""
    choices = []
    for i in range(2):
        u = x.clone()
        u[..., 2] = i
        choices.append(controller.path(u))
    return torch.where(x[..., 2:3] == 0, *choices)


def predict(net, pure, x):
    logits = net.controller.path(x)
    matched = held(net.controller, x)
    with patch.object(net.controller, "path", lambda _: logits):
        full = net.path(x)
    with patch.object(net.controller, "path", lambda _: matched):
        same = net.path(x)
    values = torch.cat((full, same, pure.path(x), net.path(x, correction=False)), -1)
    return values[:, -1], (0.1 * logits.tanh()), (0.1 * matched.tanh())


@torch.inference_mode()
def experiment(net, x, y, reference):
    mean, shifts = drift(net, torch.from_numpy(x["train"][:SIZE]))
    pure = collapse(net, mean)
    trace = dict(mean=mean.numpy(), training=shifts.numpy())
    forecasts = {v: {} for v in VERSIONS}
    for k in SPLITS[1:]:
        data = torch.from_numpy(x[k])
        groups = zip(*(predict(net, pure, part) for part in data.split(128)), strict=True)
        out, delta, fixed = (torch.cat(g).numpy() for g in groups)
        np.testing.assert_array_equal(out[:, 0], reference[k][:, -1, 0], strict=True)
        if k in ("id", "short", "long"):
            np.testing.assert_array_equal(delta, fixed, strict=True)
        trace.update({k: out, k + "_delta": delta, k + "_held": fixed})
        for v, vector in zip(VERSIONS, out.T, strict=True):
            forecasts[v][k] = vector.astype(float)
    rows = [dict(version=v, **score(p, y)) for v, p in forecasts.items()]
    return rows, trace


def run(seed, replay):
    pilot = seed == 54991
    parent = "planar_pilot" if pilot else PARENT
    name = NAME if pilot else NAME + "_replication"
    identity, keys, x, arrays = recovery.inputs(parent, seed)
    archive = Archive(name if pilot else f"{name}/{seed}", replay)
    rows, evidence = [], {}
    with planar.installed():
        for j, task in enumerate(keys):
            y = {k: v[:, j] for k, v in arrays.items()}
            for m in CONTEXTS:
                model = "context_" + m
                key = f"{task}/{seed}/{model}"
                root = LOCAL / parent / "trials" / key / "attempt-001"
                rec = read_record(root / "record.json")
                require(
                    rec["key"] == key
                    and rec["study"] == identity
                    and rec["status"] == "ok"
                    and {k: v["key"] for k, v in rec["data"].items()} == keys[task],
                    "Unpaired study",
                )
                evidence[key] = {k: file_hash(root / k) for k in ("weights.pt", "predictions.npz")}
                require(evidence[key].items() <= rec["files"].items(), "Changed weights or scores")
                net = Field(TASKS[task], 32, m).eval()
                net.load_state_dict(
                    torch.load(root / "weights.pt", weights_only=True, map_location="cpu")
                )
                with np.load(root / "predictions.npz") as ref:
                    results, trace = experiment(net, x, y, ref)
                require(results[0]["switch"] == rec["primary"], "Changed Switch RMSE")
                tag = dict(seed=seed, task=task, model=model, train_key=keys[task]["train"])
                rows.extend(tag | r for r in results)
                archive.save(task + "_" + model, **trace)
    paths = [
        Path(__file__),
        OUT / parent / "plan.json",
        ROOT / f"notes/{name}.md",
        ROOT / "planar/models.py",
        ROOT / "readouts/models.py",
        ROOT / "scripts/planar_recovery.py",
        ROOT / "scripts/readout_deploy.py",
    ]
    if not pilot:
        paths.append(ROOT / "notes/planar_context.md")
    archive.finish(dict(scores=rows), paths, seed=seed, study=identity, keys=keys, models=evidence)
    print(seed, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in (54991,) if args.worker is None else SEEDS[args.worker :: 2]:
        run(seed, args.replay)
