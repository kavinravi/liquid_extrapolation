"""Alter command histories inside fitted Transformers while preserving every pure input."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import planar
import readouts
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from readouts.models import Sequence
from scripts import planar_contrasts as pc, readout_contrasts as rc
from scripts.readout_deploy import score
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

METHODS = ("base", "last", "output", "hidden", "route", "cell", "residual", "increment")
SETS = {
    "readout": (readouts, 50991, rc.SEEDS, tuple(m for m in rc.LARGE if m != "standalone")),
    "planar": (planar, 54991, pc.SEEDS, tuple(m for m in pc.LARGE if m != "standalone")),
}


def join(a, b, pick):
    """Select held values or add the changes along the observed command sequence."""
    last = torch.where(pick, b, a)
    # Add the offset at each change of command. This form telescopes exactly on pure words.
    changes = (pick[:, :-1].int() - pick[:, 1:].int()) * (b[:, :-1] - a[:, :-1])
    return last, torch.cat((last[:, :1], last[:, 1:] + changes.cumsum(1)), 1)


def inspect(net, x, replace=None):
    """Record the second residual and cell outputs at the existing module boundaries."""
    z, h = [], []

    def record(m, args):
        z.append(args[0])
        if replace is not None:
            return (replace,)

    def capture(m, args, out):
        h.append(out[0] if isinstance(out, tuple) else out)

    with (
        net.net.norm.register_forward_pre_hook(record),
        net.net.cell.register_forward_hook(capture),
    ):
        y = net.path(x)
    require(len(z) == len(h) == 1 and y.shape == (*x.shape[:2], 1), "Unknown model layout")
    return z[0], h[0], y


@torch.inference_mode()
def route(net, x):
    held = []
    for j in (0, 1):
        a = x.clone()
        a[..., 2] = j
        held.append(inspect(net, a))
    pick = x[..., 2:3] == 1
    (za, ha, ya), (zb, hb, yb) = held
    last, joined = join(za, zb, pick)
    _, pre = join(za + ha, zb + hb, pick)
    final, output = join(ya, yb, pick)
    z, h, y = inspect(net, x)
    _, selected, cell = inspect(net, x, last)
    head = net.net.head
    values = (
        y,
        final,
        output,
        head(pre),
        head(last + selected),
        cell,
        head(last + h),
        head(joined + selected),
    )
    return {k: v[:, -1, 0] for k, v in zip(METHODS, values, strict=True)}


def predictions(net, bank, source):
    out = {k: {} for k in METHODS}
    trace = {}
    for split, (x, _) in bank.items():
        if split == "train":
            continue
        batches = [route(net, part) for part in x.split(128)]
        for k in METHODS:
            v = torch.cat([p[k] for p in batches]).numpy()
            if k == "base" or split in ("id", "long", "short"):
                np.testing.assert_array_equal(v, source[split][:, -1, 0], strict=True)
            trace[split + "_" + k] = v
            out[k][split] = v.astype(float)
    return out, trace


def run(study, seed, replay):
    provider, pilot, _, models = SETS[study]
    parent = study + ("_pilot" if seed == pilot else "_replication")
    name = parent + "_routing"
    root = LOCAL / parent
    meta = read_manifest(root)
    cfg = meta["config"]
    plan = OUT / parent / "plan.json"
    require(
        meta == json.loads(plan.read_text())
        and seed in cfg["seeds"]
        and cfg["eval_batch"] == 128
        and cfg["training"]["width"] == 32,
        "Changed fitting plan",
    )
    arch = Archive(f"{name}/{seed}", replay)
    keys, evidence, scores = {}, {}, []
    with provider.installed():
        for task in cfg["tasks"]:
            for m in models:
                key = f"{task}/{seed}/{m}"
                path = root / "trials" / key / "attempt-001"
                rec = read_record(path / "record.json")
                require(
                    rec["study"] == meta["identity"]
                    and rec["key"] == key
                    and rec["status"] == "ok",
                    "Wrong trial",
                )
                if task not in keys:
                    bank = open_bank(root, rec["data"])
                    keys[task] = rec["data"]
                    targets = {
                        k: v[1][:, -1, 0].double().numpy() for k, v in bank.items() if k != "train"
                    }
                require(rec["data"] == keys[task], "Unpaired cases")
                evidence[key] = {k: file_hash(path / k) for k in ("weights.pt", "predictions.npz")}
                require(evidence[key].items() <= rec["files"].items(), "Changed model")
                net = Sequence(TASKS[task], 32, m).eval()
                net.load_state_dict(
                    torch.load(path / "weights.pt", weights_only=True, map_location="cpu")
                )
                with np.load(path / "predictions.npz") as source:
                    preds, trace = predictions(net, bank, source)
                arch.save(task + "_" + m, **trace)
                for version, p in preds.items():
                    row = score(p, targets)
                    require(
                        row["id_ok"] == rec["id_ok"]
                        and (version != "base" or row["switch"] == rec["primary"]),
                        "Qualification or replay changed",
                    )
                    scores.append(dict(task=task, seed=seed, model=m, method=version, **row))
    inputs = [
        Path(__file__),
        plan,
        ROOT / "scripts/readout_deploy.py",
        ROOT / "notes/readout_routing.md",
    ]
    if seed != pilot:
        inputs.append(ROOT / "notes/readout_routing_replication.md")
    arch.finish(
        dict(scores=scores), inputs, seed=seed, study=meta["identity"], models=evidence, keys=keys
    )
    print(parent, seed, len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=SETS)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    _, pilot, seeds, _ = SETS[args.study]
    for seed in (pilot,) if args.worker is None else seeds[args.worker :: 2]:
        run(args.study, seed, args.replay)
