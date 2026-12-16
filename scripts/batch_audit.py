"""Compare every evaluation row alone and in a batch, including free and refined rollouts."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from harness.evaluation import REFINEMENTS, inference, output, refined
from harness.plan import jobs, load_config, source_hashes
from harness.runner import initialize
from harness.storage import open_bank, read_manifest, read_record, require, verify_attempt
from harness.tasks import get_task, validate_bank
from scripts.sweep_audit import tasks
from src.evaluate import rollout
from src.pilot import environment
from study.run import configure, file_hash, write_json


def compare(net, task, x, size, free):
    def run(inputs):
        def forward(v):
            return output(net, v, task, dtype=x.dtype)

        return rollout(forward, inputs, task.observed) if free else forward(inputs.clone())

    a, b = [], []
    for start in range(0, len(x), size):
        stop = min(len(x), start + size)
        # A singleton tail still needs a partner, so include its preceding row.
        batch = x[min(start, stop - 2) : stop]
        a.append(run(batch)[start - stop :])
        b.extend(run(t) for t in x[start:stop].split(1))
    batch, solo = torch.cat(a), torch.cat(b)
    require(batch.isfinite().all() and solo.isfinite().all(), "Nonfinite batch comparison")
    delta = (batch - solo).abs()
    tol = 1e-9 if x.dtype == torch.float64 else 1e-4
    changed = (delta > tol * (1 + batch.abs())).any(-1)
    flips = torch.zeros_like(changed)
    if task.classification:
        flips = batch.argmax(-1) != solo.argmax(-1)
    return dict(
        batch=batch.numpy(),
        solo=solo.numpy(),
        changed=(changed | flips).numpy(),
        flips=flips.numpy(),
        maximum=float(delta.max()),
    )


def audit(model, task, bank, batch_size=128):
    """CPU diagnostic on copies. Return a compact split table and all paired outputs."""
    task = get_task(task)
    validate_bank(task, bank)
    require(type(batch_size) is int and batch_size >= 2, "Batch size must allow a partner")
    single = deepcopy(model).cpu().float()
    double = None
    table, raw = {}, {}
    for split, (x, _) in bank.items():
        if split == "train":
            continue
        require(len(x) >= 2, "Every split needs at least two rows")
        tests = [(split, x, False)]
        if task.observed:
            tests.append((split + "_path", x, True))
        if task.name == "switching" and split in REFINEMENTS:
            tests.append((split + "_fine", refined(x, REFINEMENTS[split]), True))
        for name, inputs, free in tests:
            require(name not in table, "Duplicate split")
            with inference(single):
                first = compare(single, task, inputs, batch_size, free)
            info = table[name] = dict(n=len(x), length=inputs.shape[1])
            flagged = first["changed"].any(axis=1)
            for bits in (32, 64):
                if bits == 32:
                    result = first
                elif flagged.any():
                    if double is None:
                        double = deepcopy(model).cpu().double()
                    with inference(double):
                        result = compare(double, task, inputs.double(), batch_size, free)
                else:
                    break
                bad = result["changed"].any(axis=1)
                info[str(bits)] = dict(
                    rows=int(bad.sum()),
                    positions=int(result["changed"].sum()),
                    flips=int(result["flips"].sum()),
                    maximum=result.pop("maximum"),
                )
                raw.update({f"{name}_{bits}_{k}": v for k, v in result.items()})
            info["failed_rows"] = int((flagged & bad).sum())
    return table, raw


def trial(root, config, key, out, attempt=1):
    configure()
    require(attempt >= 1, "Expected a positive attempt number")
    cfg = load_config(config)
    meta = read_manifest(root)
    require(
        cfg == meta["config"]
        and key in {k for k, *_ in jobs(cfg)}
        and meta["sources"] == source_hashes(cfg),
        "Use the original trusted configuration and code",
    )
    name, seed, arm = key.split("/")
    task = get_task(name)
    folder = root / "trials" / key / f"attempt-{attempt:03}"
    record = read_record(folder / "record.json")
    bank = open_bank(root, record["data"])
    verify_attempt(folder, meta, key, record, bank)
    require(
        record["attempt"] == attempt and "weights.pt" in record["files"], "Missing fitted weights"
    )
    spec = {k: v for k, v in cfg["models"][arm].items() if k != "checkpoint"}
    net = initialize(task, spec, cfg["training"]["width"], int(seed), "cpu")
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    size = max(2, cfg["eval_batch"])
    require(not out.exists(), "Choose a new audit destination")
    table, raw = audit(net, task, bank, size)
    out.mkdir(parents=True)
    path = out / "predictions.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **raw)
    count = sum(r["failed_rows"] for r in table.values())
    write_json(
        out / "audit.json",
        dict(
            key=key,
            attempt=attempt,
            study=meta["identity"],
            original=record["status"],
            record=file_hash(folder / "record.json"),
            predictions=file_hash(path),
            source=file_hash(Path(__file__)),
            hardware=environment("cpu"),
            batch_size=size,
            failed_split_rows=count,
            splits=table,
        ),
    )
    print(key, len(table), "splits,", count, "split rows above both tolerances")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("key", help="task/seed/model")
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tasks(args.key.split("/")[0]):
        raise SystemExit(int(bool(trial(**vars(args)))))
