"""Measure the cost of the same closed-loop evaluator at one, two and three subdivisions."""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.evaluation import refined
from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from src.evaluate import rollout
from src.pilot import ROOT, sync
from study.run import configure, file_hash, resource_check, write_json

ARMS = ("swiglu", "gru", "affine", "two_stage", "liquid", "low_rank")


@torch.inference_mode()
def response(model, x, n):
    return rollout(model, x if n == 1 else refined(x, n), 1)


def measure(model, inputs, n, device):
    x = inputs.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    results = []
    saved = None
    for _ in range(9):
        sync(device)
        start = time.perf_counter()
        y = response(model, x, n)
        sync(device)
        results.append((time.perf_counter() - start) * 1000)
        if saved is None:
            saved = y
        else:
            require(torch.equal(y, saved), "Timing call changed prediction")
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return saved.cpu().numpy(), dict(
        ms=float(np.median(results[2:])),
        peak_bytes=peak,
        **{f"ms_{i}": v for i, v in enumerate(results)},
    )


def run(root, out, device):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Mismatched study code")
    trials = {r["key"]: r for r in records}
    jobs = [trials[f"switching/{s}/{name}"] for s in cfg["seeds"] for name in ARMS]
    item = jobs[0]["data"]["dt2"]
    x, y = open_bank(root, {"dt2": item})["dt2"]
    batch = min(cfg["eval_batch"], len(x))
    rng = random.Random(958069)
    rng.shuffle(jobs)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows = []
    for j, r in enumerate(jobs):
        require(
            r["status"] == "ok" and r["attempt"] == 1 and r["data"]["dt2"] == item,
            "Unexpected trial",
        )
        resource_check(device, root)
        _, seed, arm = r["key"].split("/")
        print(j + 1, r["key"], flush=True)
        path = root / "trials" / r["key"] / "attempt-001"
        model = build_model("switching", cfg["models"][arm], cfg["training"]["width"])
        model.load_state_dict(
            torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        )
        model.eval().to(device)
        outputs = {}
        with np.load(path / "predictions.npz") as evidence:
            for n in rng.sample([1, 2, 3], 3):
                p = np.concatenate(
                    [response(model, part.to(device), n).cpu().numpy() for part in x.split(batch)]
                )
                require(np.isfinite(p).all(), "Nonfinite trajectory")
                if n != 2:
                    np.testing.assert_array_equal(p, evidence["dt2_path" if n == 1 else "dt2_fine"])
                err = p[:, n - 1 :: n].astype(float) - y.numpy()
                outputs[f"grid{n}"] = p
                for size in rng.sample([1, batch], 2):
                    timed, stats = measure(model, x[:size], n, device)
                    delta = float(np.abs(timed - p[:size]).max())
                    if size == batch:
                        require(delta == 0, "Full-batch timing discrepancy")
                    else:
                        outputs[f"single{n}"] = timed
                    rows.append(
                        dict(
                            trial=r["trial"],
                            model=arm,
                            seed=seed,
                            folds=n,
                            batch=size,
                            rmse=np.sqrt(np.mean(err**2)),
                            check_max_abs=delta,
                            weights=r["files"]["weights.pt"],
                            **stats,
                        )
                    )
        np.savez_compressed(raw / f"{seed}-{arm}.npz", **outputs)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            device=device,
            batch=batch,
            data=item,
            sources={
                p: file_hash(ROOT / p) for p in ("scripts/rollout_cost.py", "notes/rollout_cost.md")
            },
            files={
                str(f.relative_to(out)): file_hash(f) for f in sorted(out.rglob("*")) if f.is_file()
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    run(args.root, args.out, args.device)
