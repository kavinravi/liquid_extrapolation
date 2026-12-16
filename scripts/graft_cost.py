"""Check the severe-duration accuracy and cost of two updates per command on ML2."""

import argparse
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harness import build_model
from harness.plan import assignment, digest, source_hashes
from harness.replay import compare
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import cached_cost, rollout_cost
from scripts.compare import write_csv
from study.run import configure, file_hash, resource_check, write_json

ARMS = (*rollout_cost.ARMS, "two_stage_both")


def check(model, x, y, batch, ref, device, rng):
    outputs = {}
    rows = []
    for n in rng.sample([1, 2, 3], 3):

        def run(response):
            return np.concatenate(
                [response(model, u.to(device), n).cpu().numpy() for u in x.split(batch)]
            )

        p = outputs[f"cached{n}"] = run(cached_cost.response)
        if n == 2:
            target = outputs["full2"] = run(rollout_cost.response)
        else:
            target = ref["dt2_path" if n == 1 else "dt2_fine"]
        agreement = compare({"path": target}, {"path": p}, False)
        err = p[:, n - 1 :: n].astype(float) - y.numpy()
        for size in rng.sample([1, batch], 2):
            with patch.object(rollout_cost, "response", cached_cost.response):
                timed, stats = rollout_cost.measure(model, x[:size], n, device)
            diff = compare({"batch": p[:size]}, {"batch": timed}, False)
            if size == 1:
                outputs[f"single{n}"] = timed
            else:
                np.testing.assert_array_equal(timed, p[:size])
            rows.append(
                dict(
                    folds=n,
                    batch=size,
                    rmse=np.sqrt(np.mean(err**2)),
                    cache_error=agreement["max_abs"],
                    batch_error=diff["max_abs"],
                    **stats,
                )
            )
    return rows, outputs


def run(root, out, worker):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        source_hashes(cfg) == meta["sources"]
        and cfg["tasks"] == ["switching"]
        and len(cfg["seeds"]) == 24,
        "Wrong study",
    )
    jobs = [
        (s, m)
        for s in cfg["seeds"]
        if assignment("switching", s, 4) == worker
        for m in ARMS
    ]
    require(len(jobs) == 42, "Unexpected work")
    rng = random.Random(918420 + worker)
    rng.shuffle(jobs)
    folder = out / f"worker-{worker}"
    folder.mkdir(parents=True)
    all_rows = []
    for seed, model in jobs:
        resource_check("cuda", root)
        key = f"switching/{seed}/{model}"
        trial = root / "trials" / key / "attempt-001"
        r = read_record(trial / "record.json")
        require(r["trial"] == digest([meta["identity"], key, r["data"]]), "Trial mismatch")
        require(
            r["key"] == key
            and r["status"] == "ok"
            and r["attempt"] == 1
            and r["id_ok"],
            "Wrong fit",
        )
        for file in ("weights.pt", "predictions.npz"):
            require(file_hash(trial / file) == r["files"][file], "Changed trial")
        x, y = open_bank(root, {"dt2": r["data"]["dt2"]})["dt2"]
        net = build_model("switching", cfg["models"][model], cfg["training"]["width"])
        net.load_state_dict(
            torch.load(trial / "weights.pt", weights_only=True, map_location="cpu")
        )
        net.eval().to("cuda")
        with np.load(trial / "predictions.npz") as ref:
            rows, preds = check(net, x, y, cfg["eval_batch"], ref, "cuda", rng)
        path = folder / f"{seed}-{model}.npz"
        np.savez_compressed(path, **preds)
        all_rows.extend(
            dict(seed=seed, model=model, worker=worker, trial=r["trial"], **row)
            for row in rows
        )
        write_json(
            folder / f"{seed}-{model}.json",
            dict(trial=r["trial"], rows=rows, sha256=file_hash(path)),
        )
        print(key, flush=True)
    write_csv(folder / "timing.csv", all_rows)
    print("timing complete", len(all_rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=range(4))
    args = parser.parse_args()
    run(args.root, args.out, args.worker)
