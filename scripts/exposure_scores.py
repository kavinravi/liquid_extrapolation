"""Interrogate held and reordered commands using only saved evaluation inputs and predictions."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exposure import installed
from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json
from volume.diagnostics import cube, kernel


def rms(x):
    return np.sqrt(np.mean(np.square(x.astype(np.float64))))


def score(bank, predictions, paths):
    def obs(name):
        return bank[name][1].numpy()[..., 0].astype(np.float64)

    y = {k: predictions[k][..., 0].astype(np.float64) for k in predictions}
    block = y["held"].reshape(*y["id"].shape, 4).mean(-1)
    rows = {}
    for key, v in y.items():
        truth = obs(key)
        rows[key] = rms(v - truth)
        paths[key + "_mse"] = np.mean((v - truth) ** 2, axis=1)
    p = y["order"][:, -1]
    t = obs("order")[:, -1]
    minus, plus = p[::2] - p[1::2]
    a, b = t[::2] - t[1::2]
    paths.update(order_estimate=p, order_truth=t, reaggregated=block)
    rows.update(
        drift=rms(block - y["id"]),
        recombined=rms(block - obs("id")),
        last=rms(p - t),
        minus=minus,
        plus=plus,
        contrast=minus - plus,
        truth_minus=a,
        truth_plus=b,
        contrast_error=abs((minus - plus) - (a - b)),
    )
    # Apply one fixed physical range only for the downstream tracer observation.
    for key in ("id", "twice", "four"):
        dt = bank[key][0].numpy()[..., 1]
        v = y[key].clip(-0.9, 0.9)
        error = kernel(dt, 1 + v) - kernel(dt, 1 + obs(key))
        mse, worst, j, signs = cube(error)
        achieved = np.einsum("bi,bi->b", error[np.arange(len(j)), j], signs)
        np.testing.assert_allclose(achieved, worst, atol=1e-12, rtol=0)
        rows.update(
            {
                key + "_clip": int((v != y[key]).sum()),
                key + "_tracer": np.sqrt(mse.mean()),
                key + "_worst": worst.max(),
            }
        )
        for suffix, array in zip(
            ("risk", "sup", "j", "signs"), (mse, worst, j, signs), strict=True
        ):
            paths[key + "_" + suffix] = array
    return rows


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
    require(source_hashes(meta["config"]) == meta["sources"], "Changed training sources")
    require(all(r["status"] == "ok" for r in records), "Incomplete study")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, inputs = [], {}
    prior = None
    for r in records:
        task, seed, arm = r["key"].split("/")
        if (task, seed) != prior:
            prior = task, seed
            digest = r["data"]
            bank = open_bank(root, digest)
            for part, (x, _) in bank.items():
                key = (part, seed if part == "train" else None)
                require(torch.equal(inputs.setdefault(key, x), x), "Unpaired histories")
            print(task, seed, flush=True)
        require(r["data"] == digest, "Unpaired trials")
        trial = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
        paths = {}
        with np.load(trial / "predictions.npz") as y:
            row = score(bank, y, paths)
        require(abs(row["four"] - r["primary"]) < 1e-12, "Different fourfold response error")
        if arm == "direct_diag":
            require(abs(row["contrast"]) < 1e-5, "Commuting identity failed")
        if arm in ("direct_diag", "direct_pair", "direct_feedback"):
            require(row["drift"] < 1e-5, "Inconsistent mean under subdivision")
        rows.append(
            dict(
                task=task,
                seed=seed,
                model=arm,
                trial=r["trial"],
                attempt=r["attempt"],
                id_ok=r["id_ok"],
                **row,
            )
        )
        np.savez_compressed(raw / f"{task}-{seed}-{arm}.npz", **paths)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={
                p: file_hash(ROOT / p)
                for p in ("scripts/exposure_scores.py", "volume/diagnostics.py")
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
