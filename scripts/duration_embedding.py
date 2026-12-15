"""Re-express a token embedding without changing its value at the training duration."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exposure import H, installed
from extension.flow import STEP
from harness import TASKS, build_model
from harness.evaluation import predict
from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from scripts.exposure_scores import rms
from src.pilot import ROOT
from study.run import configure, file_hash, resource_check, write_json


def shift(alpha):
    def hook(_, inputs):
        (x,) = inputs
        q = x[..., -1:]
        fixed = torch.full_like(q, H) / STEP
        return (torch.cat((x[..., :-1], fixed + alpha * (q - fixed)), -1),)

    return hook


def compare(model, task, bank, device, batch, saved, outputs):
    require((bank["train"][0][..., -1] == H).all(), "Training has multiple durations")
    y = {k: v[1].numpy().astype(np.float64) for k, v in bank.items() if k != "train"}
    for alpha in (1, 0, -1, 2):
        if alpha == 1:
            pred = predict(model, task, bank, device, batch)
        else:
            with model.embed.register_forward_pre_hook(shift(alpha)):
                pred = predict(model, task, bank, device, batch)
        for k, z in pred.items():
            v = saved[k]
            if alpha == 1 or k in ("id", "long", "persistent"):
                np.testing.assert_array_equal(v, z)
            if alpha != 1:
                outputs[f"{k}_{alpha}"] = z
            yield dict(
                alpha=alpha, split=k, rmse=rms(z - y[k]), half_gap=rms(z.astype(float) - v) / 2
            )


def run(root, out, device):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Changed sources")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows = []
    previous = None
    for r in records:
        task, seed, arm = r["key"].split("/")
        if not arm.startswith(("token_", "hybrid_")):
            continue
        require(r["status"] == "ok", "Missing trial")
        resource_check(device, root)
        if (task, seed) != previous:
            previous = task, seed
            data = r["data"]
            bank = open_bank(root, data)
        require(data == r["data"], "Mismatched data")
        path = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
        model = build_model(task, cfg["models"][arm], cfg["training"]["width"])
        model.load_state_dict(
            torch.load(path / "weights.pt", weights_only=True, map_location="cpu")
        )
        model.eval().to(device)
        tags = dict(task=task, seed=seed, model=arm, trial=r["trial"])
        outputs = {}
        with np.load(path / "predictions.npz") as saved:
            for entry in compare(
                model, TASKS[task], bank, device, cfg["eval_batch"], saved, outputs
            ):
                rows.append(tags | entry)
        np.savez_compressed(raw / f"{task}-{seed}-{arm}.npz", **outputs)
        print(r["key"], flush=True)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            device=device,
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/duration_embedding.py",
                    "notes/duration_embedding.md",
                    "scripts/exposure_scores.py",
                )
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
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    with installed():
        run(**vars(parser.parse_args()))
