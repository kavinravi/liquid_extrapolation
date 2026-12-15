"""Recheck every successful trial and reproduce any nonfinite evaluation separately."""

import argparse
from pathlib import Path

import numpy as np
import torch

from harness import build_model, get_task
from harness.evaluation import predict
from harness.plan import load_config, source_hashes
from harness.replay import replay
from harness.storage import audit, open_bank
from latent import installed
from scripts.resumed_study import interrupted
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def load(name):
    if not name.startswith("latent_") or not name.isidentifier():
        raise ValueError("Expected the name of a latent study")
    root = ROOT / "results/local" / name
    meta, records = audit(root)
    cfg = meta["config"]
    if (
        cfg != load_config(ROOT / "configs" / (name + ".json"))
        or source_hashes(cfg) != meta["sources"]
    ):
        raise ValueError("Changed study or sources")
    for r in records:
        if r["status"] == "ok":
            continue
        if (
            r["status"] != "failed"
            or "FloatingPointError: Nonfinite predictions for" not in r["error"]
            or r["previous"]
            or r["updates"] != cfg["training"]["steps"]
        ):
            raise ValueError(f"Unhandled failure or incomplete trial {r['key']}")
    previous = interrupted([r for r in records if r["status"] == "ok"])
    return root, meta, {r["key"]: r for r in records}, previous


def run(name):
    configure()
    root, meta, records, previous = load(name)
    cfg = meta["config"]
    out = ROOT / "results/sweeps" / name / "replay.json"
    if out.exists():
        raise FileExistsError(out)
    rows, failed = [], []
    for key, r in records.items():
        folder = root / "trials" / key / f"attempt-{r['attempt']:03}"
        if r["status"] == "ok":
            rows.append(replay(folder, "cpu", cfg))
            continue
        task, _, arm = key.split("/")
        net = build_model(task, cfg["models"][arm], cfg["training"]["width"]).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        arrays = predict(net, get_task(task), open_bank(root, r["data"]), "cpu", cfg["eval_batch"])
        bad = {
            k: int((~np.isfinite(v)).sum()) for k, v in arrays.items() if not np.isfinite(v).all()
        }
        if not bad or not r["error"].strip().endswith(
            "Nonfinite predictions for " + next(iter(bad))
        ):
            raise AssertionError("Nonfinite evaluation failed to reproduce")
        dest = root / "failed_predictions" / (key.replace("/", "-") + ".npz")
        dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest, **arrays)
        failed.append(
            dict(
                key=key,
                record=file_hash(folder / "record.json"),
                bad=bad,
                saved=str(dest.relative_to(root)),
                sha256=file_hash(dest),
            )
        )
    write_json(
        out,
        dict(
            device="cpu",
            records=rows,
            nonfinite=failed,
            interrupted=previous,
            source=file_hash(Path(__file__)),
            scripts={p.name: file_hash(p) for p in sorted((ROOT / "harness").glob("*.py"))},
        ),
    )
    print(len(rows), "finite trials,", len(failed), "nonfinite trials reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    with installed():
        run(parser.parse_args().study)
