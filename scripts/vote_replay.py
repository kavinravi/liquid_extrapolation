"""Replay complete voting trials and reproduce a GRU shape failure at its original tolerance."""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
from harness.evaluation import probe_bank
from harness.plan import load_config, source_hashes
from harness.replay import replay_all
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from research.evaluate import install
from scripts import vote_scores
from src.pilot import ROOT
from study.run import configure, file_hash, resource_check, write_json

CONFIG = ROOT / "configs/vote_replication.json"
SOURCE = "scripts/vote_replay.py"


def shape_failure(arm, failure):
    return (
        arm == "point_gru"
        and re.fullmatch(
            r"ValueError: Model failed (batch_shape|prefix)_fp64 probe, max error [0-9.e+-]+",
            failure,
        )
        is not None
    )


def partition(rows, steps):
    done, failed = [], []
    for r in rows:
        require(
            r.get("attempt") == 1 and not r.get("previous") and r.get("updates") == steps,
            f"Incomplete training or retry {r['key']}",
        )
        if r["status"] == "ok":
            done.append(r)
        else:
            require(
                r["status"] == "failed"
                and shape_failure(r["key"].split("/")[-1], r["error"].splitlines()[-1])
                and "weights.pt" in r["files"],
                f"Unexpected failure {r['key']}",
            )
            failed.append(r)
    require(done and failed, "Use ordinary replay for complete studies")
    return done, failed


@torch.inference_mode()
def probe(root, r, cfg, device):
    task, seed, model = r["key"].split("/")
    folder = root / "trials" / r["key"] / "attempt-001"
    bank = open_bank(root, r["data"])
    net = initialize(TASKS[task], cfg["models"][model], cfg["training"]["width"], int(seed), "cpu")
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    net.to(device).eval()
    error = r["error"].splitlines()[-1]
    try:
        probe_bank(net, TASKS[task], bank, device)
    except ValueError as exc:
        require(error == f"ValueError: {exc}", f"Failed differently for {r['key']}: {exc}")
    else:
        raise ValueError(f"Failure did not reproduce for {r['key']}")
    raw, stats = {}, []
    for bits, target in [(32, device), (64, "cpu")]:
        if bits == 64:
            net = net.cpu().double()
        for name, (x, _) in bank.items():
            if name == "train":
                continue
            x = x[:4].to(device=target, dtype=next(net.parameters()).dtype)
            # Match the evaluator's single-item and time-prefix checks exactly.
            cuts = sorted({1, x.size(1) // 2, x.size(1) - 1})
            base = net(x)
            tag = f"{name}_{bits}"
            raw[tag] = base.cpu().numpy()
            checks = [("single", base[:1], net(x[:1]))] + [
                (f"cut{k}", base[:, :k], net(x[:, :k])) for k in cuts
            ]
            for how, ref, alt in checks:
                require(torch.isfinite(alt).all() and torch.isfinite(ref).all(), "Nonfinite probe")
                raw[f"{tag}_{how}"] = alt.cpu().numpy()
                delta = (alt - ref).abs()
                stats.append(
                    dict(
                        split=name,
                        bits=bits,
                        check=how,
                        maximum=delta.max().item(),
                        flips=(alt.argmax(-1) != ref.argmax(-1)).sum().item(),
                        positions=ref.numel() // ref.size(-1),
                    )
                )
    file = root / "failed_predictions" / (r["key"].replace("/", "-") + ".npz")
    file.parent.mkdir(exist_ok=True)
    with file.open("xb") as stream:
        np.savez_compressed(stream, **raw)
    return dict(
        key=r["key"],
        error=error,
        record=file_hash(folder / "record.json"),
        weights=r["files"]["weights.pt"],
        checks=stats,
        saved=str(file.relative_to(root)),
        sha256=file_hash(file),
    )


def main(root, out, shard):
    configure()
    install()
    meta, records = audit(root)
    cfg = meta["config"]
    require(
        cfg == load_config(CONFIG) and meta["sources"] == source_hashes(cfg),
        "Changed source or study",
    )
    done, failed = partition(records, cfg["training"]["steps"])
    wrapper = file_hash(ROOT / SOURCE)
    if shard is None:
        with patch.object(vote_scores, "audit", return_value=(meta, done)):
            vote_scores.run(root, out)
        path = out / "manifest.json"
        info = json.loads(path.read_text())
        info["sources"][SOURCE] = wrapper
        info["failed"] = [r["key"] for r in failed]
    else:
        path = out
        require(not path.exists(), "Existing replay")
        rejected = []
        for r in failed:
            if r["hardware"]["shard"] == shard:
                resource_check("cuda", root)
                rejected.append(probe(root, r, cfg, "cuda"))
        with patch("harness.replay.audit", return_value=(meta, done)):
            require(replay_all([root], path, "cuda", shard, 4, CONFIG) == 0, "Replay failed")
        info = json.loads(path.read_text())
        info.update(shape_failures=rejected, source=wrapper)
    write_json(path, info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--shard", choices=range(4), type=int)
    main(**vars(cli.parse_args()))
