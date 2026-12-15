"""Keep the five row-order failures in the pilot and replay every fitted weight."""

import json
import re
from unittest.mock import patch

import numpy as np
import torch

from harness import TASKS
from harness.evaluation import probe_bank
from harness.plan import load_config, source_hashes
from harness.replay import replay_all
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from settings import installed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def recognized(arm, error):
    return arm in ("basis", "basis_four", "soft_basis") and bool(
        re.fullmatch(r"ValueError: Model failed row_order probe, max error [0-9.e+-]+", error)
    )


@torch.inference_mode()
def investigate(root, r, cfg):
    task, seed, arm = r["key"].split("/")
    folder = root / "trials" / r["key"] / "attempt-001"
    net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(seed), "cpu")
    net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True, map_location="cpu"))
    net.eval()
    bank = open_bank(root, r["data"])
    error = r["error"].splitlines()[-1]
    require(recognized(arm, error), "Unexpected failure")
    try:
        probe_bank(net, TASKS[task], bank, "cpu")
    except ValueError as exc:
        require("ValueError: " + str(exc) == error, "Different error on replay")
    else:
        raise AssertionError("Failure did not replay")
    raw = {}
    checks = []
    for bits in (32, 64):
        if bits == 64:
            net.double()
        dtype = next(net.parameters()).dtype
        for split, (x, y) in bank.items():
            if split == "train":
                continue
            x = x.to(dtype)
            tag = f"{split}_{bits}"
            small = x[:4]
            base = net(small)
            flip = net(small.flip(0)).flip(0)
            delta = (base - flip).abs()
            single = torch.cat([net(a) for a in small.split(1)])
            full = torch.cat([net(a) for a in x.split(cfg["eval_batch"])])
            for key, value in (("base", base), ("flip", flip), ("single", single), ("full", full)):
                require(torch.isfinite(value).all(), "Nonfinite probe")
                raw[f"{tag}_{key}"] = value.numpy()
            checks.append(
                dict(
                    split=split,
                    bits=bits,
                    maximum=delta.max().item(),
                    single=(base - single).abs().max().item(),
                    bad=int((delta > 1e-6 * (1 + base.abs())).sum()),
                    rmse=float((full[:, -1].double() - y[:, -1]).square().mean().sqrt()),
                )
            )
    file = root / "failed_predictions" / (r["key"].replace("/", "-") + ".npz")
    file.parent.mkdir(exist_ok=True)
    with file.open("xb") as f:
        np.savez_compressed(f, **raw)
    return dict(
        key=r["key"],
        error=error,
        checks=checks,
        record=file_hash(folder / "record.json"),
        weights=r["files"]["weights.pt"],
        saved=str(file.relative_to(root)),
        sha256=file_hash(file),
    )


def run():
    configure()
    root = ROOT / "results/local/settings_pilot"
    cfgfile = ROOT / "configs/settings_pilot.json"
    path = ROOT / "results/sweeps/settings_pilot/replay.json"
    meta, rows = audit(root)
    cfg = meta["config"]
    require(
        cfg == load_config(cfgfile) and meta["sources"] == source_hashes(cfg), "Source mismatch"
    )
    good = [r for r in rows if r["status"] == "ok"]
    bad = [r for r in rows if r["status"] == "failed"]
    require(
        not path.exists()
        and len(good) == 75
        and len(bad) == 5
        and len(rows) == 80
        and all(r["attempt"] == 1 and r["updates"] == cfg["training"]["steps"] for r in rows),
        "Wrong trial count, steps, retry or existing export",
    )
    with patch("harness.replay.audit", return_value=(meta, good)):
        require(replay_all([root], path, "cpu", config=cfgfile) == 0, "Replay failed")
    failures = [investigate(root, r, cfg) for r in bad]
    info = json.loads(path.read_text())
    info.update(order_failures=failures, source=file_hash(ROOT / "scripts/settings_replay.py"))
    write_json(path, info)


if __name__ == "__main__":
    with installed():
        run()
