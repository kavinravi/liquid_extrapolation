"""Verify every charge fit on ML2 and extract the measured curves for the two main tests."""

import argparse
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from capacitance import installed, models
from capacitance.data import COMMANDS, PROBES
from harness import TASKS, build_model
from harness.plan import digest, source_hashes
from harness.storage import history, read_manifest, require
from study.run import configure, file_hash, put_data

NAME = "charge_pilot"


def with_table(spec):
    # These branches use a single positive 16-bin law during the entire command program.
    k = spec.get("kwargs", {})
    return k.get("rule") == "flow" and k.get("bins", 16) == 16


def endpoints(y, split):
    if split == "pulse":
        return np.asarray(y)[:, -1, 0].reshape(8, -1).T
    require(split == "long", "Unknown experiment")
    return np.asarray(y)[:, PROBES:, 0]


@torch.inference_mode()
def calibration(model, bank, expected):
    """Recover the predicted capacitance on a fixed grid, without any parameters."""
    x = bank["long"][0]
    with patch.object(models, "read", wraps=models.read) as call:
        y = model(x)
    call.assert_called_once()
    table, cmd, motion = call.call_args.args
    require(
        motion.rule == "flow"
        and table.shape == (len(x), 1, 16)
        and (table > 0).all().item(),
        "Wrong clock",
    )
    require(torch.equal(cmd, x[:, PROBES:]), "Commands changed")
    drift = max(
        float(np.max(np.abs(endpoints(v.numpy(), k) - expected[k])))
        for k, v in (("long", y), ("pulse", model(bank["pulse"][0])))
    )
    require(drift < 2e-4, "Calibration replay drift")
    return table[:, 0].numpy().copy(), drift


def extract(path, out, save):
    meta = read_manifest(path)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Source revision changed")
    fit = cfg["training"]
    rows, values, times = [], [], []
    for task, seed in product(cfg["tasks"], cfg["seeds"]):
        start = perf_counter()
        t = TASKS[task]
        bank = t.batches(
            seed,
            cfg["eval_size"],
            fit["batch_size"] * fit["steps"],
            case_seed=cfg["case_seed"],
        )
        with TemporaryDirectory(dir=out) as tmp:
            data = put_data(Path(tmp), bank)
        for name, spec in cfg["models"].items():
            key = f"{task}/{seed}/{name}"
            d = path / "trials" / key
            (r,) = history(d, meta, key, data, bank)
            require(r["status"] == "ok", "Missing successful fit")
            folder = d / "attempt-001"
            with np.load(folder / "predictions.npz", allow_pickle=False) as f:
                raw = {k: endpoints(f[k], k) for k in ("long", "pulse")}
            values.append(np.column_stack((raw["long"], raw["pulse"])))
            drift = None
            if with_table(spec):
                model = build_model(t, spec, fit["width"]).eval()
                model.load_state_dict(
                    torch.load(
                        folder / "weights.pt", weights_only=True, map_location="cpu"
                    )
                )
                table, drift = calibration(model, bank, raw)
                values.append(table)
            rows.append(dict(key=key, trial=r["trial"], drift=drift))
        times.append(perf_counter() - start)
        print(task, seed, len(rows), round(times[-1], 3), flush=True)
    panel = np.stack(values)
    require(
        panel.dtype == np.float32
        and panel.shape[1:] == (cfg["eval_size"], 2 * COMMANDS)
        and np.isfinite(panel).all(),
        "Invalid measurements",
    )
    file = out / (NAME + ".npy")
    if save:
        with file.open("xb") as f:
            np.save(f, panel, allow_pickle=False)
    np.testing.assert_array_equal(np.load(file, allow_pickle=False), panel, strict=True)
    info = dict(
        study=meta["identity"],
        code=file_hash(Path(__file__)),
        file=file_hash(file),
        rows=rows,
        keys=digest(rows),
    )
    receipt = file.with_suffix(".json")
    if save:
        with receipt.open("x") as f:
            json.dump(info | dict(seconds=times), f, allow_nan=False)
    saved = json.loads(receipt.read_text())
    watched = saved.pop("seconds")
    require(
        len(watched) == len(times) and min(watched) > 0 and info == saved,
        "Changed measurements",
    )
    print(panel.shape, file_hash(receipt))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--record", action="store_true")
    args = a.parse_args()
    if args.record:
        args.out.mkdir()
    configure()
    with installed():
        extract(args.root / NAME, args.out, args.record)
