"""Recreate the archived synthetic queries, then export ordinary harness checkpoints."""

import json

import numpy as np
import torch

from aliasing import installed
from calibration import calibrate, clipped
from harness import build_model, get_task
from harness.storage import open_bank
from scripts.alias_scores import load_study
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@torch.inference_mode()
def run():
    configure()
    root, meta, records = load_study("time_input")
    cfg = meta["config"]
    src = ROOT / "results/local/clock_queries"
    previous = json.loads((src / "manifest.json").read_text())
    if previous["studies"]["time_input"] != meta["identity"]:
        raise ValueError("Source study mismatch")
    out = ROOT / "results/local/calibrated_weights"
    out.mkdir(exist_ok=False)
    files = {}
    for task in cfg["tasks"]:
        descriptor = get_task(task)
        for seed in cfg["seeds"]:
            bank = open_bank(root, records[f"{task}/{seed}/unit"]["data"])
            for name, spec in cfg["models"].items():
                r = records[f"{task}/{seed}/{name}"]
                p = root / "trials" / r["key"] / "attempt-001/weights.pt"
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
                student, w = calibrate(descriptor, net)
                stem = f"{task}-{seed}-{name}"
                f = f"raw/scaled-{stem}.npz"
                if file_hash(src / f) != previous["files"][f]:
                    raise ValueError(f"Changed evidence {f}")
                with np.load(src / f, allow_pickle=False) as data:
                    np.testing.assert_array_equal(w.numpy(), data["self_w"])
                control = clipped(descriptor, cfg["training"]["width"], **spec["kwargs"]).eval()
                control.load_state_dict(net.state_dict())
                for key in ("train", "id"):
                    x = bank[key][0]
                    if not torch.equal(control.embed(x), net.embed(x)):
                        raise ValueError("Bounded model changed a training or ID embedding")
                    if not torch.equal(control(x[:128]), net(x[:128])):
                        raise ValueError("Bounded model changed the teacher on the original grid")
                dest = out / f"{stem}.pt"
                torch.save(student.state_dict(), dest)
                files[dest.name] = file_hash(dest)
            print(task, seed, flush=True)
    write_json(out / "manifest.json", dict(study=meta["identity"], files=files))


if __name__ == "__main__":
    with installed():
        run()
