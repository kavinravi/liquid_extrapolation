"""Extract five predictions at a time from frozen calibrated models on ML2 CPU."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import torch

import blends
from basisfit import Basis
from contexts import COUNT, META
from harness import TASKS, build_model
from harness.plan import digest
from harness.storage import read_manifest, require
from scripts.compare import write_csv
from scripts.retro_verify import record
import settling
from study.run import file_hash

SETS = {"originals": ("blend_a", "blend_b"), "limits": ("settle_pilot",)}
PROGRAM = (1.0, 1.0, -0.69, 0.365)


def predict(model, prefix, query, y):
    batches = len(prefix)
    return settling.calibrated(
        model.features(prefix),
        model.features(query)[:, -1:],
        y.expand(batches, -1, -1),
        getattr(model, "unit", False),
        getattr(model, "noise", 0.001),
    )


@torch.inference_mode()
def experiment(model):
    require(
        isinstance(model, Basis) and model.rule == "ridge", "Expected affine readout"
    )
    model.double().eval()
    prefix = torch.tensor(
        [[[x, m, 0.325] for x in PROGRAM] for m in (0.0, 1.0)], dtype=torch.float64
    )
    y = torch.cat(
        (
            prefix.new_zeros(4, 1),
            torch.eye(4, dtype=prefix.dtype),
            prefix.new_tensor(
                [[0.313, -0.2], [0.41, 0.05], [-0.02, 0.01], [0.25, 0.03]]
            ),
        ),
        1,
    )
    probe = prefix.new_tensor([[[1.0, m, 2.4]] for m in (0.0, 1.0)])
    copies = probe.repeat_interleave(8, 1)
    copies[..., 2] /= 8
    raw = {}
    for name, query in (("one", probe), ("eight", copies)):
        vals = predict(model, prefix, query, y).squeeze(1)
        w = vals[:, 1:5] - vals[:, :1]
        implied = vals[:, :1] + w @ y[:, 5:]
        torch.testing.assert_close(implied, vals[:, 5:], atol=1e-9, rtol=1e-9)
        raw[name] = vals
    # Verify shortening the calibration is the only change in the readout path.
    past = prefix.repeat(1, COUNT // 4, 1)
    values = y[:, 5:].T.repeat(1, COUNT // 4).unsqueeze(-1)
    pairs = torch.cat((past, values), -1)[..., [0, 1, 3, 2]]
    joint = prefix.new_zeros(2, 8, META + 3)
    joint[:, 0, :META] = pairs.reshape(2, META)
    joint[..., META:] = copies
    reference = model(joint)[:, -1:]
    checked = predict(model, past, copies, values)
    torch.testing.assert_close(checked, reference, atol=1e-9, rtol=1e-9)
    raw["control"] = torch.cat((checked, reference), -1)
    return {k: v.numpy() for k, v in raw.items()}


def methods(cfg):
    return tuple(
        m
        for m in cfg["models"]
        if m.startswith("ridge_") or cfg["models"][m]["factory"] == "settling:Settling"
    )


def extract(root, name, archive, save):
    study = root / name
    plan = read_manifest(study)
    cfg = plan["config"]
    source = plan["identity"]
    arms = methods(cfg)
    out = []
    arrays = {}
    timings = []
    links = {}
    with settling.installed() if name.startswith("settle") else blends.installed():
        for t, s, m in product(cfg["tasks"], cfg["seeds"], arms):
            start = time.perf_counter()
            key = f"{t}/{s}/{m}"
            rec, path = record(study, source, key)
            require(rec["updates"] == 2048, "Wrong training budget")
            model = build_model(TASKS[t], cfg["models"][m], cfg["training"]["width"])
            state = torch.load(
                path / "weights.pt", map_location="cpu", weights_only=True
            )
            model.load_state_dict(state, strict=True)
            raw = experiment(model)
            links[key] = (rec["trial"], rec["files"]["weights.pt"])
            for g, a in raw.items():
                require(np.isfinite(a).all(), "Nonfinite forecast")
                arrays[key + "/" + g] = a
                if g == "control":
                    continue
                for bit, v in enumerate(a):
                    out.append(
                        dict(
                            study_id=source,
                            task=t,
                            seed=s,
                            model=m,
                            trial=rec["trial"],
                            grid=g,
                            mode=bit,
                            **{f"p{i}": float(x) for i, x in enumerate(v[:5])},
                        )
                    )
            timings.append(dict(key=key, elapsed_s=time.perf_counter() - start))
    blob = archive / (name + ".npz")
    if save:
        with blob.open("xb") as f:
            np.savez(f, **arrays)
    else:
        with np.load(blob, allow_pickle=False) as stored:
            require(set(stored.files) == set(arrays), "Lost raw outputs")
            for key, value in arrays.items():
                np.testing.assert_array_equal(value, stored[key])
    write_csv(archive / (name + ("-first.csv" if save else "-second.csv")), timings)
    return out, dict(
        source=source,
        count=len(links),
        links=digest(links),
        raw=file_hash(blob),
        script=file_hash(Path(__file__)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("panel", choices=SETS)
    parser.add_argument("--record", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = a.target.with_name(a.target.name + "_raw")
    if a.record:
        a.target.mkdir()
        archive.mkdir()
    for name in SETS[a.panel]:
        records, meta = extract(a.root, name, archive, a.record)
        f = a.target / (name + ".csv")
        if a.record:
            write_csv(f, records)
        else:
            check = archive / (name + "-check.csv")
            write_csv(check, records)
            require(f.read_bytes() == check.read_bytes(), "Forecast export changed")
        meta["table"] = file_hash(f)
        report = a.target / (name + ".json")
        if a.record:
            with report.open("x") as h:
                json.dump(meta, h, indent=2)
                h.write("\n")
        require(json.loads(report.read_text()) == meta, "Verification changed")
        print(name, len(records), file_hash(report), flush=True)


if __name__ == "__main__":
    main()
