"""Replay the pilot and run two post-hoc inference interventions."""

import argparse
import hashlib
import json
import math
import os

import torch

from src.evaluate import score
from src.models import Transformer
from src.pilot import ROOT, digest
from src.tasks import CONDITIONS, generate


def reset_carry(cell, inputs, output):
    # Give the last recurrent sublayer one independent, zero-initialized row per token.
    shape = inputs[0].shape
    fresh = cell.forward(*(x.reshape(-1, 1, x.size(-1)) for x in inputs))
    if isinstance(cell, torch.nn.GRU):
        states = fresh[0].reshape(shape)
        return states, states[:, -1].unsqueeze(0)
    return fresh.reshape(shape)


def constant_interval(cell, inputs):
    x, dt = inputs
    return x, torch.full_like(dt, 0.25)


@torch.inference_mode()
def audit(task, device):
    folder = ROOT / "results/pilot" / task
    record = json.loads((folder / "metrics.json").read_text())
    cfg = record["config"]
    assert cfg == json.loads((ROOT / "configs/pilot.json").read_text())
    env = record["environment"]
    assert digest(ROOT / "notes/benchmark_protocol.md") == env["protocol_sha256"]
    for name, checksum in env["source_sha256"].items():
        assert digest(ROOT / "src" / name) == checksum
    batches, seen = {}, set()
    assert set(record["data"]) == {"train", *CONDITIONS[task]}
    for split, info in record["data"].items():
        x, y = generate(task, split, info["shape"][0], cfg["seed"])
        data = hashlib.sha256(x.numpy())
        data.update(y.numpy())
        assert data.hexdigest() == info["sha256"]
        keys = {hashlib.sha256(row).digest() for row in x.numpy()}
        assert len(keys) == len(x) and seen.isdisjoint(keys)
        seen.update(keys)
        if split != "train":
            batches[split] = (x.to(device), y.to(device))

    differences = {}
    diagnostics = {}
    primary = "final_accuracy" if task == "register" else "rollout_rmse"
    for arm, run in record["runs"].items():
        checkpoint = folder / run["checkpoint"]
        assert digest(checkpoint) == run["checkpoint_sha256"]
        model = Transformer(task, arm, cfg["width"]).to(device).eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        assert sum(p.numel() for p in model.parameters()) == run["parameters"]
        if task == "register" and device == "cuda":
            cpu_model = Transformer(task, arm, cfg["width"]).eval()
            cpu_model.load_state_dict(model.state_dict())
            for x, _ in batches.values():
                assert torch.equal(cpu_model(x.cpu()).argmax(-1), model(x).argmax(-1).cpu())
        for split, batch in batches.items():
            actual, _ = score(task, model, *batch, probe=split == "id")
            expected = run["metrics"][split]
            assert actual.keys() == expected.keys()
            for k, value in actual.items():
                differences[f"{arm}/{split}/{k}"] = abs(value - expected[k])
                # Allow relative error on secondary CPU GRU metrics since cuDNN permits TF32.
                rtol = 1e-3 if device == "cpu" and arm == "gru" and k != primary else 0
                assert math.isclose(value, expected[k], rel_tol=rtol, abs_tol=1e-5), (
                    task,
                    arm,
                    split,
                    k,
                    value,
                    expected[k],
                )
        if task == "register" and arm in ("cfc", "gru"):
            model.last.sub.register_forward_hook(reset_carry)
            splits = ("id", "gap1", "gap2")
        elif task == "switching" and arm == "cfc":
            model.last.sub.register_forward_pre_hook(constant_interval)
            splits = ("id", "dt1", "dt2")
        else:
            continue
        diagnostics[arm] = {s: score(task, model, *batches[s])[0][primary] for s in splits}
    worst = max(differences, key=differences.get)
    return {
        "max_abs_replay_difference": differences[worst],
        "metric": worst,
        "max_primary_difference": max(
            v for k, v in differences.items() if k.endswith("/" + primary)
        ),
        "interventions": diagnostics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({task: audit(task, args.device) for task in CONDITIONS}, indent=2))
