"""Inference-only clock and representation probes for every completed time-grid fit."""

import argparse
import json
import lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from extension import paths
from extension.flow import STEP
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def ordinary_bias(x, slopes):
    index = torch.arange(x.size(1), device=x.device)
    offsets = index[None, :] - index[:, None]
    return (slopes * offsets).masked_fill(offsets > 0, -torch.inf)


def change_clock(kind):
    def prehook(layer, inputs):
        clock = inputs[0].clone()
        if kind == "mean":
            clock[..., -1] = 1.0
        elif kind == "clip":
            clock[..., -1].clamp_(0.75, 1.25)
        else:
            raise ValueError(kind)
        return (clock,)

    return prehook


@torch.inference_mode()
def predictions(net, x, x_fine, device):
    def infer(features):
        return torch.cat([net(a.to(device)).cpu() for a in features.split(256)]).numpy()

    result = dict(coarse=infer(x), fine=infer(x_fine)[:, 7::8])
    if net.view == "token":
        for name in ("clip", "mean"):
            hook = net.embed.register_forward_pre_hook(change_clock(name))
            try:
                result[name] = infer(x)
            finally:
                hook.remove()
    if net.view == "event":
        with patch("extension.flow.event_bias", ordinary_bias):
            np.testing.assert_allclose(infer(x), result["coarse"], rtol=1e-4, atol=1e-5)
            result["repeat"] = infer(x_fine)[:, 7::8]
        frozen = x.clone()
        frozen[..., -1] = STEP
        result["frozen"] = infer(frozen)
    return result


def measure(base, ledger, out, device):
    summary = json.loads(lzma.decompress(ledger.read_bytes()))
    out.mkdir(parents=True, exist_ok=False)
    probes = []
    for run in summary["runs"]:
        cfg = run["config"]
        folder = base / run["key"] / run["arm"]
        if file_hash(folder / "weights.pt") != run["files"]["weights.pt"]:
            raise ValueError(folder)
        net = paths.model(run["arm"], cfg).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )

        def read(split):
            p = base / "data" / (run["data"][split] + ".npz")
            assert file_hash(p) == summary["data"][run["data"][split]]["sha256"]
            with np.load(p) as f:
                return torch.from_numpy(f["x"]), f["y"]

        x, y = read("x8")
        fine, z = read("x8_fine")
        assert np.array_equal(y, z[:, 7::8])
        data = predictions(net.to(device), x, fine, device)
        with np.load(folder / "predictions.npz") as original:
            diff = np.abs(data["coarse"] - original["x8"]).max()
            fine_diff = np.abs(data["fine"] - original["x8_fine"][:, 7::8]).max()
        delta = float(max(diff, fine_diff))
        if delta > 1e-3:
            raise ValueError(f"Unexpected prediction change {folder} {delta}")
        scores = {
            k: float(np.mean((v.astype(np.float64) - y) ** 2) ** 0.5) for k, v in data.items()
        }
        name = f"{cfg['task']}-{cfg['seed']}-{run['arm']}.npz"
        np.savez(out / name, **data)
        probes.append(
            dict(
                task=cfg["task"],
                seed=cfg["seed"],
                arm=run["arm"],
                replay_max=delta,
                file=name,
                sha256=file_hash(out / name),
                **scores,
            )
        )
    report = dict(
        probes=probes,
        ledger=file_hash(ledger),
        device=device,
        torch=torch.__version__,
        script=file_hash(Path(__file__)),
        protocol=file_hash(ROOT / "notes/grid_probes.md"),
    )
    write_json(out / "probes.json", report)
    print(
        len(probes),
        "checked, largest absolute prediction difference",
        max(r["replay_max"] for r in probes),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    configure()
    measure(**vars(parser.parse_args()))
