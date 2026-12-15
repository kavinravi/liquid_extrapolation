"""Changing the input history on frozen Silverbox predictors, with no measured feedback."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from extension.flow import STEP
from harness import build_model
from harness.plan import load_config, source_hashes
from harness.storage import audit
from scripts.circuit_reference import METHODS, fit, simulate, train_data
from scripts.compare import write_csv
from silverbox.evaluate import (
    HOLDOUT,
    PERIOD,
    SHA,
    TRAIN,
    Y_SCALE,
    archive,
    encode,
    installed,
    training,
)
from src.models import CfC
from study.models import Relaxation
from study.run import configure, file_hash, utc, write_json

WARM = 32
DROP = 50
GRID = (64, 256, 1024, 0)
OFFICIAL = {"multisine": slice(105712, 127400), "arrow": slice(100, 40575)}


def token_forward(net, x, tile=256):
    """Same causal Transformer, computing only one tile of the full attention mask at a time."""
    if net.view != "token" or x.shape[0] != 1:
        raise ValueError("Expected a single token-attention record")
    _, length, _ = x.shape
    pos = torch.arange(length, device=x.device)

    def attention(z, norm, projection, output):
        q, k, v = projection(norm(z)).view(1, length, 3, 4, -1).permute(2, 0, 3, 1, 4).unbind(0)
        blocks = []
        for i in range(0, length, tile):
            stop = min(i + tile, length)
            offset = pos[None, :stop] - pos[i:stop, None]
            mask = (net.slopes * offset).masked_fill_(offset > 0, -torch.inf)
            a = F.scaled_dot_product_attention(
                q[:, :, i:stop], k[:, :, :stop], v[:, :, :stop], attn_mask=mask
            )
            blocks.append(a.transpose(1, 2).reshape(1, stop - i, -1))
        return z + output(torch.cat(blocks, dim=1))

    dt = x[..., -1:]
    z = net.embed(torch.cat((x[..., :-1], dt / STEP), -1))
    block = net.first
    z = attention(z, block.attn_norm, block.qkv, block.out)
    z = z + block.sub(block.sub_norm(z))
    z = attention(z, net.attn_norm, net.qkv, net.proj)
    u = net.norm(z)
    if isinstance(net.cell, nn.GRU):
        change = net.cell(u)[0]
    elif isinstance(net.cell, CfC):
        change = net.cell(u, dt)
    elif isinstance(net.cell, Relaxation):
        change = net.cell(u, dt / STEP)
    else:
        change = net.cell(u)
    return net.head(z + change)


def blocks(x, length):
    if not length:
        return x.unsqueeze(0)
    if length <= WARM or len(x) <= DROP:
        raise ValueError("Insufficient context or signal")
    stride = length - WARM
    z = x[DROP - WARM :]
    extra = (-(len(x) - DROP)) % stride
    # Repeat the final excitation to keep shapes uniform. No padded prediction is scored.
    if extra:
        z = torch.cat((z, z[-1:].expand(extra, -1)), dim=0)
    return z.unfold(0, length, stride).transpose(1, 2).contiguous()


def stitch(y, n, length):
    if not length:
        if y.shape != (1, n):
            raise ValueError("Bad stream prediction")
        return y[0, DROP:]
    if y.shape != ((n - DROP + length - WARM - 1) // (length - WARM), length):
        raise ValueError("Bad block prediction")
    return y[:, WARM:].reshape(-1)[: n - DROP]


def predict(model, x, length):
    b = blocks(x, length)
    if isinstance(model, tuple):
        kind, coef = model
        return simulate(b[..., 0].double().numpy(), coef, kind)
    if length == 0 and getattr(model, "view", None) == "token":
        return token_forward(model, b)[..., 0].double().numpy()
    batch = max(1, min(128, 8192 // b.shape[1]))
    return torch.cat([model(v)[..., 0] for v in b.split(batch)]).double().numpy()


def scores(z, truth, record):
    if z.shape != truth.shape or truth.ndim != 1:
        raise ValueError("Misaligned predictions")
    subsets = {record: slice(None)}
    if record == "arrow":
        if len(z) != 40575 - 100 - DROP:
            raise ValueError("Expected the full arrow")
        subsets.update(prefix=slice(None, 32000 - DROP), tail=slice(32000 - DROP, None))
    for split, idx in subsets.items():
        err = z[idx] - truth[idx]
        with np.errstate(over="ignore", invalid="ignore"):
            rmse = np.sqrt(np.mean(err**2))
        ok = bool(np.isfinite(rmse))
        yield dict(
            split=split,
            n=len(err),
            finite=ok,
            volts=float(rmse) if ok else None,
            max_abs=np.max(np.abs(err)) if ok else None,
            rms=np.sqrt(np.mean(truth[idx] ** 2)),
        )


def networks(root, cfg, records, train, raw):
    u, y = train_data(train)
    output = {"u": u, "y": y}
    for name in METHODS:
        coef, fitted = fit(u, y, name)
        output[name + "_coef"] = coef
        output[name + "_fit"] = fitted
        yield name, "fixed", "deterministic", True, (name, coef)
    np.savez_compressed(raw / "references.npz", **output)
    for r in records:
        task, seed, name = r["key"].split("/")
        net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
        path = root / "trials" / r["key"] / "attempt-001" / "weights.pt"
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        yield name, seed, r["trial"], r["id_ok"], net


@torch.inference_mode()
def run(root, out, official=False):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    if (
        cfg["tasks"] != ["silverbox_dev"]
        or source_hashes(cfg) != meta["sources"]
        or any(r["status"] != "ok" or r["previous"] for r in records)
    ):
        raise ValueError("Expected original, complete Silverbox study")
    if official and cfg != load_config("configs/silver_replication.json"):
        raise ValueError("Official records require the locked configuration")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    info = dict(
        study=meta["identity"],
        official=official,
        grid=GRID,
        archive=SHA,
        start=utc(),
        sources={
            s: file_hash(Path(s))
            for s in (
                "scripts/silver_transfer.py",
                "scripts/circuit_reference.py",
                "silverbox/evaluate.py",
            )
        },
    )
    write_json(out / "started.json", info)
    path = os.environ["SILVERBOX_ZIP"]
    train = training(path)
    start = HOLDOUT["id"] - TRAIN.start
    signals = {"development": train[start : start + PERIOD]}
    if official:
        arr = archive(path)
        signals = {k: torch.from_numpy(arr[sl].copy()) for k, sl in OFFICIAL.items()}
    np.savez_compressed(raw / "measurements.npz", **{k: z.numpy() for k, z in signals.items()})
    inputs = {k: encode(z)[0] for k, z in signals.items()}
    rows = []
    for name, seed, trial, ok, model in networks(root, cfg, records, train, raw):
        arrays = {}
        for record, x in inputs.items():
            truth = signals[record][DROP:, 1].double().numpy()
            for length in GRID:
                pred = predict(model, x, length)
                arrays[f"{record}_{length}"] = pred
                z = stitch(pred, len(x), length) * Y_SCALE
                for stat in scores(z, truth, record):
                    rows.append(
                        dict(model=name, seed=seed, trial=trial, id_ok=ok, length=length, **stat)
                    )
        np.savez_compressed(raw / f"{name}-{seed}.npz", **arrays)
        print(utc(), name, seed, flush=True)
    write_csv(out / "scores.csv", rows)
    files = {
        str(p.relative_to(out)): file_hash(p)
        for p in [out / "scores.csv", out / "started.json", *raw.glob("*.npz")]
    }
    write_json(out / "manifest.json", dict(**info, end=utc(), files=files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--official", action="store_true")
    with installed():
        run(**vars(p.parse_args()))
