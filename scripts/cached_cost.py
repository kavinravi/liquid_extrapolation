"""Compare incremental switching rollouts with all outputs from the full-prefix timing study."""

import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from harness import build_model
from harness.evaluation import refined
from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from hybrids.cells import LowRank, TwoStage
from scripts import rollout_cost
from scripts.compare import write_csv
from src.evaluate import rollout
from src.models import SwiGLU
from src.pilot import ROOT
from study.models import Relaxation
from study.run import configure, file_hash, resource_check, write_json


def relax(p, h, t):
    rate, target = p.chunk(2, -1)
    return h - torch.expm1(-F.softplus(rate) * t) * (target.tanh() - h)


def advance(cell, z, dt, state, base):
    if isinstance(cell, SwiGLU):
        return cell(z), None
    if isinstance(cell, nn.GRU):
        return cell(z, state)
    if isinstance(cell, Relaxation):
        h = torch.zeros_like(z) if state is None else state
        value = z if cell.mode == "affine" else torch.cat((z, h), -1)
        h = relax(cell.map(value), h, dt / base)
        return h, h
    cell = cell.cell
    if isinstance(cell, LowRank):
        h = torch.zeros_like(z) if state is None else state
        h = relax(cell.map(torch.cat((z, cell.compress(h)), -1)), h, dt / cell.clock)
        return h, h
    require(isinstance(cell, TwoStage) and cell.carry and not cell.constant, "Unknown cached cell")
    a, h = (torch.zeros_like(z),) * 2 if state is None else state
    a = relax(cell.context(z), a, dt / cell.clock)
    h = relax(cell.response(torch.cat((z, a), -1)), h, dt / cell.clock)
    return h, (a, h)


@torch.inference_mode()
def response(model, x, n):
    seq = x if n == 1 else refined(x, n)
    b, length, _ = seq.shape
    d = model.embed.out_features
    # Start each row at an aligned address for CUDA attention, even on short prefixes.
    pos = torch.arange((length + 7) // 8 * 8, device=x.device, dtype=x.dtype)
    bias = model.slopes * (pos[None, :] - pos[:length, None])
    cache = x.new_empty(2, 2, b, 4, length, d // 4)
    states = [None, None]

    def last(prefix):
        step = prefix.shape[1]
        token = prefix[:, -1:]
        dt = token[..., -1:]
        z = model.embed(token)
        for layer, block in enumerate((model.first, model.last)):
            qkv = block.qkv(block.attn_norm(z)).view(b, 1, 3, 4, d // 4)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            keys, values = cache[layer, :, :, :, :step].unbind(0)
            keys[:, :, -1:] = k
            values[:, :, -1:] = v
            a = F.scaled_dot_product_attention(
                q, keys, values, attn_mask=bias[..., step - 1 : step, :step]
            )
            z = z + block.out(a.transpose(1, 2).reshape(b, 1, d))
            update, states[layer] = advance(
                block.sub, block.sub_norm(z), dt, states[layer], model.clock
            )
            z = z + update
        return token[..., :1] + dt * model.head(z)

    return rollout(last, seq, 1)


def run(root, prior, out, device):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    original = json.loads((prior / "manifest.json").read_text())
    require(source_hashes(cfg) == meta["sources"], "Wrong study sources")
    require(
        original["study"] == meta["identity"] and original["device"] == device,
        "Wrong timing reference",
    )
    by_key = {r["key"]: r for r in records}
    jobs = [by_key[f"switching/{s}/{m}"] for s in cfg["seeds"] for m in rollout_cost.ARMS]
    item = original["data"]
    x, y = open_bank(root, {"dt2": item})["dt2"]
    sizes = (1, original["batch"])
    rng = random.Random(958069)
    rng.shuffle(jobs)
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows = []
    for j, r in enumerate(jobs):
        require(
            r["status"] == "ok" and r["attempt"] == 1 and r["data"]["dt2"] == item, "Wrong trial"
        )
        resource_check(device, root)
        _, seed, arm = r["key"].split("/")
        print(j + 1, r["key"], flush=True)
        path = root / "trials" / r["key"] / "attempt-001"
        net = build_model("switching", cfg["models"][arm], cfg["training"]["width"])
        net.load_state_dict(torch.load(path / "weights.pt", weights_only=True, map_location="cpu"))
        net.eval().to(device)
        key = f"raw/{seed}-{arm}.npz"
        require(
            file_hash(prior / key) == original["files"][key], "Different reference trajectories"
        )
        outputs = {}
        with np.load(prior / key) as data, patch.object(rollout_cost, "response", response):
            for n in rng.sample([1, 2, 3], 3):
                p = np.concatenate(
                    [response(net, u.to(device), n).cpu().numpy() for u in x.split(sizes[1])]
                )
                err = p[:, n - 1 :: n].astype(float) - y.numpy()
                outputs[f"grid{n}"] = p
                for size in rng.sample(sizes, 2):
                    timed, stats = rollout_cost.measure(net, x[:size], n, device)
                    if size == 1:
                        outputs[f"single{n}"] = timed
                        diff = timed - data[f"single{n}"]
                    else:
                        np.testing.assert_array_equal(timed, p[:size])
                        diff = p - data[f"grid{n}"]
                    delta = float(np.abs(diff).max())
                    require(delta < 1e-5, f"Cache discrepancy {delta}")
                    rows.append(
                        dict(
                            trial=r["trial"],
                            model=arm,
                            seed=seed,
                            folds=n,
                            batch=size,
                            rmse=np.sqrt(np.mean(err**2)),
                            check_max_abs=delta,
                            weights=r["files"]["weights.pt"],
                            **stats,
                        )
                    )
        np.savez_compressed(out / key, **outputs)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            device=device,
            timing_reference=file_hash(prior / "manifest.json"),
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/rollout_cost.py",
                    "notes/cached_cost.md",
                    "scripts/cached_cost.py",
                )
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("prior", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(cli.parse_args()))
