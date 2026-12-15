"""Test equal-length words representing the identity in each group action."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np
import torch

from extension.composition import SIZES, encode, model
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def continuations(task, initial, seed):
    g = torch.Generator().manual_seed(61_000_000 + seed)
    n = len(initial)
    choose = torch.randint(2, (n, 8, 1), generator=g)
    mixed = 2 * ((torch.arange(20) >= 10).long() + choose).remainder(2)
    out = {}
    for j, name in enumerate(("idle", "rotate", "involution", "mixed")):
        actions = mixed.flatten(1) if j == 3 else torch.full((n, 160), j)
        x, y = encode(task, initial, actions)
        assert (y[:, 20::20] == initial[:, None]).all()
        out[name] = (x[:, 1:], y[:, 1:])
    return out


@torch.inference_mode()
def run(base, ledger, out, device):
    out.mkdir(exist_ok=False, parents=True)
    summary = json.loads(lzma.decompress(ledger.read_bytes()))
    records = []
    inputs = {}
    for r in summary["runs"]:
        cfg, arm = r["config"], r["arm"]
        task, seed = cfg["task"], cfg["seed"]
        name = f"{task}-{seed}"
        folder = base / r["key"] / arm
        if name not in inputs:
            bank = base / "data" / (r["data"]["id"] + ".npz")
            assert file_hash(bank) == summary["data"][r["data"]["id"]]["sha256"]
            with np.load(bank) as f:
                x, y = (torch.from_numpy(f[k][:128]) for k in ("x", "y"))
            words = continuations(task, y[:, -1], seed)
            cases = {k: (torch.cat((x, a), 1), torch.cat((y, b), 1)) for k, (a, b) in words.items()}
            inputs[name] = cases
            np.savez(
                out / (name + ".npz"),
                **{
                    k + "_" + j: e.numpy()
                    for k, p in cases.items()
                    for j, e in zip(("x", "y"), p, strict=True)
                },
            )
        assert file_hash(folder / "weights.pt") == r["files"]["weights.pt"]
        net = model(arm, cfg).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
        )
        net.to(device)
        logits = {}
        scores = {}
        finals = []
        with np.load(folder / "predictions.npz") as f:
            prefix = f["id"][:128]
        for word, (x, y) in inputs[name].items():
            p = net(x.to(device)).cpu().numpy()
            assert p.shape == (*y.shape, SIZES[task]) and np.isfinite(p).all()
            logits[word] = p
            ok = p.argmax(-1) == y.numpy()
            scores[word + "_prefix_delta"] = float(np.max(np.abs(p[:, :24] - prefix)))
            scores[word + "_prefix_flips"] = int((p[:, :24].argmax(-1) != prefix.argmax(-1)).sum())
            for length in (20, 40, 80, 160):
                scores[f"{word}_{length}"] = float(ok[:, 23 + length].mean())
            scores[word + "_trace"] = float(ok[:, 24:].all(1).mean())
            finals.append(ok[:, -1])
        scores["all_four"] = float(np.stack(finals).all(0).mean())
        file = out / (name + "-" + arm + ".npz")
        np.savez(file, **logits)
        records.append(
            dict(
                task=task,
                seed=seed,
                arm=arm,
                file=file.name,
                sha256=file_hash(file),
                input_sha256=file_hash(out / (name + ".npz")),
                **scores,
            )
        )
    write_json(
        out / "rewrites.json",
        dict(
            records=records,
            device=device,
            source=file_hash(Path(__file__)),
            ledger=file_hash(ledger),
            protocol=file_hash(ROOT / "notes/rewrites.md"),
        ),
    )
    print(
        len(records),
        "fits checked, maximum prefix flips",
        max(r["idle_prefix_flips"] for r in records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    configure()
    run(**vars(parser.parse_args()))
