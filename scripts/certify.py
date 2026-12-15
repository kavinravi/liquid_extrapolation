"""Enumerate the reachable quantized states of the point-context CfCs and GRUs."""

import argparse
import json
import lzma
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from extension.composition import SIZES, model
from scripts.certcheck import check_network
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

RESOLUTIONS = (1, 2, 4, 8, 16, 32, 64)


def make_step(net, n):
    net = net.cpu().eval().double()
    z = net.embed(torch.eye(n + 3, dtype=torch.float64))
    z = z + net.first(z)
    u = net.norm(z)
    if net.kind == "gru":
        u = u + net.time_vector

    def step(codes, symbols, m):
        h = torch.from_numpy(codes).double() / m
        x = u[symbols]
        if net.kind == "gru":
            y = net.cell(x[:, None], h[None])[0][:, 0]
        elif net.kind == "cfc":
            hidden = F.silu(net.cell.backbone(torch.cat((x, h), -1)))
            p, q, a, b = net.cell.heads(hidden).chunk(4, -1)
            gate = (0.24 * a + b).sigmoid()
            y = p.tanh() * (1 - gate) + q.tanh() * gate
        else:
            raise ValueError(net.kind)
        scaled = m * y
        q = scaled.round()
        logits = net.head(z[symbols] + q / m)
        assert logits.isfinite().all() and y.isfinite().all() and q.abs().max() <= m
        values, indices = logits.topk(2)
        return (
            q.to(torch.int8).numpy(),
            indices[:, 0].numpy(),
            float((values[:, 0] - values[:, 1]).min()),
            float((0.5 - (scaled - q).abs()).min()),
        )

    return step


def successors(label, n):
    second = (-label) % 4 if n == 4 else 1 - label if label < 2 else label
    return label, (label + 1) % n, second


def search(step, d, n, m, limit=16384):
    if not 1 <= m <= 127 or limit < n:
        raise ValueError("Invalid finite grid or search bound")
    root_states, outputs, margin, boundary = step(np.zeros((n, d), dtype=np.int8), np.arange(n), m)
    codes = [v.copy() for v in root_states]
    labels = list(range(n))
    parents = [(-1, i) for i in range(n)]
    known = {(h.tobytes(), i): i for i, h in enumerate(codes)}
    edges = np.full((limit, 3), -1, dtype=np.int32)
    predicted = np.full((limit, 3), -1, dtype=np.int8)

    def result(status, word=None):
        stats = dict(
            status=status,
            states=len(codes),
            checked=int((predicted >= 0).sum() + n),
            logit_margin=margin,
            boundary_steps=boundary,
            witness=word,
        )
        graph = dict(
            roots=np.arange(n),
            codes=np.stack(codes),
            labels=np.array(labels),
            edges=edges[: len(codes)],
            output=predicted[: len(codes)],
            initial_output=outputs,
        )
        return stats, graph

    for i, y in enumerate(outputs):
        if i != y:
            return result("counterexample", [i])
    cursor = 0
    while cursor < len(codes):
        stop = min(cursor + 512, len(codes))
        states = np.repeat(np.stack(codes[cursor:stop]), 3, axis=0)
        next_h, y, gap, distance = step(states, np.tile(np.arange(n, n + 3), stop - cursor), m)
        margin, boundary = min(margin, gap), min(boundary, distance)
        for j in range(cursor, stop):
            for a, y_true in enumerate(successors(labels[j], n)):
                ix = 3 * (j - cursor) + a
                predicted[j, a] = y[ix]
                if y[ix] != y_true:
                    word = [a]
                    p = j
                    while p >= 0:
                        p, act = parents[p]
                        word.append(act)
                    return result("counterexample", word[::-1])
                pair = (next_h[ix].tobytes(), y_true)
                if pair not in known:
                    if len(codes) == limit:
                        return result("limit")
                    known[pair] = len(codes)
                    labels.append(y_true)
                    codes.append(next_h[ix].copy())
                    parents.append((j, a))
                edges[j, a] = known[pair]
        cursor = stop
    return result("closed")


@torch.inference_mode()
def certify(base, ledger, out):
    out.mkdir(exist_ok=False, parents=True)
    summary = json.loads(lzma.decompress(ledger.read_bytes()))
    results = []
    for r in summary["runs"]:
        arm, cfg = r["arm"], r["config"]
        if arm not in ("point_cfc", "point_gru"):
            continue
        task, seed = cfg["task"], cfg["seed"]
        n = SIZES[task]
        source = base / r["key"] / arm / "weights.pt"
        assert file_hash(source) == r["files"]["weights.pt"]
        net = model(arm, cfg)
        net.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        step = make_step(net, n)
        weights = {k: v.numpy() for k, v in net.state_dict().items()}
        name = f"{task}-{arm}-{seed}"
        for m in RESOLUTIONS:
            stats, graph = search(step, cfg["width"], n, m)
            if stats["status"] == "closed":
                assert stats["logit_margin"] > 0 and stats["boundary_steps"] > 0
                check_network(graph, weights, arm, n, m)
            target = out / f"{name}-{m}.npz"
            np.savez_compressed(target, **graph)
            results.append(
                dict(
                    task=task,
                    seed=seed,
                    arm=arm,
                    m=m,
                    file=target.name,
                    sha256=file_hash(target),
                    source=r["files"]["weights.pt"],
                    **stats,
                )
            )
            print(name, m, stats["status"], stats["states"], flush=True)
    write_json(
        out / "certificates.json",
        dict(
            results=results,
            ledger=file_hash(ledger),
            torch=torch.__version__,
            scripts={
                p: file_hash(ROOT / p)
                for p in ("notes/certification.md", "scripts/certify.py", "scripts/certcheck.py")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    configure()
    certify(**vars(parser.parse_args()))
