"""Look for concrete action-word errors, independent of the finite search budget."""

import argparse
import itertools
import json
import lzma
from pathlib import Path

import numpy as np
import torch

from extension.composition import encode, model, SIZES
from scripts.certcheck import numpy_cell
from scripts.certify import make_step
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

MOTIFS = ((0,), (1,), (2,), (1, 2), (2, 0), (1, 0), (1, 2, 0), (2, 0, 0, 0, 0))


def words(task):
    n = SIZES[task]
    cases = []
    for start in range(n):
        for a, b in itertools.product(range(3), repeat=2):
            for motif in MOTIFS:
                tail = (motif * 192)[:192]
                cases.append((start, a, b, *tail))
    raw = torch.tensor(cases)
    return encode(task, raw[:, 0], raw[:, 1:])


def witness(tokens, y, logits, n):
    hit = np.argwhere(logits.argmax(-1) != y)
    if not len(hit):
        return None
    row, t = hit[hit[:, 1].argmin()]
    scores = np.sort(logits[row, t])
    return dict(
        example=int(row),
        length=int(t + 1),
        initial=int(tokens[row, 0]),
        action=(tokens[row, 1 : t + 1] - n).tolist(),
        truth=int(y[row, t]),
        predicted=int(logits[row, t].argmax()),
        margin=float(scores[-1] - scores[-2]),
    )


@torch.inference_mode()
def run(base):
    out = base / "witnesses"
    out.mkdir(exist_ok=False)
    ledger = base / "composition.json.xz"
    fits = json.loads(lzma.decompress(ledger.read_bytes()))["runs"]
    records = []
    cases = {}
    for task in SIZES:
        x, y = words(task)
        cases[task] = (x, y.numpy())
        np.savez(out / (task + ".npz"), x=x.numpy(), y=y.numpy())
    for r in fits:
        cfg, arm = r["config"], r["arm"]
        if arm not in ("point_gru", "point_cfc"):
            continue
        task, seed = cfg["task"], cfg["seed"]
        x, y = cases[task]
        n = SIZES[task]
        tokens = x[..., :-1].argmax(-1).numpy()
        file = base / "runs/composition" / r["key"] / arm / "weights.pt"
        assert file_hash(file) == r["files"]["weights.pt"]
        net = model(arm, cfg).eval()
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        raw = net(x).numpy()
        full = net.double()(x.double()).numpy()
        independent = numpy_cell({k: v.numpy() for k, v in net.state_dict().items()}, arm, n)
        step = make_step(net, n)
        h = np.zeros((len(x), 64), np.int8)
        trace = []
        for symbol in tokens.T:
            code, logits = independent(h.astype(float) / 8, symbol, 8)
            h, classes, _, _ = step(h, symbol, 8)
            assert np.array_equal(h, code) and np.array_equal(classes, logits.argmax(-1))
            trace.append(logits)
        outputs = dict(original32=raw, original64=full, quantized8=np.stack(trace, axis=1))
        saved = out / f"{task}-{seed}-{arm}.npz"
        np.savez(saved, **outputs)
        for kind, value in outputs.items():
            assert np.isfinite(value).all() and value.shape == (*y.shape, n)
            bad = witness(tokens, y, value, n)
            records.append(
                dict(
                    task=task,
                    seed=seed,
                    arm=arm,
                    mode=kind,
                    n=len(y),
                    length=y.shape[1],
                    weights=r["files"]["weights.pt"],
                    raw_sha256=file_hash(saved),
                    inputs=file_hash(out / (task + ".npz")),
                    first=bad,
                    exact=float(np.all(value.argmax(-1) == y, axis=1).mean()),
                )
            )
        print(
            task,
            seed,
            arm,
            [None if not a["first"] else a["first"]["length"] for a in records[-3:]],
            flush=True,
        )
    assert len(records) == 96
    write_json(
        out / "witnesses.json",
        dict(
            ledger=file_hash(ledger),
            driver=file_hash(ROOT / "scripts/witnesses.py"),
            motifs=MOTIFS,
            records=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    configure()
    run(parser.parse_args().base)
