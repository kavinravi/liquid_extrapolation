"""Evaluate polynomial lifts and independent tree products on known scalar plants."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from galerkin import encode, generator, transition
from scripts.clock_witness import schedules
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

LAW = {"linear": {}, "cubic": {"cubic": 6.0}, "abs": {"absolute": 6.0}}
DRIVES = np.array([-1, -0.75, -0.5, -0.31, 0, 0.23, 0.51, 0.82, 1])
DURATIONS = np.array([1 / 512, 1 / 128, 1 / 32, 1 / 8, 1 / 2])
MODES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def schedules_by_case():
    cases = {}
    for i, step in enumerate(itertools.product(DRIVES, DURATIONS)):
        cases[f"one_{i}"] = np.linspace(-1, 1, 257), np.array([step])
    rng = np.random.default_rng(195531)
    for tag, length, dt in [
        ("coarse", 32, 1 / 32),
        ("fine", 512, 1 / 512),
        ("fixed", 512, 1 / 8),
        ("varied", 512, None),
        ("long", 4096, 1 / 8),
    ]:
        for i in range(4 if tag == "long" else 8):
            u = rng.choice(DRIVES, length)
            t = rng.choice(DURATIONS, length) if dt is None else np.full(length, dt)
            cases[f"{tag}_{i}"] = (
                (np.zeros(1) if tag == "long" else np.linspace(-1, 1, 33)),
                np.stack([u, t], 1),
            )
    for i, series in enumerate(schedules()):
        cases[f"order_{i}"] = np.zeros(1), series[:, ::2]
    return cases


def exact(x, commands, law):
    z = x
    out = np.empty((len(commands), len(x), 2))
    for i, (u, t) in enumerate(commands):
        a = np.exp(-2 * t)
        e = z - u
        if law == "linear":
            w = a * e
            integral = -e * np.expm1(-2 * t) / 2
        elif law == "abs":
            b = -3 * abs(e) * np.expm1(-2 * t)
            w = a * e / (1 + b)
            integral = np.sign(e) * np.log1p(b) / 6
        elif law == "cubic":
            w = a * e / np.sqrt(1 - 3 * e * e * np.expm1(-4 * t))
            integral = np.arctan2(np.sqrt(3) * (e - w), 1 + 3 * e * w) / (2 * np.sqrt(3))
        else:
            raise ValueError(law)
        z = u + w
        out[i, :, 0] = z
        out[i, :, 1] = u + integral / t
    return out


def tree(seq):
    # Form a product without using the initial state. Pair consecutive operators at each level.
    while len(seq) > 1:
        half = len(seq) // 2 * 2
        seq = [a @ b for a, b in zip(seq[:half:2], seq[1:half:2], strict=True)] + seq[half:]
    return seq[0]


def simulate(x, commands, m, steps):
    start = encode(x, m)
    h = start
    seq = [steps[tuple(pair)] for pair in commands]
    pred = np.empty((len(seq), len(x), 2))
    for i, step in enumerate(seq):
        extended = h @ step[:-1]
        h = extended[:, :-1]
        pred[i, :, 0] = h[:, 1]
        pred[i, :, 1] = extended[:, -1] / commands[i, 1]
    final = start @ tree(seq)[:-1, :]
    diff = np.max(abs(final[:, 1] - pred[-1, :, 0]))
    area = commands[:, 1] @ pred[:, :, 1]
    delta = np.max(abs(final[:, -1] - area))
    if max(diff, delta) > 1e-8 or not np.isfinite(pred).all():
        raise ArithmeticError("Lifted products disagree or overflow")
    return pred, dict(tree_state=diff, tree_area=delta)


def run(out):
    configure()
    out.mkdir(parents=True, exist_ok=False)
    (out / "raw").mkdir()
    files, rows = {}, []

    def save(name, **data):
        f = out / "raw" / (name + ".npz")
        with f.open("xb") as stream:
            np.savez_compressed(stream, **data)
        files[str(f.relative_to(out))] = file_hash(f)

    cases = schedules_by_case()
    save(
        "commands",
        **{k + t: a for k, v in cases.items() for t, a in zip(("_x", "_ut"), v, strict=True)},
    )
    for law, kwargs in LAW.items():
        truth = {k: exact(x, c, law) for k, (x, c) in cases.items()}
        save(law, **truth)
        for m in MODES:
            matrices = {u: generator(u, m, **kwargs) for u in DRIVES}
            bound = max(np.linalg.eigvalsh((g + g.T)[1:, 1:] / 2).max() for g in matrices.values())
            if bound > -1 + 1e-9:
                raise ArithmeticError("Loss of derivative contraction")
            steps = {
                (u, t): transition(matrices[u], t) for u, t in itertools.product(DRIVES, DURATIONS)
            }
            raw = {}
            for name, (x, c) in cases.items():
                pred, checks = simulate(x, c, m, steps)
                raw[name] = pred
                err = abs(pred - truth[name])
                if law == "linear" and err.max() > 1e-8:
                    raise ArithmeticError("Linear control failed")
                row = dict(
                    law=law,
                    modes=m,
                    case=name,
                    steps=len(c),
                    states=len(x),
                    elapsed=c[:, 1].sum(),
                    stability=bound,
                    **checks,
                )
                for i, key in enumerate(("endpoint", "mean")):
                    a = err[:, :, i]
                    row[key + "_peak"] = a.max()
                    row[key + "_rmse"] = np.sqrt(np.mean(a * a))
                    row[key + "_first"] = a[0].max()
                    row[key + "_last"] = a[-1].max()
                if name.startswith("order_"):
                    row["query"] = pred[-1, 0, 1] * 0.6
                    row["truth"] = truth[name][-1, 0, 1] * 0.6
                rows.append(row)
            save(f"{law}_{m}", **raw)
            print(law, m, max(r["endpoint_peak"] for r in rows[-len(cases) :]), flush=True)
    write_csv(out / "scores.csv", rows)
    files["scores.csv"] = file_hash(out / "scores.csv")
    src = [
        "scripts/galerkin_scores.py",
        "galerkin/__init__.py",
        "notes/galerkin_protocol.md",
        "scripts/clock_witness.py",
        "scripts/compare.py",
    ]
    write_json(
        out / "manifest.json", dict(files=files, sources={p: file_hash(ROOT / p) for p in src})
    )
    print(len(rows), "records", len(files), "files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
