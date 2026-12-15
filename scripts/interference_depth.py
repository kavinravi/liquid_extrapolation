"""Replay mixed controllers with matched two-pass and signed-scan continuations."""

import argparse
import json
from pathlib import Path
import numpy as np

from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from interference import HALF, installed
from scripts.compare import write_csv
from scripts.interference_scores import rms
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SPLITS = ("id", "cross", "wide", "small8", "large8", "large16")
MODELS = ("shared", "state", "swiglu", "cfc", "gru", "liquid", "affine")


def controls(x):
    x = x.astype(float)
    z, v = x[:, 0, :2].T * HALF
    pz = pv = np.ones(len(x))
    pw = last = area = np.zeros(len(x))
    prior = x[:, 0, 3].astype(bool)
    out = []
    for bit, read, h in x[..., 3:].transpose(1, 2, 0):
        b = bit.astype(bool)
        px, py = np.where(b, pv, pz), np.where(b, pz, pv)
        guess = np.sqrt(py) * np.exp(1j * np.where(b, z, v))
        switch = b != prior
        out.append((b, read, h, py - 1, -last * switch, -(np.sin(area) ** 2) * switch, guess))
        area = (1 - h) * HALF - np.where(switch, 0.0, area)
        z, v = np.where(b, z, z + v), np.where(b, z + v, v)
        last, prior = np.sin((1 - h) * HALF) ** 2, b
        px, pw = (1 - last) * px + last * pw, last * px + (1 - last) * pw
        pz, pv = np.where(b, pz, px), np.where(b, px, pv)
    return out


def evaluate(x, control, beta, *, direction=None, power=None):
    z, v = np.exp(1j * HALF * x[:, 0, :2].astype(float)).T
    w = np.zeros(len(x), complex)
    outputs = []
    held = []
    for i, (b, read, h, q, local, _, _) in enumerate(control):
        a, y = np.where(b, v, z), np.where(b, z, v)
        held.append(y)
        field = y if direction is None else direction[:, i]
        p = np.abs(field)
        term = p * p - 1 if power is None else power[:, i]
        g = 1 + beta[:, i, 0] * term + beta[:, i, 1] * q + beta[:, i, 2] * local
        t = HALF * h * g
        dt = read * t
        obs = -np.cos(dt * p) * w + dt * np.sinc(dt * p / np.pi) * field * a
        outputs.append((obs * y).real)
        c = np.cos(t * p)
        s = t * np.sinc(t * p / np.pi)
        u, w = -c * w + s * field * a, c * a + s * field.conj() * w
        z, v = np.where(b, z, u), np.where(b, u, v)
    norm = np.abs(z) ** 2 + np.abs(v) ** 2 + np.abs(w) ** 2
    require(np.max(np.abs(norm - 2)) < 1.0e-11, "Loss of norm")
    return np.stack(outputs, 1), np.stack(held, 1)


def alternatives(x, beta, depth):
    controls_ = controls(x)
    full, _ = evaluate(x, controls_, beta)
    bit = x[..., 3]
    switches = (bit[:, 1:] != bit[:, :-1]).cumsum(1)
    counts = np.pad(switches, ((0, 0), (1, 0)))
    signed = np.stack([c[5] for c in controls_], 1)
    guess = np.stack([c[6] for c in controls_], 1)
    power = np.zeros_like(signed)
    yield "full", full
    yield "signed", evaluate(x, controls_, beta, power=signed)[0]
    for i in range(1, depth + 1):
        scan, guess = evaluate(x, controls_, beta, direction=guess)
        cached, previous = evaluate(x, controls_, beta, power=power)
        power = abs(previous) ** 2 - 1
        mask = counts < i
        for name, y in (("scan", scan), ("cache", cached)):
            require(np.max(np.abs(y[mask] - full[mask])) < 2.0e-10, "Violation of switch bound")
            yield name + str(i), y


def measure(bank, path):
    arrays = {}
    rows = []
    with np.load(path, allow_pickle=False) as data:
        for k in SPLITS:
            x, y = bank[k]
            rates = data[k + "_rates"]
            ref = data[k + "_double"]
            depth = x.shape[1] if k.startswith("large") else 4
            for name, value in alternatives(x.numpy(), rates, depth):
                if (
                    name == "full"
                    or k in ("id", "cross", "wide")
                    and name not in ("scan1", "cache1")
                ):
                    np.testing.assert_allclose(value, ref, rtol=0, atol=2.0e-10)
                arrays[k + "_" + name] = value
                rows.append(
                    dict(
                        split=k,
                        rule=name,
                        terminal=rms(value[:, -1] - y[:, -1, 0].numpy()),
                        discrepancy=rms(value[:, -1] - ref[:, -1]),
                        peak=np.max(np.abs(value - ref)),
                    )
                )
    return rows, arrays


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
        require(meta["sources"] == source_hashes(meta["config"]), "Source mismatch")
        scores = root.with_name(root.name + "_scores")
        source = scores / "manifest.json"
        parent = json.loads(source.read_text())
        require(parent["study"] == meta["identity"], "Study mismatch")
        raw = out / "raw"
        raw.mkdir(parents=True)
        rows = []
        prior = None
        for r in records:
            task, seed, model = r["key"].split("/")
            require(r["status"] == "ok", "Missing fit")
            if model not in MODELS:
                continue
            if (task, seed) != prior:
                prior = task, seed
                bank = open_bank(root, r["data"])
                print(task, seed, flush=True)
            f = "raw/" + r["trial"] + ".npz"
            require(file_hash(scores / f) == parent["files"][f], "Changed rate array")
            data, arrays = measure(bank, scores / f)
            np.savez_compressed(out / f, **arrays)
            for record in data:
                rows.append(dict(task=task, seed=seed, model=model, trial=r["trial"], **record))
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            rate_source=file_hash(source),
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/interference_scores.py",
                    "scripts/interference_depth.py",
                    "interference/__init__.py",
                )
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(rows), "continuations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
