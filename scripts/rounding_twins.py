"""Find different gains that agree on every training label and disagree after cancellation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from extension.flow import STEP
from harness.storage import open_bank, read_record
from resonance import law, simulate
from scripts.compare import write_csv
from scripts.rounding import certify, setup, trajectory
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def digest(x):
    return hashlib.sha256(x.tobytes(order="C")).hexdigest()


def position(params, x):
    fixed = setup(params, len(x))
    pulse = np.ldexp(x[:, 0].astype(float), fixed[0])
    z = trajectory(fixed, pulse.tolist(), x[:, 1].astype(int).tolist())
    return np.array([q / fixed[1] for q in z])


def challenge(a, b):
    x = np.zeros((391, 3), np.float32)
    x[:, 2] = STEP
    x[1::2, 1] = 1
    x[0, 0] = 0.25
    for j in (2, 4, 6):
        q, r = (position(p, x[: j + 1])[-1] for p in (a, b))
        x[j, 0] = -(q + r) / 2
    exact = np.stack([position(p, x) for p in (a, b)]).astype(np.float32)
    commands = torch.from_numpy(x[None])
    actual = np.stack([simulate(commands.double(), *p)[0, :, 0].float().numpy() for p in (a, b)])
    if np.max(np.abs(x[:, 0])) > 0.6:
        raise ArithmeticError("Pulse out of range")
    for p, z in zip((a, b), exact, strict=True):
        certify(x[None], z[None, :, None], p)
    return x, exact, actual


def alternate(x, y, params):
    d, g, eta = params
    commands = torch.from_numpy(x).double()
    for k in range(41, 53):
        for sign in (1, -1):
            other = d, g + sign * 2.0 ** (-k), eta
            if not (1.25 <= other[1] <= 1.5):
                continue
            test = simulate(commands, *other).float().numpy()
            changes = int(np.count_nonzero(test.view(np.uint32) != y.view(np.uint32)))
            yield (
                other,
                dict(exponent=k, sign=sign, gain=other[1], changed=changes, sha256=digest(test)),
            )
            if changes == 0:
                return


def evaluate(seed, x, y, raw):
    original = law(seed, True)
    if digest(simulate(torch.from_numpy(x).double(), *original).float().numpy()) != digest(y):
        raise ValueError("Original train labels do not replay")
    log = []
    result = dict(
        seed=seed,
        d=original[0],
        g=original[1],
        eta=original[2],
        labels=int(y.size),
        train_x=digest(x),
        train_y=digest(y),
        matched=False,
        certified=False,
    )
    for other, entry in alternate(x, y, original):
        log.append(dict(seed=seed, **entry))
        if entry["changed"]:
            continue
        result.update(
            matched=True,
            alternate=other[1],
            delta=other[1] - original[1],
            alternate_y=entry["sha256"],
        )
        commands, exact, actual = challenge(original, other)
        np.savez_compressed(raw / f"{seed}.npz", x=commands, exact=exact, simulated=actual)
        result.update(
            terminal_a=float(exact[0, -1]),
            terminal_b=float(exact[1, -1]),
            half_gap=abs(float(exact[0, -1]) - float(exact[1, -1])) / 2,
            sim_half_gap=abs(float(actual[0, -1]) - float(actual[1, -1])) / 2,
            rounding_diff=float(np.max(abs(actual.astype(float) - exact))),
            test_x=digest(commands),
            test_y=digest(exact),
        )
        try:
            for prefix, values in (("original", original), ("other", other)):
                cert = certify(x, y, values)
                result.update({f"{prefix}_{k}": v for k, v in cert.items()})
            result["certified"] = True
        except ArithmeticError as error:
            result["failure"] = str(error)
        break
    return result, log


@torch.inference_mode()
def run(name):
    configure()
    root = ROOT / "results/local" / name
    out = root.parent / (name + "_twins")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((root / "manifest.json").read_text())
    rows, logs, paths = [], [], []
    records = {}
    for seed in manifest["config"]["seeds"]:
        record = root / "trials" / "kick_nonlinear" / str(seed) / "gru/attempt-001/record.json"
        rec = read_record(record)
        if rec["study"] != manifest["identity"] or rec["key"] != f"kick_nonlinear/{seed}/gru":
            raise ValueError("Wrong parent study")
        records[str(seed)] = file_hash(record)
        x, y = open_bank(root, {"train": rec["data"]["train"]})["train"]
        row, log = evaluate(seed, x.numpy(), y.numpy(), raw)
        rows.append(row)
        logs.extend(log)
        if row["matched"]:
            with np.load(raw / f"{seed}.npz") as arrays:
                xx, ideal, sim = (arrays[k] for k in ("x", "exact", "simulated"))
            for j, (u, m, t) in enumerate(xx):
                paths.append(
                    dict(
                        seed=seed,
                        index=j,
                        pulse=u.item(),
                        mode=int(m),
                        duration=t.item(),
                        q_a=ideal[0, j].item(),
                        q_b=ideal[1, j].item(),
                        sim_a=sim[0, j].item(),
                        sim_b=sim[1, j].item(),
                    )
                )
        print(
            seed,
            row["matched"],
            row["certified"],
            row.get("half_gap"),
            row.get("failure"),
            flush=True,
        )
    write_csv(out / "scores.csv", rows)
    write_csv(out / "search.csv", logs)
    if paths:
        write_csv(out / "paths.csv", paths)
    sources = [
        Path(__file__),
        ROOT / "scripts/rounding.py",
        ROOT / "notes/rounding.md",
        ROOT / "resonance/__init__.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=manifest["identity"],
            training_records=records,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["resonance_replication", "driven_replication"])
    run(parser.parse_args().study)
