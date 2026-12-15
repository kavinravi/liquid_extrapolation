"""Separate common output drift, wrong pulse gain and numerical coincidences."""

import argparse
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.storage import open_bank
from resonance import CASES, Oscillator, Switched, installed, law, simulate
from scripts.alias_scores import geometry, rms
from scripts.compare import write_csv
from scripts.pulse_reference import identify
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def paired(x, y, forecast):
    """Commands are paired in opposite halves. Only the first, signed pulse can differ."""
    left, right = np.split(x, 2)
    a, b = np.split(forecast[:, -1, 0].astype(float), 2)
    z, minus = np.split(y[:, -1, 0].astype(float), 2)
    u = left[:, 0, 0].astype(float)
    if not (
        np.array_equal(left[:, 1:], right[:, 1:])
        and np.array_equal(left[:, 0, 1:], right[:, 0, 1:])
        and np.array_equal(u, -right[:, 0, 0])
        and (u > 0).all()
        and np.array_equal(z, -minus)
    ):
        raise ValueError("Expected opposite pulses and identical schedules")
    g = geometry(z, minus, a, b)
    odd = (a - b) / 2
    valid = z != 0
    return dict(
        drift=g["midpoint_error"],
        response_error=g["contrast_error"],
        signed_ratio=odd @ z / (z @ z) if valid.any() else None,
        input_gain=rms(odd) / rms(u),
        needed_gain=rms(z) / rms(u),
        coincident=np.mean(a == b),
        correct_order=np.mean((odd * z)[valid] > 0) if valid.any() else None,
        both_signs=np.mean(((a * z > 0) & (b * z < 0))[valid]) if valid.any() else None,
    )


def measure(bank, pred):
    levels = {}
    for split, (x, y) in bank.items():
        y = y.double().numpy()
        v = pred[split]
        if v.shape != y.shape or not np.isfinite(v).all():
            raise ValueError("Malformed forecast")
        err = v - y
        levels[split] = dict(
            rmse=rms(err),
            terminal=rms(err[:, -1]),
            zero=rms(y),
            terminal_zero=rms(y[:, -1]),
            peak=np.max(np.abs(v)),
        )
        if split.startswith(("pulse", "reverse")):
            levels[split].update(paired(x.numpy(), y, v))
    return levels


def fitted(net):
    if isinstance(net, Oscillator):
        return dict(zip(("d", "g", "eta"), map(float, net.values()), strict=True))
    if isinstance(net, Switched):
        a, b = (4 * net.a).numpy()
        cycle = a @ b
        return dict(
            spectral_radius=np.max(np.abs(np.linalg.eigvals(cycle))),
            aligned=-cycle[0, 0],
            cycle32=np.linalg.matrix_power(cycle, 32)[0, 0],
        )
    return {}


@torch.inference_mode()
def run(name):
    configure()
    root, meta, records, previous = load_resumed(name)
    cfg = meta["config"]
    out = root.parent / (name + "_scores")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, estimates = [], []
    for seed in cfg["seeds"]:
        for task in cfg["tasks"]:
            prefix = f"{task}/{seed}/"
            data = records[prefix + cfg["baseline"]]["data"]
            bank = open_bank(root, data)
            params, coeff, counts = identify(*bank.pop("train"))
            d, g, eta = law(seed, task == CASES[1])
            context = dict(task=task, seed=seed, true_d=d, true_g=g, true_eta=eta)
            estimates.append(
                dict(**context, model="regression", d=params[0], g=params[1], eta=params[2])
            )
            ref = {k: simulate(x.double(), *params).numpy() for k, (x, _) in bank.items()}
            np.savez_compressed(
                raw / f"{task}-{seed}-regression.npz", **ref, coeff=coeff, counts=counts
            )
            ref_levels = measure(bank, ref)
            id_score = ref_levels["id"]
            for k, row in ref_levels.items():
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        model="regression",
                        precision=64,
                        split=k,
                        qualified=id_score["rmse"] < id_score["zero"] / 2,
                        **row,
                    )
                )
            for model, spec in cfg["models"].items():
                rec = records[prefix + model]
                if rec["data"] != data:
                    raise ValueError("Unpaired data")
                fit = root / "trials" / rec["key"] / f"attempt-{rec['attempt']:03}"
                with np.load(fit / "predictions.npz") as saved:
                    pred = dict(saved)
                net = build_model(task, spec, cfg["training"]["width"]).eval()
                net.load_state_dict(
                    torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
                )
                net.double()
                estimates.append(dict(**context, model=model, **fitted(net)))
                fp64 = {k: net(x.double()).numpy() for k, (x, _) in bank.items()}
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **fp64)
                for bits, outputs in ((32, pred), (64, fp64)):
                    for k, row in measure(bank, outputs).items():
                        if bits == 32 and row["terminal"] != rec["metrics"][k]["terminal"]:
                            raise ValueError("Terminal score mismatch")
                        rows.append(
                            dict(
                                task=task,
                                seed=seed,
                                model=model,
                                precision=bits,
                                split=k,
                                qualified=rec["id_ok"],
                                **row,
                            )
                        )
            print(seed, task, flush=True)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "parameters.csv", estimates)
    sources = [
        Path(__file__),
        ROOT / "scripts/resumed_study.py",
        ROOT / "scripts/alias_scores.py",
        ROOT / "scripts/pulse_reference.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["resonance_pilot", "gain_pilot", "resonance_replication"])
    with installed():
        run(parser.parse_args().study)
