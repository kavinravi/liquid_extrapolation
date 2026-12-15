"""Evaluate fixed checkpoints on the binary32 block-separation construction."""

import argparse
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.storage import open_bank
from resonance import installed, law, simulate
from scripts.alias_scores import geometry
from scripts.compare import write_csv
from scripts.pulse_bits import LEVELS, calibrate, distinguish, examples
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def metrics(y, pred, cycles):
    if pred.shape != y.shape or cycles not in (16, 32, 48, 90):
        raise ValueError("Unexpected horizon or shapes")
    k = 8 + 2 * cycles
    a, b = np.split(y[:, k, 0].astype(float), 2)
    u, v = np.split(pred[:, k, 0].astype(float), 2)
    if not np.isfinite(pred[:, : k + 1]).all():
        return dict(finite=False)
    if not np.all(a * b < 0):
        raise ValueError("Missing opposite labels")
    return dict(
        finite=True,
        **geometry(a, b, u, v),
        both_signs=np.mean((a * u > 0) & (b * v > 0)),
        coincident=np.mean(u == v),
        peak=float(np.max(np.abs(pred[:, : k + 1]))),
    )


@torch.inference_mode()
def run(name):
    configure()
    root, meta, records, previous = load_resumed(name)
    cfg = meta["config"]
    out = root.parent / (name + "_stress")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, parameters = [], []
    task = "kick_nonlinear"
    for seed in cfg["seeds"]:
        prefix = f"{task}/{seed}/"
        data = records[prefix + cfg["baseline"]]["data"]
        train = open_bank(root, {"train": data["train"]})["train"]
        estimates = calibrate(*train)
        truth = law(seed, True)
        bank = {}
        arrays = {}
        for k in LEVELS:
            blocks = examples(seed, k)
            x, y = bank[k] = distinguish(truth, blocks)
            arrays.update({f"blocks{k}": blocks, f"x{k}": x.numpy(), f"y{k}": y.numpy()})
        np.savez_compressed(raw / f"{seed}-data.npz", **arrays)

        def trial(model, bits, fn, qualified):
            predictions = {}
            for k, (x, y) in bank.items():
                pred = fn(x).numpy()
                predictions[f"pred{k}"] = pred
                for n in (16, 32, 48, 90):
                    rows.append(
                        dict(
                            seed=seed,
                            model=model,
                            qualified=qualified,
                            bits=bits,
                            exponent=k,
                            cycles=n,
                            **metrics(y.numpy(), pred, n),
                        )
                    )
            np.savez_compressed(raw / f"{seed}-{model}-{bits}.npz", **predictions)

        for model, params in {"known": truth, **estimates}.items():
            parameters.append(
                dict(
                    seed=seed,
                    model=model,
                    d=params[0],
                    g=params[1],
                    eta=params[2],
                    max_error=max(abs(u - v) for u, v in zip(params, truth, strict=True)),
                )
            )
            for bits in (32, 64):
                trial(
                    model,
                    bits,
                    lambda x, p=params, b=bits: simulate(x if b == 32 else x.double(), *p),
                    None,
                )
        for model, spec in cfg["models"].items():
            rec = records[prefix + model]
            if rec["data"] != data:
                raise ValueError("Unpaired training data")
            fit = root / "trials" / rec["key"] / f"attempt-{rec['attempt']:03}"
            net = build_model(task, spec, cfg["training"]["width"]).eval()
            net.load_state_dict(
                torch.load(fit / "weights.pt", map_location="cpu", weights_only=True)
            )
            trial(model, 32, net, rec["id_ok"])
            net.double()
            trial(model, 64, lambda x, m=net: m(x.double()), rec["id_ok"])
        print(seed, flush=True)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "parameters.csv", parameters)
    sources = [
        Path(__file__),
        *(
            ROOT / "scripts" / (s + ".py")
            for s in ["pulse_bits", "pulse_reference", "alias_scores", "resumed_study"]
        ),
        ROOT / "notes/pulse_bits.md",
        ROOT / "notes/pulse_stress.md",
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
    parser.add_argument("study", choices=["resonance_replication", "driven_replication"])
    with installed():
        run(parser.parse_args().study)
