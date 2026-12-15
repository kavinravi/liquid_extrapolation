"""Condition on a drive history to score every sign sequence for tracer-blind clocks."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

from harness import TASKS
from harness.models import build_model
from harness.plan import source_hashes
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from study.run import configure, file_hash, resource_check, write_json
from volume import ACTUATORS, LAWS, Clock, flux, installed, reference
from volume.diagnostics import cube, kernel, probes, rank_bound


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(float)))))


def identify(x, y, law):
    """Small, deterministic nonlinear least-squares control with known transport readout."""
    start, lower, upper = [1.5, 0.45], [0.4, 0.1], [6.0, 0.85]
    if law != "linear":
        adaptive = law == "adaptive"
        start.append(0 if adaptive else 1)
        lower.append(-2 if adaptive else 0.05)
        upper.append(2 if adaptive else 8)
    trace = []

    def residual(p):
        values = flux(x, reference(x, law, *p)) - y
        trace.append([*p, rms(values)])
        return values.ravel()

    t = time.perf_counter()
    result = least_squares(residual, start, bounds=(lower, upper), x_scale="jac", max_nfev=100)
    info = dict(
        seconds=time.perf_counter() - t,
        success=bool(result.success),
        calls=len(trace),
        train=rms(result.fun),
    )
    return result.x, np.array(trace), info


def conditional(x, predicted, truth, speed, paths, split):
    dt = x[..., 2]
    true_speed, matrix = truth
    approx = kernel(dt, speed)
    error = approx - matrix
    mse, sup, row, witness = cube(error)
    output = np.einsum("ijk,ik->ij", approx, x[..., 1])
    diff = np.abs(output - predicted)
    if diff.max() > 2e-6:
        raise ValueError(f"Inconsistent clock readout at {split}, max difference {diff.max()}")
    hi = np.einsum("bij,bj->bi", approx, witness)
    target = np.einsum("bij,bj->bi", matrix, witness)
    np.testing.assert_allclose((hi - target)[np.arange(len(x)), row], sup, atol=2e-12)
    phase = ((speed - true_speed) * dt).cumsum(1)
    for name, values in dict(
        speed=speed,
        phase=phase,
        mse=mse,
        sup=sup,
        row=row,
        signs=witness,
        witness_prediction=hi,
        witness_target=target,
    ).items():
        paths[f"{split}_{name}"] = values
    return dict(
        conditional=float(np.sqrt(mse.mean())),
        worst=float(sup.max()),
        mean_worst=float(sup.mean()),
        speed_rmse=rms(speed - true_speed),
        volume_rmse=rms(phase),
        discrepancy=float(diff.max()),
    )


def analyze_model(data, guess, speed_fn, truth, tags, paths):
    rows = []
    for split, (x, y) in data.items():
        p = guess[split]
        if not np.isfinite(p).all() or p.shape != y.shape:
            raise ValueError(f"Unexpected prediction at {split}")
        paths[split + "_prediction"] = p
        scores = dict(rmse=rms(p - y), peak=float(np.abs(p - y).max()))
        if split == "held":
            aggregated = p.reshape(*guess["id"].shape, 4).mean(-1)
            scores.update(
                recombined=rms(aggregated - data["id"][1]), drift=rms(aggregated - guess["id"])
            )
        if split == "order":
            scores.update(
                first=p[0, -1], second=p[1, -1], last_error=float(np.abs(p[:, -1] - y[:, -1]).max())
            )
        if split == "rank":
            scores.update(rank_probe=rank_bound(p[:, -1]), rank_floor=rank_bound(y[:, -1]))
        if speed_fn is not None:
            scores.update(conditional(x, p, truth[split], speed_fn(x), paths, split))
        rows.append(dict(**tags, split=split, **scores))
    return rows


def evaluate_model(net, bank, batch, device):
    def apply(x, func):
        return torch.cat(
            [func(y.to(device)).cpu() for y in torch.from_numpy(x).split(batch)]
        ).numpy()

    guess = {k: apply(x, net)[..., 0].astype(float) for k, (x, _) in bank.items()}
    return guess, (lambda x: apply(x, net.speed)) if isinstance(net, Clock) else None


def bank_data(bank, law):
    data = {
        k: (x.numpy(), y.numpy()[..., 0].astype(float))
        for k, (x, y) in bank.items()
        if k != "train"
    }
    for name, x in zip(("order", "rank"), probes(), strict=True):
        x = x.astype(np.float32)
        data[name] = x, flux(x, reference(x, law))
    truth = {}
    for k, (x, y) in data.items():
        v = reference(x, law)
        matrix = kernel(x[..., 2], v)
        np.testing.assert_allclose(np.einsum("ijk,ik->ij", matrix, x[..., 1]), y, atol=1e-7, rtol=0)
        truth[k] = v, matrix
    return data, truth


@torch.inference_mode()
def run(root, dest, device):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    require(source_hashes(cfg) == meta["sources"], "Changed study source")
    require(all(r["status"] == "ok" for r in records), "Missing fits")
    by_key = {r["key"]: r for r in records}
    raw = dest / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    rows, rates, banks = [], [], {}
    for law in LAWS:
        task = "volume_" + law
        for seed in cfg["seeds"]:
            print(task, seed, flush=True)
            group = f"{task}/{seed}"
            digest = by_key[group + "/" + cfg["baseline"]]["data"]
            bank = open_bank(root, digest)
            x, y = bank["train"]
            for split, (inputs, _) in bank.items():
                key = (split, seed if split == "train" else None)
                require(torch.equal(banks.setdefault(key, inputs), inputs), "Unpaired input bank")
            data, truth = bank_data(bank, law)
            common = dict(task=task, seed=seed)
            for model, spec in cfg["models"].items():
                resource_check(device, root)
                r = by_key[group + "/" + model]
                require(r["data"] == digest, "Unmatched trial data")
                directory = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
                net = build_model(TASKS[task], spec, cfg["training"]["width"])
                net.load_state_dict(
                    torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
                )
                net.eval().to(device)
                guess, speed = evaluate_model(net, data, cfg["eval_batch"], device)
                with np.load(directory / "predictions.npz") as saved:
                    require(set(guess) == set(saved.files) | {"order", "rank"}, "Wrong splits")
                    for k in saved.files:
                        np.testing.assert_array_equal(guess[k], saved[k][..., 0])
                tags = dict(**common, model=model, id_ok=r["id_ok"], attempt=r["attempt"])
                if isinstance(net, Clock) and net.kind in ACTUATORS:
                    a, c, b = [v.item() for v in net.coefficients()]
                    rates.append(dict(**tags, rate=a, amplitude=c, strength=b))
                paths = {}
                rows.extend(analyze_model(data, guess, speed, truth, tags, paths))
                np.savez_compressed(raw / f"{task}-{seed}-{model}.npz", **paths)
            for kind in ("unit", "true", *ACTUATORS):
                paths = {}
                if kind == "unit":

                    def speed(inputs):
                        return np.ones(inputs.shape[:2])
                elif kind == "true":

                    def speed(inputs, kind=law):
                        return reference(inputs, kind)
                else:
                    params, trace, info = identify(x.numpy()[:8], y.numpy()[:8, :, 0], kind)
                    paths["solver"] = trace
                    rates.append(
                        dict(
                            **common,
                            model="fit_" + kind,
                            rate=params[0],
                            amplitude=params[1],
                            strength=params[2] if len(params) == 3 else 0,
                            **info,
                        )
                    )

                    def speed(inputs, kind=kind, p=params):
                        return reference(inputs, kind, *p)

                name = kind if kind in ("unit", "true") else "fit_" + kind
                guess = {k: flux(v, speed(v)) for k, (v, _) in data.items()}
                tags = dict(**common, model=name)
                rows.extend(analyze_model(data, guess, speed, truth, tags, paths))
                np.savez_compressed(raw / f"{task}-{seed}-{name}.npz", **paths)
    write_csv(dest / "scores.csv", rows)
    write_csv(dest / "parameters.csv", rates)
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            device=device,
            seeds=cfg["seeds"],
            sources={"scripts/volume_scores.py": file_hash(Path(__file__))},
            files={
                str(p.relative_to(dest)): file_hash(p)
                for p in sorted(dest.rglob("*"))
                if p.is_file()
            },
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    with installed():
        run(args.root, args.out, args.device)
