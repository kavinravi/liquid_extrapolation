"""Simple continuous-time reference. Refit from paired training controls and scalar targets."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from harness.plan import load_config
from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

RATES = np.geomspace(0.25, 8, 8)
PAIRS = np.triu_indices(len(RATES))
ARMS = ("filters", "quadratic")
CHUNK = 512


def memory(u):
    """Input columns are known command, optional binary mode, and duration."""
    force = u[..., :1].astype(float)
    if u.shape[-1] == 3:
        mode = u[..., 1:2]
        force = np.concatenate([force, mode, mode * force], -1)
    elif u.shape[-1] != 2:
        raise ValueError("Unsupported command")
    z = np.zeros((len(u), force.shape[2], len(RATES)))
    history = []
    for v, t in zip(force.transpose(1, 0, 2), u[..., -1].T, strict=True):
        g = -np.expm1(-t[:, None, None] * RATES)
        z = z + g * (v[..., None] - z)
        history.append(z)
    return np.stack(history, 1).reshape(len(u), u.shape[1], -1)


def design(x, observed):
    h = memory(x[..., observed:])
    v = h[..., : len(RATES)]
    i, j = PAIRS
    return np.concatenate([np.ones_like(h[..., :1]), h, v[..., i] * v[..., j]], -1)


def fit(x, y):
    obs = y.shape[-1]
    gram = rhs = 0
    for i in range(0, len(x), CHUNK):
        a = design(x[i : i + CHUNK], obs)
        a = a.reshape(-1, a.shape[-1])
        gram += a.T @ a
        rhs += a.T @ y[i : i + CHUNK, :, 0].ravel()
    coef = np.zeros((2, len(gram)))
    for j, n in enumerate((len(gram) - len(PAIRS[0]), len(gram))):
        reg = gram[:n, :n] + 1e-9 * x.shape[0] * x.shape[1] * np.eye(n)
        coef[j, :n] = np.linalg.solve(reg, rhs[:n])
    require(np.isfinite(coef).all(), "Invalid coefficients")
    return coef


def predict(coef, x, obs):
    return np.concatenate(
        [design(x[i : i + CHUNK], obs) @ coef.T for i in range(0, len(x), CHUNK)]
    )


def run(config, path):
    from harness import TASKS
    from scheduling import decisions

    training = config["training"]
    count = training["steps"] * training["batch_size"]
    for name in config["tasks"]:
        if name.endswith("visible"):
            continue
        for seed in config["seeds"]:
            data = TASKS[name].batches(
                seed, config["eval_size"], count, case_seed=config["case_seed"]
            )
            start = time.perf_counter()
            x, y = data["train"]
            coef = fit(x.numpy(), y.numpy())
            elapsed = time.perf_counter() - start
            rows = [dict(task=name, seed=seed, model=m) for m in ARMS]
            private = {"coefficients": coef}
            for k, (x, y) in data.items():
                p = private[k] = predict(coef, x.numpy(), y.shape[2])
                for j, r in enumerate(rows):
                    if k.startswith("choose_"):
                        s = decisions(torch.from_numpy(p[:, -1, j]), y[:, -1, 0])
                        for m, v in s.items():
                            r[k + "_" + m] = v
                    else:
                        ends = (
                            slice(1, None, 2)
                            if k in ("equal", "uneven")
                            else slice(None)
                        )
                        r[k] = float(
                            np.mean((p[:, ends, j] - y[:, ends, 0].numpy()) ** 2) ** 0.5
                        )
                        if k == "id":
                            scale = y.double().square().mean().sqrt().item()
                            one = (
                                (x[..., :1].double() - y).square().mean().sqrt().item()
                            )
                            r.update(
                                scale_id=scale,
                                persist_one=one,
                                passed=int(r[k] < 0.8 * min(scale, one)),
                            )
            if path is not None:
                with (path / f"{name}_{seed}.npz").open("xb") as f:
                    np.savez(f, **private, fit_seconds=elapsed)
            for j, row in enumerate(rows):
                row.update({f"coef_{i}": float(v) for i, v in enumerate(coef[j])})
                yield row


def main():
    from scripts.sweep_audit import tasks

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    name = args.config.stem
    dest = OUT / name / "filters.csv"
    raw = ROOT / "results/local" / (name + "_filters") if args.record else None
    if raw:
        require(not dest.exists(), "Existing reference")
        raw.mkdir()
    with tasks("schedule_lag_hidden"):
        cfg = load_config(args.config)
        require(all(t.startswith("schedule_") for t in cfg["tasks"]), "Wrong reference")
        records = list(run(cfg, raw))
    if raw:
        write_csv(dest, records)
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "filters.csv"
            write_csv(copy, records)
            require(file_hash(copy) == file_hash(dest), "Filter result changed")
    print(name, len(records), file_hash(dest))


if __name__ == "__main__":
    main()
