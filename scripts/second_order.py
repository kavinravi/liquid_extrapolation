"""First-response system identification for the same recorded simulation draws."""

import argparse
import hashlib
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import least_squares
import torch

from harness.plan import load_config
from harness.storage import require
from scheduling import decisions, installed
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash


def advance(y, v, u, t, k, d):
    h = d / 2
    q = h * h - k
    z = np.sqrt(np.abs(q)) * t
    c = np.where(q >= 0, np.cosh(z), np.cos(z))
    s = np.where(q >= 0, np.sinh(z), np.sin(z)) / np.where(z == 0, 1, z)
    s = np.where(z == 0, t, t * s)
    decay = np.exp(-h * t)
    x = y - u
    return u + decay * (x * c + (v + h * x) * s), decay * (v * c - (k * x + h * v) * s)


def commands(x):
    require(x.shape[-1] in (3, 4), "Expected a single reading and known controls")
    mode = x[..., 2] if x.shape[-1] == 4 else np.zeros(x.shape[:2])
    require(np.isin(mode, [0, 1]).all(), "Unexpected mode")
    return x[..., 1].astype(float), mode.astype(int), x[..., -1].astype(float)


def predict(x, params):
    u, m, t = commands(x)
    y = v = np.zeros(len(x))
    predictions = []
    for a, b, h in zip(u.T, m.T, t.T, strict=True):
        if params.shape[1] == 1:
            y = a + (y - a) * np.exp(-params[b, 0] * h)
        else:
            y, v = advance(y, v, a, h, *params[b].T)
        predictions.append(y)
    return np.stack(predictions, axis=1)


def fit(x, y, order):
    require(order in (1, 2), "Unknown order")
    n = 7 * len(x) // 8
    u, m, t = (v[:, 0] for v in commands(x[:, :1]))
    params = []
    for mode in range(2 if x.shape[-1] == 4 else 1):
        mask = m[:n] == mode
        a, b, h = u[:n][mask], y[:n, 0, 0][mask], t[:n][mask]
        require(len(h) >= order, "Unobserved regime")

        def residual(p):
            if order == 1:
                return a * (-np.expm1(-p[0] * h)) - b
            return advance(0, 0, a, h, *p)[0] - b

        result = least_squares(
            residual,
            [2.0] if order == 1 else [4.0, 4.0],
            bounds=(0.01, 40.0),
            gtol=1e-12,
            xtol=1e-12,
            ftol=1e-12,
        )
        require(result.success and np.isfinite(result.x).all(), "No finite solution")
        params.append(result.x)
    params = np.stack(params)
    errors = predict(x[:, :1], params)[:, 0] - y[:, 0, 0]
    return params, float(np.mean(errors[:n] ** 2)), float(np.mean(errors[n:] ** 2))


def run(cfg, save):
    from harness import TASKS

    size = cfg["training"]["batch_size"] * cfg["training"]["steps"]
    for task in cfg["tasks"]:
        if task.endswith("_visible"):
            continue
        require(task.startswith("schedule_"), "Unexpected experiment")
        for seed in cfg["seeds"]:
            bank = TASKS[task].batches(
                seed, cfg["eval_size"], size, case_seed=cfg["case_seed"]
            )
            x, y = (a.numpy() for a in bank["train"])
            path = ROOT / "results/local" / (save or "") / f"{task}_{seed}.npz"
            times = []
            raw = {}
            rows = []
            for order in (1, 2):
                start = time.perf_counter()
                params, train, validation = fit(x, y, order)
                times.append(time.perf_counter() - start)
                row = dict(
                    task=task,
                    seed=seed,
                    order=order,
                    train=train,
                    validation=validation,
                    selected=0,
                )
                row.update({f"coef{i}": v for i, v in enumerate(params.flat)})
                raw[f"fit{order}"] = params
                for key, (inputs, targets) in bank.items():
                    p = predict(inputs.numpy(), params)
                    require(np.isfinite(p).all(), "Nonfinite trajectory")
                    raw[f"pred{order}_{key}"] = p
                    if key.startswith("choose_"):
                        score = decisions(torch.from_numpy(p[:, -1]), targets[:, -1, 0])
                        row.update({k + "_" + key[7:]: v for k, v in score.items()})
                    else:
                        ends = (
                            slice(1, None, 2)
                            if key in ("equal", "uneven")
                            else slice(None)
                        )
                        row["path_" + key] = float(
                            np.sqrt(
                                np.mean((p[:, ends] - targets.numpy()[:, ends, 0]) ** 2)
                            )
                        )
                rows.append(row)
            min(rows, key=lambda r: r["validation"])["selected"] = 1
            signature = hashlib.sha256()
            for p in raw.values():
                signature.update(p.tobytes())
            if save:
                with path.open("xb") as file:
                    np.savez(file, **raw, seconds=times)
            for row in rows:
                yield row | dict(sha256=signature.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    name = args.config.stem
    out = OUT / name / "second_order.csv"
    raw = name + "_second_order" if args.record else None
    if raw:
        require(not out.exists(), "Refuse to overwrite results")
        (ROOT / "results/local" / raw).mkdir()
    with installed():
        cfg = load_config(args.config)
        rows = list(run(cfg, raw))
    if raw:
        write_csv(out, rows)
    else:
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / out.name
            write_csv(copy, rows)
            require(
                file_hash(copy) == file_hash(out), "Estimates or predictions changed"
            )
    print(name, len(rows), file_hash(out))


if __name__ == "__main__":
    main()
