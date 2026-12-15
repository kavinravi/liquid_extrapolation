"""Audit the raw-channel banks and test subtracting the population mean after training."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from feature import GAINS, Learned, generate, installed, posterior
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@lru_cache
def grid(law, order):
    if law == "wave":
        v, w = np.polynomial.legendre.leggauss(order)
    else:
        v, w = np.polynomial.hermite_e.hermegauss(order)
    w = (w[:, None] * w / w.sum() ** 2).ravel()
    x = np.stack(np.meshgrid(v, v, indexing="ij"), axis=-1).reshape(-1, 2)
    a, b = x.T
    target = {
        "correlation": a * b,
        "axes": (a * a - b * b) / 2,
        "radial": (a * a + b * b) / 2 - 1,
        "wave": np.sqrt(6) * a * np.sin(np.pi * b),
    }[law]
    np.testing.assert_allclose([w.sum(), w @ target, w @ target**2], [1, 0, 1], atol=1e-12)
    return torch.from_numpy(x), w, target


@torch.no_grad()
def moments(law, net, order):
    x, w, target = grid(law, order)
    f = net.score(x).flatten().numpy()
    mean = w @ f
    sd = np.sqrt(w @ (f - mean) ** 2)
    cross = w @ ((f - mean) * target)
    row = dict(mean=mean, sd=sd, correlation=cross / sd if sd else 0.0)
    if hasattr(net.base, "table"):
        table = net.base.coefficients(torch.eye(4, dtype=x.dtype))
        gain = table[:, 0].numpy()
        rate = torch.nn.functional.softplus(table[:, 1]).numpy()
        truth = np.asarray(GAINS)
        phi = f[:, None] * gain
        s = target[:, None] * truth
        mu = mean * gain.mean()
        var = w @ ((phi - mu) ** 2).mean(1)
        cov = cross * (truth * gain).mean()
        norm = np.sqrt(var * (truth**2).mean())
        row.update(
            bias=mu,
            standardized=mu / np.sqrt(var) if var else 0.0,
            rate=rate.mean(),
            alignment=cov / norm if norm else 0.0,
            score_error=np.sqrt(w @ ((phi - s) ** 2).mean(1)),
            centered_error=np.sqrt(w @ ((phi - mean * gain - s) ** 2).mean(1)),
        )
        for j in range(4):
            row[f"gain_{j}"], row[f"rate_{j}"] = gain[j], rate[j]
    require(np.isfinite(list(row.values())).all(), "Nonfinite score moments")
    return row


def verify(law, seed, bank):
    data = {}
    for split, (x, y) in bank.items():
        inputs, sign, z, flips = generate(law, seed, len(x), split)
        np.testing.assert_array_equal(x.numpy(), inputs)
        target = sign if split == "train" else posterior(law, inputs)
        np.testing.assert_array_equal(y[..., 0].numpy(), target.astype(np.float32))
        data[split + "_sign"] = sign
        data[split + "_draws"] = z
        data[split + "_flips"] = flips
    return data


def rmse(y, target):
    return np.sqrt(np.mean((y - target) ** 2))


@torch.no_grad()
def measure(net, law, bank, truth, pred, batch):
    row, arrays = {}, {}
    learned = isinstance(net, Learned)
    if learned:
        net.double()
        row = moments(law, net, 64)
        coarse = moments(law, net, 48)
        row["quad_gap"] = max(abs(row[k] - coarse[k]) for k in row)
        net.float()
    for k, (x, y) in bank.items():
        if k == "train":
            continue
        f = pred[k][:, -1, 0].astype(float)
        t = truth[k + "_sign"][:, -1]
        answer = y[:, -1, 0].double().numpy()
        row[k] = rmse(f, answer)
        row[k + "_zero"] = rmse(0, answer)
        row[k + "_sign_mse"] = np.mean((f - t) ** 2)
        row[k + "_bayes_mse"] = np.mean((answer - t) ** 2)
        row[k + "_accuracy"] = np.mean((np.sign(f) == t) + 0.5 * (f == 0))
        if learned and net.score.kind == "raw" and k in ("id", "mild", "weak"):
            for label, bias in (("cpu", 0.0), ("centered", row["mean"])):
                outputs = []
                for part in x.split(batch):
                    obs = net.score(part[..., 4:6]) - float(bias)
                    h = part[..., -1:]
                    inputs = torch.cat((part[..., :4], obs, h.sqrt() * obs, h), -1)
                    outputs.append(net.base(inputs))
                result = torch.cat(outputs).numpy()
                arrays[k + "_" + label] = result
                row[k + "_" + label] = rmse(result[:, -1, 0].astype(float), answer)
                if label == "cpu":
                    row[k + "_cpu_gap"] = np.max(abs(result.astype(float) - pred[k]))
    require(np.isfinite(list(row.values())).all(), "Nonfinite diagnostics")
    return row, arrays


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(source_hashes(cfg) == meta["sources"], "Different training sources")
        require(records and all(r["status"] == "ok" for r in records), "Incomplete fits")
        require(cfg["case_seed"] is None, "Expected new cases for each seed")
        raw = out / "raw"
        raw.mkdir(parents=True)
        rows, params = [], []
        previous = None
        for r in records:
            task, s, arm = r["key"].split("/")
            law, seed = task.removeprefix("feature_"), int(s)
            if (task, seed) != previous:
                data = r["data"]
                bank = open_bank(root, data)
                truth = verify(law, seed, bank)
                np.savez_compressed(raw / f"{task}_{seed}.npz", **truth)
                previous = task, seed
                print(task, seed, flush=True)
            require(r["data"] == data, "Different banks")
            folder = root / "trials" / r["key"] / f"attempt-{r['attempt']:03d}"
            net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], seed, "cpu")
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            tags = dict(
                task=task,
                model=arm,
                seed=seed,
                trial=r["trial"],
                attempt=r["attempt"],
                id_ok=r["id_ok"],
            )
            if isinstance(net, Learned):
                # Exact weights for the small score and scalar tables only.
                state = {
                    k: v.tolist()
                    for k, v in net.state_dict().items()
                    if k.startswith("score.") or k == "base.table"
                }
                params.append(
                    tags | dict(weights=json.dumps(state, allow_nan=False, separators=(",", ":")))
                )
            with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
                row, arrays = measure(net.eval(), law, bank, truth, pred, cfg["eval_batch"])
            require(abs(row["weak"] - r["primary"]) < 1e-14, "Different primary")
            rows.append(tags | row)
            if arrays:
                np.savez_compressed(raw / (r["trial"] + ".npz"), **arrays)
    write_csv(out / "scores.csv", rows)
    write_csv(out / "parameters.csv", params)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={"scripts/feature_scores.py": file_hash(ROOT / "scripts/feature_scores.py")},
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(rows), "models,", len(params), "observation functions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
