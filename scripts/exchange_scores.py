"""Apply each compatible continuation to the same fitted weights and score all three laws."""

import argparse
from pathlib import Path
import numpy as np
import torch

from exchange import coefficients, installed, simulate
from harness import TASKS
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

CLOCKS = ("state", "power", "local")


def rms(x):
    return np.sqrt(np.mean(x**2))


def gradients(net, x, y, clocks):
    reference = None
    for clock in clocks:
        net.clock = clock
        pred = net(x)
        loss = (pred - y).square().mean()
        trace = (pred, *torch.autograd.grad(loss, tuple(net.parameters())))
        if reference is None:
            reference = trace
        for a, b in zip(trace, reference, strict=True):
            require(
                torch.equal(a, b) and a.isfinite().all(), "Different two-step maps or gradients"
            )


def labels(bank, params):
    result = {}
    for k, (x, y) in bank.items():
        if k == "train":
            continue
        for law in CLOCKS:
            target, energy, h = simulate(x.numpy(), params, clock=law)
            if law == "state":
                np.testing.assert_array_equal(y[..., 0].numpy(), target.astype(np.float32))
            else:
                np.testing.assert_allclose(
                    target[:, :2], result[k + "_state"][:, :2], rtol=0, atol=2e-14
                )
            np.testing.assert_allclose(np.sum(np.abs(h) ** 2, axis=2), 2, rtol=0, atol=5e-13)
            result[k + "_" + law] = target
            result[k + "_" + law + "_energy"] = energy
    return result


@torch.no_grad()
def measure(net, bank, truth, pred, clocks):
    rows = []
    arrays = {}
    for clock in clocks:
        net.clock = clock
        row = dict(clock=clock)
        if hasattr(net, "slope"):
            row["gain"] = 2 * net.slope.item()
        if hasattr(net, "offset"):
            row["eta0"], row["eta1"] = net.offset.tolist()
        for k, (x, y) in bank.items():
            if k == "train":
                continue
            out = net(x.double())[..., 0].numpy()
            require(np.isfinite(out).all(), "Nonfinite continuation")
            if clock != clocks[0]:
                np.testing.assert_array_equal(out[:, :2], arrays[k + "_" + clocks[0]][:, :2])
            else:
                row[k + "_from_saved"] = np.max(np.abs(out - pred[k][..., 0]))
                row[k + "_saved"] = rms((pred[k][:, -1, 0].astype(float) - y[:, -1, 0].numpy()))
            for law in CLOCKS:
                goal = truth[k + "_" + law][:, -1]
                row[k + "_" + law] = rms(out[:, -1] - goal)
                row[k + "_zero_" + law] = rms(goal)
            arrays[k + "_" + clock] = out
        rows.append(row)
    return rows, arrays


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
        cfg = meta["config"]
        require(source_hashes(cfg) == meta["sources"], "Changed training sources")
        require(records and all(r["status"] == "ok" for r in records), "Incomplete fits")
        raw = out / "raw"
        raw.mkdir(parents=True)
        rows = []
        prior = None
        for r in records:
            task, seed, model = r["key"].split("/")
            if (task, seed) != prior:
                prior = task, seed
                data = r["data"]
                bank = open_bank(root, data)
                params = coefficients(task.split("_")[1], int(seed))
                truth = labels(bank, params)
                np.savez_compressed(
                    raw / f"{task}-{seed}.npz",
                    eta=params[0],
                    gain=params[1],
                    kappa=params[2],
                    **truth,
                )
                print(task, seed, flush=True)
            require(r["data"] == data, "Unpaired bank")
            trial = root / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            net = initialize(
                TASKS[task], cfg["models"][model], cfg["training"]["width"], int(seed), "cpu"
            )
            net.load_state_dict(
                torch.load(trial / "weights.pt", map_location="cpu", weights_only=True)
            )
            clocks = (
                ("common",)
                if net.kind in ("fixed", "phase") or net.kind.startswith("plain_")
                else CLOCKS
            )
            if clocks == CLOCKS:
                gradients(
                    net.train(),
                    *(a[: cfg["training"]["batch_size"]] for a in bank["train"]),
                    clocks,
                )
            # Fixed rate does not consult the controller. Use the state implementation for it.
            use = ("state",) if clocks == ("common",) else clocks
            with np.load(trial / "predictions.npz", allow_pickle=False) as pred:
                result, arr = measure(net.eval().double(), bank, truth, pred, use)
            require(
                abs(result[0][TASKS[task].primary + "_saved"] - r["primary"]) < 1e-12,
                "Mismatched primary",
            )
            for c, score in zip(clocks, result, strict=True):
                score["clock"] = c
                rows.append(
                    dict(
                        task=task,
                        seed=seed,
                        model=model,
                        trial=r["trial"],
                        attempt=r["attempt"],
                        id_ok=r["id_ok"],
                        true_gain=params[1],
                        kappa=params[2],
                        **score,
                    )
                )
            np.savez_compressed(raw / (r["trial"] + ".npz"), **arr)
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={
                p: file_hash(ROOT / p)
                for p in (
                    "scripts/exchange_scores.py",
                    "exchange/__init__.py",
                    "exchange/models.py",
                )
            },
            files={
                str(p.relative_to(out)): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()
            },
        ),
    )
    print(len(records), "fits", len(rows), "continuations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
