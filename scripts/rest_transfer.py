"""A physically inert history. Intervene on past keys and values in ordinary attention."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
import torch

from chains import installed, simulate
from harness.plan import source_hashes
from harness.storage import read_manifest, require
from scripts.history_transfer import checkpoint
from scripts.inversion_transfer import BLOCKS
from scripts.pause_transfer import MODELS, raw_record, write
from study.run import configure, file_hash

TASKS = tuple(
    "responsecurve_" + v
    for v in ("lag_keep100", "valve_keep100", "chain_second", "chain_third")
)
VIEWS = ("empty", "ordinary", "last", "long", "split", "extended")
GRID = ("short", "long")
SOURCES = (
    "rest_transfer",
    "inversion_transfer",
    "pause_transfer",
    "history_probe",
    "history_transfer",
)


def examples(task, seed, count=128):
    require(task in TASKS and count > 0, "Unknown rest test")
    _, law, view = task.split("_")
    u = np.array([-0.5, 0.5])
    q = np.random.default_rng([781049, seed]).random((count, 9))
    times = np.stack((0.175 + 0.15 * q, 0.56 + 0.08 * q)).astype("f").astype(float)
    t = np.broadcast_to(times[..., -1:], (2, count, 2))
    x, y = simulate(
        law,
        view,
        seed,
        np.broadcast_to(u, t.shape).reshape(-1, 1),
        None,
        t.reshape(-1, 1),
    )
    query = x.double().numpy().reshape(2, count, 2, 1, 3)
    truth = y.double().numpy().reshape(t.shape)
    require(
        np.all(truth[..., 1] > truth[..., 0]) and np.all(query[..., 0] == 0),
        "Invalid starting state",
    )
    ordinary, long = times[..., :8]
    repeated = long.repeat(2, axis=-1)
    histories = (
        long[:, :0],
        ordinary,
        np.column_stack((ordinary[:, :7], long[:, -1])),
        long,
        repeated / 2,
        repeated,
    )
    return dict(zip(VIEWS, histories, strict=True)), query, truth


def sequence(t, query):
    x = np.zeros((*query.shape[:-2], t.shape[1] + 1, 3))
    x[..., -1:, :] = query
    x[..., :-1, 2] = t[None, :, None, :]
    return torch.from_numpy(x).flatten(0, 2)


def predict(net, x, cache=None, mask=0):
    """Bits 0 through 3 select K1,V1,K2,V2 from the ordinary history."""
    require(
        0 <= mask < 16
        and ((not mask and cache is None) or (cache is not None and len(cache) == 2)),
        "Missing attention history",
    )
    seen = []

    def hook(module, inputs, out):
        j = len(seen)
        current = out.unflatten(-1, (3, -1))
        if cache is not None:
            current = current.clone()
            # Keep unselected second-layer tensors at their untouched long values.
            for offset in (0, 1):
                source = cache[(mask >> (2 * j + offset)) & 1][j]
                require(current.shape == source.shape, "Different history shapes")
                current[:, :-1, offset + 1] = source[:, :-1, offset + 1]
        seen.append(current)
        return current.flatten(-2)

    with ExitStack() as handlers:
        for block in (net.first, net.last):
            handlers.enter_context(block.qkv.register_forward_hook(hook))
        y = net(x)[:, -1, 0].reshape(2, -1, 2)
    require(len(seen) == 2, "Unexpected attention blocks")
    return y.numpy(), seen


def gap(y):
    return y[..., 1] - y[..., 0]


def score(y, p, empty):
    actual, estimate, ref = map(gap, (y, p, empty))
    require(
        y.shape == p.shape == empty.shape
        and y.shape[0] == y.shape[-1] == 2
        and (actual > 0).all()
        and np.isfinite(p).all(),
        "Invalid predictions",
    )

    def rms(x):
        return np.sqrt(np.mean(x**2, axis=1))

    return dict(
        inverted=(estimate <= 0).mean(1),
        ties=(estimate == 0).mean(1),
        gap=estimate.mean(1),
        actual=actual.mean(1),
        gap_rmse=rms(estimate - actual),
        rmse=rms((p - y).reshape(2, -1)),
        shift=rms(estimate - ref),
        changed=(np.sign(estimate) != np.sign(ref)).mean(1),
    )


@torch.inference_mode()
def evaluate(net, model, histories, query):
    out = {}
    caches = {}
    for view in VIEWS:
        x = sequence(histories[view], query)
        if model != "swiglu":
            p = net(x)[:, -1, 0].reshape(2, -1, 2).numpy()
        else:
            p, rec = predict(net, x)
            if view in ("ordinary", "long"):
                caches[view] = rec
        out[view] = p
    if model == "swiglu":
        x = sequence(histories["long"], query)
        cache = caches["long"], caches["ordinary"]
        for mask in range(16):
            p, _ = predict(net, x, cache, mask)
            if mask in (0, 15):
                np.testing.assert_allclose(
                    p, out["ordinary" if mask else "long"], atol=1e-11, rtol=0
                )
            else:
                out[f"cache{mask}"] = p
    return out


def trial(root, meta, task, seed):
    history, queries, truth = examples(task, seed)
    arrays = history | dict(query=queries, truth=truth)
    rows = []
    for model in MODELS:
        info, net = checkpoint(root, meta, task, seed, model)
        out = evaluate(net, model, history, queries)
        for view, pred in out.items():
            arrays[model + "_" + view] = pred
            metrics = score(truth, pred, out["empty"])
            for i, g in enumerate(GRID):
                rows.append(
                    info
                    | dict(view=view, grid=g)
                    | {k: v[i] for k, v in metrics.items()}
                )
    require(len(rows) == 124, "Incomplete instrument")
    return rows, arrays


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and source_hashes(cfg) == meta["sources"]
        and set(TASKS) <= set(cfg["tasks"])
        and set(cfg["models"]) == set(MODELS)
        and cfg["training"]["width"] == 48,
        "Changed source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    runs, rows = [], []
    with installed():
        for task in TASKS:
            for s in cfg["seeds"]:
                start = time.perf_counter()
                scores, arrays = trial(root, meta, task, s)
                rows.extend(scores)
                file = out / "raw" / f"{task}_{s}.npz"
                raw_record(file, arrays, record)
                runs.append(
                    dict(
                        raw=file.name,
                        sha256=file_hash(file),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, s, len(rows), flush=True)
    file = out / "scores.csv"
    write(file, rows, record)
    receipt = out / "receipt.json"
    data = dict(
        study=meta["identity"],
        scores=file_hash(file),
        runs=runs,
        torch=str(torch.__version__),
        numpy=np.__version__,
        sources={
            k + ".py": file_hash(Path(__file__).with_name(k + ".py")) for k in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    old = json.loads(receipt.read_text())
    for r, p in zip(runs, old["runs"], strict=True):
        require(0 < p["seconds"] < float("inf"), "Invalid time")
        r["seconds"] = p["seconds"]
    require(data == old, "Replay differs")
    print(root.name, len(rows), file_hash(file), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
