"""Test the sign of a command change when the previous sampling rate changes."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from chains import TASK_NAMES, installed, simulate
from harness.plan import source_hashes
from harness.storage import read_manifest, require
from scripts.history_transfer import checkpoint
from scripts.pause_transfer import MODELS, expanded, raw_record, write
from study.run import configure, file_hash

SOURCES = ("inversion_transfer", "pause_transfer", "history_transfer", "history_probe")
BLOCKS = {
    f"chain_{n}": tuple(range(a, a + 16)) for n, a in (("a", 96985), ("b", 106189))
}
VIEWS = ("ordinary", "last", "long", "split")


def cases(task, seed, count=128):
    _, law, view = task.split("_")
    rng = np.random.default_rng([682535, seed])
    levels = rng.uniform(-1, 1, (count, 8))
    q = rng.random((count, 9))
    t = np.stack((0.175 + 0.15 * q, 0.56 + 0.08 * q))
    actions = np.array([-0.5, 0.5])
    require(np.all(levels[:, -1, None] != actions), "Actual command must change")
    shape = (2, count, 2)
    drives = np.concatenate(
        (
            np.broadcast_to(levels[None, :, None, :], (*shape, 8)),
            np.broadcast_to(actions, shape)[..., None],
        ),
        -1,
    ).reshape(-1, 9)
    data = {}
    for k, tag in zip((0, 1, 8), VIEWS, strict=False):
        past = np.where(np.arange(8) >= 8 - k, t[1, :, :8], t[0, :, :8])
        dt = np.concatenate(
            (
                np.broadcast_to(past[None, :, None, :], (*shape, 8)),
                np.broadcast_to(t[:, :, -1, None], shape)[..., None],
            ),
            -1,
        )
        x, y = simulate(law, view, seed, drives, None, dt.reshape(-1, 9))
        x = x.double().numpy().reshape(*shape, 9, 3)
        truth = y[:, -1, 0].double().numpy().reshape(shape)
        h = x[0, :, 0, :8].copy()
        np.testing.assert_array_equal(
            x[..., :8, :], np.broadcast_to(h[None, :, None], x[..., :8, :].shape)
        )
        require((truth[..., 1] > truth[..., 0]).all(), "Nonpositive response")
        data[tag] = dict(history=h, query=x[..., -1, :].copy(), truth=truth)
    return data


def losses(p, y):
    """Each error set in goal space is an interval or its complement."""
    require(
        p.shape == y.shape
        and p.ndim == 3
        and p.shape[0] == p.shape[2] == 2
        and np.isfinite(p).all()
        and np.all(y[..., 1] > y[..., 0]),
        "Invalid choices",
    )
    t = y.mean(-1).clip(-1, 1)
    cut = np.where(p[..., 0] == p[..., 1], 1, p.mean(-1).clip(-1, 1))
    lower, upper = np.minimum(t, cut), np.maximum(t, cut)
    d = (upper - lower) / 2
    common = np.maximum(0, upper.min(0) - lower.max(0)) / 2
    invert = p[..., 0] > p[..., 1]
    # If the assumed order reverses, complement the corresponding error interval.
    first = np.where(invert[0], d[1] - common, common)
    error = np.where(invert, 1 - d, d)
    joint = np.where(invert[1], error[0] - first, first)
    return dict(
        average=error.mean(),
        either=(error.sum(0) - joint).mean(),
        sorted_average=d.mean(),
        sorted_either=(d.sum(0) - common).mean(),
        mass=(abs(t[1] - t[0]) / 2).mean(),
    )


@torch.inference_mode()
def evaluate(net, items):
    def predict(x):
        return torch.cat(
            [net(r)[:, -1, 0] for r in torch.from_numpy(x).split(128)]
        ).numpy()

    for name in VIEWS:
        data = items["long" if name == "split" else name]
        h, q, y = (data[k] for k in ("history", "query", "truth"))
        extra = {}
        if name == "split":
            half = h.copy()
            half[:, -1, -1] /= 2
            mid = predict(half)
            h = expanded(h, mid)
            extra = dict(midpoint=mid)
        x = np.concatenate(
            (
                np.broadcast_to(h[None, :, None], (*q.shape[:-1], *h.shape[1:])),
                q[..., None, :],
            ),
            -2,
        )
        p = predict(x.reshape(-1, *x.shape[-2:])).reshape(y.shape)
        gap = y[..., 1] - y[..., 0]
        delta = p[..., 1] - p[..., 0]
        metrics = dict(view=name, **losses(p, y))
        for i, g in enumerate(("short", "long")):
            for k, v in dict(
                inverted=(delta[i] <= 0).mean(),
                equal=(delta[i] == 0).mean(),
                minimum=gap[i].min(),
                separation=gap[i].mean(),
                prediction=delta[i].mean(),
                rmse=np.sqrt(((p[i] - y[i]) ** 2).mean()),
            ).items():
                metrics[g + "_" + k] = v
        yield metrics, dict(pred=p, **extra)


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and set(cfg["tasks"]) == set(TASK_NAMES)
        and set(cfg["models"]) == set(MODELS)
        and cfg["training"]["width"] == 48
        and source_hashes(cfg) == meta["sources"],
        "Changed source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    runs, rows = [], []
    with installed():
        for task in TASK_NAMES:
            for s in cfg["seeds"]:
                start = time.perf_counter()
                problems = cases(task, s)
                arrays = {
                    v + "_" + k: x for v, d in problems.items() for k, x in d.items()
                }
                for model in MODELS:
                    info, net = checkpoint(root, meta, task, s, model)
                    for metrics, raw in evaluate(net, problems):
                        rows.append(info | metrics)
                        arrays.update(
                            {
                                model + "_" + metrics["view"] + "_" + k: x
                                for k, x in raw.items()
                            }
                        )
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
    require(len(runs) == 288 and len(rows) == 9216, "Wrong cohort size")
    table = out / "scores.csv"
    write(table, rows, record)
    receipt = out / "receipt.json"
    data = dict(
        study=meta["identity"],
        scores=file_hash(table),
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
        require(0 < p["seconds"] < float("inf"), "Invalid timing")
        r["seconds"] = p["seconds"]
    require(old == data, "Replay differs")
    print(root.name, len(rows), file_hash(table), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
