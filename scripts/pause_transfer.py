"""One corrective move after an ordinary history or a run of longer commands."""

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from harness.plan import source_hashes
from harness.storage import read_manifest, require
from plants import coefficients, advance
from scheduling import installed
from scripts.compare import write_csv
from scripts.history_transfer import BLOCKS, checkpoint
from scripts.history_probe import TASKS
from study.run import configure, file_hash

SOURCES = ("pause_transfer", "history_probe", "history_transfer")
MODELS = (
    "swiglu",
    "gru",
    "power",
    "affine",
    "liquid",
    "liquid_const",
    "two_stage_both",
    "low_rank",
)
GRIDS = ("ordinary", "longer")
GOALS = ("hold", "zero")
COUNTS = (0, 1, 8)


def views(k):
    return ("measured", "missing") + (("split", "dense") if k else ())


def problems(law, seed, k, count=128):
    """All variants share commands, modes, time quantiles and future times."""
    require(k in COUNTS and count > 0, "Bad past")
    rng = np.random.default_rng([274288, seed])
    u = rng.uniform(-1, 1, (count, 8))
    mode = rng.integers(0, 2, (count, 9))
    q = rng.random((count, 9))
    lengths = np.stack((0.175 + 0.15 * q, 0.56 + 0.08 * q))
    dt = np.where(np.arange(8) >= 8 - k, lengths[1, :, :8], lengths[0, :, :8])
    rate = coefficients(law, seed)
    y = z = np.zeros(count)
    readings = []
    for j in range(8):
        readings.append(y)
        if j == 7:
            mid, vel = advance(law, y, z, u[:, j], mode[:, j], dt[:, j] / 2, *rate)
        y, z = advance(law, y, z, u[:, j], mode[:, j], dt[:, j], *rate)
    check = advance(law, mid, vel, u[:, -1], mode[:, 7], dt[:, -1] / 2, *rate)
    np.testing.assert_allclose(check, (y, z), atol=5e-10, rtol=0)

    def tokens(a, b, m, d):
        items = [a, b] + ([m] if law == "exchange" else []) + [d]
        return np.stack(np.broadcast_arrays(*items), -1)

    history = tokens(np.stack(readings, 1), u, mode[:, :8], dt)
    goal = np.stack((y, np.zeros_like(y)), 1)
    sign = np.array([-1.0, 1.0])
    actions = goal.clip(-0.75, 0.75)[..., None] + np.array([0.25, 0.5])[:, None] * sign
    clock = lengths[:, :, None, None, -1]
    regime = mode[:, None, None, -1]
    query = tokens(y[:, None, None], actions, regime, clock)
    truth, _ = advance(
        law, y[:, None, None], z[:, None, None], actions, regime, clock, *rate
    )
    return dict(history=history, query=query, truth=truth, goal=goal, mid=mid, hidden=z)


def expanded(history, mid):
    x = np.concatenate((history, history[:, -1:]), 1)
    x[:, -2:, -1] /= 2
    x[:, -1, 0] = mid
    return x


def paths(a, k, last):
    """Only the past is re-encoded. A missing final reading never enters its question."""
    h = a["history"]
    q = a["query"]
    yield "measured", h, q
    unseen = q[:, :, 1:].copy()
    unseen[..., 0] = last(h)[None, :, None, None]
    yield "missing", h, unseen
    if k:
        half = h.copy()
        half[:, -1, -1] /= 2
        yield "split", expanded(h, last(half)), q
        yield "dense", expanded(h, a["mid"]), q


def decide(pred, truth, goal):
    require(
        pred.shape == truth.shape == (len(goal), 2) and np.isfinite(pred).all(),
        "Invalid forecast",
    )
    predicted = abs(pred - goal[:, None])
    loss = abs(truth - goal[:, None])
    regret = loss[np.arange(len(goal)), predicted.argmin(1)] - loss.min(1)
    return dict(
        wrong=(regret > 0).mean(),
        regret=regret.mean(),
        rmse=np.mean((truth - pred) ** 2) ** 0.5,
        oracle=loss.min(1).mean(),
        opportunity=np.abs(loss[:, 0] - loss[:, 1]).mean(),
    )


def scores(a, k, view, pred):
    indices = (1,) if view == "missing" else (0, 1)
    require(pred.shape == (2, len(a["goal"]), len(indices), 2), "Wrong output layout")
    for g, grid in enumerate(GRIDS):
        for i, j in enumerate(indices):
            yield dict(
                previous=k,
                view=view,
                grid=grid,
                goal=GOALS[j],
                **decide(pred[g, :, i], a["truth"][g, :, j], a["goal"][:, j]),
            )


@torch.inference_mode()
def assess(net, a, k):
    def last(batch):
        z = torch.from_numpy(batch)
        return torch.cat([net(v)[:, -1, 0] for v in z.split(128)]).numpy()

    for view, h, q in paths(a, k, last):
        before = np.broadcast_to(h[None, :, None, None], (*q.shape[:-1], *h.shape[-2:]))
        x = np.concatenate((before, q[..., None, :]), axis=-2)
        p = last(x.reshape(-1, *x.shape[-2:])).reshape(q.shape[:-1])
        yield view, p, h[:, -1, 0], q[0, :, 0, 0, 0]


def raw_record(path, arrays, record):
    if record:
        with path.open("xb") as f:
            np.savez(f, **arrays)
    else:
        with np.load(path, allow_pickle=False) as data:
            require(set(data) == set(arrays), "Changed raw keys")
            for k, v in arrays.items():
                np.testing.assert_array_equal(data[k], v, strict=True)


def write(path, rows, record):
    if record:
        require(not path.exists(), "Previous scores")
        write_csv(path, rows)
    with path.open() as f:
        require(
            list(csv.DictReader(f))
            == [{k: str(v) for k, v in r.items()} for r in rows],
            "Changed scores",
        )


def run(root, out, record):
    configure()
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        tuple(cfg["seeds"]) == BLOCKS[root.name]
        and set(MODELS) <= set(cfg["models"])
        and set(TASKS) <= set(cfg["tasks"])
        and source_hashes(cfg) == meta["sources"]
        and cfg["training"]["width"] == 48,
        "Different source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    rows = []
    runs = []
    with installed():
        for task in TASKS:
            for s in cfg["seeds"]:
                start = time.perf_counter()
                cases = {k: problems(task.split("_")[1], s, k) for k in COUNTS}
                arrays = {
                    f"{k}_{key}": v for k, a in cases.items() for key, v in a.items()
                }
                for model in MODELS:
                    info, net = checkpoint(root, meta, task, s, model)
                    for k, a in cases.items():
                        for view, p, middle, current in assess(net, a, k):
                            prefix = f"{model}_{k}_{view}"
                            arrays[prefix] = p
                            if view == "split":
                                arrays[prefix + "_mid"] = middle
                            if view == "missing":
                                arrays[prefix + "_end"] = current
                            rows.extend(info | r for r in scores(a, k, view, p))
                path = out / "raw" / f"{task}_{s}.npz"
                raw_record(path, arrays, record)
                runs.append(
                    dict(
                        raw=path.name,
                        sha256=file_hash(path),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, s, len(rows), flush=True)
    require(len(rows) == 17408 and len(runs) == 64, "Incomplete pause study")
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
            n + ".py": file_hash(Path(__file__).with_name(n + ".py")) for n in SOURCES
        },
    )
    if record:
        with receipt.open("x") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    old = json.loads(receipt.read_text())
    for curr, prev in zip(runs, old["runs"], strict=True):
        require(prev["seconds"] > 0, "Invalid timer")
        curr["seconds"] = prev["seconds"]
    require(old == data, "Changed replay")
    print(root.name, len(rows), file_hash(table), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
