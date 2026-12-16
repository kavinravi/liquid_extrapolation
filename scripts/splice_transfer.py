"""Re-encode the most recent wait. Cross the final recurrent state and query context."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from harness.plan import source_hashes
from harness.storage import read_manifest, require
from plants import advance, coefficients
from scheduling import installed
from scripts.history_transfer import BLOCKS, checkpoint
from scripts.pause_transfer import TASKS, GRIDS, decide, expanded, raw_record, write
from study.run import configure, file_hash

SOURCES = ("splice_transfer", "pause_transfer", "history_probe", "history_transfer")
MODELS = ("swiglu", "liquid", "power", "affine")
PLAIN = ("measured", "split", "linear", "stale")
ALL = PLAIN + ("state", "context", "internal")
ARMS = tuple((m, v) for m in MODELS for v in (PLAIN if m == "swiglu" else ALL))


def histories(law, seed, count=256):
    rng = np.random.default_rng([499056, seed])
    u = rng.uniform(-1, 1, (count, 8))
    mode = rng.integers(0, 2, (count, 9))
    q = rng.random((count, 9))
    dt = 0.56 + 0.08 * q
    rate = coefficients(law, seed)
    y = z = np.zeros(count)
    readings = []
    for j in range(8):
        readings.append(y)
        y, z = advance(law, y, z, u[:, j], mode[:, j], dt[:, j], *rate)

    def tokens(x, v, m, t):
        fields = [x, v] + ([m] if law == "exchange" else []) + [t]
        return np.stack(np.broadcast_arrays(*fields), -1)

    h = tokens(np.stack(readings, 1), u, mode[:, :8], dt[:, :8])
    action = y.clip(-0.75, 0.75)[:, None] + np.array([-0.25, 0.25])
    t = np.stack((0.175 + 0.15 * q[:, -1], dt[:, -1]))[..., None]
    future = tokens(y[:, None], action, mode[:, -1, None], t)
    target, _ = advance(
        law, y[:, None], z[:, None], action, mode[:, -1, None], t, *rate
    )
    return dict(history=h, query=future, truth=target, goal=y, hidden=z)


def inputs(history, query):
    past = np.broadcast_to(
        history[None, :, None], (*query.shape[:-1], *history.shape[1:])
    )
    a = np.concatenate((past, query[..., None, :]), axis=-2)
    return torch.from_numpy(a).flatten(0, 2)


def capture(net, batch):
    """Save only the arguments needed to replay the last sublayer and head."""
    values = []

    def remember(module, args):
        values.extend(args)

    with (
        net.last.sub_norm.register_forward_pre_hook(remember),
        net.last.sub.register_forward_pre_hook(remember),
    ):
        forecast = net(batch)[:, -1, 0]
    residual, tokens, clock = values
    return forecast, (residual[:, -1:], tokens, clock)


def cross(net, query, receiver, donor, internal=False):
    residual, token, dt = receiver
    _, old, clock = donor
    z, v = old[:, :-1], clock[:, :-1]
    if internal:
        # Two half steps inside the cell with exactly the same normalized input.
        z = torch.cat((z, z[:, -1:]), 1)
        half = v[:, -1:] / 2
        v = torch.cat((v[:, :-1], half, half), 1)
    features = torch.cat((z, token[:, -1:]), 1)
    intervals = torch.cat((v, dt[:, -1:]), 1)
    h = net.last.sub(features, intervals)
    result = net.head(residual + h[:, -1:])[:, 0, 0]
    return query[:, 0] + query[:, -1] * result


@torch.inference_mode()
def forecasts(net, a, model):
    history, query = a["history"], a["query"]
    half = history.copy()
    half[:, -1, -1] /= 2
    predicted = torch.cat(
        [net(x)[:, -1, 0] for x in torch.from_numpy(half).split(128)]
    ).numpy()
    last = history[:, -1, 0]
    paths = dict(
        measured=history,
        split=expanded(history, predicted),
        linear=expanded(history, 0.5 * (a["goal"] + last)),
        stale=expanded(history, last),
    )
    batches = [inputs(h, query).split(128) for h in paths.values()]
    outputs = {v: [] for m, v in ARMS if m == model}
    for chunks in zip(*batches, strict=True):
        pair = []
        for v, x in zip(paths, chunks, strict=True):
            if v in ("measured", "split") and model != "swiglu":
                pred, cache = capture(net, x)
                torch.testing.assert_close(
                    cross(net, x[:, -1], cache, cache), pred, rtol=0, atol=2e-12
                )
                pair.append(cache)
            else:
                pred = net(x)[:, -1, 0]
            outputs[v].append(pred)
        if pair:
            m, s = pair
            here = chunks[0][:, -1]
            require(torch.equal(here, chunks[1][:, -1]), "Query changed")
            outputs["state"].append(cross(net, here, m, s))
            outputs["context"].append(cross(net, here, s, m))
            internal = cross(net, here, m, m, True)
            if model == "affine":
                torch.testing.assert_close(
                    internal, outputs["measured"][-1], rtol=0, atol=2e-12
                )
            outputs["internal"].append(internal)
    return predicted, {
        k: torch.cat(v).numpy().reshape(query.shape[:-1]) for k, v in outputs.items()
    }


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
        "Changed source study",
    )
    if record:
        out.mkdir()
        (out / "raw").mkdir()
    scores, runs = [], []
    with installed():
        for task in TASKS:
            for seed in cfg["seeds"]:
                start = time.perf_counter()
                a = histories(task.split("_")[1], seed)
                arrays = a.copy()
                for model in MODELS:
                    info, net = checkpoint(root, meta, task, seed, model)
                    mid, outputs = forecasts(net, a, model)
                    arrays[model + "_mid"] = mid
                    for view, p in outputs.items():
                        arrays[model + "_" + view] = p
                        for j, grid in enumerate(GRIDS):
                            scores.append(
                                info
                                | dict(view=view, grid=grid)
                                | decide(p[j], a["truth"][j], a["goal"])
                            )
                path = out / "raw" / f"{task}_{seed}.npz"
                raw_record(path, arrays, record)
                runs.append(
                    dict(
                        raw=path.name,
                        sha256=file_hash(path),
                        seconds=time.perf_counter() - start,
                    )
                )
                print(task, seed, len(scores), flush=True)
    require(len(scores) == 3200 and len(runs) == 64, "Incomplete study")
    table = out / "scores.csv"
    write(table, scores, record)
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
        with receipt.open("x") as fp:
            json.dump(data, fp, indent=2)
            fp.write("\n")
    old = json.loads(receipt.read_text())
    for now, prev in zip(runs, old["runs"], strict=True):
        require(0 < prev["seconds"] < float("inf"), "Invalid timer")
        now["seconds"] = prev["seconds"]
    require(data == old, "Replay failed")
    print(root.name, len(scores), file_hash(table), file_hash(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    run(args.root, args.output, args.record)
