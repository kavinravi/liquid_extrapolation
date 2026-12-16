"""Use an inverse estimated from the observed unit step to transfer long time maps."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

import orbits
from harness.plan import source_hashes
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import orbit_forecast as fo
from scripts import orbit_intervention as iv
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def wrap(x):
    return (x % 1.0) % 1.0


class Local:
    def __init__(self, x, y):
        require(x.shape[1] in (2, 3) and y.shape == (len(x), 2) and len(x) >= 16, "Invalid memory")
        box = [1.0, 1.0, 4.0][: x.shape[1]]
        self.tree = cKDTree(x, boxsize=box)
        self.y = y

    def __call__(self, x, nearest=False):
        idx = self.tree.query(x, k=1 if nearest else 16)[1]
        if nearest:
            return self.y[idx]
        z = self.tree.data[idx] - x[:, None, :]
        z[..., :2] -= np.rint(z[..., :2])
        design = np.concatenate((np.ones_like(z[..., :1]), z), axis=-1)
        transpose = design.transpose(0, 2, 1)
        gram = transpose @ design
        gram[:, 1:, 1:] += 1e-10 * np.eye(x.shape[1])
        return np.linalg.solve(gram, transpose @ self.y[idx])[:, 0]

    def size(self):
        return self.tree.data.nbytes + self.y.nbytes


def memory(train):
    x, y = (t.numpy().reshape(-1, t.shape[-1]).astype(float) for t in train)
    pos = x[:, :2]
    dt = x[:, -1]
    label = y[:, :2] / orbits.SCALE
    is_one = dt == 1
    require(is_one.sum() == len(dt) // 2 and dt.min() == 1, "Wrong anchor set")
    target = wrap(pos[is_one] + label[is_one])
    return (target, -label[is_one]), (
        np.column_stack((wrap(pos[~is_one]), dt[~is_one])),
        label[~is_one],
    )


def queries(seed, family, n=512):
    rng = np.random.default_rng([45401, seed])
    x = rng.random((n, 2))
    t = (np.arange(n) + rng.random(n)) / n
    law = orbits.system(seed, family)
    target = orbits.exact(x, t, law)
    true = orbits.exact(x, np.full(n, -1.0), law)
    check = orbits.exact(wrap(x + true), 1 + t, law) + true
    np.testing.assert_allclose(target, check, rtol=0, atol=2e-12)
    return x, t, target, true


def timed(fn, *args):
    start = perf_counter()
    result = fn(*args)
    return result, perf_counter() - start


def metric(p, y, t):
    err = p - y
    require(err.shape == y.shape == (len(t), 2) and np.isfinite(err).all(), "Invalid prediction")
    bins = np.sqrt(np.mean(err.reshape(8, -1, 2) ** 2, axis=(1, 2)))
    first = t < 0.125
    return dict(
        rmse=np.sqrt(np.mean(err**2)),
        early=np.sqrt(np.mean((err[first] / np.maximum(1 / 128, t[first, None])) ** 2)),
        **{f"bin{i}": b for i, b in enumerate(bins)},
    )


@torch.no_grad()
def predictions(net, x, t, reverse, near, r, truth, lookup):
    def f(z, h):
        return fo.step(net, torch.from_numpy(wrap(z)), torch.from_numpy(h[:, None])).numpy()

    one = np.ones_like(t)
    yield "direct", *timed(f, x, t)
    forward, elapsed = timed(f, x, 1 + t)
    yield "shift", forward, elapsed
    anchor, cost = timed(f, x, one)
    yield "subtract", forward - anchor, elapsed + cost
    after, cost = timed(reverse, wrap(x + forward + t[:, None] * np.array([1.0, 0.0])))
    yield "after", forward + after, elapsed + cost
    learned, elapsed = timed(f, x + r, 1 + t)
    yield "before", r + learned, elapsed + lookup["before"]
    base, cost = timed(f, x + r, one)
    yield "corrected", learned - base, elapsed + lookup["before"] + cost
    pred, cost = timed(f, x + near, 1 + t)
    yield "nearest", near + pred, cost + lookup["nearest"]
    pred, cost = timed(f, x + truth, 1 + t)
    yield "oracle", truth + pred, cost


def group(root, cfg, task, seed, trials):
    _, family, design = task.split("_")
    x, t, y, truth = queries(seed, family)
    ids = []
    for arm in cfg["models"]:
        trial = trials[task, arm, seed]
        folder = root / "trials" / task / str(seed) / arm / f"attempt-{int(trial['attempt']):03d}"
        ids.append(read_record(folder / "record.json")["data"]["train"])
    require(all(z == ids[0] for z in ids), "Different training labels")
    bank = open_bank(root, {"train": ids[0]})["train"]
    (inputs, other), load_time = timed(memory, bank)
    reverse, build_time = timed(Local, *inputs)
    r, search = timed(reverse, x)
    near, nearest = timed(reverse, x, True)
    tag = dict(seed=seed, task=task, family=family, design=design)
    data = dict(x=x, t=t, y=y, truth=truth, reverse=r, nearest=near)
    info = tag | dict(
        bank=ids[0]["key"],
        n=len(inputs[0]),
        bytes=reverse.size(),
        load_s=load_time,
        build_s=build_time,
        search_s=search,
        nearest_s=nearest,
        reverse=np.sqrt(np.mean((r - truth) ** 2)),
        nearest=np.sqrt(np.mean((near - truth) ** 2)),
    )
    if design == "spread":
        forward, build = timed(Local, *other)
        p, cost = timed(forward, np.column_stack((wrap(x + r), 1 + t)))
        data["local"] = r + p
        info.update(
            forward_bytes=forward.size(),
            forward_build_s=build,
            local_s=cost + search,
            **metric(r + p, y, t),
        )
    scores = []
    for arm in cfg["models"]:
        row = trials[task, arm, seed]
        net, sha = iv.run_one(root, cfg, row)
        net.eval().double()
        for method, output, elapsed in predictions(
            net, x, t, reverse, near, r, truth, dict(before=search, nearest=nearest)
        ):
            data[arm + "__" + method] = output
            scores.append(
                tag
                | dict(
                    model=arm,
                    method=method,
                    trial=row["trial"],
                    weights=sha,
                    id_ok=row["id_ok"],
                    attempt=row["attempt"],
                    seconds=elapsed,
                    **metric(output, y, t),
                )
            )
    return data, info, scores


def run(name, replay=False):
    configure()
    root = iv.LOCAL / name
    out = OUT / (name + "_bridge")
    folder = iv.LOCAL / out.name / "raw"
    report = OUT / name / "report"
    entry = index(report)
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        entry["id"] == meta["identity"]
        and source_hashes(cfg) == meta["sources"]
        and entry["planned"] == entry["complete"] == entry["replayed"]
        and entry["max_abs"] == 0,
        "Wrong parent or unreplayed fits",
    )
    trials = dict(rows(report / "trials.csv"))
    deps = [Path(__file__), Path(iv.__file__), Path(fo.__file__), ROOT / "notes/orbit_bridge.md"]
    if name == "orbit_replication":
        deps.append(ROOT / "notes/orbit_bridge_replication.md")
    sources = {str(p.relative_to(ROOT)): file_hash(p) for p in deps}
    if not replay:
        folder.mkdir(parents=True)
    files, scores, systems = {}, [], []
    with orbits.installed():
        for seed, task in product(cfg["seeds"], cfg["tasks"]):
            arrays, info, rows_out = group(root, cfg, task, seed, trials)
            p = folder / f"{task}-{seed}.npz"
            if replay:
                with np.load(p) as old:
                    require(old.files == list(arrays), "Different outputs")
                    for k, v in arrays.items():
                        np.testing.assert_array_equal(v, old[k], strict=True)
            else:
                with p.open("xb") as f:
                    np.savez(f, **arrays)
            files["raw/" + p.name] = file_hash(p)
            scores.extend(rows_out)
            systems.append(info)
            print(seed, task, len(scores), flush=True)
    require(len(scores) == 8 * entry["planned"], "Incorrect number of predictions")
    if not replay:
        out.mkdir()
    for fn, table in (("scores.csv", scores), ("systems.csv", systems)):
        if replay:
            with (out / fn).open() as f:
                for r, old in zip(table, csv.DictReader(f), strict=True):
                    require(
                        all(
                            (k.endswith("_s") or k == "seconds" or old[k] == str(v))
                            for k, v in r.items()
                        ),
                        "Different scores",
                    )
        else:
            write_csv(out / fn, table)
        files[fn] = file_hash(out / fn)
    result = dict(
        study=entry["id"],
        files=files,
        sources=sources,
        replay=file_hash(report.parent / "replay.json"),
    )
    path = out / "manifest.json"
    if replay:
        require(json.loads(path.read_text()) == result, "Different record")
    else:
        write_json(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("orbit_pilot", "orbit_integrators", "orbit_replication"))
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
