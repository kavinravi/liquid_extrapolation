"""Quantify decoder integration error on frozen 64-interval queries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import broad_smooth as smooth, broad_storage as bs, rotation_polynomial as poly
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

NAME = "storage_accuracy"
WIDTH = 64
LEVELS = (1, 4, 8)


def discrepancies(prediction):
    best = prediction[8]
    return {f"diff_{i}": bs.errors(prediction[i], best)["vector"] for i in (1, 4)}


def run(replay=False):
    out = OUT / NAME
    public = OUT / smooth.NAME
    raw = ROOT / "results/local"
    folder = raw / NAME / "raw"
    if not replay:
        folder.mkdir(parents=True)
    files = {}
    dt = bs.attitude.PERIOD
    sources = [
        Path(__file__),
        Path(smooth.__file__),
        Path(poly.__file__),
        Path(bs.__file__),
        ROOT / "notes/storage_accuracy.md",
        public / "queries.csv",
    ]
    upstream = {}
    for name in (bs.NAME, smooth.NAME):
        path = OUT / name / "manifest.json"
        sources.append(path)
        upstream[name] = json.loads(path.read_text())["files"]

    def load(name, stem):
        key = "raw/" + stem + ".npz"
        path = raw / name / key
        require(file_hash(path) == upstream[name][key], "Changed input")
        with np.load(path) as f:
            return dict(f)

    def save(stem, arrays):
        key = stem + ".npz"
        files["raw/" + key] = bs.turn_scores.save(folder / key, arrays, replay)

    require(
        file_hash(public / "queries.csv") == upstream[smooth.NAME]["queries.csv"], "Changed queries"
    )
    with (public / "queries.csv").open() as f:
        queries = list(csv.DictReader(f))
    inputs, encoded = {}, {}
    for j in range(6, 10):
        inputs[j] = v = load(bs.NAME, f"inputs-{j}")
        base = load(bs.NAME, f"record-{j}-block-{WIDTH}")
        for level in LEVELS:
            encoded[j, level] = s = poly.encode(v["raw"], dt, WIDTH, base, level)
            if level == 1:
                old = load(smooth.NAME, f"block-{j}-{WIDTH}")
                for k in s:
                    np.testing.assert_array_equal(old[k], s[k], strict=True)
            else:
                save(f"summary-{j}-{level}", s)
    scores = []
    for q in queries:
        kind, seed, mat = q["query"], int(q["seed"]), np.array(json.loads(q["matrix"]))
        data = {}
        for j in range(6, 10):
            u = inputs[j]
            raw_query = load(smooth.NAME, f"query-{j}-{kind}-{seed}")
            np.testing.assert_array_equal(mat, raw_query["matrix"], strict=True)
            rate = -dt * (u["raw"] @ mat[:, :3].T + mat[:, 3])
            target = bs.ref.apply(u["first"], rate)[1][:, -1]
            np.testing.assert_array_equal(target, raw_query["target"], strict=True)
            data[j] = pred = dict(target=target, truth=u["truth"])
            for level in LEVELS:
                decoded = poly.decode(encoded[j, level], WIDTH * dt, mat, level)
                for m, rot in decoded.items():
                    p = (bs.product(rot) @ u["first"][..., None])[..., 0]
                    if level == 1:
                        np.testing.assert_array_equal(p, raw_query[f"{m}_{WIDTH}"], strict=True)
                    pred[f"{m}_{level}"] = p
            save(f"query-{j}-{kind}-{seed}", pred)
        data[0] = {key: np.concatenate([p[key] for p in data.values()]) for key in data[6]}
        require(len(data[0]["target"]) == 485, "Wrong window set")
        for j, arrays in data.items():
            for m in poly.SIZE:
                pred = {n: arrays[f"{m}_{n}"] for n in LEVELS}
                change = discrepancies(pred)
                for n, estimate in pred.items():
                    row = dict(
                        query=kind,
                        seed=seed,
                        record=j,
                        method=m,
                        refinement=n,
                        windows=len(estimate),
                    )
                    err = bs.errors(estimate, arrays["target"])
                    if seed == 0:
                        opt = bs.errors(
                            estimate, arrays["truth"], arrays["truth"][:, 0].astype(np.float32)
                        )
                        err.update({"optical_" + k: v for k, v in opt.items()})
                    scores.append(row | change | err)
        if seed % 8 == 0:
            print(kind, seed, len(scores), flush=True)

    require(len(queries) == 130 and len(scores) == 130 * 5 * 8 * 3, "Wrong number of checks")
    table = out / "scores.csv"
    if not replay:
        out.mkdir()
        write_csv(table, scores)
    else:
        with table.open() as f:
            for row, r in zip(scores, csv.DictReader(f), strict=True):
                require(
                    {k: v for k, v in r.items() if v != ""} == {k: str(v) for k, v in row.items()},
                    "Different score",
                )
    files[table.name] = file_hash(table)
    manifest = dict(files=files, sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources})
    if replay:
        require(json.loads((out / "manifest.json").read_text()) == manifest, "Different manifest")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
