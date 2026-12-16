"""Test smooth reconstructions on new calibration draws at fixed storage."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import broad_storage as bs, rotation_polynomial as poly
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

NAME = "broad_smooth"
SEEDS = range(49101, 49165)
SIZE = bs.SIZE | poly.SIZE


def evaluate(j, load, save, queries):
    dt = bs.attitude.PERIOD
    inputs = load(f"inputs-{j}")
    u, v, truth = (inputs[k] for k in ("raw", "first", "truth"))
    summaries = {}
    for width in bs.WIDTHS:
        base = load(f"record-{j}-block-{width}")
        extra = poly.encode(u, dt, width, base)
        fine = poly.encode(u, dt, width, base, 2)
        peak = max(np.linalg.norm(extra[k], axis=-1).max() for k in ("line_anchor", "quad_anchor"))
        summaries[width] = (base, extra, fine, peak)
        save(f"block-{j}-{width}", extra | {"refined_" + k: v for k, v in fine.items()})
    for kind, seed, mat in queries:
        target = bs.ref.apply(v, -dt * (u @ mat[:, :3].T + mat[:, 3]))[1][:, -1]
        data = dict(target=target, matrix=mat)
        tag = dict(record=j, windows=len(v), query=kind, seed=seed)
        if seed == 0:
            old = load(f"record-{j}-query-{kind}-0")
            np.testing.assert_array_equal(target, old["reference"])
        for width, (base, extra, fine, peak) in summaries.items():
            h = width * dt

            def apply(rotation):
                return (bs.product(rotation) @ v[..., None])[..., 0]

            decoded = bs.decode(base, h, mat) | poly.decode(extra, h, mat)
            require(decoded.keys() == SIZE.keys(), "Missing encoder")
            check = seed in (49101, 49102)
            if check:
                test = poly.decode(fine, h, mat, 2)
            for key, size in SIZE.items():
                pred = apply(decoded[key])
                np.testing.assert_allclose(
                    np.linalg.norm(pred, axis=1), np.linalg.norm(v, axis=1), rtol=0, atol=2e-12
                )
                data[f"{key}_{width}"] = pred
                if seed == 0 and key in bs.SIZE:
                    np.testing.assert_array_equal(pred, old[f"{key}_{width}"])
                row = tag | dict(width=width, method=key, size=size, peak=peak)
                error = ""
                if check and key in poly.SIZE:
                    fine_prediction = apply(test[key])
                    data[f"refined_{key}_{width}"] = fine_prediction
                    error = bs.errors(pred, fine_prediction)["vector"]
                yield row | dict(target="product", refinement=error) | bs.errors(pred, target)
                if seed == 0:
                    yield (
                        row
                        | dict(target="optical", refinement="")
                        | bs.errors(pred, truth, truth[:, 0].astype(np.float32))
                    )
        save(f"query-{j}-{kind}-{seed}", data)


def run(replay=False):
    out = OUT / NAME
    upstream = OUT / bs.NAME
    raw = ROOT / "results/local"
    folder = raw / NAME / "raw"
    if not replay:
        folder.mkdir(parents=True)
    meta = json.loads((upstream / "manifest.json").read_text())
    files = {}
    parents = {}

    def load(stem):
        key = "raw/" + stem + ".npz"
        path = raw / bs.NAME / key
        parents[key] = file_hash(path)
        require(parents[key] == meta["files"][key], "Changed reference")
        with np.load(path) as f:
            return dict(f)

    def save(stem, data):
        key = stem + ".npz"
        files["raw/" + key] = bs.turn_scores.save(folder / key, data, replay)

    check = poly.restrict(save)
    questions = [(q, 0, load(f"record-4-query-{q}-0")["matrix"]) for q in ("unit", "ls")]
    for seed in SEEDS:
        questions.extend(bs.queries(seed))
    rows = []
    for j in range(4, 10):
        start = time.perf_counter()
        rows.extend(evaluate(j, load, save, questions))
        print(j, len(rows), time.perf_counter() - start, flush=True)
    require(
        len(rows) == 6 * (2 * len(SEEDS) + 4) * len(bs.WIDTHS) * len(SIZE) and len(check) == 48,
        "Wrong counts",
    )
    if not replay:
        out.mkdir()
    params = [dict(query=k, seed=s, matrix=json.dumps(m.tolist())) for k, s, m in questions]
    for name, table in (("queries.csv", params), ("smooth.csv", check), ("scores.csv", rows)):
        path = out / name
        if replay:
            with path.open() as f:
                for row, record in zip(table, csv.DictReader(f), strict=True):
                    require({k: str(v) for k, v in row.items()} == record, "Changed table")
        else:
            write_csv(path, table)
        files[name] = file_hash(path)
    paths = [
        Path(__file__),
        Path(poly.__file__),
        Path(bs.__file__),
        ROOT / "notes/broad_smooth.md",
        upstream / "manifest.json",
    ]
    manifest = dict(
        files=files,
        parent_arrays=parents,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
    )
    if replay:
        require(json.loads((out / "manifest.json").read_text()) == manifest, "Changed manifest")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
