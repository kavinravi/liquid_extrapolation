"""Compress high-rate movement once, then answer different calibration queries."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import attitude
from harness.storage import require
from scripts import broad_reference as ref, turn_scores
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

NAME = "broad_storage"
WIDTHS = (8, 16, 32, 64, 128, 256)
SIZE = dict(
    mean=3,
    halves=6,
    thirds=9,
    thirteen=39,
    nominal=3,
    rotate=3,
    tangent=39,
    area=6,
    moment=9,
    residual=6,
    centered=9,
)


def exp(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape, 3)


def log(r):
    return Rotation.from_matrix(r.reshape(-1, 3, 3)).as_rotvec().reshape(r.shape[:-1])


def product(rot):
    """Later rotations act on the left."""
    result = rot[..., 0, :, :]
    for i in range(1, rot.shape[-3]):
        result = rot[..., i, :, :] @ result
    return result


def sections(increments, count):
    n = increments.shape[-2]
    start = np.arange(count)[:, None] * n
    step = np.arange(n)[None, :] * count
    overlap = (np.minimum(start + n, step + count) - np.maximum(start, step)).clip(min=0)
    return (overlap / count) @ increments


def merge(left, right, s, t):
    i, b, c = left
    j, d, e = right
    return i + j, b + d + np.cross(j, i) / 2, c + e + (s * j - t * i) / 2


def integrals(v, dt):
    """Moments of consecutive piecewise-constant increments, including time."""
    n = v.shape[-2]
    i = v.sum(-2)
    b = np.cross(v, np.cumsum(v, axis=-2) - v).sum(-2) / 2
    c = np.einsum("t,...ti->...i", dt * (np.arange(n) + 0.5 - n / 2), v)
    return i, b, c


def nominal(u, dt):
    """Block product and its left-trivialized 3 by 12 Jacobian at [identity, zero]."""
    r = -dt * u
    matrices = exp(r)
    jac = ref.transpose_left(r[..., None, :], np.eye(3))
    full = np.broadcast_to(np.eye(3), matrices.shape[:-3] + (3, 3))
    result = np.zeros(full.shape + (4,))
    for j in reversed(range(u.shape[-2])):
        v = -dt * (full @ jac[..., j, :, :])
        result[..., :3] += v[..., None] * u[..., None, None, j, :]
        result[..., 3] += v
        full = full @ matrices[..., j, :, :]
    return log(full), result


def encode(u, dt, width):
    require(
        u.ndim == 3 and u.shape[-1] == 3 and width > 0 and u.shape[1] % width == 0 and dt > 0,
        "Invalid blocks",
    )
    blocks = u.reshape(len(u), -1, width, 3)
    v = dt * blocks
    i, b, c = integrals(v, dt)
    initial, jac = nominal(blocks, dt)
    undo = exp(i / 2)
    e = log(undo @ exp(initial) @ undo)
    return dict(
        mean=i,
        halves=sections(v, 2),
        thirds=sections(v, 3),
        thirteen=sections(v, 13),
        rotation=initial,
        jacobian=jac,
        area=b,
        time=c,
        residual=e,
    )


def decode(s, h, mat):
    w, b = mat[:, :3], mat[:, 3]
    i = s["mean"]
    z = -i @ w.T - h * b
    result = dict(mean=exp(z))
    for key in ("halves", "thirds", "thirteen"):
        v = s[key]
        result[key] = product(exp(-v @ w.T - (h / v.shape[-2]) * b))
    r = s["rotation"]
    result["nominal"] = exp(r)
    result["rotate"] = exp(r @ w.T - h * b)
    change = np.einsum("...ijk,jk->...i", s["jacobian"], mat - np.eye(3, 4))
    result["tangent"] = exp(change) @ result["nominal"]
    cof = np.cross(w[:, [1, 2, 0]], w[:, [2, 0, 1]], axis=0)
    area = s["area"] @ cof.T
    moment = np.cross(s["time"] @ w.T, b)
    result["area"] = exp(z + area)
    result["moment"] = exp(z + area + moment)
    residual = s["residual"] @ cof.T
    half = exp(z / 2)
    result["residual"] = half @ exp(residual) @ half
    result["centered"] = half @ exp(residual + moment) @ half
    return result


def queries(seed):
    rng = np.random.default_rng(seed)
    w = np.eye(3) + 0.2 * rng.standard_normal((3, 3)) / np.sqrt(3)
    yield "linear", seed, np.column_stack((w, np.zeros(3)))
    yield "affine", seed, np.column_stack((w, 0.5 * rng.standard_normal(3)))


def errors(prediction, truth, projection=None):
    e = prediction - truth
    scalar = e[:, 0] if projection is None else prediction[:, 0] - projection
    return dict(
        rmse=np.sqrt(np.mean(scalar**2)),
        vector=np.sqrt(np.sum(e**2) / len(e)),
        maximum=np.linalg.norm(e, axis=1).max(),
    )


def evaluate(u, dt, first, widths, questions, save, record=0, truth=None, earlier=None):
    summaries = {width: encode(u, dt, width) for width in widths}
    for width, s in summaries.items():
        save(f"block-{width}", s)
    for kind, seed, mat in questions:
        steps = -dt * (u @ mat[:, :3].T + mat[:, 3])
        target = ref.apply(first, steps)[1][:, -1]
        raw = dict(matrix=mat, reference=target)
        tag = dict(record=record, windows=len(first), query=kind, seed=seed)
        optical = truth is not None and seed == 0
        if optical:
            projection = truth[:, 0].astype(np.float32)
            row = errors(target, truth, projection)
            previous = earlier[kind + "_full", record]
            for key in ("rmse", "vector"):
                np.testing.assert_allclose(row[key], float(previous[key]), atol=1e-15, rtol=1e-13)
            yield (
                tag
                | dict(
                    width=1, seconds=dt, method="full", size=3, max_residual="", target="optical"
                )
                | row
            )
        for width, summary in summaries.items():
            decoded = decode(summary, width * dt, mat)
            require(decoded.keys() == SIZE.keys(), "Missing method")
            peak = np.linalg.norm(summary["residual"], axis=-1).max()
            for method, rotation in decoded.items():
                pred = (product(rotation) @ first[..., None])[..., 0]
                np.testing.assert_allclose(
                    np.linalg.norm(pred, axis=1), np.linalg.norm(first, axis=1), rtol=0, atol=1e-12
                )
                raw[f"{method}_{width}"] = pred
                meta = tag | dict(
                    width=width,
                    seconds=width * dt,
                    method=method,
                    size=SIZE[method],
                    max_residual=peak,
                )
                yield meta | dict(target="product") | errors(pred, target)
                if optical:
                    yield meta | dict(target="optical") | errors(pred, truth, projection)
        save(f"query-{kind}-{seed}", raw)


def scaling(save):
    u = np.random.default_rng(49000).uniform(-0.5, 0.5, (256, 24, 3))
    v = np.broadcast_to([0.0, 1.0, 0.0], (256, 3))
    save("controlled", dict(u=u, v=v))
    table = []
    for p in range(10):
        table.extend(
            evaluate(
                u,
                2.0 ** (-p) / 24,
                v,
                [24],
                queries(49001),
                lambda name, a: save(f"duration-{p}-{name}", a),
            )
        )
    return table


def run(replay=False):
    out = OUT / NAME
    folder = ROOT / "results/local" / NAME / "raw"
    if not replay:
        folder.mkdir(parents=True)
    files = {}

    def save(name, arrays):
        key = name + ".npz"
        files["raw/" + key] = turn_scores.save(folder / key, arrays, replay)

    upstream = OUT / "broad_evaluation_scores"
    meta = json.loads((upstream / "manifest.json").read_text())

    def table(name):
        require(file_hash(upstream / name) == meta["files"][name], "Changed reference")
        with (upstream / name).open() as f:
            return list(csv.DictReader(f))

    (fit,) = [r for r in table("fits.csv") if r["model"] == "ls"]
    earlier = {
        (r["model"], int(r["record"])): r
        for r in table("scores.csv")
        if r["scheme"] == "id" and r["record"] != "0" and r["model"] in ("ls_full", "unit_full")
    }
    questions = [
        ("unit", 0, np.eye(3, 4)),
        ("ls", 0, np.array(json.loads(fit["par"])).reshape(3, 4)),
    ]
    for seed in range(49001, 49017):
        questions.extend(queries(seed))

    controlled = scaling(save)
    rows = []
    for j in range(4, 10):
        idx, ok, v, truth, u = attitude.samples(j, 256)
        first = v.astype(float)
        save(f"inputs-{j}", dict(starts=idx, usable=ok, first=first, truth=truth, raw=u))
        rows.extend(
            evaluate(
                u,
                attitude.PERIOD,
                first,
                WIDTHS,
                questions,
                lambda name, a: save(f"record-{j}-{name}", a),
                j,
                truth,
                earlier,
            )
        )
        print(j, len(rows), flush=True)
    require(
        len(rows) == 6 * (36 * len(WIDTHS) * len(SIZE) + 2) and len(controlled) == 20 * len(SIZE),
        "Missing data",
    )
    if not replay:
        out.mkdir()
    params = [dict(query=k, seed=s, matrix=json.dumps(a.tolist())) for k, s, a in questions]
    for name, data in (("queries.csv", params), ("scores.csv", rows), ("scaling.csv", controlled)):
        path = out / name
        if replay:
            with path.open() as f:
                for a, b in zip(data, csv.DictReader(f), strict=True):
                    require({k: str(v) for k, v in a.items()} == b, "Different table")
        else:
            write_csv(path, data)
        files[name] = file_hash(path)
    paths = (
        Path(__file__),
        Path(ref.__file__),
        Path(turn_scores.__file__),
        Path(attitude.__file__),
        ROOT / "attitude/sources.json",
        ROOT / "notes/broad_storage.md",
        upstream / "manifest.json",
        upstream / "scores.csv",
        upstream / "fits.csv",
    )
    manifest = dict(files=files, sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths})
    if replay:
        require(json.loads((out / "manifest.json").read_text()) == manifest, "Changed manifest")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
