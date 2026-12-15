"""Matched scan counts after fitting the same three coefficients."""

import csv
import json

import numpy as np
import torch

from harness.storage import require
from phasecorrect.iterate import Propagation, output
from scripts.compare import write_csv
from scripts.interference_scores import NAMES, rms
from scripts.phase_fitted import SCALES
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

LEVELS = {
    "nominal": (16,),
    "large16": (2, 4, 8, 16),
    "small16": (2, 4, 8, 16),
    **{str(e): (8, 16, 24, 32) for e in SCALES},
}


def guard(path, failed, reset):
    norm = torch.linalg.vector_norm(path, dim=-1)
    invalid = failed | ~norm.isfinite() | (norm > 1.0e6)
    failed = invalid.cumsum(1) > 0
    return torch.where(failed[..., None], reset[:, None], path), norm, failed


def iterations(solver):
    warm = None
    for mode, step, base in (
        ("direction", 1, 0),
        ("repair", 2, 0),
        ("newton", 1, 0),
        ("normalized", 1, 0),
        ("warm", 1, 2),
    ):
        state = warm if mode == "warm" else solver.start
        failed = torch.zeros_like(solver.bit)
        for scans in range(base + step, 9, step):
            if mode in ("repair", "direction"):
                raw = solver.direction(state, mode == "repair")
            else:
                raw = solver.newton(state, mode != "newton")
            state, norm, failed = guard(raw, failed, solver.reset)
            if mode != "newton":
                require(
                    not failed.any() and (norm.square() - 2).abs().max() < 1e-9,
                    "Lost unitary bound",
                )
            if mode == "repair" and scans == 2:
                warm = state
            yield mode, scans, output(raw).numpy(), norm.numpy(), failed.numpy()


@torch.no_grad()
def measure(x, coef, truth, reference, direction2, lengths):
    op = Propagation(torch.from_numpy(x), torch.from_numpy(coef).expand(*x.shape[:2], 3))
    rows = []
    data = {}
    for mode, count, pred, norm, failed in iterations(op):
        label = mode + str(count)
        data[label] = pred
        data[label + "_norm"] = norm
        data[label + "_failed"] = failed
        if mode == "direction" and count == 2:
            np.testing.assert_allclose(pred, direction2, rtol=0, atol=2e-8)
        for n in lengths:
            f = failed[:, n - 1]
            y = pred[:, n - 1]
            target = truth[:, n - 1]
            value = np.where(f, 0, np.clip(y, -1, 1))
            good = ~f
            rows.append(
                dict(
                    n=n,
                    mode=mode,
                    scans=count,
                    terminal=rms(value - target),
                    discrepancy=rms(value - reference[:, n - 1]),
                    failures=int(f.sum()),
                    nonfinite=int((~np.isfinite(y)).sum()),
                    clipped=int((abs(y[good]) > 1).sum()),
                    peak=float(np.max(abs(y[good]), initial=0)),
                    excess=float(np.max(np.abs(norm[good, :n] ** 2 - 2), initial=0)),
                    maxerr=float(np.max(abs(value - reference[:, n - 1]))),
                )
            )
    return rows, data


def run():
    configure()
    base = ROOT / "results/local"
    raw = base / "repair_fitted/raw"
    raw.mkdir(parents=True)
    dest = OUT / "repair_fitted"
    dest.mkdir()
    path = OUT / "phase_fitted/manifest.json"
    parent = json.loads(path.read_text())
    fits = path.with_name("fits.csv")
    require(file_hash(fits) == parent["files"][fits.name], "Wrong fitted model")
    with fits.open() as f:
        params = [t for t in csv.DictReader(f) if t["fit"] == "shared"]
    require(len(set(r["trial"] for r in params)) == len(params) == 96, "Wrong coverage")
    scores = []
    files = {}
    for r in params:
        tags = {k: r[k] for k in ("law", "design", "seed")}
        filename = "interference_{law}_{design}-{seed}.npz".format(**tags)
        before = base / "phase_fitted/raw" / filename
        name = "raw/" + filename
        require(file_hash(before) == parent["files"][name], "Different parent array")
        data = {}
        with np.load(before, allow_pickle=False) as bank:
            coef = bank["estimates"][0]
            np.testing.assert_array_equal(coef, [float(r[k]) for k in NAMES])
            for scale, lengths in LEVELS.items():
                block, values = measure(
                    bank[scale + "_x"],
                    coef,
                    bank[scale + "_truth"],
                    bank[scale + "_shared_full"],
                    bank[scale + "_shared_scan2"],
                    lengths,
                )
                label = {"small16": "small", "large16": "large"}.get(scale, scale)
                scores.extend(tags | dict(scale=label) | s for s in block)
                data.update({scale + "_" + k: v for k, v in values.items()})
        np.savez_compressed(raw / filename, **data)
        files[name] = file_hash(raw / filename)
        print(filename, len(scores), flush=True)
    require(len(scores) == 96 * 37 * 34, "Wrong score count")
    require(
        {r["scale"] for r in scores} == {"small", "large", "nominal", *map(str, SCALES)},
        "Changed scale labels",
    )
    write_csv(dest / "scores.csv", scores)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    paths = [
        str(path.relative_to(ROOT)),
        "scripts/repair_fitted.py",
        "scripts/phase_fitted.py",
        "scripts/interference_scores.py",
        "phasecorrect/iterate.py",
        "phasecorrect/__init__.py",
        "notes/repair_fitted.md",
    ]
    write_json(
        dest / "manifest.json",
        dict(
            studies=parent["studies"], sources={k: file_hash(ROOT / k) for k in paths}, files=files
        ),
    )


if __name__ == "__main__":
    run()
