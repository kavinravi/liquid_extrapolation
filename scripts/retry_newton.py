"""Sensitivities of the Newton stopping rule, with all failed values retained."""

from contextlib import ExitStack
import json
import numpy as np
import torch

from harness.storage import require
from phasecorrect.iterate import Propagation, output
from scripts.compare import write_csv
from scripts.interference_scores import rms
from scripts.repair_fitted import LEVELS
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

CONDITIONS = {"original": 1e6, "high": 1e30, "finite": np.inf}


def flags(norm, pred, limit):
    bad = (~np.isfinite(norm)) | (~np.isfinite(pred)) | (norm > limit)
    return np.logical_or.accumulate(np.logical_or.accumulate(bad, axis=-1), axis=0)


@torch.no_grad()
def extend(x, coef):
    op = Propagation(torch.from_numpy(x), torch.from_numpy(coef).expand(*x.shape[:2], 3))
    path = op.start
    readings = []
    norms = []
    stopped = torch.zeros_like(op.bit)
    for _ in range(8):
        path = op.newton(path)
        v = output(path)
        h = torch.view_as_real(path).flatten(-2)
        peak = h.abs().amax(-1)
        norm = peak * torch.linalg.vector_norm(h / peak.clamp_min(1)[..., None], dim=-1)
        norm = torch.where(peak < 1, torch.linalg.vector_norm(h, dim=-1), norm)
        readings.append(v.numpy())
        norms.append(norm.numpy())
        stopped = (stopped | ~v.isfinite() | ~norm.isfinite()).cumsum(1) > 0
        path = torch.where(stopped[..., None], op.reset[:, None], path)
    return np.stack(readings), np.stack(norms)


def summarize(pred, norm, truth, full, lengths, old, scale):
    blocked = {k: flags(norm, pred, v) for k, v in CONDITIONS.items()}
    out = dict(pred=pred, norm=norm)
    for k, f in blocked.items():
        out[k + "_first"] = np.where(f.any(0), f.argmax(0) + 1, 0).astype(np.uint8)
    for i in range(len(pred)):
        name = f"{scale}_newton{i + 1}"
        f = blocked["original"][i]
        np.testing.assert_array_equal(f, old[name + "_failed"])
        np.testing.assert_array_equal(pred[i][~f], old[name][~f])
    rows = []
    for n in lengths:
        y = pred[:, :, n - 1]
        h = norm[:, :, n - 1]
        for k, invalid in blocked.items():
            f = invalid[:, :, n - 1]
            retry = blocked["original"][:, :, n - 1] & ~f
            good = retry & (np.abs(y - full[:, n - 1]) < 0.01)
            stable = good & (np.abs(h - np.sqrt(2)) < 0.01)
            first = np.zeros(len(truth), bool)
            ever = first.copy()
            for i in range(len(y)):
                value = np.where(f[i], 0, np.clip(y[i], -1, 1))
                rows.append(
                    dict(
                        n=n,
                        rule=k,
                        scans=i + 1,
                        failures=int(f[i].sum()),
                        first=int((f[i] & ~first).sum()),
                        newly_allowed=int(retry[i].sum()),
                        recovered=int(good[i].sum()),
                        stable=int(stable[i].sum()),
                        temporary=int((ever & ~good[i]).sum()),
                        ever=int((ever | good[i]).sum()),
                        terminal=rms(value - truth[:, n - 1]),
                        discrepancy=rms(value - full[:, n - 1]),
                    )
                )
                first |= f[i]
                ever |= good[i]
    return rows, out


def run():
    configure()
    raw = ROOT / "results/local/retry_newton/raw"
    raw.mkdir(parents=True)
    dest = OUT / "retry_newton"
    dest.mkdir()
    parents = {key: OUT / key / "manifest.json" for key in ("phase_fitted", "repair_fitted")}
    records = {k: json.loads(p.read_text()) for k, p in parents.items()}
    input_files = records["phase_fitted"]["files"]
    files = {}
    scores = []
    for name in sorted(input_files):
        if not name.startswith("raw/"):
            continue
        filename = name.split("/")[-1]
        _, law, suffix = filename.removesuffix(".npz").split("_")
        design, seed = suffix.split("-")
        with ExitStack() as stack:
            arrays = []
            for k, source in records.items():
                path = ROOT / "results/local" / k / "raw" / filename
                require(file_hash(path) == source["files"][name], "Different reference inputs")
                arrays.append(stack.enter_context(np.load(path, allow_pickle=False)))
            before, old = arrays
            stored = {}
            for scale, lengths in LEVELS.items():
                x = before[scale + "_x"]
                pred, norm = extend(x, before["estimates"][0])
                block, values = summarize(
                    pred,
                    norm,
                    before[scale + "_truth"],
                    before[scale + "_shared_full"],
                    lengths,
                    old,
                    scale,
                )
                label = {"small16": "small", "large16": "large"}.get(scale, scale)
                scores.extend(
                    dict(law=law, design=design, seed=seed, scale=label) | s for s in block
                )
                stored.update({scale + "_" + k: v for k, v in values.items()})
        np.savez_compressed(raw / filename, **stored)
        files[name] = file_hash(raw / filename)
        print(filename, len(scores), flush=True)
    require(len(scores) == 96 * 37 * 24, "Wrong score count")
    write_csv(dest / "scores.csv", scores)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    paths = [str(p.relative_to(ROOT)) for p in parents.values()] + [
        "scripts/retry_newton.py",
        "scripts/repair_fitted.py",
        "notes/retry_newton.md",
        "phasecorrect/__init__.py",
        "phasecorrect/iterate.py",
        "scripts/interference_scores.py",
    ]
    write_json(
        dest / "manifest.json",
        dict(
            studies=records["phase_fitted"]["studies"],
            sources={p: file_hash(ROOT / p) for p in paths},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
