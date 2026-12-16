"""Test frozen models on independent inputs sharing a reset and terminal question."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import mixing as m
from harness import TASKS
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from mixing import models
from scripts import mixing_response as r, mixing_replay
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash

PILOT = "mixing_twins"
FULL = PILOT + "_replication"
SEEDS = tuple(range(59101, 59133))
NAMES = (*r.CONTROLS, *models.MODELS)


def frozen(folder, meta, level, seed, kind):
    task = f"mixing_{level}"
    key = f"{task}/{seed}/{kind}"
    base = folder / "trials" / key / "attempt-001"
    rec = read_record(base / "record.json")
    cfg = meta["config"]
    path = base / "weights.pt"
    require(
        rec["study"] == meta["identity"]
        and rec["key"] == key
        and rec["attempt"] == 1
        and rec["updates"] == cfg["training"]["steps"]
        and file_hash(path) == rec["files"][path.name],
        "Parent weights changed",
    )
    if rec["status"] != "ok":
        require(
            rec["status"] == "failed"
            and mixing_replay.recognized(key, rec["error"].splitlines()[-1]),
            "Unexpected parent failure",
        )
    model = initialize(TASKS[task], cfg["models"][kind], cfg["training"]["width"], seed, "cpu")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.double().eval(), rec["status"], rec["files"][path.name]


@torch.inference_mode()
def forecasts(model, x):
    y = torch.from_numpy(x)
    return torch.cat([model(z)[:, :, 0] for z in y.split(128)]).numpy()


def targets(x, true):
    row = np.arange(len(x))
    z = x[:, 0, :2].copy()
    j = x[:, 0, 8:10].argmax(1)
    result = []
    for token in x.transpose(1, 0, 2):
        kind = token[:, 2:6].argmax(1)
        i = kind // 2
        angle = z[row, i] + true[kind]
        z[row, 1 - i] += token[:, 6] * np.sin(angle) + token[:, 7] * np.cos(angle)
        result.append(np.sqrt(2) * np.cos(z[row, j] + token[:, 10]))
    y = np.column_stack(result)
    np.testing.assert_array_equal(y[:, -1], m.observe(x, true))
    require(
        np.max(abs(y[:, -1] - m.observe(x, true, np.longdouble))) < 1e-5, "Check target precision"
    )
    return y


def run(folder, meta, seed, name, replay):
    archive = Archive(f"{name}/{seed}", replay)
    theta = m.phases(seed)
    estimates, scores, spectra = [], [], []
    for level, A in m.AMPLITUDES.items():
        x, ids = r.sample(seed, A)
        words = r.swap(x, ids)
        y = {k: targets(v, theta) for k, v in words.items()}
        archive.save(level, x=x, **{f"ids{t}": q for t, q in ids.items()}, **y)
        tic = perf_counter()
        baselines = {k: r.predict(v, A, theta) for k, v in words.items()}
        baseline_s = perf_counter() - tic
        for kind in NAMES:
            status = "analytic"
            sha = "analytic"
            gap = 0.0
            if kind in r.CONTROLS:
                p = {k: baselines[k][kind] for k in words}
                elapsed = baseline_s
            else:
                model, status, sha = frozen(folder, meta, level, seed, kind)
                tic = perf_counter()
                p = {k: forecasts(model, v) for k, v in words.items()}
                elapsed = perf_counter() - tic
                for t in r.LENGTHS:
                    # Restore the original end-only input and compare with prefix extraction.
                    cropped = m.prefix(words["pair"][:16], t)
                    diff = abs(forecasts(model, cropped)[:, -1] - p["pair"][:16, t - 1])
                    gap = max(gap, float(diff.max()))
                require(gap < 1e-5, "Unexpected question effect")
            require(all(np.isfinite(v).all() for v in p.values()), "Incomplete forecasts")
            tag = dict(seed=seed, panel=level, model=kind, status=status)
            estimates.append(tag | dict(weights=sha, forecast_s=elapsed, prefix_gap=gap))
            rows, parts = r.measurements(tag, y, p)
            scores.extend(rows)
            spectra.extend(parts)
            archive.save(f"{level}_{kind}", **p)
        print(seed, level, len(scores), flush=True)
    require(
        len(estimates) == 46 and len(scores) == 414 and len(spectra) == 230, "Unexpected test count"
    )
    sources = [
        Path(__file__),
        ROOT / f"notes/{PILOT}_pilot.md",
        ROOT / "scripts/mixing_walk.py",
        OUT / name / f"environment_{0 if name == PILOT else (seed - SEEDS[0]) % 4}.json",
        OUT / folder.name / "plan.json",
        *[Path(z.__file__) for z in (m, models, r, mixing_replay)],
    ]
    if name == FULL:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(
        dict(estimates=estimates, scores=scores, spectra=spectra),
        sources,
        study=meta["identity"],
        seed=seed,
        pairs=r.CASES,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else FULL
    folder = LOCAL / ("mixing_pilot" if pilot else "mixing_replication")
    meta = read_manifest(folder)
    require(meta == json.loads((OUT / folder.name / "plan.json").read_text()), "Plan mismatch")
    seeds = (59091,) if pilot else SEEDS[args.worker :: 4]
    if not args.replay:
        (OUT / name).mkdir(exist_ok=True)
        with (OUT / name / f"environment_{args.worker or 0}.json").open("x") as f:
            json.dump(environment("cpu") | dict(seeds=seeds), f, indent=2)
    with m.installed():
        for seed in seeds:
            run(folder, meta, seed, name, args.replay)
