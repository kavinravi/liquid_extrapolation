"""Measure matched readouts on fixed nodes against the prior quadrature check."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import readouts as r
from harness.storage import require
from scripts import readout_decoder as d, readout_resolution as source
from scripts.endpoint_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash

NAME = "readout_decoder"
ORDERS = source.ORDERS[:-2]


def compare(x, theta, alpha, n):
    speeds, w, L, mass = d.design(n)
    tic = time.perf_counter()
    z = d.lift(x, theta, speeds)
    start = time.perf_counter()
    y = d.observe(z, alpha)
    fixed = y @ w
    switch = time.perf_counter()
    lifted = d.observe(z @ L.T, alpha) @ mass
    done = time.perf_counter()
    wrapped = d.observe((z % 1) @ L.T, alpha) @ mass
    check = (y @ L.T) @ mass
    np.testing.assert_allclose(check, fixed, rtol=0, atol=2e-13)
    record = dict(lift=z, interpolated_reading=check)
    info = dict(
        bank_s=start - tic,
        fixed_s=switch - start,
        lifted_s=done - switch,
        agreement=np.abs(check - fixed).max(),
    )
    return dict(fixed=fixed, lifted=lifted, wrapped=wrapped), record, info


def run(replay):
    arch = Archive(NAME, replay)
    ref = Path("readout_resolution")
    evidence = json.loads((OUT / ref / "manifest.json").read_text())
    sources = [
        Path(__file__),
        Path(d.__file__),
        Path(d.readout_paths.__file__),
        Path(r.__file__),
        ROOT / "notes/readout_decoder.md",
        OUT / ref / "manifest.json",
    ]
    rows = []
    for n in ORDERS:
        speeds, w, L, mass = d.design(n)
        arch.save(f"design_{n}", speeds=speeds, weights=w, matrix=L, mass=mass)
    for seed in source.SEEDS:
        folder = Path(source.NAME) / str(seed)
        p = OUT / folder / "manifest.json"
        sources.append(p)
        data = source.study.LOCAL / folder / "raw/readouts_blindp_project_3.npz"
        meta = json.loads(p.read_text())
        require(
            meta["seed"] == seed and file_hash(data) == meta["files"]["raw/" + data.name],
            "Wrong fit",
        )
        with np.load(data) as f:
            theta, alpha = f["theta"], f["sensor"]
        for k in source.SPLITS:
            x = r.generate(seed, k, 256)
            target = source.study.LOCAL / ref / "raw" / f"{seed}_{k}.npz"
            require(evidence["files"]["raw/" + target.name] == file_hash(target), "Wrong cases")
            with np.load(target) as f:
                truth, mean = f["truth"], f["average_96"]
            trace = {}
            for n in ORDERS:
                preds, record, info = compare(x, theta, alpha, n)
                trace.update({f"{label}_{n}": v for label, v in (record | preds).items()})
                row = dict(seed=seed, split=k, order=n, states=2 * n, **info)
                for label, v in preds.items():
                    require(v.shape == mean.shape and np.isfinite(v).all(), "Bad dimensions")
                    row[label + "_peak"] = np.abs(v - mean).max()
                    row[label + "_mse"] = np.mean((v - mean) ** 2)
                    row[label + "_risk"] = np.mean((v - truth) ** 2)
                rows.append(row)
            arch.save(f"{seed}_{k}", **trace)
        print(seed, len(rows), flush=True)
    require(len(rows) == 2376, "Incomplete comparison")
    arch.finish(dict(scores=rows), sources, orders=list(ORDERS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(parser.parse_args().replay)
