"""Reuse the archived planar projection for eight continuous generators and four readouts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import planar_recovery as pr, readout_deploy, unitary as u
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash


def heads(m):
    return ("linear", "end") + (("ratio",) if m in u.NORMALIZE else ()) + ("refresh",)


def inputs(parent, prior, seed):
    identity, keys, x, y = pr.inputs(parent, seed)
    source = OUT / prior / "manifest.json"
    meta = json.loads(source.read_text())
    require(
        (meta["study"], meta["keys"], meta["seed"]) == (identity, keys, seed), "Mismatched origin"
    )

    def load(name, key):
        rel = f"raw/{name}.npz"
        path = pr.study.LOCAL / prior / rel
        require(file_hash(path) == meta["files"][rel], "Changed projection input")
        with np.load(path) as f:
            return f[key]

    clean = y["train"]
    noise = np.random.default_rng([55371, seed]).normal(size=clean.shape)
    labels = load("labels", "training")
    expected = np.column_stack([clean + sd * noise for sd in pr.NOISE])
    np.testing.assert_array_equal(labels, expected, strict=True)
    coefficients = [load(f"projection_{i}", "project") for i in range(2)]
    return identity, keys, x, y, labels, coefficients, source


def evaluate(arch, tag, x, query, labels, coeffs):
    tic = time.perf_counter()
    net = tag["model"]
    steps, saved, stats = [], {}, {}
    for j, c in enumerate(coeffs):
        G, trace = u.fit(c, net)
        steps.append(u.Step(G))
        saved.update({f"{k}_{j}": v for k, v in trace.items()})
        stats.update(
            {
                f"{k}_{j}": v
                for k, v in dict(
                    rank=trace["rank"],
                    residual=np.linalg.norm(trace["residual"]),
                    symmetric=np.linalg.norm(trace["compression"]),
                    generator=np.linalg.norm(G),
                    rotations=len(steps[-1].rate),
                ).items()
            }
        )
    stats["solve_s"] = time.perf_counter() - tic
    reports = []
    states = {}
    for h in heads(net):
        if h in ("linear", "refresh"):
            tic = time.perf_counter()
            states = {
                k: u.run(inp, steps, refresh=h == "refresh", held=k == "train")
                for k, inp in x.items()
            }
            duration = time.perf_counter() - tic
            current = states["switch"]
            off_surface = np.linalg.norm(
                current - u.real_features(u.position(current), u.BAND), axis=1
            )
            saved[h + "_departure"] = off_surface
            saved[h + "_mass"] = current[:, 0]
            stats.update(departure=np.mean(off_surface), clamps=int((current[:, 0] < 0.2).sum()))
        tic = time.perf_counter()
        F = u.decode(states["train"], h)
        alpha, _, rank, sv = np.linalg.lstsq(F, labels, rcond=1e-10)
        require(np.isfinite(alpha).all() and rank > 0, "Invalid sensor")
        residual = labels - F @ alpha
        test = {k: u.decode(z, h) @ alpha for k, z in states.items() if k != "train"}
        data = dict(sensor=alpha, sv=sv, residual=residual, **test)
        saved.update({h + "_" + k: v for k, v in data.items()})
        scores = readout_deploy.score(test, query)
        if h != "refresh":
            require(scores["consistency"] < 1e-7, "Subdivision mismatch")
        row = dict(
            sensor_rank=rank,
            train=np.sqrt(np.mean(residual**2)),
            state_s=duration,
            read_s=time.perf_counter() - tic,
        )
        reports.append(tag | dict(head=h) | stats | row | scores)
    stem = f"{tag['task']}_{pr.NOISE.index(tag['noise'])}_{net}"
    arch.save(stem, **saved)
    return reports


def run(parent, prior, name, seed, replay, protocol=None):
    arch = pr.study.Archive(name, replay)
    identity, keys, x, y, labels, coefficients, source = inputs(parent, prior, seed)
    rows = []
    for i, task in enumerate(keys):
        query = {k: vals[:, i] for k, vals in y.items() if k != "train"}
        for a, sigma in enumerate(pr.NOISE):
            j = i + len(keys) * a
            coeffs = [c[..., j] for c in coefficients]
            for m in u.MODELS:
                tag = dict(
                    task=task, seed=seed, noise=sigma, model=m, train_key=keys[task]["train"]
                )
                rows.extend(evaluate(arch, tag, x, query, labels[:, j], coeffs))
        print(seed, task, len(rows), flush=True)
    files = [Path(__file__), ROOT / "notes/unitary_pilot.md", OUT / parent / "plan.json", source]
    files.extend(
        Path(mod.__file__)
        for mod in (
            pr,
            pr.r,
            pr.study,
            pr.shared,
            pr.maps.m,
            pr.f,
            pr.maps.endpoint_shift,
            readout_deploy,
            u,
        )
    )
    if protocol:
        files.extend([ROOT / f"notes/{protocol}.md", ROOT / f"scripts/{protocol}.py"])
    require(len(rows) == 432, "Incomplete unitary grid")
    arch.finish(dict(scores=rows), files, seed=seed, study=identity, keys=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run("planar_pilot", "planar_recovery", "unitary_pilot", 54991, parser.parse_args().replay)
