"""Recombine archived proposals or continue the identical prefix with larger batches."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import motifs
from harness.storage import read_manifest, require
from scripts import motifs_gauss as prev
from scripts.motifs_recovery_replication import PARENT, SEEDS
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

gn, rec = prev.gn, prev.rec
SOURCE = "motifs_gauss_replication"
NAME = "motifs_batch_replication"
SIZES = {"large": (4096,) * 4, "growing": (1024, 2048, 4096, 9216)}
SPECS = tuple((0.1, k + "_direct") for k in ("mean", "proposals", *SIZES))


def aggregate(trajectory, proposals):
    theta = trajectory["theta"][64:]
    if proposals:
        steps = trajectory["step"][64:]
        values = theta + steps / np.maximum(1, np.linalg.norm(steps, axis=1, keepdims=True) / 0.5)
    else:
        values = np.where(trajectory["accepted"][64:, None], trajectory["proposal"][64:], theta)
        np.testing.assert_array_equal(values[-1], trajectory["final"], strict=True)
    require(values.shape == (64, 52), "Invalid averaging window")
    return gn.constrain(values.mean(0), "direct"), dict(values=values)


def continuation(theta, x, order, t, y, sizes):
    start, trace, accepted = 16384, {}, 0
    for j, n in enumerate(sizes):
        b = slice(start, start + n)
        theta, data = gn.fit(theta, "direct", x[b], order, t[b], y[b], size=n, damping=1e-4)
        trace.update({f"{k}_{j}": v for k, v in data.items()})
        accepted += int(data["accepted"][0])
        start += n
    require(start == len(x) == 32768, "Incorrect sample budget")
    return theta, trace, accepted


def estimate(trajectory, method, x, order, t, y):
    k = method.split("_")[0]
    if k in SIZES:
        theta = trajectory["theta"][64]
        verify = trajectory["proposal"] if trajectory["accepted"][63] else trajectory["theta"]
        np.testing.assert_array_equal(theta, verify[63], strict=True)
        result, trace, accepted = continuation(theta, x, order, t, y, SIZES[k])
        return result, trace, accepted + int(trajectory["accepted"][:64].sum())
    require(k in ("mean", "proposals"), "Unknown rule")
    theta, trace = aggregate(trajectory, k == "proposals")
    return theta, trace, int(trajectory["accepted"].sum())


def run(seed, replay):
    pilot = seed == 56991
    parent, source, name = (
        ("motifs_pilot", "motifs_gauss", "motifs_batch")
        if pilot
        else (PARENT, f"{SOURCE}/{seed}", f"{NAME}/{seed}")
    )
    if not pilot and not replay:
        (OUT / NAME).mkdir(exist_ok=True)
    plan = OUT / parent / "plan.json"
    meta = read_manifest(LOCAL / parent)
    manifest = OUT / source / "manifest.json"
    old = json.loads(manifest.read_text())
    study = meta["identity"]
    require(
        meta == json.loads(plan.read_text()) and (old["study"], old["seed"]) == (study, seed),
        "Unknown study",
    )
    sources = [Path(__file__), Path(prev.__file__), manifest, plan, ROOT / "notes/motifs_batch.md"]
    if not pilot:
        initial = OUT / SOURCE / "initial_arrays.json"
        sources.append(initial)
        if seed <= 57104:
            hashes = json.loads(initial.read_text())
            raw = {f"{seed}/{k}": v for k, v in old["files"].items() if k.startswith("raw/")}
            require(
                len(raw) == 342 and all(hashes[k] == v for k, v in raw.items()), "First fit changed"
            )
    archive = Archive(name, replay)
    scores, pairs = [], []
    for design, word in motifs.ORDERS.items():
        keys, banks, x, t, labels = rec.samples(LOCAL / parent, study, seed, design)
        require(keys == old["keys"][design], "Changed banks")
        order, start, fits, probes = motifs.letters(word), rec.fit.basis(t), {}, {}
        for i, system in enumerate(motifs.SYSTEMS):
            bank = banks[system]
            index = i + len(motifs.SYSTEMS)
            features = rec.features(bank)
            y = labels[:, index]
            source_trace = prev.previous(source, f"{design}_cold_direct_{index}", old)
            for noise, method in SPECS:
                tic = perf_counter()
                theta, trace, accepted = estimate(source_trace, method, x, order, t, y)
                elapsed = perf_counter() - tic
                poly = rec.fit.powers(gn.unpack(theta, "direct")[0])
                pred = {
                    k: rec.fit.trajectory(*data, poly) @ theta[:4, None]
                    for k, data in features.items()
                }
                pred["training"] = rec.fit.trajectory(x, order, start, poly) @ theta[:4, None]
                tag = dict(
                    seed=seed,
                    policy=design,
                    system=system,
                    noise=noise,
                    method=method,
                    index=index,
                    train_key=keys[system]["train"],
                )
                row, final, p = prev.score(
                    archive, tag, bank, x, order, t, y, features, theta, start, pred
                )
                archive.save(f"{design}_{method}_{index}_updates", **trace)
                scores.append(row | dict(fit_s=elapsed, accepted=accepted))
                fits[method, system], probes[method, system] = final, p
        for (noise, method), (pair, (a, b)) in product(SPECS, rec.checks.PAIRS.items()):
            blind = keys[a]["train"] == keys[b]["train"]
            if blind:
                np.testing.assert_array_equal(fits[method, a], fits[method, b], strict=True)
            stats = rec.checks.pair_error(
                *(banks[n]["probe"][1][:, -1, 0].double().numpy() for n in (a, b)),
                probes[method, a],
                probes[method, b],
                blind,
            )
            pairs.append(
                dict(
                    seed=seed,
                    policy=design,
                    method=method,
                    pair=pair,
                    noise=noise,
                    blind=blind,
                    **stats,
                )
            )
        print(seed, design, len(scores), flush=True)
    require(len(scores) == 72 and len(pairs) == 24, "Incomplete study")
    archive.finish(
        dict(scores=scores, pairs=pairs),
        sources,
        seed=seed,
        study=study,
        keys=old["keys"],
        adam=old["adam"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in (56991,) if args.worker is None else SEEDS[args.worker :: 2]:
        run(seed, args.replay)
