"""Separate under-optimization from changed observations on the late Dense failures."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import motifs
from harness.storage import require
from scripts import motifs_validation as old
from scripts.readout_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

SEEDS = (57818, 57851, 57884)
gn, rec, prev = old.gn, old.rec, old.prev


def run(replay):
    archive = Archive("motifs_continue", replay)
    sources = [Path(__file__), ROOT / "notes/motifs_continue.md"] + [
        Path(m.__file__) for m in (old, gn, prev, old.window.batch, rec, rec.fit)
    ]
    scores = []
    for seed in SEEDS:
        folder = f"{old.NAME}/{seed}"
        manifest = OUT / folder / "manifest.json"
        sources.append(manifest)
        meta = json.loads(manifest.read_text())
        require(meta["seed"] == seed, "Unknown source")

        def load(key):
            return prev.previous(folder, key, meta)

        noise = load("noise")["values"]
        for d, word in motifs.ORDERS.items():
            bank = load("train_" + d)
            x = bank["tokens"][:, 0, :4].astype(float)
            t = bank["tokens"][..., 8].astype(float)
            order = motifs.letters(word)
            basis = rec.fit.basis(t)
            for sys, noisy in product(("rotation", "decay"), (False, True)):
                stem = d + "_" + sys
                phase = "final" if noisy else "clean"
                trace = load(stem + "_" + phase + "_trace")
                base = load(stem + ("_proposals" if noisy else "_clean"))
                y = bank[sys] + noise if noisy else bank[sys]
                targets = load(stem + "_targets")
                length = str(len(motifs.system(seed, sys)[-1]))
                test = {}
                for k in prev.SPLITS:
                    inp = load("input_" + (d if k == "id" else length) + "_" + k)["tokens"]
                    test[k] = (
                        inp[:, 0, :4].astype(float),
                        inp[..., 4:7].argmax(2),
                        rec.fit.basis(inp[..., 8].astype(float)),
                    )
                final = trace["final"]
                for stage in ("first", "twice", "thrice", "restart"):
                    info = {}
                    if stage != "first":
                        initial = (
                            gn.initial(seed + 10**6, "direct") if stage == "restart" else final
                        )
                        start = perf_counter()
                        final, trace = gn.fit(initial, "direct", x, order, t, y)
                        info["fit_s"] = perf_counter() - start
                    theta = old.window.batch.aggregate(trace, True)[0] if noisy else final
                    poly = rec.fit.powers(gn.unpack(theta, "direct")[0])
                    fitted = rec.fit.trajectory(x, order, basis, poly) @ theta[:4]
                    preds = {k: rec.fit.trajectory(*v, poly) @ theta[:4] for k, v in test.items()}
                    if stage == "first":
                        for k, v in dict(final=theta, training=fitted, **preds).items():
                            np.testing.assert_array_equal(v, base[k], strict=True)
                    else:
                        archive.save(
                            f"{seed}_{stem}_{phase}_{stage}",
                            **trace,
                            last=final,
                            estimate=theta,
                            training=fitted,
                            **preds,
                        )
                    errs = {k: prev.rms(v - targets[k]) for k, v in preds.items()}
                    require(
                        all(np.isfinite(v) for v in errs.values())
                        and prev.rms(preds["mixed"] - preds["fine"]) < 1e-10,
                        "Invalid forecast",
                    )
                    blocks = np.mean(trace["residual"].reshape(16, -1) ** 2, axis=1) ** 0.5
                    scores.append(
                        dict(
                            seed=seed,
                            policy=d,
                            system=sys,
                            noisy=noisy,
                            stage=stage,
                            train=prev.rms(fitted - y),
                            accepted=int(trace["accepted"].sum()),
                            **info,
                            **errs,
                            **{f"block_{j + 1}": v for j, v in enumerate(blocks)},
                        )
                    )
        print(seed, len(scores), flush=True)
    require(len(scores) == 144, "Incomplete experiment")
    archive.finish(dict(scores=scores), sources, seeds=list(SEEDS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run(parser.parse_args().replay)
