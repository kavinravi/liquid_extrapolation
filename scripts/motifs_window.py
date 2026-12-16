"""Audit proposal averaging before and after projection using archived training paths."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

import motifs
from harness.storage import read_manifest, require
from scripts import motifs_batch as batch
from scripts.motifs_recovery_replication import PARENT, SEEDS
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

NAME = "motifs_window"
gn, rec, prev = batch.gn, batch.rec, batch.prev


def window(block):
    require(block.shape == (8,) and np.isfinite(block).all() and (block >= 0).all(), "Bad losses")
    return next(j * 8 for j in (8, 4, 2, 1) if block[-j:].max() <= 2 * block[-j:].min())


def avg_decay(a):
    return -np.trace(a, axis1=1, axis2=2).mean() / 4


def run(seed, replay):
    folders = [f"{d}/{seed}" for d in (batch.SOURCE, batch.NAME)]
    files = [OUT / d / "manifest.json" for d in folders]
    refs = [json.loads(p.read_text()) for p in files]
    study = read_manifest(LOCAL / PARENT)["identity"]
    require(all(r["seed"] == seed and r["study"] == study for r in refs), "Wrong run")
    if not replay:
        (OUT / NAME).mkdir(exist_ok=True)
    archive = Archive(f"{NAME}/{seed}", replay)
    scores = []
    for design in motifs.ORDERS:
        keys, banks, *_ = rec.samples(LOCAL / PARENT, study, seed, design)
        require(all(r["keys"][design] == keys for r in refs), "Changed banks")
        blind = {}
        for (i, system), mode in product(enumerate(motifs.SYSTEMS), ("cold", "warm")):
            index = i + len(motifs.SYSTEMS)
            stem = f"{design}_{mode}_direct_{index}"
            trace = prev.previous(folders[0], stem, refs[0])
            bank = banks[system]
            test = rec.features(bank)
            loss = (trace["residual"].reshape(16, -1) ** 2).mean(1)
            size = window(loss[8:])
            projected = gn.constrain(trace["proposal"][64:].mean(0), "direct")
            proposal, values = batch.aggregate(trace, True)
            selected = gn.constrain(values["values"][-size:].mean(0), "direct")
            data = dict(mse=loss, proposal_rows=values["values"], size=np.asarray(size))
            base = (
                prev.previous(folders[1], f"{design}_proposals_direct_{index}", refs[1])
                if mode == "cold"
                else None
            )
            for method, theta in (
                ("projected", projected),
                ("proposal", proposal),
                ("selected", selected),
            ):
                rates = gn.unpack(theta, "direct")[0]
                poly = rec.fit.powers(rates)
                pred = {k: rec.fit.trajectory(*q, poly) @ theta[:4] for k, q in test.items()}
                if method == "proposal" and base is not None:
                    np.testing.assert_array_equal(theta, base["final"], strict=True)
                    for k, p in pred.items():
                        np.testing.assert_array_equal(p, base[k], strict=True)
                key = keys[system]["train"], mode, method
                np.testing.assert_array_equal(theta, blind.setdefault(key, theta), strict=True)
                err = {
                    k: prev.rms(p - bank[k][1][:, -1, 0].double().numpy()) for k, p in pred.items()
                }
                require(
                    prev.rms(pred["mixed"] - pred["fine"]) < 1e-10
                    and all(np.isfinite(v) for v in err.values()),
                    "Invalid forecast",
                )
                scores.append(
                    dict(
                        seed=seed,
                        policy=design,
                        system=system,
                        mode=mode,
                        method=method,
                        size=size if method == "selected" else 64,
                        id_ok=bool(
                            err["id"] < 0.5 * prev.rms(bank["id"][1][:, -1, 0].double().numpy())
                        ),
                        decay=avg_decay(rates),
                        true_decay=avg_decay(motifs.physical(motifs.system(seed, system))[0]),
                        **{f"block_{j + 1}": v for j, v in enumerate(loss)},
                        **err,
                    )
                )
                data[method] = theta
                data.update({method + "_" + k: v for k, v in pred.items()})
            archive.save(stem, **data)
    require(len(scores) == 108, "Missing scores")
    archive.finish(
        dict(scores=scores),
        [Path(__file__), Path(batch.__file__), *files, ROOT / "notes/motifs_window.md"],
        study=study,
        seed=seed,
    )
    print(seed, len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in SEEDS[args.worker :: 2]:
        run(seed, args.replay)
