"""Verify paired training equality and decompose errors above the information lower bound."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

import motifs
from harness.storage import open_bank, read_manifest, read_record, require
from motifs.models import MODELS
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from study.run import configure, file_hash

PAIRS = {"sign": ("plus", "minus"), "damping": ("lossless", "lossy")}


def banks(folder, study, seed):
    cases, references, labels = {}, {}, {}
    for name, order in product(motifs.SYSTEMS, motifs.ORDERS):
        task = f"motifs_{name}_{order}"
        key = f"{task}/{seed}/swiglu"
        rec = read_record(folder / "trials" / key / "attempt-001/record.json")
        require(rec["study"] == study and rec["key"] == key, "Study mismatch")
        meta = cases[name, order] = rec["data"]
        bank = open_bank(folder, meta)
        require(set(bank) == set(motifs.SPLITS), "Missing condition")
        for split, (x, y) in bank.items():
            if split not in ("train", "id"):
                require(
                    references.setdefault((split, name), meta[split]["key"]) == meta[split]["key"],
                    "Test set varies with training design",
                )
            else:
                start = x[:, 0, :4]
                times = torch.stack(
                    [x[..., 8][x[..., j] == 1].reshape(len(x), 3) for j in range(4, 7)]
                )
                require(
                    torch.equal(start, references.setdefault((split, "start"), start.contiguous()))
                    and torch.equal(times, references.setdefault((split, "times"), times))
                    and np.all(
                        x[..., 4:7].argmax(2).numpy() == motifs.letters(motifs.ORDERS[order])
                    ),
                    "Unmatched training design",
                )
        labels[name] = bank["probe"][1][:, -1, 0].double().numpy()
    return cases, labels


def trial(folder, study, key, bank):
    root = folder / "trials" / key / "attempt-001"
    rec = read_record(root / "record.json")
    require(
        (rec["study"], rec["key"], rec["data"], rec["status"]) == (study, key, bank, "ok")
        and all(
            file_hash(root / k) == rec["files"][k]
            for k in ("weights.pt", "training.npy", "predictions.npz")
        ),
        "Changed artifacts or nonfirst result",
    )
    with np.load(root / "predictions.npz") as f:
        predictions = dict(f)
    return (
        torch.load(root / "weights.pt", map_location="cpu", weights_only=True),
        np.load(root / "training.npy", allow_pickle=False),
        predictions,
    )


def pair_error(y, z, p, q, blind):
    floor = np.mean(((y - z) / 2) ** 2)
    mse = (np.mean((p - y) ** 2) + np.mean((q - z) ** 2)) / 2
    center = np.mean(((p + q - y - z) / 2) ** 2)
    gap = np.mean(((p - q - y + z) / 2) ** 2)
    np.testing.assert_allclose(mse, center + gap, atol=1e-14)
    if blind:
        require(np.array_equal(p, q), "Differing predictions on identical data")
        np.testing.assert_allclose(gap, floor, atol=1e-14)
    return dict(
        half_rms=np.sqrt(floor),
        rms=np.sqrt(mse),
        excess=mse - floor,
        center_mse=center,
        difference_mse=gap,
    )


def check(parent, replay):
    folder = LOCAL / parent
    meta = read_manifest(folder)
    plan = OUT / parent / "plan.json"
    require(meta == json.loads(plan.read_text()), "Study mismatch")
    study = meta["identity"]
    archive = Archive(parent + "_checks", replay)
    rows = []
    for s in meta["config"]["seeds"]:
        cases, labels = banks(folder, study, s)
        for (pair, (a, b)), policy in product(PAIRS.items(), motifs.ORDERS):
            left, right = cases[a, policy], cases[b, policy]
            blind = policy == "two" or (pair == "damping" and policy == "three")
            for split in ("train", "id", "held", "reverse", "probe"):
                same = left[split]["key"] == right[split]["key"]
                require(
                    same == (split in ("held", "reverse") or (blind and split != "probe")),
                    "Incorrect pair labels",
                )
            for m in MODELS:
                (w, t, p), (v, r, q) = [
                    trial(folder, study, f"motifs_{n}_{policy}/{s}/{m}", cases[n, policy])
                    for n in (a, b)
                ]
                weights = w.keys() == v.keys() and all(torch.equal(w[k], v[k]) for k in w)
                trace = all(np.array_equal(t[k], r[k]) for k in t.dtype.names if k != "host_s")
                predictions = p.keys() == q.keys() and all(np.array_equal(p[k], q[k]) for k in p)
                if blind:
                    require(weights and trace and predictions, "Hidden pair training changed")
                errors = pair_error(
                    labels[a],
                    labels[b],
                    p["probe"][:, -1, 0].astype(float),
                    q["probe"][:, -1, 0].astype(float),
                    blind,
                )
                rows.append(
                    dict(
                        seed=s,
                        pair=pair,
                        policy=policy,
                        model=m,
                        blind=blind,
                        same_weights=weights,
                        same_trace=trace,
                        same_predictions=predictions,
                        left=left["train"]["key"],
                        right=right["train"]["key"],
                        **errors,
                    )
                )
        print(s, len(rows), flush=True)
    archive.finish(dict(checks=rows), [Path(__file__), plan], study=study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=("motifs_pilot", "motifs_replication"))
    parser.add_argument("--replay", action="store_true")
    opts = parser.parse_args()
    configure()
    check(opts.parent, opts.replay)
