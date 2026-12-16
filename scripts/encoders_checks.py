"""Check hidden coordinates, order matching and the two-world bound from fitted artifacts."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

import encoders
import motifs
from encoders.models import MODELS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import motifs_checks as checks
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from study.run import configure


def banks(folder, study, seed):
    cases, refs, labels = {}, {}, {}
    for law, order in product(motifs.SYSTEMS, motifs.ORDERS):
        key = f"encoders_{law}_{order}/{seed}/swiglu"
        rec = read_record(folder / "trials" / key / "attempt-001/record.json")
        require((rec["study"], rec["key"], rec["status"]) == (study, key, "ok"), "Study mismatch")
        meta = cases[law, order] = rec["data"]
        bank = open_bank(folder, meta)
        require(set(bank) == set(encoders.SPLITS), "Wrong condition bank")
        for k, (x, y) in bank.items():
            if k not in ("train", "id", "outer"):
                require(
                    refs.setdefault((k, law), meta[k]["key"]) == meta[k]["key"],
                    "Unpaired evaluation",
                )
            else:
                start = x[:, 0, :4].contiguous()
                times = torch.stack(
                    [x[..., 8][x[..., j] == 1].reshape(len(x), 3) for j in range(4, 7)]
                )
                require(
                    torch.equal(start, refs.setdefault((k, "start"), start))
                    and torch.equal(times, refs.setdefault((k, "times"), times))
                    and (
                        x[..., 4:7].argmax(2).numpy() == motifs.letters(motifs.ORDERS[order])
                    ).all(),
                    "Unpaired start or duration",
                )
        for out, inside in (("joint", "probe"), ("outer", "id")):
            x, z = bank[out][0], bank[inside][0]
            torch.testing.assert_close(
                x[:, 0, :4], z[:, 0, :4].sign() * (1.1 + 0.4 * z[:, 0, :4].abs()), rtol=0, atol=2e-7
            )
            require(
                torch.equal(x[..., 4:], z[..., 4:]) and not x[:, 1:, :4].any(),
                "Unpaired outer input",
            )
        labels[law] = bank["probe"][1][:, -1, 0].double().numpy()
    return cases, labels


def check(parent, replay):
    folder = LOCAL / parent
    meta = read_manifest(folder)
    plan = OUT / parent / "plan.json"
    require(meta == json.loads(plan.read_text()), "Study mismatch")
    study = meta["identity"]
    archive = Archive(parent + "_checks", replay)
    rows = []
    for seed in meta["config"]["seeds"]:
        cases, labels = banks(folder, study, seed)
        for (pair, (a, b)), d in product(checks.PAIRS.items(), motifs.ORDERS):
            blind = d == "two" or (d == "three" and pair == "damping")
            for k in encoders.SPLITS:
                same = cases[a, d][k]["key"] == cases[b, d][k]["key"]
                require(
                    same == (k in ("held", "reverse") or blind and k in ("train", "id", "outer")),
                    "Hidden order check failed",
                )
            for m in MODELS:
                (w, t, p), (v, r, q) = [
                    checks.trial(folder, study, f"encoders_{n}_{d}/{seed}/{m}", cases[n, d])
                    for n in (a, b)
                ]
                weights = w.keys() == v.keys() and all(torch.equal(w[k], v[k]) for k in w)
                trace = all(np.array_equal(t[k], r[k]) for k in t.dtype.names if k != "host_s")
                preds = p.keys() == q.keys() and all(np.array_equal(p[k], q[k]) for k in p)
                if blind:
                    require(weights and trace and preds, "Different fit on identical data")
                err = checks.pair_error(
                    labels[a],
                    labels[b],
                    p["probe"][:, -1, 0].astype(float),
                    q["probe"][:, -1, 0].astype(float),
                    blind,
                )
                rows.append(
                    dict(
                        seed=seed,
                        pair=pair,
                        policy=d,
                        model=m,
                        blind=blind,
                        same_weights=weights,
                        same_trace=trace,
                        same_predictions=preds,
                        left=cases[a, d]["train"]["key"],
                        right=cases[b, d]["train"]["key"],
                        **err,
                    )
                )
        print(seed, len(rows), flush=True)
    archive.finish(dict(checks=rows), [Path(__file__), Path(checks.__file__), plan], study=study)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=("encoders_pilot", "encoders_replication"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    check(args.parent, args.replay)
