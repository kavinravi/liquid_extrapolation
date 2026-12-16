"""Check imports and compare Gauss–Newton fits with both earlier fitting procedures."""

import csv
import json
import math
from itertools import combinations, product

from harness.storage import require
from scripts import motifs_gauss as study, motifs_recovery_summary as prior
from scripts.compare import write_csv
from scripts.motifs_recovery_replication import PARENT, SEEDS
from scripts.sweep_summary import OUT
from study.run import file_hash

main = prior.main
NAME = "motifs_gauss_replication"
ALL = tuple(prior.PREFIX[n] + m for n, m in study.SPECS)
FITS = tuple(m for m in ALL if "_copy_" not in m)


def tables(folder, seed, study_id, zero, *, specs=study.SPECS):
    meta = json.loads((folder / "manifest.json").read_text())
    pilot = seed == 56991
    source = OUT / ("motifs_recovery" if pilot else f"motifs_recovery_replication/{seed}")
    old = json.loads((source / "manifest.json").read_text())
    require(
        meta["study"] == old["study"] == study_id
        and meta["seed"] == old["seed"] == seed
        and meta["keys"] == old["keys"]
        and len(meta["adam"]) == 18,
        "Mismatched banks",
    )
    if specs == study.SPECS and not pilot and seed <= 57104:
        hashes = json.loads((OUT / NAME / "initial_arrays.json").read_text())
        original = {k: v for k, v in hashes.items() if k.startswith(f"{seed}/")}
        raw = {f"{seed}/" + k: v for k, v in meta["files"].items() if k.startswith("raw/")}
        require(
            len(hashes) == 1368 and len(original) == 342 and raw == original,
            "Results differ from first pass",
        )

    def read(path, manifest):
        require(manifest["files"][path.name] == file_hash(path), "Changed table")
        with path.open() as f:
            return list(csv.DictReader(f))

    originals = {
        (r["policy"], r["system"], float(r["noise"]), r["method"]): r
        for r in read(source / "scores.csv", old)
        if r["head"] == "peel"
    }
    data, pairs = {}, {}
    first = product(main.ORDERS, main.SYSTEMS, specs)
    for r, (d, system, (n, m)) in zip(read(folder / "scores.csv", meta), first, strict=True):
        k, model = system + "_" + d, prior.PREFIX[n] + m
        base = zero[k, seed]
        x = {j: base[j] if j.startswith("zero_") else float(r[j]) for j in main.METRICS}
        ok = x["id"] < 0.5 * x["zero_id"]
        slot = main.SYSTEMS.index(system) + len(main.SYSTEMS) * study.rec.NOISE.index(n)
        require(
            (
                r["policy"],
                r["system"],
                float(r["noise"]),
                r["method"],
                int(r["seed"]),
                r["id_ok"],
                r["train_key"],
                int(r["index"]),
            )
            == (d, system, n, m, seed, str(ok), meta["keys"][d][system]["train"], slot)
            and 0 <= float(r["double"]) <= 1e-10
            and 0 <= float(r["single"]) <= 0.0002
            and abs(float(r["single_probe"]) - x["probe"]) <= float(r["single"]) + 1e-14
            and x["consistency"] < 1e-10
            and all(0 <= v < math.inf for v in x.values())
            and 0 <= int(r["accepted"]) <= 128,
            "Invalid score",
        )
        if m.startswith("copy_"):
            key = "control_skew" if m == "copy_skew" else "control_contraction"
            original = originals[d, system, n, key]
            require(
                all(r[k] == original[k] for k in (*study.SPLITS, "id_ok", "train", "consistency")),
                "Copy differs from source",
            )
        data[k, model, seed] = x | dict(first=True, id_ok=ok)
    second = product(main.ORDERS, specs, main.PAIRS)
    for r, (d, (n, m), p) in zip(read(folder / "pairs.csv", meta), second, strict=True):
        blind = d == "two" or (d == "three" and p == "damping")
        require(
            (r["policy"], float(r["noise"]), r["method"], r["pair"], int(r["seed"]), r["blind"])
            == (d, n, m, p, seed, str(blind)),
            "Unmatched pair",
        )
        pairs[p, d, prior.PREFIX[n] + m, seed] = r
    return data, pairs


def comparisons():
    for (a, b), m in product(combinations(main.ORDERS, 2), FITS):
        yield b, m, a, m
    for d in main.ORDERS:
        for prefix in prior.PREFIX.values():
            for k in ("skew", "full", "direct"):
                cold, warm = (prefix + mode + "_" + k for mode in ("cold", "warm"))
                for candidate in (cold, warm):
                    yield d, candidate, d, prefix + "copy_" + ("skew" if k == "skew" else "full")
                yield d, warm, d, cold
            for mode in ("cold_", "warm_"):
                p = prefix + mode
                yield d, p + "direct", d, p + "full"
                yield d, p + "full", d, p + "skew"
            for other in ("cold_full", "warm_full", "cold_direct"):
                yield d, prefix + "twice_full", d, prefix + other
        for k in ("full", "skew"):
            yield d, "clean_cold_" + k, d, k
        for k in ("full", "clean_cold_full", "clean_warm_full"):
            yield d, "clean_adam_full", d, k


def compute(data, seeds=SEEDS):
    roster = list(comparisons())
    require(
        len(set(roster)) == len(roster) == 156
        and set(data) == set(product(main.PANELS, main.ORDERS, main.MODELS + ALL, seeds)),
        "Bad roster",
    )
    tests, draws = main.compare(data, seeds, roster)
    thresholds, changes = prior.extra(data, seeds, FITS)
    require(len(tests) == 2184 and len(thresholds) == 120, "Incomplete tests")
    prior.decide(tests, thresholds)
    return tests, draws, thresholds, changes


def exposed(table, models=ALL):
    for (p, d, m, s), r in table.items():
        if m in models and (p == "dense" or d == "four" or (p == "sign" and d == "three")):
            yield dict(panel=p, policy=d, model=m, seed=s, above_point_one=r["probe"] > 0.1, **r)


if __name__ == "__main__":
    for parent, folder, seeds in (
        ("motifs_pilot", "motifs_gauss", (56991,)),
        (PARENT, NAME, SEEDS),
    ):
        data, means = prior.read(parent, folder, seeds, loader=tables, methods=ALL)
        write_csv(OUT / folder / "means.csv", means)
        write_csv(OUT / folder / "exposed.csv", list(exposed(data)))
    for name, items in zip(
        ("contrasts", "contrast_seeds", "thresholds", "threshold_seeds"), compute(data), strict=True
    ):
        print(name, len(items))
        write_csv(OUT / NAME / (name + ".csv"), items)
