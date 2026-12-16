"""Recover trained endpoint tables and verify every emitted 32-interval policy."""

import argparse
from collections import defaultdict
import json
from itertools import product
from pathlib import Path
from statistics import fmean

import numpy as np

from harness.plan import digest
from harness.storage import require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.held_summary import read, save
from scripts.mode_export import NAME, ENDPOINTS
from scripts.mode_policy import (
    GRID,
    ref,
    rounded_reference,
    probe,
    candidates,
    policy,
    certificate,
)
from scripts.sweep_summary import OUT
from study.run import file_hash
from switchpaths import N, decode, readings

ROOT = OUT / NAME
FIELDS = {
    (k, v): k + "_" + v
    for k in (
        "id",
        "short",
        "sixteen",
        "balanced",
        "alternating",
        "probe",
        "fine",
        "coarse",
    )
    for v in ("rmse", "maximum", "gap", "final")
}
LIMIT = 70997 * (ref.SCALE * GRID // 10**7)


def exported(cfg, local):
    meta = json.loads((ROOT / "plan.json").read_text())
    identity = meta.pop("identity")
    trials = {
        f"{t}/{s}/{m}": r["trial"] for (t, m, s), r in rows(ROOT / "report/trials.csv")
    }
    keys = list(product(cfg["tasks"], cfg["seeds"], cfg["models"]))
    for p in (
        [OUT / "private" / (NAME + "_export") / NAME, ROOT / "endpoints"]
        if local
        else [ROOT / "endpoints"]
    ):
        info = json.loads(p.with_suffix(".json").read_text())
        f = p.with_suffix(".npy")
        require(
            identity == digest(meta) == info["study"]
            and len(keys) == len(trials) == info["count"]
            and info["trials"] == digest(trials)
            and info["source"] == file_hash(Path(__file__).with_name("mode_export.py"))
            and info["file"] == file_hash(f),
            "Mismatched endpoint export",
        )
        data = np.load(f, allow_pickle=False)
        require(
            data.shape == (len(keys), ENDPOINTS, 2)
            and data.dtype == np.float32
            and np.isfinite(data).all(),
            "Corrupt endpoint panel",
        )
        if local and p != ROOT / "endpoints":
            for ext in (".json", ".npy"):
                dest = (ROOT / "endpoints").with_suffix(ext)
                source = p.with_suffix(ext)
                if not dest.exists():
                    with dest.open("xb") as g:
                        g.write(source.read_bytes())
                require(file_hash(source) == file_hash(dest), "Compact copy changed")
    return dict(zip(keys, decode(data), strict=True))


def run_policy(actions, cal):
    orders = policy(actions, cal)
    proof = certificate(cal, orders)
    status = (
        "pass"
        if proof["upper"] < LIMIT
        else "refuted"
        if proof["lower"] >= LIMIT
        else "open"
    )
    return dict(
        result=status,
        left=cal[0],
        right=cal[1],
        **proof,
        count=len(set(orders)),
        orders=" ".join(f"{w:08x}" for w in orders),
    )


def exact():
    i, j = np.indices((N + 1, N + 1)).reshape(2, -1)
    m = np.tile([0, 1, 0], (len(i), 1))
    q = readings(m, np.stack([i, j, 2 * N - i - j], 1) * 0.05)[:, -1].reshape(
        N + 1, N + 1, 2
    )
    return run_policy(candidates(q), probe(rounded_reference()))


def compare(data, trials):
    controls = probe(rounded_reference())
    decisions = []
    blocks = defaultdict(list)
    for (t, s, m), z in data.items():
        row = trials[t, m, s]
        cal = probe(z[:2])
        fine, coarse = z[2:].reshape(2, N + 1, N + 1, 2)
        row["split_rms"] = float(np.mean((fine - coarse) ** 2) ** 0.5)
        row["split_max"] = float(abs(fine - coarse).max())
        for grid, q in zip(("fine", "coarse"), (fine, coarse), strict=True):
            actions = candidates(q)
            for source, y in (("forecast", cal), ("given", controls)):
                proof = run_policy(actions, y)
                decisions.append(
                    dict(
                        task=t,
                        seed=s,
                        model=m,
                        grid=grid,
                        source=source,
                        qualified=row["passed"],
                        **proof,
                    )
                )
                blocks[t, m, grid, source].append(decisions[-1])
    counts = []
    for (t, m, g, h), block in blocks.items():
        counts.append(
            dict(
                task=t,
                model=m,
                grid=g,
                source=h,
                n=len(block),
                qualified=sum(r["qualified"] for r in block),
                passed=sum(r["qualified"] and r["result"] == "pass" for r in block),
                refuted=sum(r["result"] == "refuted" for r in block),
                unresolved=sum(r["result"] == "open" for r in block),
                mean_lower=fmean(r["lower"] for r in block) / (GRID * ref.SCALE),
                mean_upper=fmean(r["upper"] for r in block) / (GRID * ref.SCALE),
                worst=max(r["upper"] for r in block) / (GRID * ref.SCALE),
            )
        )
    return decisions, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        action="store_true",
        help="Verify and retain the original synthetic forecast tables",
    )
    args = parser.parse_args()
    cfg, trials = read(NAME, FIELDS)
    d, c = compare(exported(cfg, args.record), trials)
    require(
        len(d) == 4 * len(trials) and all(r["n"] == len(cfg["seeds"]) for r in c),
        "Incomplete policy set",
    )
    save(NAME, cfg, trials)
    write_csv(ROOT / "decisions.csv", d)
    write_csv(ROOT / "counts.csv", c)
    write_csv(ROOT / "reference.csv", [exact()])
    print(len(d), sum(r["passed"] for r in c), "qualified passes")
