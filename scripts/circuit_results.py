"""Paired amplitude extrapolation on held phases and independent validation records."""

import json
from collections import defaultdict

import numpy as np

from extension.measured import NAMES, SHA
from scripts.compare import OUT, load, write_csv
from scripts.extension_results import contrast, lines, uniform
from src.pilot import ROOT
from study.run import file_hash

FIRS = ("degree_1", "degree_3")
FEEDBACK = "token_liquid"


def tail(name, arm, seed, metrics):
    levels = (*NAMES, "arrow") if name == "validation" else NAMES
    assert set(metrics) == set(levels)
    return dict(
        bank=name,
        arm=arm,
        seed=seed,
        qualified=metrics["id"]["relative"] < 0.5,
        **{f"{k}_{m}": metrics[k][m] for k in levels for m in ("rmse", "relative")},
    )


def collect():
    original = json.loads((OUT / "measured_reference.json").read_text())
    held = json.loads((OUT / "validation.json").read_text())
    assert original["source"] == held["dataset"] == SHA
    assert original["max_abs_train_test_correlation"] < 0.99
    assert held["train_max_correlation"] < 0.99
    for path, sha in held["hashes"].items():
        assert file_hash(ROOT / path) == sha
    assert set(held["sources"]) == {"measured", "circuit"}
    rows = []
    weights, common = {}, {}
    for study, sha in held["sources"].items():
        assert file_hash(OUT / (study + ".json.xz")) == sha
        for r in load(study):
            arm, seed = r["arm"], r["config"]["seed"]
            assert common.setdefault(seed, (r["config"], r["data"])) == (r["config"], r["data"])
            weights[arm, seed] = r["files"]["weights.pt"]
            rows.append(tail("phases", arm, seed, r["metrics"]))
    assert len(weights) == 128 and len(common) == 8
    for m in held["models"]:
        assert weights.pop((m["arm"], m["seed"])) == m["weights"]
        rows.append(tail("validation", m["arm"], m["seed"], m["metrics"]))
    assert not weights
    for arm in FIRS:
        rows.append(tail("phases", arm, "", original[arm]))
        rows.append(tail("validation", arm, "", held["references"][arm]))
    phase_id = {(r["arm"], r["seed"]): r["qualified"] for r in rows if r["bank"] == "phases"}
    for r in rows:
        r["bank_id"] = r["qualified"]
        r["qualified"] = phase_id[r["arm"], r["seed"]]
    return rows


def analyze():
    rows = collect()
    table = defaultdict(lambda: defaultdict(list))
    for row in rows:
        table[row["bank"]][row["arm"]].append(row)
    means, comparisons, pairs = [], [], []
    for bank, groups in sorted(table.items()):
        assert len(groups) == 18
        for arm, group in sorted(groups.items()):
            group.sort(key=lambda r: r["seed"])
            assert len(group) == (1 if arm in FIRS else 8)
            cols = [k for k in group[0] if k.endswith(("_rmse", "_relative"))]
            means.append(
                dict(
                    bank=bank,
                    arm=arm,
                    n=len(group),
                    n_id=sum(r["qualified"] for r in group),
                    n_bank_id=sum(r["bank_id"] for r in group),
                    a5_sd=np.std([r["a5_rmse"] for r in group], ddof=1) if len(group) > 1 else None,
                    **uniform(group, cols),
                )
            )
        for arm in sorted(groups):
            if arm == FEEDBACK:
                continue
            ref = groups[arm][0] if arm in FIRS else None
            stats = contrast(groups, FEEDBACK, arm, "a5_rmse", "a4_rmse", ref)
            comparisons.append(dict(bank=bank, **stats))
            for x, y in zip(
                groups[FEEDBACK], groups[arm] if ref is None else [ref] * 8, strict=True
            ):
                pairs.append(
                    dict(
                        bank=bank,
                        arm=FEEDBACK,
                        control=arm,
                        seed=x["seed"],
                        **{k: y[k] - x[k] for k in cols if k.endswith("_rmse")},
                    )
                )
    assert len(rows) == 260 and len(pairs) == 272
    write_csv(OUT / "circuit.csv", list(lines("circuit")))
    for suffix, values in (
        ("", rows),
        ("_means", means),
        ("_contrasts", comparisons),
        ("_paired", pairs),
    ):
        write_csv(OUT / f"amplitude{suffix}.csv", values)


if __name__ == "__main__":
    analyze()
