"""Analyze fixed grids without ranking on one fortunate seed."""

import argparse
import json
from collections import defaultdict

import numpy as np

from scripts.compare import OUT, effect, holm, load, write_csv

ACTION_STUDIES = ("composition", "cells")

FLOW_PAIRS = [
    ("event_affine", "token_affine"),
    ("event_spiral", "token_spiral"),
    ("event_cubic", "event_affine"),
    ("event_pitchfork", "event_cubic"),
    ("event_spiral", "event_affine"),
    ("event_affine", "point_affine"),
]


def uniform(rows, keys):
    return {k: np.mean([r[k] for r in rows]) for k in keys}


def lines(study):
    records = load(study)
    paired = {"cells": "composition", "circuit": "measured"}.get(study)
    if paired:
        by_key = {r["key"]: (r["data"], r["config"]) for r in load(paired)}
    for r in records:
        if paired:
            assert by_key[r["key"]] == (r["data"], r["config"])
        arm = r["arm"]
        m = r["metrics"]
        cfg = r["config"]
        if study in ACTION_STUDIES:
            ok = m["id"]["final"] >= 0.95
        else:
            ok = m["id"]["rmse"] < 0.5 * m["id"]["zero"]
        yield dict(
            task=cfg["task"],
            seed=cfg["seed"],
            arm=arm,
            qualified=int(ok),
            params=r["params"],
            train_s=r["train_s"],
            ms=r["ms"],
            tok_s=r["tok_s"],
            peak_mib=r["peak_bytes"] / 2**20,
            clips=r["clips"],
            tokens=r["tokens"],
            last_loss=r["last_loss"],
            **{f"{s}_{k}": v for s, metric in m.items() for k, v in metric.items()},
        )


def contrast(table, a, b, primary, mild, ref=None):
    x = table[a]
    y = table[b] if ref is None else [ref] * len(x)
    if ref is None:
        assert [r["seed"] for r in x] == [r["seed"] for r in y]
    p, q = [np.array([r[primary] for r in rows]) for rows in (x, y)]
    ok = all(r["qualified"] for r in x + y)
    ratio = 1 - p.mean() / q.mean()
    same = np.mean([r[mild] for r in x]) <= np.mean([r[mild] for r in y])
    stats = effect(q - p)
    return dict(
        arm=a,
        control=b,
        mean=p.mean(),
        control_mean=q.mean(),
        rel_gain=ratio,
        all_id=ok,
        mild_guard=same,
        lead=ok and same and ratio >= 0.10 and stats["low"] > 0,
        **stats,
    )


def summarize(study):
    rows = list(lines(study))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["task"]][r["arm"]].append(r)
    averages, contrasts = [], []
    for task, table in sorted(groups.items()):
        tests = []
        for arm, data in sorted(table.items()):
            data.sort(key=lambda r: r["seed"])
            main = (
                "act192_final"
                if study in ACTION_STUDIES
                else ("x8_rmse" if study == "grids" else "a5_rmse")
            )
            stats = dict(
                task=task,
                arm=arm,
                n=len(data),
                n_id=sum(r["qualified"] for r in data),
                primary_sd=np.std([r[main] for r in data], ddof=1),
            )
            if study in ACTION_STUDIES:
                stats["pass_count"] = sum(r["qualified"] and r[main] >= 0.9 for r in data)
                stats["perfect"] = sum(
                    all(v == 1 for k, v in r.items() if k.endswith("_exact")) for r in data
                )
                for base in ("end", "space"):
                    tests.append(
                        dict(
                            task=task,
                            arm=arm,
                            control=base + "192",
                            **effect([r[base + "192_final"] - r["act192_final"] for r in data]),
                        )
                    )
            averages.append(
                stats
                | uniform(
                    data, [k for k in data[0] if k not in ("task", "arm", "seed", "qualified")]
                )
            )
        if study == "grids":
            tests = [
                dict(task=task, **contrast(table, a, b, "x8_rmse", "x3_rmse"))
                for a, b in FLOW_PAIRS
            ]
            holm(tests)
        if study == "measured":
            ref = json.loads((OUT / "measured_reference.json").read_text())
            best = {
                f"{n}_rmse": min(ref[d][n]["rmse"] for d in ("degree_1", "degree_3"))
                for n in ("id", "a4", "a5")
            }
            best["qualified"] = best["id_rmse"] < 0.5 * ref["degree_1"]["id"]["zero"]
            for a in ("token_cfc", "token_affine", "token_liquid", "token_spiral"):
                for b in ("token_swiglu", "best_fir", a.replace("token_", "point_")):
                    if b == "best_fir" or b in table:
                        tests.append(
                            dict(
                                task=task,
                                **contrast(
                                    table,
                                    a,
                                    b,
                                    "a5_rmse",
                                    "a4_rmse",
                                    best if b == "best_fir" else None,
                                ),
                            )
                        )
        contrasts.extend(tests)
    write_csv(OUT / f"{study}.csv", rows)
    write_csv(OUT / f"{study}_means.csv", averages)
    write_csv(OUT / f"{study}_contrasts.csv", contrasts)


def probes():
    report = json.loads((OUT / "probes.json").read_text())
    from study.run import file_hash, ROOT

    assert report["ledger"] == file_hash(OUT / "grids.json.xz")
    assert report["protocol"] == file_hash(ROOT / "notes/grid_probes.md")
    assert report["script"] == file_hash(ROOT / "scripts/grid_probes.py")
    groups = defaultdict(list)
    for r in report["probes"]:
        groups[(r["task"], r["arm"])].append(r)
    assert len(groups) == 48 and all(len({r["seed"] for r in g}) == 8 for g in groups.values())
    write_csv(
        OUT / "probes_means.csv",
        [
            dict(
                task=t,
                arm=a,
                n=len(g),
                max_replay=max(r["replay_max"] for r in g),
                **uniform(
                    g,
                    [
                        k
                        for k in ("coarse", "fine", "clip", "mean", "repeat", "frozen")
                        if k in g[0]
                    ],
                ),
            )
            for (t, a), g in sorted(groups.items())
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("grids", *ACTION_STUDIES, "measured", "probes"))
    name = parser.parse_args().study
    if name == "probes":
        probes()
    else:
        summarize(name)
