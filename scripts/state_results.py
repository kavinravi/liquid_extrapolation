"""Check the lineage and aggregate the different finite and continuous action probes."""

import json
from collections import defaultdict

import numpy as np

from extension.composition import SIZES
from scripts.compare import OUT, load, write_csv
from scripts.extension_results import uniform
from scripts.witnesses import words
from src.pilot import ROOT
from study.run import file_hash


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def key(r):
    return r["task"], r["arm"], r["seed"]


def inputs(rows):
    return {(r["config"]["task"], r["arm"], r["config"]["seed"]): r for r in rows}


def check_bad(r, x, y):
    bad = r["first"]
    assert (bad is None) == (r["exact"] == 1)
    if bad is None:
        return
    i, t = bad["example"], bad["length"] - 1
    assert 0 <= i < len(x) and 0 <= t < x.shape[1]
    labels = x[i, : t + 1, :-1].argmax(-1)
    assert labels[0].item() == bad["initial"]
    assert (labels[1:] - (x.shape[-1] - 4)).tolist() == bad["action"]
    assert y[i, t].item() == bad["truth"] != bad["predicted"]
    assert 0 <= bad["predicted"] < x.shape[-1] - 4 and bad["margin"] >= 0


def rewrites(fits):
    info = read("rewrites")
    assert info["ledger"] == file_hash(OUT / "composition.json.xz")
    assert info["source"] == file_hash(ROOT / "scripts/rewrites.py")
    assert info["protocol"] == file_hash(ROOT / "notes/rewrites.md")
    rows = info["records"]
    assert len(rows) == len(fits) and {key(r) for r in rows} == set(fits)
    by = defaultdict(list)
    for r in rows:
        by[key(r)[:2]].append(r)
    fields = [
        k for k in rows[0] if k not in ("task", "seed", "arm", "sha256", "input_sha256", "file")
    ]
    write_csv(
        OUT / "rewrites_means.csv",
        [dict(task=t, arm=a, **uniform(group, fields)) for (t, a), group in sorted(by.items())],
    )


def motifs(fits):
    bank = {t: words(t) for t in SIZES}
    info = read("witnesses")
    assert info["driver"] == file_hash(ROOT / "scripts/witnesses.py")
    assert info["ledger"] == file_hash(OUT / "composition.json.xz")
    prior = {}
    for r in info["records"]:
        assert r["weights"] == fits["composition"][key(r)]["files"]["weights.pt"]
        check_bad(r, *bank[r["task"]])
        prior[key(r), r["mode"]] = r
    assert len(prior) == 96
    by = defaultdict(list)
    rows = []
    cases = set()
    for name, models in fits.items():
        info = read("words_" + name)
        assert info["ledger"] == file_hash(OUT / f"{name}.json.xz")
        for file, sha in info["sources"].items():
            assert file_hash(ROOT / file) == sha
        cases.add(info["cases"])
        assert {key(r) for r in info["records"]} == set(models)
        for r in info["records"]:
            fit = models[key(r)]
            assert r["weights"] == fit["files"]["weights.pt"]
            for prec in ("32", "64"):
                outcome = r["fp" + prec]
                check_bad(outcome, *bank[r["task"]])
                if (key(r), "original" + prec) in prior:
                    a = prior[key(r), "original" + prec]
                    assert a["exact"] == outcome["exact"] and a["first"] == outcome["first"]
            m = fit["metrics"]
            bad = r["fp32"]["first"]
            row = dict(
                task=r["task"],
                arm=r["arm"],
                seed=r["seed"],
                id_ok=m["id"]["final"] >= 0.95,
                sampled_perfect=all(view["exact"] == 1 for view in m.values()),
                act192=m["act192"]["final"],
                end192=m["end192"]["final"],
                space192=m["space192"]["final"],
                exact32=r["fp32"]["exact"],
                exact64=r["fp64"]["exact"],
                all32=bad is None,
                all64=r["fp64"]["first"] is None,
                first_length=bad["length"] if bad else None,
                reproduced=r.get("reproduced"),
                weights=r["weights"],
            )
            row["joint"] = row["sampled_perfect"] and row["all32"] and row["all64"]
            rows.append(row)
            by[key(r)[:2]].append(row)
    assert len(cases) == 1 and len(rows) == 464 and len(by) == 58
    aggregates = []
    for (task, arm), g in sorted(by.items()):
        assert len(g) == 8
        failures = [r["first_length"] for r in g if r["first_length"] is not None]
        aggregates.append(
            dict(
                task=task,
                arm=arm,
                n=len(g),
                **{
                    k: sum(r[k] for r in g)
                    for k in ("id_ok", "sampled_perfect", "all32", "all64", "joint")
                },
                **uniform(g, ("act192", "end192", "space192", "exact32", "exact64")),
                failed=len(failures),
                reproduced=sum(r["reproduced"] is True for r in g),
                shortest=min(failures, default=None),
            )
        )
    write_csv(OUT / "words.csv", rows)
    write_csv(OUT / "words_means.csv", aggregates)


def certificates(fits):
    data = read("certificates")
    assert data["ledger"] == file_hash(OUT / "composition.json.xz")
    for f, h in data["scripts"].items():
        assert file_hash(ROOT / f) == h
    extended, real = read("extended"), read("continuous")
    assert extended["parent"] == real["parent"] == file_hash(OUT / "certificates.json")
    assert extended["weights"] == real["weights"]
    for f, h in real["hashes"].items():
        assert file_hash(ROOT / f) == h
    extra = {(r["task"], r["seed"], r["m"]): r for r in extended["results"]}
    assert len(extra) == 5
    rows = []
    ids = set()
    for r in data["results"]:
        assert fits[key(r)]["files"]["weights.pt"] == r["source"]
        identity = (*key(r), r["m"])
        assert identity not in ids
        ids.add(identity)
        use = r
        if r["arm"] == "point_cfc" and r["status"] == "limit":
            use = extra.pop((r["task"], r["seed"], r["m"]))
            assert use["source"] == r["source"]
        if use["status"] == "closed":
            assert use["checked"] == use["states"] * 3 + SIZES[r["task"]]
        rows.append(
            dict(
                task=r["task"],
                arm=r["arm"],
                seed=r["seed"],
                m=r["m"],
                original=r["status"],
                final=use["status"],
                states=use["states"],
                checked=use["checked"],
            )
        )
    assert len(ids) == 224 and not extra
    real_rows = []
    for r in real["rows"]:
        k = (r["task"], "point_cfc", r["seed"])
        assert fits[k]["files"]["weights.pt"] == r["source"]
        n = SIZES[r["task"]]
        assert r["checked"] - n == 3 * (r["balls"] + r["checked"] - n - r["leaves"])
        assert r["min_margin"] > 0 and r["min_slack"] > 0 and r["noise"] == 1e-5
        assert np.isfinite(r["max_radius"]) and r["max_radius"] <= 0.25
        real_rows.append({k: v for k, v in r.items() if k != "attempts"})
    assert len({(r["task"], r["seed"]) for r in real_rows}) == len(real_rows) == 16
    write_csv(OUT / "quantization.csv", rows)
    write_csv(OUT / "continuous.csv", real_rows)


if __name__ == "__main__":
    records = {name: inputs(load(name)) for name in ("composition", "cells")}
    rewrites(records["composition"])
    motifs(records)
    certificates(records["composition"])
