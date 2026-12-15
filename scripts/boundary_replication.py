"""Check how many extra states sparse labels can rule out on independent training draws."""

import argparse
import json
import lzma
import re
from ast import literal_eval
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from scripts.conformance import difference, diversion, exhaustive, failure
from scripts.identify import SEEDS, identify
from src.pilot import ROOT
from study.run import file_hash, write_json

OUT = ROOT / "results/sweeps/boundary"
SOURCE = ROOT / "results/local/identification"


def export():
    hashes = json.loads((SOURCE / "manifest.json").read_text())["files"]
    cases = {}
    for seed in SEEDS:
        for schedule in ("mixed", "uniform", "tail"):
            name = f"raw/echo8-{seed}-{schedule}.npz"
            if file_hash(SOURCE / name) != hashes[name]:
                raise ValueError("Observation hash mismatch")
            with np.load(SOURCE / name, allow_pickle=False) as data:
                for law in ("label", "control") if schedule != "tail" else ("label",):
                    rows = Counter(
                        (int(i), "".join(map(str, w[:k])), int(v))
                        for i, w, k, v in zip(
                            data["start"], data["word"], data["stop"], data[law], strict=True
                        )
                    )
                    cases[f"{seed}-{schedule}-{law}"] = dict(
                        file=name,
                        sha256=hashes[name],
                        rows=[[*k, v] for k, v in sorted(rows.items())],
                    )
    with lzma.open(OUT / "observations.json.xz", "xt") as f:
        json.dump(cases, f, separators=(",", ":"))


def tail(n, rows):
    status, fit, _ = identify(n, rows, True)
    if status != "unique":
        raise ValueError("No identity-assisted fit")
    actions, emit = fit
    move = [v for src in zip(*actions, strict=True) for v in src]
    a = actions.index(list(range(n)))
    altered = move + move[:3]
    altered[3 * n + a] = n
    return (
        dict(move=move, emit=emit),
        dict(starts=[n, *range(1, n)], move=altered, emit=[*emit, 1 - emit[0]], repeat=a),
    )


def bound(n, rows):
    try:
        base = exhaustive(n, rows, 3)
    except ValueError as e:
        # The archived verifier reports the first competing table in its exception.
        match = re.fullmatch(r"Compatible alternative at (\d+) states: (\(.+\)) (\(.+\))", str(e))
        if not match:
            raise
        k, move, emit = match.groups()
        base = exhaustive(n, rows, int(k) - n - 1)
        return base, dict(
            starts=list(range(n)), move=list(literal_eval(move)), emit=list(literal_eval(emit))
        )
    for extra in range(4, 7):
        try:
            return base, diversion(base, rows, extra)
        except ValueError as e:
            if str(e) != "No diversion found":
                raise
    raise ValueError("No upper bound in search range")


def verify(base, alt, rows):
    move, emit, starts = alt["move"], alt["emit"], alt["starts"]
    n = len(base["emit"])
    if (
        len(starts) != n
        or len(move) != 3 * len(emit)
        or any(v not in range(len(emit)) for v in move + starts)
        or not set(emit) <= {0, 1}
        or failure(base["move"], base["emit"], rows)
        or failure(move, emit, ((starts[i], s, y) for i, s, y in rows))
    ):
        raise ValueError("Invalid table or training mismatch")
    word = difference(base["move"], base["emit"], move, emit, starts)
    if not word or alt.get("word", word) != word:
        raise ValueError("Missing or invalid witness")
    if "repeat" in alt:
        a, j = alt["repeat"], starts[0]
        if word != [0] or base["move"][a] != 0 or move[3 * j + a] != j:
            raise ValueError("Long repetition is not a witness")
    return word


def run():
    out, scores = {}, []
    with lzma.open(OUT / "observations.json.xz", "rt") as f:
        cases = json.load(f)
    for name, data in cases.items():
        seed, schedule, law = name.split("-")
        if sum(r[-1] for r in data["rows"]) != 24576:
            raise ValueError("Wrong label count")
        rows = [(i, bytes(map(int, s)), y) for i, s, y, _ in data["rows"]]
        base, alt = (tail if schedule == "tail" else bound)(8, rows)
        alt["word"] = verify(base, alt, rows)
        out[name] = dict(base=base, alternative=alt)
        lower = base["counts"][-1]["states"] if "counts" in base else None
        upper = len(alt["emit"])
        if lower and lower >= upper:
            raise ValueError("Inconsistent bounds")
        scores.append(
            dict(
                seed=seed,
                schedule=schedule,
                law=law,
                unique_rows=len(rows),
                guaranteed=lower,
                ambiguous=upper,
                tokens=len(alt["word"]),
            )
        )
        print(name, lower, upper, alt["word"], flush=True)
    if set(cases) != {
        f"{seed}-{schedule}-{law}"
        for seed in SEEDS
        for schedule in ("mixed", "uniform", "tail")
        for law in ("label", "control")
        if (schedule, law) != ("tail", "control")
    }:
        raise ValueError("Missing draws")
    return out, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.export:
        OUT.mkdir(parents=True, exist_ok=True)
        export()
    elif any(
        file_hash(ROOT / p) != h for p, h in json.loads((OUT / "hashes.json").read_text()).items()
    ):
        raise ValueError("File hash mismatch")
    tables, scores = run()
    path = OUT / "tables.json"
    if args.export:
        write_json(path, tables)
        write_csv(OUT / "draws.csv", scores)
        sources = (
            Path(__file__),
            ROOT / "scripts/conformance.py",
            ROOT / "scripts/identify.py",
            ROOT / "notes/boundary_replication.md",
            OUT / "observations.json.xz",
            path,
            OUT / "draws.csv",
        )
        write_json(OUT / "hashes.json", {str(p.relative_to(ROOT)): file_hash(p) for p in sources})
    elif tables != json.loads(path.read_text()):
        raise ValueError("Result changed")
