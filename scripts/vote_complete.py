"""Verify strict counterexamples or all-word invariants for all fresh structured controllers."""

import argparse
import csv
import json
import lzma
from pathlib import Path

from scripts.compare import write_csv
from scripts.sweep_audit import check, sources
from scripts.sweep_summary import OUT
from scripts.vote_check import cap, counterexample, verify, waiting
from scripts.vote_search import PARENT, SCORES, boxes, candidate, panel, repeat
from src.pilot import ROOT
from study.run import file_hash, write_json

DEST = OUT / "vote_complete"


def propose(key, c):
    linear = c.power == 1 and not c.votes
    w = candidate(c, 24 if linear else 64)
    if w:
        return dict(word=w)
    if linear:
        return dict(wait=repeat(c))
    if cap(c):
        return dict(cap=True)
    w = candidate(c, 160, 4)
    if w:
        return dict(word=w)
    if key == "single_mixed_probe_echo16/11352/mix_carry2":
        return dict(word=candidate(c, 450))
    if key == "single_mixed_probe_echo12/11194/mix_vote2":
        return dict(boxes=boxes(c, 0.005, refine=True))
    for tolerance in (None, 0.15, 0.05, 0.02, 0.01, 0.005, 0.002):
        try:
            proof = boxes(c, tolerance, 5000)
        except ArithmeticError:
            continue
        return dict(boxes=proof)
    raise ArithmeticError(f"No proof found for {key}")


def validate(c, proof):
    assert type(proof) is dict and len(proof) == 1
    method, value = next(iter(proof.items()))
    counts = dict(length=0, nodes=0)
    if method == "word":
        score = counterexample(c, value)
        counts["length"] = len(value)
    elif method == "wait":
        assert value and len(value) == 2 and all(type(v) is int for v in value)
        score = waiting(c, *value)
        counts["length"] = value[1] + 1
    elif method == "cap":
        assert value is True
        result = cap(c)
        assert result is not None
        score, errors = result
        counts["nodes"] = len(errors)
    elif method == "boxes":
        score = verify(c, value)
        counts["nodes"] = len(value["states"])
    else:
        raise ValueError(method)
    assert score > 0
    return dict(all_words=not counts["length"], method=method, **counts, margin=str(score))


def run(folder, generate):
    if not __debug__:
        raise RuntimeError("Do not disable proof assertions")
    proof = folder / "proofs.json.xz"
    table = folder / "scores.csv"
    manifest = folder / "manifest.json"
    study = json.loads((PARENT / "plan.json").read_text())["identity"]
    if generate:
        folder.mkdir(parents=True, exist_ok=False)
        answers = {}
    else:
        meta = json.loads(manifest.read_text())
        assert meta["study"] == study and set(meta["files"]) == {table.name, proof.name}
        sources(meta["sources"])
        for name, digest in meta["files"].items():
            check(folder / name, digest)
        with lzma.open(proof, "rt") as f:
            answers = json.load(f)
    rows = []
    for key, t, c in panel():
        if generate:
            answers[key] = propose(key, c)
        result = validate(c, answers[key])
        rows.append(dict(key=key, trial=t["trial"], id_ok=t["id_ok"], **result))
        if len(rows) % 256 == 0:
            print(len(rows), "checked", flush=True)
    assert len(rows) == len(answers) == 2048
    if generate:
        with lzma.open(proof, "xt") as f:
            json.dump(answers, f, separators=(",", ":"))
        write_csv(table, rows)
        paths = [
            "scripts/vote_complete.py",
            "scripts/vote_check.py",
            "scripts/vote_search.py",
            "scripts/action_analysis.py",
            "scripts/ratio_certificate.py",
            "scripts/simplex_certificate.py",
            "notes/vote_certificate.md",
            "research/evaluate.py",
            "research/policies.py",
            "mixture/__init__.py",
            "consensus/__init__.py",
            "carry/__init__.py",
        ]
        paths.extend(
            str(p.relative_to(ROOT))
            for p in [
                PARENT / "plan.json",
                PARENT / "report/trials.csv",
                SCORES / "parameters.csv",
                SCORES / "manifest.json",
                SCORES / "id_disagreements.csv",
            ]
        )
        write_json(
            manifest,
            dict(
                study=study,
                sources={k: file_hash(ROOT / k) for k in paths},
                files={p.name: file_hash(p) for p in (proof, table)},
            ),
        )
    with table.open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in r.items()} for r in rows]
    good = sum(r["all_words"] for r in rows)
    print(
        good,
        "all-word proofs,",
        len(rows) - good,
        "counterexamples,",
        sum(r["nodes"] for r in rows),
        "regions",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generate", type=Path)
    args = p.parse_args()
    run(args.generate or DEST, args.generate is not None)
