"""Check all clean-word decisions for the original fitted structured action models."""

import argparse
import csv
import json
import lzma
from pathlib import Path

from research.evaluate import machine
from scripts.action_execution import rows
from scripts.compare import write_csv
from scripts.ratio_certificate import search, verify, wrong_gap
from scripts.sweep_audit import check, sources
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import file_hash, write_json

DEST = OUT / "action_complete"
# These were selected after examining finite errors and reachable trajectories.
TOLERANCE = {
    "single_mixed_probe_echo8/2519/square": 0.002,
    "single_staged_probe_echo8/2543/square": 0.003,
    "single_mixed_probe_echo8/2671/fourth": 0.7,
}


def run(folder, generate):
    if not __debug__:
        raise RuntimeError("Proof checks require Python assertions")
    report = OUT / "action_sweep/report"
    meta = json.loads((report / "study.json").read_text())
    assert index(report)["replayed"] == 960
    evidence = OUT / "action_weights/scores.csv"
    upstream = json.loads((evidence.parent / "manifest.json").read_text())
    assert upstream["study"] == meta["identity"]
    check(evidence, upstream["files"]["scores.csv"])
    if generate:
        folder.mkdir(parents=True, exist_ok=False)
    else:
        record = json.loads((folder / "manifest.json").read_text())
        assert record["study"] == meta["identity"]
        sources(record["sources"])
        for name, digest in record["files"].items():
            assert Path(name).name == name
            check(folder / name, digest)
    config = meta["config"]["models"]
    trials = {
        k: r
        for k, r in rows(report / "trials.csv")
        if config[r["model"]].get("factory") == "research.policies:Simplex"
    }
    items = []
    for key, row in rows(evidence):
        spec = config[row["model"]].get("kwargs", {})
        assert spec.get("scale", 6) == 6
        q = None if spec.get("logits") else spec.get("power", 1)
        trial = trials.pop(key)
        assert row["trial"] == trial["trial"] and trial["status"] == "ok"
        w, b, failure = (json.loads(row[k]) for k in ("transitions", "decoder", "failure"))
        law = row["task"].split("_probe_")[1]
        table, colors = (t.tolist() for t in machine(law))
        if key in TOLERANCE:
            path = folder / (row["trial"] + ".json.xz")
            if generate:
                candidate = search(w, table, q, TOLERANCE[key])
                with lzma.open(path, "xt") as f:
                    json.dump(candidate, f, separators=(",", ":"))
            with lzma.open(path, "rt") as f:
                proof = json.load(f)
            margin = verify(w, b, table, colors, q, proof)
            entries = dict(
                all_words=True, boxes=len(proof["states"]), sequence="", origin=path.name
            )
        else:
            if failure is None:
                assert key == "single_mixed_probe_echo8/2659/square"
                seq = [0, 1] + [0] * 61 + [2, 2, 1, 1]
                origin = "search"
            else:
                _, origin, _, seq, _, _ = failure
            margin = wrong_gap(w, b, seq, table, colors, q)
            assert margin > 0, key
            entries = dict(all_words=False, boxes=0, sequence=json.dumps(seq), origin=origin)
        items.append(dict(key=key, trial=row["trial"], **entries, margin=str(margin)))
    assert not trials and len(items) == 384
    scores = folder / "scores.csv"
    if generate:
        write_csv(scores, items)
        paths = [
            ROOT / p
            for p in (
                "scripts/action_complete.py",
                "scripts/ratio_certificate.py",
                "scripts/action_analysis.py",
                "scripts/action_execution.py",
                "scripts/simplex_certificate.py",
                "research/evaluate.py",
                "research/policies.py",
                "notes/action_complete.md",
            )
        ]
        paths.extend([report / "study.json", report / "trials.csv", evidence])
        write_json(
            folder / "manifest.json",
            dict(
                study=meta["identity"],
                sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
                files={p.name: file_hash(p) for p in sorted(folder.iterdir())},
            ),
        )
    with scores.open() as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in row.items()} for row in items]
    print(
        len(items),
        "controllers,",
        sum(r["all_words"] for r in items),
        "proved correct,",
        sum(not r["all_words"] for r in items),
        "counterexamples,",
        3 * sum(r["boxes"] for r in items),
        "certified edges",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generate", type=Path, help="Search and verify in a fresh output directory"
    )
    folder = parser.parse_args().generate
    run(folder or DEST, folder is not None)
