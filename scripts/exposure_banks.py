"""Export content keys of the paired interval banks for independent estimators."""

import argparse
from pathlib import Path

from exposure import installed
from harness.plan import source_hashes
from harness.storage import audit, require
from scripts.compare import write_csv
from study.run import configure, file_hash, write_json


def run(root, out):
    configure()
    with installed():
        meta, records = audit(root)
    require(source_hashes(meta["config"]) == meta["sources"], "Changed sources")
    banks = {}
    for r in records:
        require(r["status"] == "ok", "Incomplete study")
        key = r["key"].rsplit("/", 1)[0]
        require(banks.setdefault(key, r["data"]) == r["data"], "Unpaired records")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for group, v in sorted(banks.items()):
        task, seed = group.split("/")
        for split, item in sorted(v.items()):
            rows.append(dict(task=task, seed=seed, split=split, key=item["key"]))
    scores = out / "scores.csv"
    write_csv(scores, rows)
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            sources={"scripts/exposure_banks.py": file_hash(Path(__file__))},
            files={"scores.csv": file_hash(scores)},
        ),
    )
    print(len(banks), "bank groups,", len(rows), "content keys")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
