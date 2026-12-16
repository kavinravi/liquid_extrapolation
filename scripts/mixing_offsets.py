"""Check phase subtraction at higher precision on every calibration fit."""

import argparse
import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import mixing_active as a, mixing_grid, mixing_jitter
from scripts.endpoint_study import Archive
from study.run import file_hash


NAME = "mixing_offsets"
STUDIES = {
    a.NAME: a.SEEDS,
    **{m.PILOT + "_replication": m.SEEDS for m in (mixing_grid, mixing_jitter)},
}


def difference(v, true):
    raw = v.astype(np.longdouble) - true
    period = 2 * np.arccos(np.longdouble(-1))
    return raw - period * np.rint(raw / period)


def rescore(name, seed, sources, archive):
    parent = a.OUT / name / str(seed) / "manifest.json"
    sources.append(parent)
    files = json.loads(parent.read_text())["files"]
    root = a.ROOT / "results/local" / name / str(seed)

    def load(key):
        require(file_hash(root / key) == files[key], "Changed measurement")
        return np.load(root / key)

    with load("raw/data.npz") as data:
        k, uv, true = data["kind"], data["wd"], data["parameters"]
    for key in sorted(files):
        if not key.startswith("raw/") or key == "raw/data.npz":
            continue
        stem = Path(key).stem
        n, cap, policy = stem.split("_")
        tag = dict(study=name, seed=seed, labels=n, cap=cap, policy=policy)
        with load(key) as data:
            v, cov = data["theta"], data["covariance"]
            old = np.angle(np.exp(1j * (v - true)))
            new = difference(v, true)
            changed = not np.array_equal(old, new)
            yield tag | dict(changed=changed, max_delta=float(abs(old - new).max())), False
            if not changed:
                continue
            results = dict(original=old, corrected=new)
            for t, record in a.e.relative(k, uv, new, cov, a.LENGTHS, np.longdouble):
                for head in a.HEADS:
                    field = f"{head}_{t}"
                    first = data[field]
                    last = record[head]
                    results[field] = last
                    error = abs(first - last)
                    yield (
                        tag
                        | dict(
                            length=t,
                            head=head,
                            mse=last.mean(),
                            prior=first.mean(),
                            mean_gap=error.mean(),
                            max_gap=error.max(),
                            count=(error > 0.001).sum(),
                        ),
                        True,
                    )
            archive.save(f"{seed}_{stem}", **results)


def run(worker, replay):
    name0 = f"{NAME}/worker_{worker}"
    if not replay:
        (a.OUT / NAME).mkdir(exist_ok=True)
        require(not (a.OUT / name0).exists(), "Output exists")
    # A completed raw export can be verified before writing its missing tables.
    verify = replay or (a.ROOT / "results/local" / name0 / "raw").exists()
    archive = Archive(name0, verify)
    sources = [
        Path(__file__),
        a.ROOT / f"notes/{NAME}.md",
        *[Path(m.__file__) for m in (a, a.e, mixing_grid, mixing_jitter)],
    ]
    estimates, scores = [], []
    for name, seeds in STUDIES.items():
        for seed in seeds[worker::4]:
            for row, detail in rescore(name, seed, sources, archive):
                (scores if detail else estimates).append(row)
            print(seed, len(estimates), len(scores), flush=True)
    require(
        len(estimates) == (34 + 52 + 45) * 16
        and len(scores) == 45 * sum(r["changed"] for r in estimates),
        "Incomplete fits",
    )
    if verify:
        expected = {f"raw/{p.name}" for p in archive.root.glob("*.npz")}
        require(set(archive.files) == expected, "Unexpected raw files")
    archive.replay = replay
    archive.finish(dict(estimates=estimates, scores=scores), sources, worker=worker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4), required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    a.configure()
    run(args.worker, args.replay)
