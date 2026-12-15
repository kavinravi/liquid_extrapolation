"""Verify positional marginals and measure linear vs edge supervision in the actual banks."""

import numpy as np

from alignment import FIELDS, POLICIES
from harness.plan import jobs
from harness.storage import open_bank, read_manifest, read_record, require
from reversals import arrange
from scripts.compare import write_csv
from scripts.sweep_audit import LOCAL, OUT, record
from src.pilot import ROOT
from study.run import file_hash, write_json


def separation(x, y, edge):
    """Reach of the linear trajectory. The two trajectories agree up to the first hit."""
    z = np.zeros(len(x))
    peak = np.full(len(x), -np.inf)
    for u, h in x.astype(float).transpose(1, 2, 0):
        r = u - z
        peak = np.maximum(peak, r)
        z = u - r * np.exp(-2 * h)
    changed = np.any(y != edge, axis=(1, 2))
    require(not np.any(changed & (peak < 1.8 - 1e-11)), "Labels changed inside common support")
    delta = edge.astype(float) - y
    return dict(
        histories=len(x),
        maximum=peak.max(),
        hits=int((peak > 1.8).sum()),
        changed=int(changed.sum()),
        positions=int(np.count_nonzero(delta)),
        max_gap=abs(delta).max(),
        terminal_rms=np.mean(delta[:, -1] ** 2) ** 0.5,
    )


def compare(data, seed):
    x, _ = data["linear", "uniform"]["train"]
    rows = []
    for policy in POLICIES:
        reference = data["linear", policy]
        target = arrange(x[..., 0], policy, seed)
        same = 0.0
        for law in FIELDS:
            values = data[law, policy]
            uniform = data[law, "uniform"]
            require(values.keys() == reference.keys(), "Mismatched test splits")
            for split, (u, labels) in values.items():
                np.testing.assert_array_equal(u, reference[split][0])
                if split == "train":
                    np.testing.assert_array_equal(u[..., 0], target)
                    np.testing.assert_array_equal(u[..., 1], x[..., 1])
                    np.testing.assert_array_equal(
                        np.sort(u[..., 0], axis=0), np.sort(x[..., 0], axis=0)
                    )
                    a, b = labels[1::2], uniform[split][1][1::2]
                    gap = abs(a - b).max()
                    same = max(same, gap)
                    require(gap <= (6e-8 if law == "skew" else 0), "Unchanged history diverged")
                else:
                    np.testing.assert_array_equal(u, uniform[split][0])
                    np.testing.assert_array_equal(labels, uniform[split][1])
        for split, (u, labels) in reference.items():
            if split == "train" or policy == "uniform":
                rows.append(
                    dict(
                        seed=seed,
                        policy=policy,
                        split=split,
                        untouched_gap=same if split == "train" else None,
                        **separation(u, labels, data["edge", policy][split][1]),
                    )
                )
    return rows


def main():
    raw = LOCAL / "alignment"
    meta = read_manifest(raw)
    banks, records, evaluation = {}, {}, {}
    for key, task, seed, _ in jobs(meta["config"]):
        path = record("alignment", key)
        r = read_record(path)
        require(r["key"] == key and r["study"] == meta["identity"], "Unexpected trial")
        data = r["data"]
        require(banks.setdefault(f"{task}/{seed}", data) == data, "Inputs differ by model")
        records[f"alignment/{key}"] = file_hash(path)
        test = {k: v for k, v in data.items() if k != "train"}
        require(evaluation.setdefault(task, test) == test, "Evaluation differs across seeds")
    rows = []
    for i, seed in enumerate(meta["config"]["seeds"]):
        paired = {}
        for law in FIELDS:
            for p in POLICIES:
                bank = open_bank(raw, banks[f"align_{law}_{p}/{seed}"])
                paired[law, p] = {k: (x.numpy(), y.numpy()) for k, (x, y) in bank.items()}
        rows.extend(r for r in compare(paired, seed) if not i or r["split"] == "train")
    dest = OUT / "alignment_inputs"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    write_json(dest / "paired_banks.json", dict(banks=banks, records=records))
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            source=file_hash(ROOT / "scripts/alignment_inputs.py"),
            files={n: file_hash(dest / n) for n in ("scores.csv", "paired_banks.json")},
        ),
    )


if __name__ == "__main__":
    main()
