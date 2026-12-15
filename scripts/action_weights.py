"""Export the four stochastic controllers and their first recorded mistakes for proof checking."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from harness.storage import audit
from research.evaluate import install
from scripts.compare import write_csv
from study.run import file_hash, write_json


def earliest(root, row, path):
    cases = []
    with np.load(path / "predictions.npz", allow_pickle=False) as saved:
        for part in saved.files:
            with np.load(
                root / "data" / (row["data"][part]["key"] + ".npz"), allow_pickle=False
            ) as f:
                pred = saved[part].argmax(-1)
                wrong = pred != f["y"]
                if wrong.any():
                    t, i = map(int, np.argwhere(wrong.T)[0])
                    x = f["x"][i]
                    seq = [int(x[0, :-4].argmax()), *x[1 : t + 1, -4:-1].argmax(-1).tolist()]
                    cases.append((t, part, i, seq, int(f["y"][i, t]), int(pred[i, t])))
    return min(cases, default=None)


def run(root, out):
    install()
    meta, records = audit(root)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in records:
        task, seed, model = row["key"].split("/")
        if meta["config"]["models"][model].get("factory") != "research.policies:Simplex":
            continue
        if row["status"] != "ok":
            raise ValueError(row["key"])
        path = root / "trials" / row["key"] / f"attempt-{row['attempt']:03}"
        weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        rows.append(
            dict(
                task=task,
                seed=seed,
                model=model,
                trial=row["trial"],
                weights=row["files"]["weights.pt"],
                transitions=json.dumps(weights["transitions"].tolist()),
                decoder=json.dumps(weights["decoder"].tolist()),
                failure=json.dumps(earliest(root, row, path)),
            )
        )
    if len(rows) != 4 * len(meta["config"]["seeds"]) * len(meta["config"]["tasks"]):
        raise ValueError("Incomplete controller panel")
    score = out / "scores.csv"
    write_csv(score, rows)
    source = Path("scripts/action_weights.py")
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            files={score.name: file_hash(score)},
            sources={str(source): file_hash(source)},
        ),
    )
    print(len(rows), "controllers")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
