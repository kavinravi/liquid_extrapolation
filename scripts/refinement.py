"""Time-grid and gate ablations on frozen small-width switching fits."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from harness import build_model
from harness.evaluation import refined
from harness.plan import source_hashes
from harness.storage import audit
from hybrids.cells import TwoStage, scan
from scripts.compare import write_csv
from src.evaluate import rollout
from study.run import configure, file_hash


class Intervention(nn.Module):
    def __init__(self, cell, mode):
        super().__init__()
        if not isinstance(cell, TwoStage) or mode not in (
            "native",
            "no_carry",
            "first",
            "second",
            "both",
        ):
            raise ValueError("Unknown two-stage intervention")
        self.cell, self.mode = cell, mode

    def forward(self, x, dt):
        t = dt / self.cell.clock
        unit = torch.ones_like(t)
        first = unit if self.mode in ("first", "both") else t
        second = unit if self.mode in ("second", "both") else t
        s = scan(self.cell.context(x), first, self.mode != "no_carry")
        return scan(self.cell.response(torch.cat((x, s), -1)), second)


@torch.inference_mode()
def probe(model, inputs, targets, folds):
    y = rollout(model, inputs, 1).numpy()
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite rollout")
    error = y[:, folds - 1 :: folds].astype(np.float64) - targets
    result = dict(
        rmse=np.sqrt(np.mean(error**2)),
        terminal=np.sqrt(np.mean(error[:, -1] ** 2)),
        peak=np.abs(y).max(),
    )
    return y, result


def run(root, out):
    configure()
    meta, records = audit(root)
    cfg = meta["config"]
    if (
        cfg["tasks"] != ["switching"]
        or source_hashes(cfg) != meta["sources"]
        or any(r["status"] != "ok" for r in records)
    ):
        raise ValueError("Require the complete switching replication and matching source")
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    raw.mkdir()
    rows, hashes = [], {}
    grids = (1, 2, 3, 4, 6)
    data = records[0]["data"]["dt2"]
    with np.load(root / "data" / (data["key"] + ".npz"), allow_pickle=False) as f:
        x, y = torch.from_numpy(f["x"][:32]), f["y"][:32]
    inputs = {n: refined(x, n) for n in grids}
    np.savez(raw / "cases.npz", targets=y, **{f"grid{n}": u.numpy() for n, u in inputs.items()})
    hashes["cases.npz"] = file_hash(raw / "cases.npz")
    for r in records:
        if r["data"]["dt2"] != data:
            raise ValueError("Expected shared cases")
        task, seed, name = r["key"].split("/")
        path = root / "trials" / r["key"] / f"attempt-{r['attempt']:03d}"
        net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
        net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
        result = {}

        def record(mode, n, scores, diff=None):
            rows.append(
                dict(
                    model=name,
                    seed=seed,
                    trial=r["trial"],
                    intervention=mode,
                    folds=n,
                    check_max_abs=diff,
                    **scores,
                )
            )

        with np.load(path / "predictions.npz", allow_pickle=False) as z:
            for n in grids:
                prediction, metrics = probe(net, inputs[n], y, n)
                diff = None
                if n in (1, 3):
                    reference = z["dt2_path" if n == 1 else "dt2_fine"][: len(x)]
                    np.testing.assert_allclose(prediction, reference, rtol=1e-5, atol=1e-5)
                    diff = np.abs(prediction - reference).max()
                result[f"grid{n}"] = prediction
                record("native", n, metrics, diff)
        if name == "two_stage":
            cell = net.last.sub.cell
            for mode in ("no_carry", "first", "second", "both"):
                net.last.sub.cell = Intervention(cell, mode)
                result[mode], scores = probe(net, inputs[1], y, 1)
                record(mode, 1, scores)
        path = raw / f"{name}-{seed}.npz"
        np.savez_compressed(path, **result)
        hashes[path.name] = file_hash(path)
        print(name, seed, len(result), flush=True)
    by = defaultdict(list)
    for row in rows:
        by[row["model"], row["intervention"], row["folds"]].append(row)
    summary = []
    for (name, mode, n), values in by.items():
        scores = [r["rmse"] for r in values]
        summary.append(
            dict(
                model=name,
                intervention=mode,
                folds=n,
                seeds=len(scores),
                mean=np.mean(scores),
                sd=np.std(scores, ddof=1),
            )
        )
    write_csv(out / "scores.csv", rows)
    write_csv(out / "summary.csv", summary)
    sources = {p: file_hash(Path(p)) for p in ("scripts/refinement.py", "notes/refinement.md")}
    logs = {p: file_hash(out / p) for p in ("scores.csv", "summary.csv")}
    (out / "manifest.json").write_text(
        json.dumps(
            dict(study=meta["identity"], cases=data, raw=hashes, sources=sources, logs=logs),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    run(**vars(p.parse_args()))
