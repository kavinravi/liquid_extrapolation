"""Shared late-state evaluation and exact replay on archived training and query banks."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from harness.storage import require
from scripts import endpoint_fit as fit, endpoint_grid as grid, turn_scores
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def evaluate(beta, q):
    x, t = q["x"].numpy(), q["t"].numpy()
    norm = np.linalg.norm(beta)
    A = grid.real_matrix(beta / max(1.0, norm))
    z = np.broadcast_to(x, (*t.shape[:-1], 2)).reshape(-1, 2)
    start = time.perf_counter()
    p, calls = grid.simulate(z, t, A)
    elapsed = time.perf_counter() - start
    p = p.reshape(q["goal"].shape)
    rate = grid.velocity(x, A)
    require(np.isfinite(p).all() and np.isfinite(rate).all(), "Nonfinite forecast")
    data = dict(
        norm=norm,
        clipped=bool(norm > 1),
        evaluations=calls,
        adaptive_s=elapsed,
        velocity=fit.fo.scores(torch.from_numpy(rate), q["velocity"]),
    )
    data.update(fit.fo.columns(fit.fo.TIMES, torch.from_numpy(p), q["goal"]))
    return data, dict(beta=beta, accurate=p, rate=rate)


class Archive:
    def __init__(self, name, replay):
        self.replay = replay
        self.root = fit.LOCAL / name / "raw"
        self.out = OUT / name
        self.files = {}
        if not replay:
            require(not self.out.exists(), "Output exists")
            self.root.mkdir(parents=True)

    def save(self, stem, **arrays):
        key = stem + ".npz"
        require("raw/" + key not in self.files, "Duplicate output")
        self.files["raw/" + key] = turn_scores.save(self.root / key, arrays, self.replay)

    def finish(self, tables, sources, **tags):
        if not self.replay:
            self.out.mkdir()
        for key, rows in tables.items():
            p = self.out / (key + ".csv")
            if self.replay:
                with p.open() as f:
                    for r, s in zip(rows, csv.DictReader(f), strict=True):
                        require(
                            {k: str(v) for k, v in r.items() if not k.endswith("_s")}
                            == {k: v for k, v in s.items() if v != "" and not k.endswith("_s")},
                            "Changed score",
                        )
            else:
                write_csv(p, rows)
            self.files[p.name] = file_hash(p)
        paths = [
            Path(__file__),
            *[Path(m.__file__) for m in (fit, fit.e, grid, fit.fo, turn_scores)],
            *sources,
        ]
        manifest = dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
            files=self.files,
            **tags,
        )
        dest = self.out / "manifest.json"
        if self.replay:
            require(manifest == json.loads(dest.read_text()), "Changed inputs")
        else:
            write_json(dest, manifest)
