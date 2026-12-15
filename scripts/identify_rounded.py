"""Run the adaptive identification experiment, keeping every queried command and response."""

import json
import lzma
from itertools import product
from pathlib import Path

import numpy as np
import torch

from resonance import law, simulate
from scripts.compare import write_csv
from scripts.excitation import collect, infer
from scripts.rounding import certify
from scripts.rounding_twins import position
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

COHORTS = ("resonance_replication", "driven_replication")


def systems():
    for name in COHORTS:
        for seed in json.loads((ROOT / f"configs/{name}.json").read_text())["seeds"]:
            yield name, seed, law(seed, True)
    for seed in range(7501, 7629):
        yield "new", seed, law(seed, True)
    for i, p in enumerate(product((0.5, 0.65), (1.25, 1.5), (0.35, 1.0))):
        yield "corner", i, p


def measure(params, x, exact):
    if exact:
        values = position(params, x).astype(np.float32)
        certify(x[None], values[None, :, None], params)
        return values
    return simulate(torch.from_numpy(x).double()[None], *params).float()[0, :, 0].numpy()


def score(params, data, stage):
    try:
        boxes = infer(data, stage)
    except ArithmeticError as failure:
        return dict(covered=False, unique=False, recovered=False, failure=str(failure)), None
    row = dict(covered=True, unique=True, recovered=True)
    raw = []
    for key, b, true in zip(("d", "g", "eta"), boxes, params, strict=True):
        val, one = b.estimate()
        row["covered"] &= b.lo <= true <= b.hi
        row["unique"] &= one
        row["recovered"] &= val == true
        row[key + "_estimate"] = val
        row[key + "_width"] = float(b.hi - b.lo)
        row[key + "_unique"] = one
        raw.append([str(b.lo), str(b.hi)])
    return row, raw


@torch.inference_mode()
def run():
    configure()
    out = ROOT / "results/sweeps/excitation"
    raw = ROOT / "results/local/excitation/raw"
    raw.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)
    scores, observations, boxes = [], [], []
    cases = list(systems())
    if len(cases) != 160 or len({p for _, _, p in cases}) != 160:
        raise ValueError("Unexpected test bank")
    for cohort, seed, params in cases:
        for label in ("ideal", "native"):
            spec = dict(cohort=cohort, seed=seed, sensor=label)
            for active in (False, True):
                runs = []

                def sensor(x, p=params, ideal=label == "ideal", calls=runs):
                    y = measure(p, x, ideal)
                    calls.append((x, y))
                    return y

                data = collect(sensor, active)
                if len(runs) != 12 or sum(len(y) for _, y in runs) != 52:
                    raise ValueError("Unmatched label budget")
                for i, (x, y) in enumerate(runs):
                    for j, ((u, m, t), response) in enumerate(zip(x, y, strict=True)):
                        observations.append(
                            dict(
                                **spec,
                                active=active,
                                trial=i,
                                step=j,
                                pulse=u.item(),
                                mode=int(m),
                                duration=t.item(),
                                y=response.item(),
                            )
                        )
                for stage in ("one", "two", "three") if active else ("passive",):
                    row, intervals = score(params, data, stage)
                    scores.append(
                        dict(**spec, stage=stage, d=params[0], g=params[1], eta=params[2], **row)
                    )
                    boxes.append(dict(**spec, stage=stage, intervals=intervals))
        print(cohort, seed, flush=True)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "observations.csv", observations)
    with lzma.open(raw / "bounds.json.xz", "wt") as f:
        json.dump(boxes, f)
    code = [
        Path(__file__),
        ROOT / "notes/excitation.md",
        ROOT / "resonance/__init__.py",
        ROOT / "scripts/excitation.py",
        ROOT / "scripts/rounding.py",
        ROOT / "scripts/rounding_twins.py",
        *(ROOT / f"configs/{s}.json" for s in COHORTS),
    ]
    write_json(
        out / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in code},
            files={p.name: file_hash(p) for p in out.glob("*.csv")}
            | {"raw/bounds.json.xz": file_hash(raw / "bounds.json.xz")},
        ),
    )
    for sensor, stage in product(("ideal", "native"), ("passive", "one", "two", "three")):
        group = [r for r in scores if r["sensor"] == sensor and r["stage"] == stage]
        print(
            sensor, stage, {k: sum(r[k] for r in group) for k in ("covered", "unique", "recovered")}
        )


if __name__ == "__main__":
    run()
