"""Late-endpoint study on the excluded seed, with no repeats of an initial state."""

import argparse
import csv
import json
from pathlib import Path

import torus
from harness.storage import require
from scripts import endpoint_fit as fit, turn_scores
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

PARENT = "torus_pilot"
NAME = "endpoint_pilot"
SEED = 45991


def run(replay=False):
    configure()
    folder = fit.LOCAL / NAME / "raw"
    out = OUT / NAME
    if not replay:
        folder.mkdir(parents=True)
    files = {}

    def save(stem, arrays):
        key = stem + ".npz"
        files["raw/" + key] = turn_scores.save(folder / key, arrays, replay)

    tasks, keys, x, t, y = fit.inputs(PARENT, SEED)
    q = {task: fit.queries(PARENT, SEED, task) for task in tasks}
    scores, timing = [], {}
    with torus.installed():
        for task, name, band, window, beta, info, elapsed in fit.by_field(
            x, t, y, tasks, save, timing
        ):
            label = f"{name}_{band}_{window}"
            data, raw = fit.evaluate(task, band, beta, q[task])
            save(f"{task}-{label}", raw)
            scores.append(
                dict(
                    task=task,
                    seed=SEED,
                    method=name,
                    band=band,
                    window=window,
                    train=keys[task],
                    fit_s=elapsed,
                )
                | info
                | data
            )
            if task == tasks[-1]:
                print(label, len(scores), flush=True)
    require(len(scores) == 8 * 31, "Wrong count")
    if not replay:
        out.mkdir()
        write_csv(out / "scores.csv", scores)
        write_json(out / "timing.json", timing)
    else:
        with (out / "scores.csv").open() as f:
            for r, s in zip(scores, csv.DictReader(f), strict=True):
                require(
                    {k: str(v) for k, v in r.items() if not k.endswith("_s")}
                    == {k: v for k, v in s.items() if v != "" and not k.endswith("_s")},
                    "Changed score",
                )
    for filename in ("scores.csv", "timing.json"):
        files[filename] = file_hash(out / filename)
    paths = (
        Path(__file__),
        Path(fit.__file__),
        Path(fit.e.__file__),
        Path(fit.fo.__file__),
        ROOT / "notes/endpoint_pilot.md",
        ROOT / "torus/models.py",
        Path(turn_scores.__file__),
        OUT / PARENT / "plan.json",
        OUT / (PARENT + "_intervention") / "manifest.json",
    )
    manifest = dict(
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in paths},
        files=files,
        train=keys,
        study=json.loads((OUT / PARENT / "plan.json").read_text())["identity"],
    )
    if replay:
        require(manifest == json.loads((out / "manifest.json").read_text()), "Changed inputs")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
