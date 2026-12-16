"""Apply every scalar law to the same records with independently changing channel scales."""

import json
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import signed_channels as ch
from scripts import signed_library as lib
from scripts.compare import write_csv
from scripts.signed_controls import interval
from scripts.signed_reference import path
from scripts.sweep_summary import OUT
from signed import G, H0, SYSTEMS, installed, response
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

PERIODS = (1, 4, 16)


def conditions(n):
    yield 0, "original"
    for j in (*PERIODS, n // 4):
        for method in ch.METHODS:
            yield j, method


def input_file(files, name):
    p = ch.LOCAL / (name + ".npz")
    require(file_hash(p) == files["raw/" + p.name], "Bad input archive")
    return np.load(p, allow_pickle=False)


def deploy(task, nets, xy, key):
    n = xy.shape[1]
    law, k, truth = SYSTEMS[task]
    p, r, c = lib.coefficients(nets)
    power = np.r_[truth, p]
    rate = np.r_[k, r]
    strength = np.r_[1.0, c]
    y = lib.fields(xy, nets)
    u = G * response(law, xy[..., 0], xy[..., 1])
    amount = np.concatenate([u[..., None], y], axis=-1)
    del y
    amount *= np.sqrt(H0) * (1 / (n * H0)) ** power
    amount *= key[..., None]
    out = path(amount, np.full((1, n, 1), 1 / n), rate, strength)
    return np.column_stack([out[:, -1], np.zeros(len(xy))])


def metrics(data, sign, tasks, names, n, s, sim):
    original = data[0, "original"]
    for (j, method), out in data.items():
        error = ((out - original[:, :, :1]) ** 2).mean(1)
        loss = ((out - sign[:, :, -1:]) ** 2).mean(1)
        change = ((out - original) ** 2).mean(1)
        for i, task in enumerate(tasks):
            for k, model in enumerate(names):
                yield dict(
                    task=task,
                    seed=s,
                    simulation=sim,
                    n=n,
                    periods=j,
                    input=method,
                    model=model,
                    error=error[i, k],
                    sign_loss=loss[i, k],
                    change=change[i, k],
                )


def contrasts(rows, tasks, seeds, models):
    table = {
        (r["task"], r["n"], r["periods"], r["input"], r["model"], r["seed"]): r["error"]
        for r in rows
    }
    require(len(table) == len(rows), "Duplicate results")
    for task in tasks:
        for n in ch.LENGTHS:

            def means(a, b):
                v = np.array([[table[(task, n, *arm, s)] for s in seeds] for arm in (a, b)])
                return dict(
                    task=task,
                    n=n,
                    periods=a[0],
                    input=a[1],
                    model=a[2],
                    other_periods=b[0],
                    other_input=b[1],
                    control=b[2],
                    candidate=v[0].mean(),
                    baseline=v[1].mean(),
                    **interval(v[1] - v[0]),
                )

            for j, method in conditions(n):
                for model in models:
                    if method == "selected":
                        for other in ch.METHODS:
                            if other != method:
                                yield means((j, method, model), (j, other, model))
                        yield means((j, method, model), (0, "original", model))
                    if model != "joint":
                        yield means((j, method, model), (j, method, "joint"))
                for other in ("scalar", "fast_pivot", "fixed", "pivot_linear", "pivot_learn"):
                    yield means((j, method, "pivot"), (j, method, other))


def run():
    configure()
    cfg, panels, identity = lib.exports()
    files = json.loads((OUT / "signed_channels/manifest.json").read_text())["files"]
    tasks = cfg["tasks"]
    require(tasks == list(SYSTEMS), "Different systems")
    folder = ROOT / "results/local/signed_changes/raw"
    folder.mkdir(parents=True)
    recorded, rows = {}, []
    for s, sim in zip(cfg["seeds"], ch.SEEDS, strict=True):
        libraries = {t: lib.models(t, s, cfg, panels) for t in tasks}
        names = ["truth", *libraries[tasks[0]], "zero"]
        require(all(["truth", *v, "zero"] == names for v in libraries.values()), "Library order")
        for n in ch.LENGTHS:
            tag = f"{sim}_{n}"
            with input_file(files, tag) as f:
                key, sign, xy = f["key"], f["sign"], f["ideal"]

            def predict(v):
                return np.stack(
                    [deploy(t, libraries[t], v.swapaxes(1, 2), key[i]) for i, t in enumerate(tasks)]
                )

            data = {(0, "original"): predict(xy)}
            for j in (*PERIODS, n // 4):
                with input_file(files, f"{tag}_{j}") as f:
                    for method in ch.METHODS:
                        data[j, method] = predict(f[method])
            require(list(data) == list(conditions(n)), "Different interventions")
            rows.extend(metrics(data, sign, tasks, names, n, s, sim))
            dest = folder / (tag + ".npz")
            with dest.open("xb") as f:
                np.savez(
                    f,
                    tasks=np.array(tasks),
                    models=np.array(names),
                    **{f"{method}_{j}": v for (j, method), v in data.items()},
                )
            recorded["raw/" + dest.name] = file_hash(dest)
            print(s, n, len(rows), flush=True)
    ci = list(contrasts(rows, tasks, cfg["seeds"], names))
    require((len(rows), len(ci), len(recorded)) == (172800, 22968, 48), "Incomplete results")
    out = OUT / "signed_changes"
    out.mkdir()
    for label, table in (("scores", rows), ("intervals", ci)):
        dest = out / f"{label}.csv"
        write_csv(dest, table)
        recorded[dest.name] = file_hash(dest)
    sources = (
        "notes/signed_channels.md",
        "scripts/signed_channels.py",
        "scripts/signed_reference.py",
        "scripts/signed_library.py",
        "scripts/signed_controls.py",
        "scripts/signed_scores.py",
        "scripts/feature_length.py",
        "results/sweeps/signed_channels/manifest.json",
        "results/sweeps/signed_reference/manifest.json",
        "results/sweeps/signed_replication_scores/manifest.json",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=identity,
            source=file_hash(Path(__file__)),
            files=recorded,
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
