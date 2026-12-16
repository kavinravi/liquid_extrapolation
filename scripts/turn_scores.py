"""Verify equivalent histories and separate four-world error into observable and missing terms."""

import argparse
import csv
import json
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np

import turns
from harness import TASKS
from harness.storage import open_bank, require
from scripts import orbit_scores, turn_reference as ref
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SPLITS = turns.SPLITS[1:]
REFERENCES = ("regression", "oracle", "local_oracle")


def common(i, j, order, timing):
    return (order == "hidden" or i % 2 == j % 2) and (timing == "grid" or i // 2 == j // 2)


def components(y, order, timing):
    """World order p0, m0, p1, m1. Shape (world, record, token, sensor)."""
    p, m, q, n = y
    sign = (p - m + q - n) / 4
    turn = (q + n - p - m) / 4
    both = (q - n - p + m) / 4
    v, w, r = [np.mean(a * a) for a in (sign, turn, both)]
    floor = (v if order == "hidden" else 0.0) + (w if timing == "grid" else 0.0)
    if order == "hidden" or timing == "grid":
        floor += r
    target = np.stack(
        [y[[j for j in range(4) if common(i, j, order, timing)]].mean(0) for i in range(4)]
    )
    np.testing.assert_allclose(floor, np.mean((y - target) ** 2), atol=1e-26, rtol=1e-12)
    return target, dict(floor=floor, sign=v, winding=w, interaction=r)


def regression(bank, law, order, timing):
    x, y = bank["train"]
    start = time.perf_counter()
    point, arrays = ref.estimate(x, y)
    fitted = ref.predict(x, point)
    train = time.perf_counter() - start
    loss = (fitted - y) ** 2
    arrays.update(parameters=point, train=fitted, train_loss=loss)
    oracle = ref.ideal(law, order, timing)
    durations = {}
    for key in REFERENCES:
        start = time.perf_counter()
        for k in SPLITS:
            arrays[key + "_" + k] = ref.predict(
                bank[k][0], point if key == "regression" else oracle, local=key == "local_oracle"
            )
        durations[key + "_s"] = time.perf_counter() - start
    return arrays, dict(
        train_rmse=np.sqrt(np.mean(loss)),
        parameters=json.dumps(point.tolist()),
        fit_s=train,
        **durations,
    )


def save(path, arrays, replay):
    if replay:
        with np.load(path) as saved:
            require(saved.files == list(arrays), "Unexpected arrays")
            for name, a in arrays.items():
                np.testing.assert_array_equal(saved[name], a, strict=True)
    else:
        with path.open("xb") as f:
            np.savez(f, **arrays)
    return file_hash(path)


def panel(root, cfg, trials, seed, family, order, timing, folder, files, replay):
    tag = dict(seed=seed, family=family, order=order, timing=timing)
    systems, checks, scores = [], [], []
    inputs, targets, calibration = {}, {k: [] for k in SPLITS}, []
    tasks = [f"turns_{family}_{w}_{order}_{timing}" for w in turns.WORLDS]
    for world, task in zip(turns.WORLDS, tasks, strict=True):
        law = turns.system(seed, family, world)
        records = [trials[task, seed, m][0] for m in cfg["models"]]
        ids = records[0]["data"]
        require(all(r["data"] == ids for r in records), "Banks differ between arms")
        expected = TASKS[task].batches(seed, cfg["eval_size"], ids["train"]["shape"][0])
        bank = {}
        for k, (x, y) in open_bank(root, ids).items():
            bank[k] = x.numpy(), y.numpy()
            for actual, truth in zip(bank[k], expected[k], strict=True):
                np.testing.assert_array_equal(actual, truth.numpy(), strict=True)
            np.testing.assert_array_equal(bank[k][0], inputs.setdefault(k, bank[k][0]))
            if k != "train":
                targets[k].append(bank[k][1])
        arrays, info = regression(bank, law, order, timing)
        calibration.append(arrays)
        path = folder / f"{task}-{seed}.npz"
        files["raw/" + path.name] = save(path, arrays, replay)
        systems.append(
            tag
            | dict(
                task=task,
                world=world,
                law=json.dumps([float(v) for v in law]),
                **info,
                **{k: ids[k]["key"] for k in turns.SPLITS},
            )
        )
    eq = [(i, j) for i, j in combinations(range(4), 2) if common(i, j, order, timing)]
    for i, j in combinations(range(4), 2):
        for k in ("train", "id"):
            require((systems[i][k] == systems[j][k]) == ((i, j) in eq), "Unexpected equivalence")
    for i, j in eq:
        for k in calibration[i]:
            np.testing.assert_array_equal(calibration[i][k], calibration[j][k])
    truth = {k: np.stack(v).astype(float) for k, v in targets.items()}
    parts = {k: components(y, order, timing) for k, y in truth.items()}
    for m in (*cfg["models"], *REFERENCES):
        first = True
        if m in REFERENCES:
            pred = {k: np.stack([v[m + "_" + k] for v in calibration]) for k in SPLITS}
            fit = np.mean((pred["id"] - truth["id"]) ** 2, axis=(1, 2, 3)) < 0.25 * np.mean(
                truth["id"] ** 2, axis=(1, 2, 3)
            )
            passed = int(fit.sum())
        else:
            records = [trials[t, seed, m] for t in tasks]
            passed = sum(r["id_ok"] for r, _ in records)
            first = all(r["attempt"] == 1 for r, _ in records)
            answers = {k: [] for k in SPLITS}
            for (r, path), world in zip(records, turns.WORLDS, strict=True):
                checks.append(
                    tag
                    | dict(
                        world=world,
                        model=m,
                        trial=r["trial"],
                        id_ok=r["id_ok"],
                        attempt=r["attempt"],
                        weights=r["files"]["weights.pt"],
                        predictions=r["files"]["predictions.npz"],
                    )
                )
                with np.load(path / "predictions.npz") as output:
                    for k in SPLITS:
                        answers[k].append(output[k])
            for i, j in eq:
                for k in ("predictions.npz", "weights.pt"):
                    require(
                        records[i][0]["files"][k] == records[j][0]["files"][k], "Different fits"
                    )
            pred = {k: np.stack(v).astype(float) for k, v in answers.items()}
        for k in SPLITS:
            y, u = truth[k], pred[k]
            for i, j in eq:
                np.testing.assert_array_equal(u[i], u[j])
            target, energy = parts[k]
            mse = np.mean((u - y) ** 2)
            excess = np.mean((u - target) ** 2)
            np.testing.assert_allclose(mse, energy["floor"] + excess, rtol=1e-12, atol=1e-24)
            if m not in REFERENCES:
                reported = np.mean([r["metrics"][k]["rmse"] ** 2 for r, _ in records])
                np.testing.assert_allclose(mse, reported, rtol=1e-12, atol=1e-24)
            if m == "oracle":
                require(excess < 1e-14, "Conditional mean disagrees with simulator")
            scores.append(
                tag
                | dict(
                    model=m,
                    split=k,
                    id_passes=passed,
                    first=first,
                    rmse=np.sqrt(mse),
                    final_rmse=np.sqrt(np.mean((u[:, :, -1] - y[:, :, -1]) ** 2)),
                    excess=excess,
                    **energy,
                )
            )
    return scores, systems, checks


def run(name, replay=False):
    configure()
    root = ROOT / "results/local" / name
    out = OUT / (name + "_scores")
    folder = root.with_name(out.name) / "raw"
    if not replay:
        folder.mkdir(parents=True)
    entry = index(OUT / name / "report")
    files, scores, systems, checks = {}, [], [], []
    with turns.installed():
        cfg, trials = orbit_scores.verified(root, entry)
        for s, f, o, t in product(cfg["seeds"], turns.FAMILIES, turns.ORDERS, turns.SCHEDULES):
            a, b, c = panel(root, cfg, trials, s, f, o, t, folder, files, replay)
            scores.extend(a)
            systems.extend(b)
            checks.extend(c)
            print(s, f, o, t, len(scores), flush=True)
    require(
        len(checks) == entry["planned"] and len(systems) == 48 * len(cfg["seeds"]), "Trial count"
    )
    if not replay:
        out.mkdir()
    for filename, table in (
        ("scores.csv", scores),
        ("systems.csv", systems),
        ("models.csv", checks),
    ):
        path = out / filename
        if replay:
            with path.open() as f:
                for row, original in zip(table, csv.DictReader(f), strict=True):
                    require(
                        row.keys() == original.keys()
                        and all(k.endswith("_s") or str(v) == original[k] for k, v in row.items()),
                        "Changed score",
                    )
        else:
            write_csv(path, table)
        files[filename] = file_hash(path)
    sources = (
        Path(__file__),
        Path(ref.__file__),
        Path(orbit_scores.__file__),
        ROOT / "notes/turn_reference.md",
    )
    manifest = dict(
        study=entry["id"],
        replay=file_hash(OUT / name / "replay.json"),
        files=files,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
    )
    if replay:
        require(json.loads((out / "manifest.json").read_text()) == manifest, "Changed manifest")
    else:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("turn_pilot", "turn_replication"))
    parser.add_argument("--replay", action="store_true")
    run(**vars(parser.parse_args()))
