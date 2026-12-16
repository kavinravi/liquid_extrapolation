"""Per-record and pooled endpoint checks, including independent rotation fits."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import attitude as a
from attitude.models import Motion
from harness import TASKS
from harness.models import build_model
from harness.storage import open_bank, require
from scripts import broad_reference as ref, orbit_scores, turn_scores
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def rms(x):
    return np.sqrt(np.mean(np.square(x.astype(float))))


def metadata(task):
    for group, trials in a.TRIALS[task].items():
        for scheme in ("id",) if group == "train" else a.SCHEMES:
            span, width = a.SCHEMES[scheme]
            for j in trials:
                idx, ok, *_ = a.samples(j, span)
                for i, keep in zip(idx, ok, strict=True):
                    yield dict(
                        group=group,
                        scheme=scheme,
                        record=j,
                        start=i,
                        end=i + span,
                        usable=keep,
                        intervals=width,
                        repeats=4 if scheme == "repeat" else 1,
                        seconds=span * a.PERIOD,
                    )


def calibrate(task, save):
    x, y = (p.numpy() for p in a.panel(a.TRIALS[task]["train"], "id"))
    fitted, fits = {}, []
    for method in ref.METHODS:
        tic = time.perf_counter()
        fitted[method] = v = ref.fit(x, y[:, -1, 0], method)
        elapsed = time.perf_counter() - tic
        save(method, v)
        fits.append(
            dict(
                model=method,
                windows=len(x),
                fit_s=elapsed,
                par=json.dumps(v["par"].tolist()),
                singular=json.dumps(v["singular"].tolist()),
                condition=v["singular"][0] / v["singular"][-1],
                **{k: v[k] for k in ("rmse", "optimality", "evaluations", "status")},
            )
        )
    return fitted, fits


def controls(task, fitted, save):
    refs, samples = {}, {}
    for group, numbers in a.TRIALS[task].items():
        if group == "train":
            continue
        for scheme, (span, _) in a.SCHEMES.items():
            k = a.split_name(group, scheme)
            x, y = (p.numpy() for p in a.panel(numbers, scheme))
            _, _, _, v, raw = zip(*(a.samples(j, span) for j in numbers), strict=True)
            vectors = np.concatenate(v)
            np.testing.assert_array_equal(y[:, -1, 0], vectors[:, 0].astype(np.float32))
            parts = np.repeat(numbers, list(map(len, v)))
            samples[k] = dict(
                scheme=scheme, group=group, record=parts, truth=vectors, target=y[:, -1, 0], input=x
            )
            answers = ref.orientations(x, np.concatenate(raw), a.PERIOD, fitted)
            save(k, dict(record=parts, truth=vectors, target=y[:, -1, 0], **answers))
            for method, vector in answers.items():
                refs.setdefault(method, {})[k] = vector
            if scheme in ("repeat", "fine", "coarse"):
                base = a.split_name(group, "id")
                for col in ("truth", "record", "target"):
                    np.testing.assert_array_equal(samples[k][col], samples[base][col])
                if scheme == "repeat":
                    for method in ("unit", "ls", "ls_zero"):
                        np.testing.assert_allclose(
                            answers[method], refs[method][base], rtol=0, atol=5e-14
                        )
    return refs, samples


def summarize(samples, predictions, model, seed, saved=None):
    rows, detail = [], {}
    for k, s in samples.items():
        v = predictions[k].astype(float)
        require(
            v.shape in ((len(s["record"]), 1), s["truth"].shape) and np.isfinite(v).all(),
            "Wrong shape",
        )
        e = v[:, 0] - s["target"]
        state = v.shape[1] == 3
        detail[k + "_prediction"] = v
        detail[k + "_se"] = e**2
        if state:
            dist = np.linalg.norm(v - s["truth"], axis=1)
            detail[k + "_vector_se"] = dist**2
        paired = s["scheme"] in ("repeat", "fine", "coarse")
        if paired:
            base = predictions[a.split_name(s["group"], "id")]
            delta = v[:, 0] - base[:, 0]
            detail[k + "_delta"] = delta
        for j in (*np.unique(s["record"]), 0):
            mask = s["record"] == j if j else slice(None)
            row = dict(
                model=model,
                seed=seed,
                group=s["group"],
                scheme=s["scheme"],
                split=k,
                record=j,
                windows=len(e[mask]),
                rmse=rms(e[mask]),
                peak=np.max(abs(e[mask])),
                zero=rms(s["target"][mask]),
                vector=rms(dist[mask]) if state else "",
                consistency=rms(delta[mask]) if paired else "",
                extra_data=model.endswith("_full"),
            )
            if j == 0 and saved is not None:
                for m in ("rmse", "peak", "zero"):
                    np.testing.assert_allclose(
                        saved["metrics"][k][m], row[m], rtol=1e-13, atol=1e-15
                    )
            rows.append(row)
    return rows, detail


@torch.inference_mode()
def learned(task, seed, name, cfg, r, path, samples, save):
    net = build_model(task, cfg["models"][name], cfg["training"]["width"]).eval()
    physical = isinstance(net, Motion)
    if physical:
        net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    answers = {}
    with np.load(path / "predictions.npz") as pred:
        require(set(pred.files) == set(samples), "Missing panel")
        for k, s in samples.items():
            y = pred[k]
            require(not y[:, :-1].any(), "Unexpected unmasked output")
            if physical:
                v = torch.cat(
                    [
                        net.path(t)[:, -1]
                        for t in torch.from_numpy(s["input"]).split(cfg["eval_batch"])
                    ]
                ).numpy()
                np.testing.assert_array_equal(y[:, -1, 0], v[:, 0])
                if name != "linear":
                    require(np.max(np.linalg.norm(v, axis=1)) <= 1 + 1e-5, "Unexpected expansion")
                answers[k] = v
            else:
                answers[k] = y[:, -1]
    rows, arrays = summarize(samples, answers, name, seed, r)
    require(file_hash(path / "training.npy") == r["files"]["training.npy"], "Changed trace")
    log = np.load(path / "training.npy")
    losses = log["token_loss"]
    require(not losses[:, :, :-1].any() and np.all(log["phase"] == 4), "Unmasked training loss")
    arrays["training_mse"] = losses[:, :, -1].astype(float).mean(axis=1)
    save(f"{name}-{seed}", arrays)
    return rows, dict(
        model=name,
        seed=seed,
        trial=r["trial"],
        id_ok=r["id_ok"],
        attempt=r["attempt"],
        labels=losses.shape[0] * losses.shape[1],
        last_mse=arrays["training_mse"][-1],
        weights=r["files"]["weights.pt"],
        **{k: json.dumps(v.detach().tolist()) for k, v in net.named_parameters() if physical},
    )


def run(name, replay=False):
    configure()
    root = ROOT / "results/local" / name
    out = OUT / (name + "_scores")
    folder = root.with_name(out.name) / "raw"
    if not replay:
        folder.mkdir(parents=True)
    files = {}

    def save(stem, arrays):
        key = stem + ".npz"
        files["raw/" + key] = turn_scores.save(folder / key, arrays, replay)

    entry = index(OUT / name / "report")
    scores, models = [], []
    with a.installed():
        cfg, trials = orbit_scores.verified(root, entry)
        (task,) = cfg["tasks"]
        fitted, fits = calibrate(task, save)
        refs, samples = controls(task, fitted, save)
        for method, predictions in refs.items():
            rows, arrays = summarize(samples, predictions, method, 0)
            scores.extend(rows)
            save("reference-" + method, arrays)
        for seed in cfg["seeds"]:
            ids = trials[task, seed, next(iter(cfg["models"]))][0]["data"]
            expected = TASKS[task].batches(seed, cfg["eval_size"], ids["train"]["shape"][0])
            require(set(ids) == set(expected), "Incorrect splits")
            for k, tensors in open_bank(root, ids).items():
                for v, w in zip(tensors, expected[k], strict=True):
                    np.testing.assert_array_equal(v.numpy(), w.numpy(), strict=True)
                if k != "train":
                    np.testing.assert_array_equal(tensors[0].numpy(), samples[k]["input"])
            for m in cfg["models"]:
                r, path = trials[task, seed, m]
                require(r["data"] == ids and r["attempt"] == 1, "Mismatched observations")
                rows, info = learned(task, seed, m, cfg, r, path, samples, save)
                scores.extend(rows)
                models.append(info)
            print(seed, len(scores), flush=True)
    require(len(models) == entry["planned"], "Wrong number of fits")
    if not replay:
        out.mkdir()
    for filename, table in (
        ("scores.csv", scores),
        ("models.csv", models),
        ("fits.csv", fits),
        ("windows.csv", list(metadata(task))),
    ):
        path = out / filename
        if replay:
            with path.open() as f:
                for row, refrow in zip(table, csv.DictReader(f), strict=True):
                    require(
                        all(k == "fit_s" or str(row.get(k, "")) == v for k, v in refrow.items())
                        and row.keys() <= refrow.keys(),
                        "Changed table",
                    )
        else:
            write_csv(path, table)
        files[filename] = file_hash(path)
    sources = (
        Path(__file__),
        Path(ref.__file__),
        Path(orbit_scores.__file__),
        Path(turn_scores.__file__),
        ROOT / "notes/broad_reference.md",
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("broad_pilot", "broad_evaluation"))
    p.add_argument("--replay", action="store_true")
    run(**vars(p.parse_args()))
