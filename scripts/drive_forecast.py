"""Forecast the last commands using voltages alone and seal predictions before scoring."""

import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.io import loadmat

from ced import RECORDS, SHA, TRAIN, encode, estimation, installed
from harness import build_model
from scripts.balancing import error
from scripts.drive_dense import FRACTIONS, classical, dense, neural
from scripts.drive_refs import design, physical, training_fit
from scripts.compare import write_csv
from scripts.resumed_study import load_resumed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

DEST = ROOT / "results/local/drive_forecast"
EVIDENCE = ROOT / "results/sweeps/drive_dev/replay.json"


def voltages():
    path = Path(os.environ["CED_ZIP"])
    if file_hash(path) != SHA:
        raise ValueError("Archive mismatch")
    rows = []
    with ZipFile(path) as z:
        for name, keys in [("DATAPRBS.MAT", RECORDS[:3]), ("DATAUNIF.MAT", RECORDS[3:])]:
            names = ["u" + k for k in keys]
            data = loadmat(z.open(name), variable_names=names)
            rows.extend(data[k][350:, 0] for k in names)
    x = np.stack(rows).astype(float)
    if x.shape != (5, 150):
        raise ValueError("Wrong forecast length")
    return x


def outputs(probes, magnitude):
    coarse = probes[:, 10:29, 2]
    return {
        "probes": probes,
        "coarse": np.abs(coarse) if magnitude else coarse,
        **{k: v[:, 10:] for k, v in dense(probes, magnitude).items()},
    }


def qualify(pred, y):
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid development prediction")
    loss = error(pred[:, TRAIN:] - y[:, TRAIN:])
    return dict(id_rmse=loss, qualified=bool(loss < 0.5 * error(y[:, TRAIN:])))


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load_resumed("drive_dev")
    replay = json.loads(EVIDENCE.read_text())
    if (
        previous
        or len(records) != 132
        or len(replay["records"]) != 132
        or any(
            "error" in r
            or r["max_abs"] != 0
            or r["flips"]
            or "check_error" in r
            or not r["checks"]
            or r["study"] != meta["identity"]
            for r in replay["records"]
        )
    ):
        raise ValueError("Need all unmodified fits and exact replay")
    raw = DEST / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    voltage = voltages()
    x = encode(torch.from_numpy(voltage))
    dev, y = estimation()
    y = y[:, :, 0].double().numpy()
    np.savez_compressed(raw / "inputs.npz", voltage=voltage, dev=dev.numpy(), y_dev=y)
    params, fits, history = training_fit()
    np.savez_compressed(raw / "fitting.npz", **history, **params)
    write_csv(DEST / "starts.csv", fits)
    rows = []
    for name, p in params.items():
        magnitude = name in ("physical", "rectified")

        def probes(u):
            return classical(name, p, u)

        val = probes(dev[:, :, 0].double().numpy() * 2)[..., 2]
        uid = f"reference-{name}"
        info = qualify(abs(val) if magnitude else val, y)
        rows.append(dict(model=name, seed=0, file=uid, **info))
        save = outputs(probes(voltage[:, ::5]), magnitude)
        if name == "physical":
            lags = design(voltage[:, ::5], 30)
            save["exact"] = abs(physical(lags, p, FRACTIONS))[:, 10:]
            np.testing.assert_allclose(
                abs(physical(lags, p, [1]))[:, 10:29, 0], save["coarse"], atol=1e-10
            )
        np.savez_compressed(raw / (uid + ".npz"), **save)
    cfg = meta["config"]
    verified = {r["key"]: r["record"] for r in replay["records"]}
    for key, rec in records.items():
        task, seed, m = key.split("/")
        folder = root / "trials" / key / f"attempt-{rec['attempt']:03}"
        if file_hash(folder / "record.json") != verified[key]:
            raise ValueError("Record mismatch")
        net = build_model(task, cfg["models"][m], cfg["training"]["width"]).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
        )
        pred = net(dev).numpy()
        with np.load(folder / "predictions.npz") as p:
            np.testing.assert_array_equal(pred, p["id"])
        info = qualify(pred[:, :, 0].astype(float), y)
        if info["qualified"] != rec["id_ok"]:
            raise ValueError("ID decision mismatch")
        uid = seed + "-" + m
        rows.append(dict(model=m, seed=int(seed), file=uid, **info))
        save = outputs(neural(net, x), net.readout != "linear")
        if any(not np.isfinite(v).all() for v in save.values()):
            raise ArithmeticError(f"Nonfinite measured forecast {key}")
        np.savez_compressed(raw / (uid + ".npz"), **save)
        print(key, flush=True)
    write_csv(DEST / "inventory.csv", rows)
    sources = [
        Path(__file__),
        ROOT / "scripts/drive_dense.py",
        ROOT / "scripts/drive_refs.py",
        ROOT / "scripts/balancing.py",
        ROOT / "scripts/resumed_study.py",
    ]
    write_json(
        DEST / "manifest.json",
        dict(
            study=meta["identity"],
            replay=file_hash(EVIDENCE),
            dataset=SHA,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(DEST)): file_hash(p) for p in DEST.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
