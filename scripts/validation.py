"""Open the separate multisine and growing-amplitude circuit records after freezing all fits."""

import argparse
import json
import lzma
import os
import zipfile
from pathlib import Path

import numpy as np
import torch

from extension import measured
from extension.run import predict
from scripts.study_audit import verify_sources
from src.pilot import ROOT
from study.run import configure, file_hash, groups, put_data, utc, write_json
from supplement import circuit


def split(record, length):
    if record.shape != (32768, 2) or not np.isfinite(record).all():
        raise ValueError("Unexpected validation data")
    x, y = torch.from_numpy(record[512:length]).reshape(-1, measured.WINDOW, 2).split(1, -1)
    return torch.cat((x / measured.SCALE, torch.full_like(x, measured.STEP)), -1), y.contiguous()


def read_validation(filename):
    training = measured.load_arrays(filename)[:3, :16, 512:, 0].reshape(48, -1)
    out = {}
    with zipfile.ZipFile(filename) as z:
        for i, name in enumerate((*measured.NAMES, "arrow"), 1):
            arrow = name == "arrow"
            path = "ParWHFiles/ParWHData_Validation" + ("Arrow" if arrow else f"_Level{i}") + ".csv"
            with z.open(path) as f:
                data = np.loadtxt(
                    f,
                    delimiter=",",
                    skiprows=1,
                    usecols=(2, 3) if arrow else (3, 4),
                    dtype=np.float32,
                )
            out[name] = split(data, 32768 if arrow else 16384)

    def normalized(x):
        y = x.double()
        y -= y.mean(1, keepdim=True)
        return y / y.norm(dim=1, keepdim=True)

    held = torch.stack([x[..., 0].reshape(-1)[: training.shape[1]] for x, _ in out.values()])
    correlation = float((normalized(training) @ normalized(held).T).abs().max())
    if not correlation < 0.99:
        raise ValueError("Potential duplicate validation phase")
    return out, correlation


def scores(replay, bank):
    result = {}
    for key, (_, y) in bank.items():
        target = y[:, measured.WARM :].double().numpy()
        out = replay[key]
        assert out.shape == target.shape and np.isfinite(out).all()
        square = (out.astype(np.float64) - target) ** 2
        rms = np.sqrt(square.mean())
        zero = np.sqrt((target**2).mean())
        result[key] = dict(
            rmse=float(rms),
            zero=float(zero),
            relative=float(rms / zero),
            peak=float(np.abs(out).max()),
        )
    return result


def refits(base):
    sources, jobs, by_seed = {}, {}, {}
    for study in ("measured", "circuit"):
        path = base / (study + ".json.xz")
        ledger = json.loads(lzma.decompress(path.read_bytes()))
        sources[study] = file_hash(path)
        cfg = ROOT / "configs" / (study + ".json")
        verify_sources(ledger["hashes"], cfg)
        expected = {
            (k, a): c for _, k, c, arms in groups(json.loads(cfg.read_text())) for a in arms
        }
        for r in ledger["runs"]:
            assert r["config"] == expected.pop((r["key"], r["arm"]))
            seed = r["config"]["seed"]
            assert by_seed.setdefault(seed, r["data"]) == r["data"]
            source = base / "runs" / study / r["key"] / r["arm"] / "weights.pt"
            assert file_hash(source) == r["files"]["weights.pt"]
            jobs[r["arm"], seed] = (r, source)
        assert not expected
    assert len(jobs) == 128 and len(by_seed) == 8
    return sources, jobs


def run(base):
    sources, jobs = refits(base)
    out = base / "validation"
    out.mkdir(exist_ok=False)
    bank, correlation = read_validation(os.environ["PARWH_ZIP"])
    report = dict(
        start=utc(),
        sources=sources,
        dataset=measured.SHA,
        inputs=put_data(out, bank),
        hashes={
            p: file_hash(ROOT / p)
            for p in (
                "scripts/validation.py",
                "notes/circuit.md",
                "extension/measured.py",
                "supplement/circuit.py",
                "extension/run.py",
            )
        },
        train_max_correlation=correlation,
        models=[],
        references={},
    )
    a = measured.load_arrays(os.environ["PARWH_ZIP"])
    baseline = {}
    for degree in (1, 3):
        w = measured.reference_fit(a, degree)
        key = f"degree_{degree}"
        tail = {}
        baseline[key + "_weights"] = w.numpy()
        for name, batch in bank.items():
            x, _ = measured.regressors(batch)
            tail[name] = (measured.features(x, degree) @ w).reshape(-1, measured.WARM, 1).numpy()
            baseline[key + "_" + name] = tail[name]
        report["references"][key] = scores(tail, bank)
    np.savez(out / "fir.npz", **baseline)
    report["fir"] = file_hash(out / "fir.npz")
    for (arm, seed), (r, src) in sorted(jobs.items()):
        net = circuit.model(arm, r["config"])
        net.load_state_dict(torch.load(src, weights_only=True, map_location="cpu"))
        forecasts = predict(net, bank, "cpu")
        target = out / f"{arm}_{seed}.npz"
        np.savez(target, **forecasts)
        with np.load(target, allow_pickle=False) as f:
            assert set(f.files) == set(bank)
            tail = {k: v[:, measured.WARM :] for k, v in f.items()}
            metrics = scores(tail, bank)
        report["models"].append(
            dict(
                arm=arm,
                seed=seed,
                weights=r["files"]["weights.pt"],
                metrics=metrics,
                raw=target.name,
                sha256=file_hash(target),
            )
        )
        print(utc(), arm, seed, flush=True)
    report["end"] = utc()
    write_json(out / "validation.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    configure()
    run(parser.parse_args().base)
