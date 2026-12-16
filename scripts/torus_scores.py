"""Check the simulator independently and qualify transfer against fitted constant drift."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import orbits
import torus
from harness.plan import source_hashes
from harness.storage import open_bank, read_manifest, read_record, require
from scripts.compare import write_csv
from scripts.exposure_contrasts import rows
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def reference(z, t, law):
    family, c, d, phase, w = law

    def rhs(_, flat):
        points = flat.reshape(-1, 2)
        x, y = points.T
        a, b = 2 * np.pi * x, 2 * np.pi * y
        p, q = (2 * np.pi * phase).T
        dx, dy = np.full_like(x, c), np.full_like(y, d)
        if family == "shear":
            for i, r in enumerate((0.18, 0.115, 0.08, 0.055)):
                dy += r * w[i] * np.sin((i + 1) * a + p[i])
        elif family == "cells":
            for i, r in enumerate((0.26, 0.13)):
                plus = np.sin((i + 1) * (a + b) + p[i] + q[i])
                minus = np.sin((i + 1) * (a - b) + p[i] - q[i])
                dx += 0.5 * r * w[i] * (plus + minus)
                dy += 0.5 * r * w[i] * (minus - plus)
        elif family == "coupled":
            u = np.exp(1j * (a + p[0]))
            v = np.exp(1j * (b + q[0]))
            dx += 0.13 * w[0] * v.real + 0.09 * w[1] * (u * u * v.conj() * np.exp(1j * p[1])).imag
            dy += 0.17 * w[2] * u.imag + 0.10 * w[3] * (u * v * v * np.exp(1j * q[1])).real
        elif family == "vortices":
            for i, (weight, width) in enumerate(((0.64, 3.0), (-0.52, 5.0))):
                X, Y = a + p[i], b + q[i]
                kernel = (
                    weight * w[i] * np.exp(-2 * width * (np.sin(X / 2) ** 2 + np.sin(Y / 2) ** 2))
                )
                dx -= np.sin(Y) * kernel
                dy += np.sin(X) * kernel
        else:
            raise ValueError(family)
        return np.column_stack((t * dx, t * dy)).ravel()

    sol = solve_ivp(
        rhs, (0.0, 1.0), z.ravel(), method="DOP853", atol=1e-14, rtol=5e-13, t_eval=[1.0]
    )
    require(sol.success, sol.message)
    return sol.y[:, -1].reshape(-1, 2) - z - np.column_stack((t, t * 0.0))


def measurements(bank, law, seed):
    results = {}
    for i, k in enumerate(orbits.SPLITS):
        x, y = (v.numpy().reshape(-1, v.shape[-1]).astype(float) for v in bank[k])
        dt = x[:, -1]
        labels = y[:, :2] / orbits.SCALE
        if k == "train":
            drift = (dt @ labels) / (dt @ dt)
            results.update(dx=drift[0], dy=drift[1])
        else:
            results[k] = np.sqrt(np.mean((labels - dt[:, None] * drift) ** 2))
        idx = np.random.default_rng([46019, seed, i]).choice(
            len(x), size=min(64, len(x)), replace=False
        )
        truth = reference(x[idx, :2], dt[idx], law)
        results[k + "_max"] = np.max(abs(labels[idx] - truth))
        require(results[k + "_max"] < 2e-7, "Displacement error on a saved example")
    return results


def run(name):
    configure()
    root = ROOT / "results/local" / name
    out = OUT / (name + "_scores")
    report = OUT / name / "report"
    idx = index(report)
    meta = read_manifest(root)
    cfg = meta["config"]
    require(
        meta["identity"] == idx["id"]
        and source_hashes(cfg) == meta["sources"]
        and idx["planned"] == idx["complete"] == idx["replayed"]
        and idx["max_abs"] == 0,
        "Expected verified panel",
    )
    systems, scores = [], []
    trials = dict(rows(report / "trials.csv"))
    for key, r in rows(report / "metrics.csv"):
        if r["metric"] == "rmse":
            require(r["split"] not in trials[key], "Duplicate endpoint")
            trials[key][r["split"]] = float(r["value"])
    for task in cfg["tasks"]:
        _, family, drift = task.split("_")
        for seed in cfg["seeds"]:
            law = torus.system(seed, family, drift)
            _, c, d, phase, w = law
            tag = dict(task=task, family=family, drift=drift, seed=seed)
            ids = None
            for arm in cfg["models"]:
                row = trials[task, arm, seed]
                path = (
                    root / "trials" / task / str(seed) / arm / f"attempt-{int(row['attempt']):03d}"
                )
                r = read_record(path / "record.json")
                require(
                    r["trial"] == row["trial"]
                    and r["study"] == idx["id"]
                    and r["primary"] == row["short"],
                    "Wrong trial",
                )
                if ids is None:
                    ids = r["data"]
                    fit = measurements(open_bank(root, ids), law, seed)
                    systems.append(
                        tag
                        | dict(
                            c=c,
                            d=d,
                            phase=json.dumps(phase.tolist()),
                            amplitudes=json.dumps(w.tolist()),
                            **fit,
                            **{"data_" + k: v["key"] for k, v in ids.items()},
                        )
                    )
                require(ids == r["data"], "Different training banks")
                scores.append(
                    tag
                    | dict(
                        model=arm,
                        trial=row["trial"],
                        attempt=row["attempt"],
                        id_ok=row["id_ok"],
                        drift_ok=row["id"] < fit["id"],
                        **{k: row[k] for k in orbits.SPLITS[1:]},
                        **{"constant_" + k: fit[k] for k in orbits.SPLITS[1:]},
                    )
                )
            print(task, seed, max(v for k, v in fit.items() if k.endswith("_max")), flush=True)
    out.mkdir()
    tables = {"systems.csv": systems, "scores.csv": scores}
    for fn, table in tables.items():
        write_csv(out / fn, table)
    write_json(
        out / "manifest.json",
        dict(
            study=idx["id"],
            replay=file_hash(report.parent / "replay.json"),
            sources={str(Path(__file__).relative_to(ROOT)): file_hash(Path(__file__))},
            files={k: file_hash(out / k) for k in tables},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("torus_pilot", "torus_replication"))
    run(**vars(parser.parse_args()))
