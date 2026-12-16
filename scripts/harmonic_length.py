"""Choose observation maps at training length, then deploy on independent finer histories."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t

import curved
import feature
from harness import TASKS
from harness.plan import load_config
from harness.runner import initialize
from harness.storage import require
from scripts import feature_scores, harmonic_scores
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.feature_length import check, fields, read
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SOURCE = "harmonic_replication"
LAWS = ("local", "poly", "wave", "radial")
LENGTHS = (16, 256, 4096, 65536)
FREE = ("raw_table_feedback", "large_raw", "free_stein", "free_large", "free_cosine")
LINEAR = "linear_cosine"


def sample(law, seed, n, batch=32):
    rng = np.random.default_rng([29347, seed, LAWS.index(law), n])
    shape = n, batch
    ids = rng.integers(4, size=shape, dtype=np.int64).astype(np.int8)
    flips = rng.random(shape)
    sign = signals(flips, feature.RATE)
    a = np.asarray(feature.GAINS)[ids] / np.sqrt(n)
    z = rng.random((3, *shape)) if law in ("wave", "poly") else rng.normal(size=(2, *shape))
    if law in curved.BASE:
        if law == "poly":
            u, v, noise = z[0], 2 * z[1] - 1, z[2]
        else:
            u, v, noise = abs(z[0]), z[1], rng.random(shape)
            z = np.stack((*z, noise))
        prob = (1 + sign * np.tanh(a * curved.score(law, u, v))) / 2
        u = np.where(noise < prob, u, -u)
    else:
        u, v = feature.readings(law, sign, a, z)
    return dict(ids=ids, flips=flips, sign=sign, z=z, x=np.stack((u, v), axis=-1))


def select(validation):
    require(len(validation) == 10 and set(FREE) < validation.keys(), "Missing table")
    original = {m: float(r["id"]) for m, r in validation.items()}
    restricted = {m: v for m, v in original.items() if m not in FREE}
    corrected = {
        m: float(validation[m]["id_centered"]) if m in FREE else v for m, v in original.items()
    }
    require(np.isfinite([*original.values(), *corrected.values()]).all(), "Nonfinite ID score")
    first = min(original, key=original.get)
    last = min(corrected, key=corrected.get)
    return {
        "all": first,
        "constrained": min(restricted, key=restricted.get),
        "correct_selected": "correct_" + first if first in FREE else first,
        "correct_then_select": "correct_" + last if last in FREE else last,
    }


def panel(law, seed, cfg, scores, params):
    task = "feature_" + law
    nets, validation, offsets = {}, {}, {}
    for model, spec in cfg["models"].items():
        if spec["factory"] != "harmonic:model" or not spec["kwargs"].get("table", True):
            continue
        key = task, seed, model
        s, p = scores[key], params[key]
        require(s["trial"] == p["trial"] and s["attempt"] == p["attempt"] == "1", "Bad trial")
        net = initialize(TASKS[task], spec, cfg["training"]["width"], seed, "cpu")
        net.load_state_dict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in json.loads(p["weights"]).items()}
        )
        nets[model] = net.eval().double()
        require((net.base.rule == "linear") == (model == LINEAR), "Wrong update")
        validation[model] = s
        moments = feature_scores.moments(law, net, 64)
        for k, v in moments.items():
            np.testing.assert_allclose(float(s[k]), v, rtol=1e-10, atol=1e-10)
        if model in FREE:
            offsets[model] = (
                net.score.intercept.item() if hasattr(net.score, "intercept") else moments["mean"]
            )
    return nets, validation, offsets, select(validation)


@torch.no_grad()
def deploy(law, data, nets, offsets):
    ids, x = data["ids"], data["x"]
    n, batch = ids.shape
    amplitude = np.asarray(feature.GAINS)[ids] / np.sqrt(n)
    ll = curved.increment(law, x[..., 0], x[..., 1], amplitude)
    # Linear runs last and applies tanh only when read out.
    models = [m for m in nets if m != LINEAR] + list(FREE) + [LINEAR]
    labels = ["optimal", *models[:9], *("correct_" + m for m in FREE), LINEAR]
    require(len(nets) == 10 and set(offsets) == set(FREE), "Bad panel")
    coeff = np.stack(
        [nets[m].base.coefficients(torch.eye(4, dtype=torch.double)).numpy() for m in models], 1
    )
    amp = coeff[..., 0] / np.sqrt(n)
    decay = np.exp(-np.logaddexp(0, coeff[..., 1]) / n)
    require((decay < 1).all(), "Unresolved rate")
    decay = np.column_stack((np.full(4, np.exp(-feature.RATE / n)), decay))
    traces = np.empty((n, batch, len(nets)))
    for j, net in enumerate(nets.values()):
        traces[..., j] = fields(net, x)
    cols = [list(nets).index(m) for m in models]
    shift = np.array(
        [
            offsets[m] if k.startswith("correct_") else 0.0
            for k, m in zip(labels[1:], models, strict=True)
        ]
    )
    y = np.zeros((batch, len(labels)))
    for key, step, f in zip(ids, ll, traces, strict=True):
        y *= decay[key]
        np.arctanh(y[:, :-1], out=y[:, :-1])
        y[:, 0] += step
        y[:, 1:] += amp[key] * (f[:, cols] - shift)
        np.tanh(y[:, :-1], out=y[:, :-1])
    y[:, -1] = np.tanh(y[:, -1])
    require(np.isfinite(y).all(), "Invalid prediction")
    data.update(
        out=y, labels=np.array(labels), traces=traces, names=np.array(list(nets)), offsets=shift
    )
    return labels


def intervals(rows):
    pairs = [(m, "all") for m in ("constrained", "correct_selected", "correct_then_select")]
    pairs.append(("correct_then_select", "constrained"))
    pairs.extend(("correct_" + m, m) for m in FREE)
    pairs.extend(zip(("stein_table_feedback", "large_stein", "cosine"), FREE[2:], strict=True))
    pairs.extend(("cosine", m) for m in ("fixed_cosine", "large_stein", LINEAR))
    for law in LAWS:
        for n in LENGTHS:
            data = {
                (r["model"], r["seed"]): r["rmse"] for r in rows if r["law"] == law and r["n"] == n
            }
            seeds = sorted({s for _, s in data})
            require(len(data) == 320 and len(seeds) == 16, "Incomplete scores")
            for a, b in pairs:
                d = np.array([data[b, s] - data[a, s] for s in seeds])
                h = t.ppf(0.975, 15) * d.std(ddof=1) / 4
                yield dict(
                    law=law,
                    n=n,
                    candidate=a,
                    control=b,
                    benefit=d.mean(),
                    low=d.mean() - h,
                    high=d.mean() + h,
                )


def run():
    configure()
    parent = OUT / SOURCE
    info = index(parent / "report")
    require(
        info["complete"] == info["replayed"]
        and info["complete"] + info["failures_reproduced"] == info["planned"] == 1024
        and info["max_abs"] == 0,
        "Incomplete replay",
    )
    with curved.installed():
        cfg = load_config(ROOT / f"configs/{SOURCE}.json")
    require(cfg == json.loads((parent / "plan.json").read_text())["config"], "Different plan")
    require(cfg["tasks"] == ["feature_" + law for law in LAWS], "Changed order")
    scores, params = read(OUT / (SOURCE + "_scores"), info["id"])
    raw = ROOT / "results/local/harmonic_length/raw"
    raw.mkdir(parents=True)
    files, rows = {}, []
    for law in LAWS:
        for seed in cfg["seeds"]:
            with curved.installed(), patch.object(feature_scores, "grid", harmonic_scores.grid):
                nets, validation, offsets, choices = panel(law, seed, cfg, scores, params)
            for n in LENGTHS:
                data = sample(law, seed, n)
                labels = deploy(law, data, nets, offsets)
                if n == 16:
                    check(data, labels, nets)
                path = raw / f"{law}_{seed}_{n}.npz"
                with path.open("xb") as f:
                    np.savez(f, **data)
                files["raw/" + path.name] = file_hash(path)
                target, sign = data["out"][:, 0], data["sign"][-1]
                for model, name in ({m: m for m in labels} | choices).items():
                    original = name.removeprefix("correct_")
                    s = validation.get(original)
                    y = data["out"][:, labels.index(name)]
                    tags = (
                        {}
                        if s is None
                        else dict(
                            trial=s["trial"],
                            id_ok=s["id_ok"] == "True",
                            id=float(s["id"]),
                            deployed_id=float(s["id_centered"] if original != name else s["id"]),
                            quad_gap=float(s["quad_gap"]),
                            cpu_gap=s.get("id_cpu_gap", ""),
                            offset=offsets.get(original, 0.0),
                            null_mean=float(s["mean"]),
                            alignment=float(s["alignment"]),
                        )
                    )
                    rows.append(
                        dict(
                            law=law,
                            seed=seed,
                            n=n,
                            model=model,
                            selected=name,
                            **tags,
                            rmse=feature_scores.rmse(y, target),
                            power=np.mean(y * y),
                            signal=np.mean(y * sign),
                            sign_mse=np.mean((y - sign) ** 2),
                            zero=np.sqrt(np.mean(target**2)),
                        )
                    )
            print(law, seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(len(rows) == 5120 and len(summary) == 240 and len(files) == 256, "Missing outputs")
    out = OUT / "harmonic_length"
    out.mkdir()
    for name, records in (("scores", rows), ("intervals", summary)):
        path = out / (name + ".csv")
        write_csv(path, records)
        files[path.name] = file_hash(path)
    sources = (
        "notes/harmonic_length.md",
        "scripts/feature_length.py",
        "scripts/bridges.py",
        "scripts/harmonic_scores.py",
        "scripts/feature_scores.py",
        f"results/sweeps/{SOURCE}_scores/manifest.json",
        f"configs/{SOURCE}.json",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=info["id"],
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
