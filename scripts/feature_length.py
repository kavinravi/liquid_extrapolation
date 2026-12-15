"""Recompute the learned score tables at finer grids, with and without centering."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from feature import GAINS, LAWS, RATE, Learned, increment, readings
from harness.storage import require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.feature_scores import moments
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

KINDS = ("raw", "rotated", "stein")
SIZES = (256, 4096, 65536)
LENGTHS = tuple(4**i for i in range(2, 9))


def sample(law, seed, n, batch=32):
    rng = np.random.default_rng([27787, seed, LAWS.index(law), n])
    shape = n, batch
    ids = rng.integers(4, size=shape, dtype=np.int64)
    uniform = rng.random(shape)
    sign = signals(uniform, RATE)
    z = rng.random((3, *shape)) if law == "wave" else rng.normal(size=(2, *shape))
    a = np.asarray(GAINS)[ids] / np.sqrt(n)
    u, v = readings(law, sign, a, z)
    return dict(ids=ids.astype(np.int8), flips=uniform, sign=sign, z=z, x=np.stack((u, v), -1))


@torch.no_grad()
def fields(net, x):
    data = torch.from_numpy(x.reshape(-1, 2))
    return torch.cat([net.score(v) for v in data.split(32768)]).numpy().reshape(x.shape[:-1])


def rebuild(weights, kind, law):
    net = Learned(32, "feedback", kind, law == "wave", True)
    data = {k: torch.tensor(v, dtype=torch.float32) for k, v in json.loads(weights).items()}
    net.load_state_dict(data, strict=True)
    return net.eval().double()


def calibration(law, seed, net):
    rng = np.random.default_rng([27791, seed, LAWS.index(law)])
    shape = max(SIZES), 2
    x = rng.uniform(-1, 1, shape) if law == "wave" else rng.normal(size=shape)
    y = fields(net, x)
    return dict(x=x, y=y, means=np.array([y[:n].mean() for n in SIZES]))


def infer(data, nets, stats, means):
    x, ids = data["x"], data["ids"]
    n, batch = ids.shape
    a = np.asarray(GAINS)[ids] / np.sqrt(n)
    law = stats["law"]
    u, v = x[..., 0], x[..., 1]
    inc = increment(law, u, v, a)
    base = a * ((u * u + v * v) / 2 - 1) if law == "radial" else inc
    headings = ["optimal", "leading"]
    offsets = [0.0, 0.0]
    align = [1.0, 1.0]
    gains = [np.zeros(4), np.zeros(4)]
    rates = [np.full(4, RATE), np.full(4, RATE)]
    bias = [0.0, 0.0]
    values = []
    labels = []
    for kind, net in nets.items():
        p = stats[kind]
        g = np.array([p[f"gain_{i}"] for i in range(4)])
        rate = np.array([p[f"rate_{i}"] for i in range(4)])
        value = fields(net, x)
        data["score_" + kind] = value
        options = [(kind, 0.0)]
        if kind == "raw":
            options.append(("population", p["mean"]))
            options.extend((f"estimated_{m}", mu) for m, mu in zip(SIZES, means, strict=True))
        for label, mu in options:
            headings.append(label)
            offsets.append(mu)
            gains.append(g)
            rates.append(rate)
            bias.append((p["mean"] - mu) * g.mean())
            align.append(p["correlation"])
            labels.append(kind)
        values.append(value)
    coeff = np.stack(gains, 1) / np.sqrt(n)
    decay = np.exp(-np.stack(rates, 1) / n)
    require((decay < 1).all(), "Rate indistinguishable from zero")
    state = np.zeros((batch, len(headings)))
    shift = np.array(offsets[2:])
    score = np.stack(values, axis=-1)
    cols = [KINDS.index(k) for k in labels]
    for j in range(n):
        key = ids[j]
        state = np.arctanh(state * decay[key])
        state[:, 0] += inc[j]
        state[:, 1] += base[j]
        state[:, 2:] += coeff[key, 2:] * (score[j][:, cols] - shift)
        np.tanh(state, out=state)
    require(np.isfinite(state).all(), "Nonfinite answer")
    data["out"] = state
    data["offsets"] = np.array(offsets)
    data["bias"] = np.array(bias)
    return headings, labels, align


@torch.no_grad()
def check(data, headings, nets):
    n, batch = data["ids"].shape
    x = np.zeros((n, batch, 7))
    x[..., :4] = np.eye(4)[data["ids"]]
    x[..., 4:6] = data["x"]
    x[..., 6] = 1 / n
    for kind, net in nets.items():
        y = net(torch.from_numpy(x.transpose(1, 0, 2)))[:, -1, 0].numpy()
        np.testing.assert_allclose(
            y, data["out"][:, headings.index(kind)], atol=1.0e-12, rtol=1.0e-12
        )


def intervals(rows):
    for law in LAWS:
        for n in LENGTHS:
            group = [r for r in rows if r["law"] == law and r["n"] == n]
            arms = list(dict.fromkeys(r["model"] for r in group))
            pairs = [("population", arm) for arm in arms if arm != "population"] + [
                ("stein", "raw")
            ]
            for candidate, control in pairs:
                a, b = [
                    {r["seed"]: r for r in group if r["model"] == arm}
                    for arm in (candidate, control)
                ]
                require(len(a) == 16 and a.keys() == b.keys(), "Bad pairing")
                delta = np.array([b[s]["rmse"] - a[s]["rmse"] for s in a])
                h = t.ppf(0.975, 15) * delta.std(ddof=1) / 4
                yield dict(
                    law=law,
                    n=n,
                    candidate=candidate,
                    control=control,
                    benefit=delta.mean(),
                    low=delta.mean() - h,
                    high=delta.mean() + h,
                    ids=sum(a[s]["id_ok"] and b[s]["id_ok"] for s in a),
                )


def read(folder, identity):
    note = json.loads((folder / "manifest.json").read_text())
    require(note["study"] == identity, "Different fitting study")
    for name in ("scores.csv", "parameters.csv"):
        path = folder / name
        require(file_hash(path) == note["files"][name], "Digest mismatch")
        with path.open() as f:
            data = {}
            for r in csv.DictReader(f):
                key = r["task"], int(r["seed"]), r["model"]
                require(key not in data, "Duplicate fit")
                data[key] = r
        yield data


def panel(law, seed, scores, params):
    models, identities, stats = {}, {}, {"law": law}
    for kind in KINDS:
        key = "feature_" + law, seed, kind + "_table_feedback"
        r, p = scores[key], params[key]
        require(
            r["trial"] == p["trial"] and r["attempt"] == p["attempt"] == "1", "Different signatures"
        )
        net = rebuild(p["weights"], kind, law)
        stats[kind] = moments(law, net, 64)
        for k, v in stats[kind].items():
            np.testing.assert_allclose(v, float(r[k]), atol=1.0e-10, rtol=1.0e-10)
        models[kind] = net
        identities[kind] = dict(trial=r["trial"], id_ok=r["id_ok"] == "True")
    return models, identities, stats


def run():
    configure()
    folder = OUT / "feature_replication"
    info = index(folder / "report")
    require(
        info["complete"] == info["replayed"] == info["planned"] == 1280 and info["max_abs"] == 0,
        "Incomplete replay",
    )
    cfg = json.loads((folder / "plan.json").read_text())["config"]
    inputs = OUT / "feature_replication_scores"
    scores, params = read(inputs, info["id"])
    raw = ROOT / "results/local/feature_length/raw"
    raw.mkdir(parents=True)
    files, rows = {}, []

    def save(tag, data):
        path = raw / (tag + ".npz")
        with path.open("xb") as f:
            np.savez(f, **data)
        files["raw/" + path.name] = file_hash(path)

    for law in LAWS:
        for seed in cfg["seeds"]:
            nets, tags, stats = panel(law, seed, scores, params)
            cal = calibration(law, seed, nets["raw"])
            save(f"{law}_{seed}_cal", cal)
            for n in LENGTHS:
                data = sample(law, seed, n)
                headings, labels, align = infer(data, nets, stats, cal["means"])
                if n <= 64:
                    check(data, headings, nets)
                save(f"{law}_{seed}_{n}", data)
                target = data["out"][:, 0]
                sign = data["sign"][-1]
                for j, label in enumerate(headings):
                    tag = tags[labels[j - 2]] if j >= 2 else dict(trial="", id_ok=True)
                    value = data["out"][:, j]
                    rows.append(
                        dict(
                            law=law,
                            seed=seed,
                            n=n,
                            model=label,
                            **tag,
                            offset=data["offsets"][j],
                            bias=data["bias"][j],
                            drift=data["bias"][j] * np.sqrt(n),
                            correlation=align[j],
                            power=np.mean(value**2),
                            rmse=np.sqrt(np.mean((value - target) ** 2)),
                            sign_mse=np.mean((value - sign) ** 2),
                            signal=np.mean(value * sign),
                            zero=np.sqrt(np.mean(target**2)),
                        )
                    )
            print(law, seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(len(rows) == 4032 and len(summary) == 252 and len(files) == 512, "Incomplete outputs")
    dest = OUT / "feature_length"
    dest.mkdir()
    for name, table in (("scores", rows), ("intervals", summary)):
        path = dest / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "notes/feature_length.md",
        "scripts/feature_scores.py",
        "scripts/bridges.py",
        "results/sweeps/feature_replication_scores/manifest.json",
    )
    write_json(
        dest / "manifest.json",
        dict(
            study=info["id"],
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
