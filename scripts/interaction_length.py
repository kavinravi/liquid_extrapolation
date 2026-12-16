"""Measure rank cost and posterior error of fixed learned maps through 65,536 readings."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t

from feature import GAINS, RATE
from harness import TASKS
from harness.plan import load_config
from harness.runner import initialize
from harness.storage import require
from interactions import LAWS, installed, score
from scripts import feature_scores, interaction_scores
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.feature_length import check, fields, read
from scripts.harmonic_length import LENGTHS
from scripts.rank_test import mid
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SOURCE = "interaction_replication"
MODELS = ("oracle", "cosine", "series3", "series8", "series16", "full8", "linear8")
MIX = {"equal": np.full(4, 0.25), "balanced": np.array([16, 21, 20, 7]) / 64}
SEGMENTS = (0, 1, 4, 16)


def sample(law, seed, n, mix, batch=32):
    rng = np.random.default_rng([31201, seed, LAWS.index(law), n])
    shape = n, batch
    key = rng.random(shape)
    ids = np.searchsorted(MIX[mix].cumsum(), key, side="right").astype(np.int8)
    flips = rng.random(shape)
    sign = signals(flips, RATE)
    z = rng.random((3, *shape))
    u, v, toss = 2 * z[0] - 1, z[1], z[2]
    a = np.asarray(GAINS)[ids] / np.sqrt(n)
    v = np.where(toss < (1 + sign * np.tanh(a * score(law, u, v))) / 2, v, -v)
    x = np.stack((u, v), -1)
    return dict(key=key, ids=ids, flips=flips, sign=sign, z=z, x=x, shift=rng.normal(size=x.shape))


def ranking(x, shift, segments):
    n = len(x)
    m = n // segments
    require(n % segments == 0 and 0 < m <= 65536, "Invalid rank width")
    source = x.transpose(1, 2, 0).reshape(-1, m)
    eta = shift[::m].transpose(1, 2, 0).reshape(-1, 1)
    y = np.tanh(np.arctanh(source) + eta)
    order = np.argsort(y, axis=1)
    require((np.diff(np.take_along_axis(y, order, 1), axis=1) > 0).all(), "Tied readings")
    np.testing.assert_array_equal(order, np.argsort(source, axis=1))
    rank = np.empty(y.shape, dtype=np.uint16)
    np.put_along_axis(rank, order, np.arange(m)[None, :], axis=1)
    return rank.reshape(x.shape[1], 2, n).transpose(2, 0, 1)


def panel(law, seed, cfg, scores, params):
    task = "feature_" + law
    nets, tags = {}, {"oracle": dict(trial="", id_ok=True)}
    with installed(), patch.object(feature_scores, "grid", interaction_scores.grid):
        for name in MODELS[1:]:
            key = task, seed, name
            s, p = scores[key], params[key]
            require(s["trial"] == p["trial"] and s["attempt"] == p["attempt"] == "1", "Bad trial")
            net = initialize(
                TASKS[task], cfg["models"][name], cfg["training"]["width"], seed, "cpu"
            )
            net.load_state_dict(
                {
                    k: torch.tensor(v, dtype=torch.float32)
                    for k, v in json.loads(p["weights"]).items()
                }
            )
            nets[name] = net.eval().double()
            require(
                net.base.rule == ("linear" if name == "linear8" else "feedback"), "Wrong update"
            )
            for k, v in feature_scores.moments(law, net, 64).items():
                np.testing.assert_allclose(v, float(s[k]), atol=1e-10, rtol=1e-10)
            tags[name] = dict(trial=s["trial"], id_ok=s["id_ok"] == "True")
    return nets, tags


@torch.no_grad()
def deploy(law, data, nets):
    ids = data["ids"]
    n, batch = ids.shape
    require(tuple(nets) == MODELS[1:], "Wrong order")
    table = np.stack(
        [net.base.coefficients(torch.eye(4, dtype=torch.double)).numpy() for net in nets.values()],
        1,
    )
    gain = np.column_stack((GAINS, table[..., 0])) / np.sqrt(n)
    rate = np.column_stack((np.full(4, RATE), np.logaddexp(0, table[..., 1])))
    decay = np.exp(-rate / n)
    require((decay < 1).all(), "Unresolved rate")
    data["models"] = np.array(MODELS)
    for j in SEGMENTS:
        x = data["x"]
        if j:
            data[f"rank{j}"] = ranking(x, data["shift"], j)
            x = mid(data[f"rank{j}"], n // j)
        values = np.empty((n, batch, len(MODELS)))
        values[..., 0] = score(law, x[..., 0], x[..., 1])
        for i, net in enumerate(nets.values(), start=1):
            values[..., i] = fields(net, x)
        state = np.zeros((batch, len(MODELS)))
        # The last column is an unbounded linear memory with a final tanh.
        for key, f in zip(ids, values, strict=True):
            state *= decay[key]
            np.arctanh(state[:, :-1], out=state[:, :-1])
            state += gain[key] * f
            np.tanh(state[:, :-1], out=state[:, :-1])
        state[:, -1] = np.tanh(state[:, -1])
        require(np.isfinite(state).all(), "Invalid prediction")
        data[f"out{j}"] = state
        if n == 16:
            check(dict(x=x, ids=ids, out=state), MODELS, nets)


def records(data, tags, **label):
    target, sign = data["out0"][:, 0], data["sign"][-1]
    for j in SEGMENTS:
        for i, model in enumerate(MODELS):
            y = data[f"out{j}"][:, i]
            yield dict(
                **label,
                segments=j,
                model=model,
                **tags[model],
                rmse=feature_scores.rmse(y, target),
                change=np.mean((y - data["out0"][:, i]) ** 2),
                power=np.mean(y**2),
                sign_mse=np.mean((y - sign) ** 2),
                zero_mse=np.mean(target**2),
            )


def intervals(rows, seeds):
    table = {
        (r["law"], r["mix"], r["n"], r["segments"], r["model"], r["seed"]): r["rmse"] for r in rows
    }
    require(len(table) == len(rows) and len(set(seeds)) == len(seeds) == 16, "Bad pairing")
    for law, mix, n, j, m in sorted({k[:-1] for k in table}):
        controls = []
        if j:
            controls.append((mix, 0, m))
        if m != "series8":
            controls.append((mix, j, "series8"))
        if mix == "balanced":
            controls.append(("equal", j, m))
        for alt, k, model in controls:
            delta = np.array(
                [table[law, alt, n, k, model, s] - table[law, mix, n, j, m, s] for s in seeds]
            )
            h = t.ppf(0.975, 15) * delta.std(ddof=1) / 4
            yield dict(
                law=law,
                n=n,
                mix=mix,
                segments=j,
                model=m,
                other_mix=alt,
                other_segments=k,
                control=model,
                benefit=delta.mean(),
                low=delta.mean() - h,
                high=delta.mean() + h,
            )


def run():
    configure()
    folder = OUT / SOURCE
    info = index(folder / "report")
    require(
        info["complete"] == info["replayed"] == info["planned"] == 768 and info["max_abs"] == 0,
        "Incomplete replay",
    )
    with installed():
        cfg = load_config(ROOT / f"configs/{SOURCE}.json")
    require(cfg == json.loads((folder / "plan.json").read_text())["config"], "Different plan")
    require(cfg["tasks"] == ["feature_" + law for law in LAWS], "Changed order")
    scores, params = read(OUT / (SOURCE + "_scores"), info["id"])
    raw = ROOT / "results/local/interaction_length/raw"
    raw.mkdir(parents=True)
    files, rows = {}, []
    for law in LAWS:
        for seed in cfg["seeds"]:
            nets, tags = panel(law, seed, cfg, scores, params)
            for mix in MIX if law == "single" else ("equal",):
                for n in LENGTHS:
                    data = sample(law, seed, n, mix)
                    deploy(law, data, nets)
                    path = raw / f"{law}_{mix}_{seed}_{n}.npz"
                    with path.open("xb") as f:
                        np.savez(f, **data)
                    files["raw/" + path.name] = file_hash(path)
                    rows.extend(records(data, tags, law=law, seed=seed, n=n, mix=mix))
                    del data
            print(law, seed, len(rows), flush=True)
    summary = list(intervals(rows, cfg["seeds"]))
    require(len(rows) == 8960 and len(summary) == 1012 and len(files) == 320, "Incomplete panel")
    out = OUT / "interaction_length"
    out.mkdir()
    for name, table in (("scores", rows), ("intervals", summary)):
        path = out / (name + ".csv")
        write_csv(path, table)
        files[path.name] = file_hash(path)
    sources = (
        "notes/interaction_length.md",
        "interactions/__init__.py",
        "scripts/interaction_scores.py",
        "scripts/feature_scores.py",
        "scripts/feature_length.py",
        "scripts/harmonic_length.py",
        "scripts/rank_test.py",
        "scripts/bridges.py",
        f"configs/{SOURCE}.json",
        f"results/sweeps/{SOURCE}_scores/manifest.json",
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
