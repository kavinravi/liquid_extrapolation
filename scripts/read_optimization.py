"""Measure how gradient descent on short terminal labels changes long-time phase error."""

import numpy as np

from harness.storage import require
from phase import OMEGA, SLOPE
from scripts.compare import write_csv
from scripts.read_precision import TIMES, difference, release, values
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

STEPS = 32768
RATE = 0.25


def design(seeds, n=32, m=256):
    samples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        key = rng.integers(4)
        for start, initial in (("zero", np.zeros(4)), ("normal", rng.standard_normal(4))):
            for lam in (0.0, 0.25):
                samples.append(dict(seed=seed, key=key, start=start, initial=initial, lam=lam))
        x = values(rng, (n, 4))
        require(np.linalg.matrix_rank(x[:, 1:] - x[:, :1]) == 3, "Deficient design")
        s = rng.uniform(0.8, 1.9, n)
        y = release(x[:, key], s)[0].real
        test = values(rng, (m, 4))
        t = rng.uniform(0.8, 1.9, m)
        for row in samples[-4:]:
            row.update(x=x, s=s, target=y, test=test, test_s=t)
    return {k: np.stack([r[k] for r in samples]) for k in samples[0]}


def point(z, x, s, y, lam):
    a = np.exp(z - z.max(1, keepdims=True))
    p = a / a.sum(1, keepdims=True)
    w = (1 + lam) * p - lam / 4
    u = (x @ w[..., None])[..., 0]
    angle = s * (OMEGA + SLOPE * u**2)
    offset = 1 - np.cos(angle)
    error = u * offset - y
    d = error * (offset + 2 * SLOPE * s * u**2 * np.sin(angle))
    g = (1 + lam) * (d[:, None, :] @ x)[:, 0, :] / x.shape[1]
    grad = p * (g - (p * g).sum(1, keepdims=True))
    return p, w, error, grad


def fit(data, steps=STEPS):
    z = data["initial"].copy()
    lam = data["lam"][:, None]
    goal = np.eye(4)[data["key"]]
    ideal = (goal + lam / 4) / (1 + lam)
    tr = {
        name: np.empty((steps + 1, len(z), size))
        for name, size in (
            ("logit", 4),
            ("prob", 4),
            ("weight", 4),
            ("error", data["x"].shape[1]),
            ("gradient", 4),
        )
    }
    for k in range(steps + 1):
        p, w, e, h = point(z, data["x"], data["s"], data["target"], lam)
        for name, value in zip(tr, (z, p, w, e, h), strict=True):
            tr[name][k] = value
        z -= RATE * h
    tr["loss"] = np.einsum("sbi,sbi->sb", tr["error"], tr["error"]) / (2 * data["x"].shape[1])
    tr["potential"] = (np.exp(-tr["logit"]) * ideal).sum(-1)
    tr["distance"] = np.linalg.norm(tr["weight"] - goal, axis=-1)
    tr["sum_error"] = abs(tr["logit"].sum(-1) - data["initial"].sum(-1))
    tr["top"] = (tr["weight"] * goal).sum(-1) > np.where(
        goal.astype(bool), -np.inf, tr["weight"]
    ).max(-1)
    require(all(np.isfinite(a).all() for a in tr.values()), "Nonfinite fit")
    np.testing.assert_allclose(tr["weight"].sum(-1), 1, atol=1e-15, rtol=0)
    require(tr["sum_error"].max() < 1.0e-10, "Logit sum drift")
    return tr


def evaluate(data, tr, i):
    powers = np.r_[0, 2 ** np.arange(int(np.log2(len(tr["loss"]) - 1)) + 1)]
    key = data["key"][i]
    test, s = data["test"][i], data["test_s"][i]
    u = test[:, key]
    z, f, _ = release(u, s)
    arrays = dict(u=u, z=z, f=f, checkpoints=powers, times=TIMES[:15])
    first = np.flatnonzero(tr["top"][:, i])
    info = dict(
        seed=data["seed"][i],
        start=data["start"][i],
        lam=data["lam"][i],
        key=key,
        first_top=first[0] if len(first) else None,
        max_loss_rise=np.diff(tr["loss"][:, i]).max(),
        max_potential_rise=np.diff(tr["potential"][:, i]).max(),
        logit_drift=tr["sum_error"][:, i].max(),
    )
    scores = []
    for k in powers:
        w = tr["weight"][k, i]
        top = w.argmax()
        gap = w[key] - np.delete(w, key).max()
        row = dict(
            **info,
            steps=k,
            loss=tr["loss"][k, i],
            potential=tr["potential"][k, i],
            distance=tr["distance"][k, i],
            gap=gap,
        )
        for name, cmd in (("read", test @ w), ("argmax", test[:, top])):
            a, b, _ = release(cmd, s)
            err = difference(z, f, a, b)[:15]
            for label, values_ in dict(command=cmd, amplitude=a, frequency=b, mse=err).items():
                arrays[f"{k}_{name}_{label}"] = values_
            row[name + "_command"] = np.sqrt(np.mean((cmd - u) ** 2))
            if name == "argmax" and top == key:
                np.testing.assert_allclose(err, 0, rtol=0, atol=1e-14)
        for j, t in enumerate(TIMES[:15]):
            scores.append(
                dict(
                    **row,
                    time=int(t),
                    **{
                        name: np.sqrt(arrays[f"{k}_{name}_mse"][j].mean())
                        for name in ("read", "argmax")
                    },
                )
            )
    return scores, arrays


def run():
    raw = ROOT / "results/local/read_optimization/raw"
    raw.mkdir(parents=True)
    files = {}

    def dump(name, arrays):
        path = raw / (name + ".npz")
        with path.open("xb") as h:
            np.savez(h, **arrays)
        files["raw/" + path.name] = file_hash(path)

    data = design(range(16701, 16717))
    dump("data", data)
    tr = fit(data)
    print(
        "largest step increases",
        *[np.diff(tr[k], axis=0).max() for k in ("loss", "potential")],
        flush=True,
    )
    rows = []
    for i in range(len(data["key"])):
        scores, arrays = evaluate(data, tr, i)
        dump(str(i), dict(index=i, **arrays, **{k: a[:, i] for k, a in tr.items()}))
        rows.extend(scores)
    require(len(rows) == 16 * 4 * 17 * 15, "Wrong grid")
    dest = OUT / "read_optimization"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "notes/read_optimization_test.md",
            "scripts/read_optimization.py",
            "scripts/read_precision.py",
            "scripts/phase_modes.py",
            "phase/__init__.py",
        )
    }
    write_json(dest / "manifest.json", dict(sources=sources, files=files))
    print(len(rows), "scores, raw bytes", sum(f.stat().st_size for f in raw.iterdir()))


if __name__ == "__main__":
    run()
