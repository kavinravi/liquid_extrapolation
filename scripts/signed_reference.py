"""Sign-only statistical fits to the exact short-record banks in the signed replication."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import legvander

from harness import TASKS
from harness.evaluation import score
from harness.plan import load_config, manifest
from harness.storage import require
from scripts.action_census import data_key
from scripts.compare import write_csv
from scripts.feature_scores import measure
from scripts.signed_scores import grid
from scripts.sweep_summary import OUT
from signed import G, H0, SYSTEMS, generate, installed
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SOURCE = "signed_replication"
METHODS = ("joint", "half", "corrected", "plugin", "local_half", "weighted")


def basis(x):
    u, v = x.T
    a = legvander(u, 8) * np.sqrt(np.arange(1, 18, 2))
    b = legvander(v, 7)[:, 1::2] * np.sqrt(np.arange(3, 16, 4))
    return (a[:, :, None] * b[:, None, :]).reshape(-1, 36)


def groups(train):
    x, signs = (v.numpy().astype(float) for v in train)
    h = x[..., -1]
    require(np.all(h == h[:, :1]), "Expected a single clock per history")
    levels, counts = np.unique(h[:, 0], return_counts=True)
    require(
        len(levels) == 2 and levels[0] == H0 and counts[0] == counts[1],
        "Expected two balanced training clocks",
    )
    require(np.all(abs(x[..., 0]) == 1) and np.all(abs(signs) == 1), "Bad polarity or label")
    y = signs[..., 0] * x[..., 0]
    flips = np.mean(np.diff(signs[h[:, 0] == H0], axis=1) != 0)
    rate = -np.log1p(-2 * np.clip(flips, 0, -np.expm1(-8 * H0) / 2)) / H0
    data = [(x[h == v, 4:6], y[h == v]) for v in levels]
    return data, np.log(levels[1] / H0), rate


def likelihood(blocks, span, fixed=False):
    """Fisher scoring in the 36 shape coefficients and optionally the common exponent."""
    p = 0.5
    width = blocks[0][0].shape[1]
    w = np.zeros(width)
    history = []
    count = sum(len(y) for _, y in blocks)
    for step in range(24):
        learn = not fixed and step > 0
        grad = np.zeros(width + int(learn))
        info = np.zeros((len(grad), len(grad)))
        loss = 0.0
        for j, (b, y) in enumerate(blocks):
            a = np.sqrt(H0) * np.exp(p * span * j)
            eta = b @ w * a
            loss += np.logaddexp(0, -2 * y * eta).sum()
            mu = np.tanh(eta)
            residual = (mu - y) * a
            delta = b.T @ residual
            design = b * (a * np.sqrt(1 - mu**2))[:, None]
            hess = design.T @ design
            grad[:width] += delta
            info[:width, :width] += hess
            if j and learn:
                # The derivative in p on group 1 is the current logit times the log spacing.
                col = w * span
                cross = hess @ col
                info[:-1, -1] = info[-1, :-1] = cross
                info[-1, -1] = col @ cross
                grad[-1] = delta @ col
        step_size = np.linalg.solve(info, grad)
        if learn and not 0.25 < p - step_size[-1] < 0.75:
            step_size[-1] = p - np.clip(p - step_size[-1], 0.25, 0.75)
            step_size[:-1] = np.linalg.solve(
                info[:-1, :-1], grad[:-1] - info[:-1, -1] * step_size[-1]
            )
        history.append(np.r_[loss / count, p, w, np.max(abs(step_size)), np.max(abs(grad)) / count])
        require(np.isfinite(history[-1]).all(), "Numerical failure in likelihood fit")
        if step and max(abs(step_size)) < 1e-10:
            return w, p, np.asarray(history)
        w -= step_size[:width]
        if learn:
            p -= step_size[-1]
    raise ValueError("Unconverged likelihood fit")


def local(x, r):
    z = (1 + x) * (r / 2)
    cell = np.clip(np.floor(z).astype(int), 0, r - 1)
    u, v = (np.sqrt(3) * (2 * (z - cell) - 1)).T
    return cell[:, 0] * r + cell[:, 1], np.column_stack((np.ones_like(u), u, v, u * v))


def projection(x, y, r):
    ids, terms = local(x, r)
    return np.column_stack(
        [np.bincount(ids, weights=y * col, minlength=r**2) for col in terms.T]
    ) * (r**2 / len(y))


def logit(x, coefficients):
    r = int(np.sqrt(len(coefficients)))
    require(coefficients.shape == (r * r, 4), "Invalid local basis")
    idx, terms = local(x, r)
    return np.arctanh(np.clip((coefficients[idx] * terms).sum(1), -0.998, 0.998))


def estimate_power(data, span):
    """Estimate Q on the other half, reversing roles once. Each point is checked once."""
    powers, coefs, values = [], [], []
    for x, y in data:
        r = max(1, round((len(y) / 2) ** (1 / 6)))
        fold = []
        for a, b in ((0, 1), (1, 0)):
            fit = projection(x[a::2], y[a::2], r)
            coefs.append(fit)
            t = logit(x[b::2], fit)
            m = np.tanh(t)
            q = t**2
            fold.append([np.mean(q), np.mean(q + 2 * t * (y[b::2] - m) / (1 - m**2))])
        values.append(fold)
    means = np.clip(np.mean(values, axis=1), 1 / 64, 1)
    for q in means.T:
        powers.append(np.clip(np.log(q[1] / q[0]) / (2 * span), 0.25, 0.75))
    return np.array(coefs), np.array(values), powers


def contrast(t0, y0, t1, y1, span):
    """Use a response-scale equation with a bounded correction at saturation."""
    m, u = np.tanh(t0), np.tanh(t1)
    correction = m * (y0 - m)
    weight = u * (1 - u**2)
    trace = []

    def value(p):
        ratio = np.exp(p * span)
        residual = np.mean(weight * (y1 - np.tanh(ratio * t1)))
        delta = ratio * np.mean(correction * (1 - np.tanh(ratio * t0) ** 2))
        trace.append((p, residual, delta))
        return residual - delta

    low, high = 0.25, 0.75
    if value(low) <= 0:
        return low, np.array(trace)
    if value(high) >= 0:
        return high, np.array(trace)
    for _ in range(26):
        mid = (low + high) / 2
        if value(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2, np.array(trace)


def weighted(data, coefficients, span):
    pred = []
    for x, y in data:
        t = np.empty_like(y)
        for j in (0, 1):
            t[j::2] = logit(x[j::2], coefficients[1 - j])
        pred.extend((t, y))
    return contrast(*pred, span)


def fit(train):
    raw = {}
    models = {}
    started = perf_counter()
    data, span, rate = groups(train)
    prep = perf_counter() - started
    start = perf_counter()
    coords = [(basis(x), y) for x, y in data]
    built = perf_counter() - start
    for name in METHODS[:2]:
        t = perf_counter()
        w, p, trace = likelihood(coords, span, fixed=name == "half")
        models[name] = dict(
            power=p, rate=rate, weights=w, seconds=prep + built + perf_counter() - t
        )
        raw[name + "_trace"] = trace
    del coords
    start = perf_counter()
    coefs, values, (plugin, corrected) = estimate_power(data, span)
    raw.update(coefficients=coefs, values=values)
    seconds = prep + perf_counter() - start
    for name, p in zip(METHODS[2:5], (corrected, plugin, 0.5), strict=True):
        models[name] = dict(power=p, rate=rate, weights=coefs[:2], seconds=seconds)
    p, raw["contrast_trace"] = weighted(data, coefs, span)
    models["weighted"] = dict(
        power=p, rate=rate, weights=coefs[:2], seconds=prep + perf_counter() - start
    )
    return models, raw


def field(x, weights):
    if weights.ndim == 1:
        return basis(x) @ weights
    return 0.5 * (logit(x, weights[0]) + logit(x, weights[1])) / np.sqrt(H0)


def path(amount, h, rate, strength):
    """Shapes are batch, time, model with the last dimension broadcast for h and parameters."""
    state = np.zeros_like(amount[:, 0])
    out = np.empty_like(amount)
    safe = np.where(strength == 0, 1, strength)
    decay = np.exp(-rate * h)
    require(np.max(decay) < 1, "Zero or unresolved rate")
    for j in range(amount.shape[1]):
        a = decay[:, j]
        prev = np.arctanh(a * np.tanh(safe * state)) / safe
        state = amount[:, j] + np.where(strength == 0, a * state, prev)
        out[:, j] = np.tanh(state)
    require(np.isfinite(out).all(), "Nonfinite filter")
    return out


def predict(models, x):
    flat = x[..., 4:6].reshape(-1, 2)
    h = x[..., -1:].astype(float)
    key = x[..., :1]
    values = np.column_stack([field(flat, d["weights"]) for d in models.values()]).reshape(
        *h.shape[:2], -1
    )
    rate, p, c = np.array(
        [[d["rate"], d["power"], d.get("strength", 1)] for d in models.values()]
    ).T
    amount = key * values * np.sqrt(H0) * (h / H0) ** p
    return path(amount, h, rate, c).astype(np.float32)


def evaluate(name, seed, bank, models, raw):
    truth, preds = {}, {}
    for k, (x, _) in bank.items():
        if k == "train":
            continue
        inputs, truth[k + "_sign"], _, _ = generate(name, seed, len(x), k)
        np.testing.assert_array_equal(x.numpy(), inputs)
        raw[k] = preds[k] = predict(models, inputs)
    nodes, w, target = grid(name, 64)
    for i, (method, params) in enumerate(models.items()):
        predictions = {k: v[..., i : i + 1] for k, v in preds.items()}
        checked = score(TASKS[name], bank, predictions)
        metrics, _ = measure(None, name, bank, truth, predictions, None)
        require(abs(metrics["weak"] - checked.primary) < 1e-13, "Inconsistent endpoint")
        rmse = np.sqrt(w @ (field(nodes.numpy(), params["weights"]) - G * target) ** 2)
        yield dict(
            task=name,
            model=method,
            seed=seed,
            attempt=1,
            id_ok=checked.id_ok,
            score_rmse=rmse,
            **{k: v for k, v in params.items() if k != "weights"},
            **metrics,
        )


def run():
    configure()
    cfg = load_config(ROOT / f"configs/{SOURCE}.json")
    identity = manifest(cfg)["identity"]
    require(
        identity == json.loads((OUT / f"preflight/{SOURCE}.json").read_text())["identity"],
        "Different sources",
    )
    folder = ROOT / "results/local/signed_reference/raw"
    folder.mkdir(parents=True)
    rows, params, banks, files = [], [], [], {}
    count = cfg["training"]["steps"] * cfg["training"]["batch_size"]
    require(list(SYSTEMS) == cfg["tasks"] and cfg["case_seed"] is None, "Different systems")
    for name in cfg["tasks"]:
        for seed in cfg["seeds"]:
            bank = TASKS[name].batches(seed, cfg["eval_size"], count)
            models, raw = fit(bank["train"])
            rows.extend(evaluate(name, seed, bank, models, raw))
            banks.append(dict(task=name, seed=seed, **{k: data_key(v) for k, v in bank.items()}))
            for key, d in models.items():
                weights = json.dumps(d["weights"].tolist(), separators=(",", ":"), allow_nan=False)
                params.append(
                    dict(
                        task=name,
                        seed=seed,
                        model=key,
                        weights=weights,
                        power=d["power"],
                        rate=d["rate"],
                    )
                )
            dest = folder / f"{name}_{seed}.npz"
            with dest.open("xb") as f:
                np.savez(f, methods=np.array(list(models)), **raw)
            files["raw/" + dest.name] = file_hash(dest)
            print(name, seed, len(rows), flush=True)
    require(len(banks) == len(files) == 96 and len(rows) == len(params) == 576, "Missing fits")
    result = OUT / "signed_reference"
    result.mkdir()
    for key, records in (("scores", rows), ("parameters", params), ("banks", banks)):
        path = result / f"{key}.csv"
        write_csv(path, records)
        files[path.name] = file_hash(path)
    inputs = (
        "notes/signed_reference.md",
        "scripts/signed_scores.py",
        "scripts/feature_scores.py",
        "scripts/action_census.py",
        f"configs/{SOURCE}.json",
    )
    write_json(
        result / "manifest.json",
        dict(
            study=identity,
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in inputs},
            files=files,
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
