"""Re-estimate response scale, exponent and transition rate without changing sensor features."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import surfaces as sf
from harness import TASKS
from harness.runner import initialize
from harness.storage import read_record, require
from scripts import signed_reference as ref
from scripts.action_census import data_key
from scripts.clock_experiment import calibration, rate_fit
from scripts.compare import write_csv
from scripts.feature_length import fields
from scripts.surface_contrasts import FOLLOWUP, SEEDS, TASK, statistics
from scripts.surface_scores import grid
from scripts.sweep_summary import OUT, index
from signed import G, H0
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SOURCE = "surface_replication"
SIZES = (16, 256, 4096, 16384)
RULES = ("original", "power", "amplitude", "rate", "both", "all", "given")
D = np.log(2)


def solve(v, y, upper):
    lo, a0, b0 = calibration(v[~upper], y[~upper])
    hi, a1, b1 = calibration(v[upper], y[upper])
    delta = np.clip(hi - lo, -D / 4, D / 4)
    b = lo
    if abs(hi - lo) > D / 4:
        root, _, _ = calibration(v * np.exp(delta * upper), y)
        b = np.clip(root, max(-1, -1 - delta), min(1, 1 - delta))
    return dict(
        lower=lo,
        upper=hi,
        lo0=a0,
        hi0=b0,
        lo1=a1,
        hi1=b1,
        b=b,
        estimate=0.5 + delta / D,
        edge=abs(hi - lo) > D / 4,
    )


def panel(source):
    root = OUT / (source + "_scores")
    identity = index(OUT / source / "report")["id"]
    meta = json.loads((root / "manifest.json").read_text())
    require(meta["study"] == identity, "Different study")
    cfg = json.loads((OUT / source / "report/study.json").read_text())["config"]

    def read(name):
        path = root / (name + ".csv")
        require(file_hash(path) == meta["files"][path.name], "Changed export")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        values = {(int(r["seed"]), r["model"]): r for r in rows}
        require(len(values) == len(rows), "Duplicate export")
        return values

    controls = {} if source == FOLLOWUP else read("reference")
    return cfg, read("parameters"), read("scores") | controls, identity


def variants(p, r, fit, flip, true):
    gain = np.exp(fit["b"])
    new = fit["estimate"]
    return dict(
        original=(1, p, r),
        power=(1, new, r),
        amplitude=(gain, p, r),
        rate=(1, p, flip),
        both=(gain, new, r),
        all=(gain, new, flip),
        given=(1, true, r),
    )


def run_filter(columns, keys, h, plans):
    ids, g, p, r, c = np.array(
        [[q[k] for k in ("idx", "gain", "power", "rate", "strength")] for q in plans]
    ).T
    decay = np.exp(-h * r[:, None])
    require(np.max(decay) < 1, "Invalid rate")
    scale = (g * np.sqrt(H0) * (h / H0) ** p)[:, None]
    ids = ids.astype(int)
    safe = np.where(c == 0, 1, c)[:, None]
    state = 0.0
    for obs, s in zip(columns.transpose(1, 2, 0), keys.T, strict=True):
        prev = np.arctanh(decay * np.tanh(safe * state)) / safe
        state = scale * s * obs[ids] + np.where(c[:, None] == 0, decay * state, prev)
    require(np.isfinite(state).all(), "Invalid output")
    return np.tanh(state)


def train_bank(seed, source, cfg, identity):
    spec = cfg["training"]
    count = spec["batch_size"] * spec["steps"]
    x, y, _, _ = sf.generate(seed, count, "train")
    key = data_key((torch.from_numpy(x), torch.from_numpy(y[..., None].astype(np.float32))))
    trials = ROOT / "results/local" / source / "trials" / TASK / str(seed)
    records = {m: read_record(trials / m / "attempt-001/record.json") for m in cfg["models"]}
    require(
        count * 16 == 393216
        and all(
            r["study"] == identity
            and r["status"] == "ok"
            and r["attempt"] == 1
            and r["data"]["train"]["key"] == key
            for r in records.values()
        ),
        "Mismatched training data",
    )
    return x, y, records, key


@torch.no_grad()
def experiment(seed, source, inputs, correction=None):
    cfg, params, scores, identity = inputs
    shape, kappa, true = sf.system(seed)
    x, y, records, key = train_bank(seed, source, cfg, identity)
    specs = cfg["models"]
    if correction is not None:
        other, weights, extra, study = correction
        _, _, repeats, shared = train_bank(seed, FOLLOWUP, other, study)
        require(
            shared == key and weights[seed, "pivot"]["weights"] == params[seed, "pivot"]["weights"],
            "Different repeat",
        )
        added = ("mid_linear", "mid_learn")
        specs = specs | {m: other["models"][m] for m in added}
        records.update({m: repeats[m] for m in added})
        params = params | {(seed, m): weights[seed, m] for m in added}
        scores = scores | {(seed, m): extra[seed, m] for m in added}
    h = x[..., 6].astype(float)
    upper = h.ravel() > H0
    require(
        upper.sum() * 2 == upper.size
        and np.all(upper.reshape(y.shape) == upper.reshape(y.shape)[:, :1]),
        "Unbalanced durations",
    )
    flip = rate_fit(y[h[:, 0] == H0])
    labels = (x[..., 0] * y).astype(float).ravel()
    xy = x[..., 4:6].astype(float).reshape(-1, 2)
    nodes, mass, truth = grid(seed)
    fits, plans, nets = [], [], []
    for model, spec in specs.items():
        old = scores[seed, model]
        if not old.get("rate"):
            continue
        entry = params[seed, model]
        require(records[model]["trial"] == entry["trial"] == old["trial"], "Wrong recorded fit")
        net = initialize(TASKS[TASK], spec, cfg["training"]["width"], seed, "cpu")
        net.load_state_dict(
            {
                key: torch.tensor(v, dtype=torch.float32)
                for key, v in json.loads(entry["weights"]).items()
            }
        )
        net.eval().double()
        p = float(net.score.power())
        r, c = map(float, net.base.coefficients())
        f = net.score(nodes).numpy().ravel()
        err = np.sqrt(mass @ (f - truth) ** 2)
        np.testing.assert_allclose(
            [p, r, c, err],
            [float(old[k]) for k in ("power", "rate", "strength", "score_rmse")],
            rtol=1e-12,
            atol=1e-12,
        )
        a = x[:7].astype(float)
        obs = fields(net, a[..., 4:6])
        ref_out = ref.path(
            (a[..., 0] * obs * np.sqrt(H0) * (a[..., 6] / H0) ** p)[..., None], a[..., 6:], r, c
        )
        np.testing.assert_allclose(
            net(torch.from_numpy(a)).numpy(), ref_out, atol=1e-12, rtol=1e-12
        )
        started = perf_counter()
        q = fields(net, xy)
        fit = solve(np.sqrt(h.ravel()) * q, labels, upper)
        seconds = perf_counter() - started
        require(np.isfinite(list(fit.values())).all(), "Invalid calibration")
        norm = np.sqrt(mass @ f**2)
        fits.append(
            dict(
                seed=seed,
                model=model,
                key=key,
                id_ok=old["id_ok"],
                truth=true,
                truth_rate=kappa,
                rate=r,
                flip=flip,
                power=p,
                strength=c,
                norm=norm,
                rmse=err,
                after=np.sqrt(mass @ (np.exp(fit["b"]) * f - truth) ** 2),
                seconds=seconds,
                **fit,
            )
        )
        for rule, (gain, pp, rr) in variants(p, r, fit, flip, true).items():
            plans.append(
                dict(
                    seed=seed,
                    model=model,
                    rule=rule,
                    idx=len(nets),
                    gain=gain,
                    power=pp,
                    rate=rr,
                    strength=c,
                )
            )
        nets.append(net)
    size = 17 if correction is None else 19
    require(len(nets) == size and len(plans) == size * len(RULES), "Missing scalar models")
    matrix = []
    for name in ("joint", "half"):
        s = scores[seed, name]
        np.testing.assert_allclose(flip, float(s["rate"]), atol=1e-13)
        plans.append(
            dict(
                seed=seed,
                model=name,
                rule="reference",
                idx=len(nets) + len(matrix),
                gain=1,
                power=float(s["power"]),
                rate=flip,
                strength=1.0,
            )
        )
        matrix.append(json.loads(params[seed, name]["weights"]))
    plans.append(
        dict(
            seed=seed,
            model="truth",
            rule="reference",
            idx=size + 2,
            gain=1,
            power=true,
            rate=kappa,
            strength=1.0,
        )
    )
    plans.append(
        dict(
            seed=seed,
            model="zero",
            rule="reference",
            idx=size + 2,
            gain=0,
            power=true,
            rate=kappa,
            strength=1.0,
        )
    )
    raw, rows = {}, []
    for n in SIZES:
        d = np.random.default_rng([39107, seed, n]).random((4, 64, n))
        d[1:3] = 2 * d[1:3] - 1
        f = G * sf.field(shape, *d[1:3])
        keys, sign = sf.readings(1 / n, kappa, d[0], d[3], f * np.sqrt(H0) * (1 / (n * H0)) ** true)
        z = d[1:3].reshape(2, -1).T
        cols = np.empty((len(z), size + 3))
        for i, net in enumerate(nets):
            cols[:, i] = fields(net, z)
        for j in range(0, len(z), 32768):
            cols[j : j + 32768, size:-1] = ref.basis(z[j : j + 32768]) @ np.array(matrix).T
        cols[:, -1] = f.ravel()
        preds = run_filter(cols.reshape(64, n, size + 3), keys, 1 / n, plans)
        check = ref.path(
            (keys * f * np.sqrt(H0) * (1 / (n * H0)) ** true)[..., None],
            np.full((1, n, 1), 1 / n),
            kappa,
            1.0,
        )
        np.testing.assert_allclose(preds[-2], check[:, -1, 0], atol=1e-11, rtol=1e-11)
        np.testing.assert_array_equal(preds[-1], 0.0)
        for plan, value in zip(plans, preds, strict=True):
            rows.append(
                plan
                | dict(
                    id_ok=scores.get((seed, plan["model"]), {}).get("id_ok", ""),
                    n=n,
                    mse=np.mean((value - preds[-2]) ** 2),
                    sign_mse=np.mean((value - sign[:, -1]) ** 2),
                )
            )
        for name, v in (("inputs", d), ("keys", keys), ("sign", sign), ("pred", preds)):
            raw[f"{name}_{n}"] = v
    return fits, rows, raw


def comparisons(models):
    for m in models:
        for rule in RULES[1:]:
            yield (m, rule), (m, "original")
        yield (m, "all"), ("joint", "reference")
    for m, others in (
        (
            "pivot",
            (
                "scalar",
                "high",
                "thirds",
                "rms",
                "fast_pivot",
                "pivot_linear",
                "pivot_learn",
                "mid_linear",
                "mid_learn",
                "mlp_pivot",
                "fixed",
            ),
        ),
        ("mlp_pivot", ("mlp", "mlp_rms", "mlp_linear", "mlp_fixed")),
        ("rms", ("fast_rms", "rms_linear", "rms_learn")),
    ):
        for other in others:
            for rule in ("original", "all"):
                yield (m, rule), (other, rule)
    yield ("joint", "reference"), ("half", "reference")


def contrasts(fits, rows):
    models = sorted({r["model"] for r in fits})
    ids = {(r["seed"], r["model"]): r["id_ok"] == "True" for r in rows if r["id_ok"]}
    data = {(r["seed"], r["n"], r["model"], r["rule"]): r["mse"] for r in rows}
    require(
        len(fits) == 1824 and len(ids) == 2016 and len(data) == len(rows) == 52608,
        "Incomplete panel",
    )
    stats = []
    for n in SIZES:
        for a, b in comparisons(models):
            both = np.array([[data[seed, n, *key] for seed in SEEDS] for key in (a, b)])
            count = sum(all(ids[s, key[0]] for key in (a, b)) for s in SEEDS)
            effect = statistics(both[1] - both[0], count)
            stats.append(
                dict(
                    n=n,
                    model=a[0],
                    rule=a[1],
                    control=b[0],
                    other=b[1],
                    candidate=both[0].mean(),
                    baseline=both[1].mean(),
                    **{
                        k: effect[k]
                        for k in ("qualified", "benefit", "low", "high", "wins", "ties")
                    },
                )
            )
    require(len(stats) == 680, "Incomplete contrasts")
    return stats


def run():
    configure()
    inputs = panel(SOURCE)
    correction = panel(FOLLOWUP)
    require(
        tuple(inputs[0]["seeds"]) == tuple(correction[0]["seeds"]) == SEEDS, "Different systems"
    )
    folder = ROOT / "results/local/surface_calibration/raw"
    folder.mkdir(parents=True)
    fits, rows, files = [], [], {}
    with sf.installed():
        for seed in SEEDS:
            block, data, raw = experiment(seed, SOURCE, inputs, correction)
            fits.extend(block)
            rows.extend(data)
            path = folder / f"{seed}.npz"
            with path.open("xb") as f:
                np.savez(f, **raw)
            files["raw/" + path.name] = file_hash(path)
            print(seed, len(fits), len(rows), flush=True)
    stats = contrasts(fits, rows)
    dest = OUT / "surface_calibration"
    dest.mkdir()
    for name, data in (("fits", fits), ("scores", rows), ("intervals", stats)):
        path = dest / (name + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (
        "notes/surface_calibration.md",
        "notes/surface_midpoint.md",
        f"results/sweeps/{FOLLOWUP}_scores/manifest.json",
        "scripts/feature_length.py",
        "scripts/action_census.py",
        "scripts/clock_experiment.py",
        "scripts/signed_reference.py",
        "scripts/surface_contrasts.py",
        "scripts/surface_scores.py",
        f"results/sweeps/{SOURCE}_scores/manifest.json",
    )
    write_json(
        dest / "manifest.json",
        dict(
            study=inputs[-1],
            source=file_hash(Path(__file__)),
            sources={p: file_hash(ROOT / p) for p in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
