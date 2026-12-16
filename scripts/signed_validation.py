"""Select scalar extrapolators with new labels at the two short training durations only."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import signed_library as lib
from scripts import signed_reference as ref
from scripts.compare import write_csv
from scripts.signed_controls import interval
from scripts.sweep_summary import OUT
from signed import G, H0, SYSTEMS, installed, response
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

LENGTHS = (16, 256, 4096, 16384)
BUDGETS = (4096, 16384, 65536, 262144)
RULES = ("short", "transfer", "assume_half", "clean", "given")
LIMITS = {"neural": 16, "all": 22}
D = np.log(2)


def oracle(name, xy, h, key):
    law, r, p = SYSTEMS[name]
    f = G * response(law, xy[..., 0], xy[..., 1])
    u = key * f * np.sqrt(H0) * (h / H0) ** p
    if h.shape[1] == 1:
        h = np.broadcast_to(h, key.shape)
    return ref.path(u[..., None], h[..., None], r, 1.0)[..., 0]


def estimates(x, signs, keys, m):
    first = slice(0, m // 2)
    y = (signs[first] * keys[first]).astype(float)
    data = [(x[i : m // 2 : 2].reshape(-1, 2), y[i::2].ravel()) for i in (0, 1)]
    r = round((len(data[0][1]) / 2) ** (1 / 6))
    a, b = data[0]
    coef = np.stack([ref.projection(a[j::2], b[j::2], r) for j in (0, 1)])
    power, trace = ref.weighted(data, coef, D)
    flips = np.mean(np.diff(signs[: m // 2 : 2], axis=1) != 0)
    rate = -np.log1p(-2 * np.clip(flips, 0, -np.expm1(-8 * H0) / 2)) / H0
    return power, rate, coef, trace


def criterion(values, y, params, length, power, rate):
    p, r, c = params
    logits = values * (np.sqrt(H0) * np.exp(np.log(length * H0) * (power - p)))
    return (
        ((np.tanh(logits) - y[..., None]) ** 2).mean((0, 1))
        + (r - rate) ** 2 / 64
        + (c**2 - 1) ** 2 / 128
    )


def validation(task, seed, rep, nets):
    m = BUDGETS[-1] // 16
    h = H0 * (1 + np.arange(m)[:, None] % 2)
    dt = np.broadcast_to(h, (m, 16))
    data = lib.sample(task, seed, dt, (34041, rep))
    xy = data.pop("xy").astype(np.float32).astype(float)
    sign, key = data["sign"], data["key"]
    params = lib.coefficients(nets)
    power, rate, c = params
    values = lib.fields(xy, nets)
    inc = key[..., None] * values * (np.sqrt(H0) * (h[..., None] / H0) ** power)
    out = data["predictions"] = ref.path(inc, dt[..., None], rate, c)
    target = data["target"] = oracle(task, xy, h, key)
    paths = data["short"] = ((out - sign[..., None]) ** 2).mean(1)
    clean = data["clean"] = ((out - target[..., None]) ** 2).mean(1)
    _, real_rate, real_power = SYSTEMS[task]
    rows = []
    for count in BUDGETS:
        m = count // 16
        p, r, coef, trace = estimates(xy, sign, key, m)
        data[f"coef_{count}"], data[f"trace_{count}"] = coef, trace
        part = slice(m // 2, m, 2)
        x, y = values[part], (sign * key)[part]
        for length in LENGTHS:
            scores = {"short": paths[:m].mean(0), "clean": clean[:m].mean(0)}
            for rule, a, k in (
                ("transfer", p, r),
                ("assume_half", 0.5, r),
                ("given", real_power, real_rate),
            ):
                scores[rule] = criterion(x, y, params, length, a, k)
            s = data[f"scores_{count}_{length}"] = np.array([scores[v] for v in RULES])
            require(np.isfinite(s).all(), "Nonfinite selection")
            for library, limit in LIMITS.items():
                for rule, j in zip(RULES, s[:, :limit].argmin(1), strict=True):
                    rows.append(
                        dict(
                            task=task,
                            seed=seed,
                            rep=rep,
                            labels=count,
                            n=length,
                            library=library,
                            rule=rule,
                            model=list(nets)[j],
                            power=p,
                            rate=r,
                        )
                    )
    return data, rows


def evaluate(task, seed, n, nets, batch=64):
    h = np.full((batch, n), 1 / n)
    data = lib.sample(task, seed, h, (34043, n))
    xy = data.pop("xy")
    answer = data["target"] = oracle(task, xy, h, data["key"])[:, -1]
    pred = data["predictions"] = lib.forecasts(nets, xy, h, data["key"])[:, -1].copy()
    mse = ((pred - answer[:, None]) ** 2).mean(0)
    signs = ((pred - data["sign"][:, -1:]) ** 2).mean(0)
    rows = [
        dict(task=task, seed=seed, n=n, model=name, error=mse[j], sign_loss=signs[j])
        for j, name in enumerate(nets)
    ]
    return data, rows


def attach(rows, tests):
    by_key = {(v["n"], v["model"]): v for v in tests}
    require(len(tests) == len(by_key) == len(LENGTHS) * LIMITS["all"], "Missing long test")
    best = {
        (n, name): min(q["error"] for q in [r for r in tests if r["n"] == n][:size])
        for n in LENGTHS
        for name, size in LIMITS.items()
    }
    for row in rows:
        q = by_key[row["n"], row["model"]]
        row.update(
            error=q["error"], sign_loss=q["sign_loss"], minimum=best[row["n"], row["library"]]
        )


def summarize(rows):
    values = defaultdict(dict)
    means = {}
    for r in rows:
        key = tuple(r[k] for k in ("task", "labels", "n", "library", "rule", "seed"))
        require(r["rep"] not in values[key], "Duplicate validation repeat")
        values[key][r["rep"]] = [r[k] for k in ("error", "sign_loss", "minimum")]
    for k, a in values.items():
        require(sorted(a) == list(range(8)), "Wrong validation repeat count")
        means[k] = np.mean([a[j] for j in range(8)], axis=0)
    seeds = sorted({k[-1] for k in means})
    require(len(seeds) == 16, "Missing seed")
    for task, count, n, library in sorted({k[:4] for k in means}):
        data = {
            method: np.array([means[task, count, n, library, method, s] for s in seeds])
            for method in RULES
        }
        pred = data["transfer"]
        for other in (*RULES, "minimum"):
            if other == "transfer":
                continue
            baseline = pred[:, 2] if other == "minimum" else data[other][:, 0]
            yield dict(
                task=task,
                labels=count,
                n=n,
                library=library,
                control=other,
                transfer=pred[:, 0].mean(),
                other=baseline.mean(),
                sign_loss=pred[:, 1].mean(),
                **interval(baseline - pred[:, 0]),
            )


def run():
    configure()
    cfg, panels, identity = lib.exports()
    folder = ROOT / "results/local/signed_validation/raw"
    folder.mkdir(parents=True)
    files, selection, tests = {}, [], []

    def save(tag, values):
        path = folder / f"{task}_{seed}_{tag}.npz"
        with path.open("xb") as f:
            np.savez(f, models=np.array(list(nets)), **values)
        files["raw/" + path.name] = file_hash(path)

    for task in cfg["tasks"]:
        for seed in cfg["seeds"]:
            nets = lib.models(task, seed, cfg, panels)
            rows = []
            for rep in range(8):
                arrays, choices = validation(task, seed, rep, nets)
                save(f"short_{rep}", arrays)
                rows.extend(choices)
                del arrays
            block = []
            for n in LENGTHS:
                arrays, results = evaluate(task, seed, n, nets)
                save(n, arrays)
                block.extend(results)
                del arrays
            attach(rows, block)
            selection.extend(rows)
            tests.extend(block)
            print(task, seed, len(tests), len(selection), flush=True)
    comparisons = list(summarize(selection))
    require(
        (len(tests), len(selection), len(comparisons), len(files)) == (8448, 122880, 960, 1152),
        "Missing comparisons",
    )
    out = OUT / "signed_validation"
    out.mkdir()
    for key, rows in (("scores", tests), ("choices", selection), ("intervals", comparisons)):
        path = out / f"{key}.csv"
        write_csv(path, rows)
        files[path.name] = file_hash(path)
    sources = (
        "notes/signed_validation.md",
        "notes/short_validation.md",
        "scripts/signed_library.py",
        "scripts/signed_reference.py",
        "scripts/signed_controls.py",
        "scripts/signed_scores.py",
        "scripts/feature_length.py",
        "results/sweeps/signed_reference/manifest.json",
        "results/sweeps/signed_replication_scores/manifest.json",
    )
    write_json(
        out / "manifest.json",
        dict(
            study=identity,
            source=file_hash(Path(__file__)),
            files=files,
            sources={k: file_hash(ROOT / k) for k in sources},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
