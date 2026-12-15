"""Continuous cut locations for a binary filter with a calibrated observation law."""

from pathlib import Path

import numpy as np
from scipy.stats import t

from harness.storage import require
from scripts.bridges import signals
from scripts.compare import write_csv
from scripts.observation_blocks import evaluate, schedule
from scripts.power import BUDGETS, G, H, K, calibrate, full
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

N = 16384
SEEDS = range(26201, 26233)
RULES = ("equal", "recent", "smooth", "matched", "a2", "a4", "a16", "a32")


def locations(n, q, d, a, d0, start=None):
    require(
        n >= 1 and d >= 2 and a > 0 and np.isfinite(q) and q >= 0 and 2 <= d0 <= d,
        "Bad spacing parameters",
    )
    if start is None:
        keep = min(n, int(np.ceil(n * 24 * np.log(d0) / q))) if q else n
    else:
        require(0 <= start < n, "Invalid suffix")
        keep = n - start
    m = min(keep, d // 2)
    t = np.linspace(0, 1, m + 1)
    total = keep * (K + q) / n
    cuts = np.unique(n - np.rint(keep * a * t / (a + total * (1 - t))).astype(int))
    while len(cuts) <= m:
        j = np.argmax(np.diff(cuts))
        cuts = np.insert(cuts, j + 1, (cuts[j] + cuts[j + 1]) // 2)
    require(
        cuts[0] == n - keep and cuts[-1] == n and np.all(np.diff(cuts) > 0), "Invalid quantiles"
    )
    return cuts


def compressed(x, gain, cuts):
    n, batch = x.shape
    sizes = np.diff(cuts)
    ratio = K / n
    duration = sizes * ratio
    times = ratio * (np.arange(cuts[0] + 1, n + 1) - np.repeat(cuts[:-1], sizes))
    stop = np.repeat(duration, sizes)
    factor = (gain / np.sqrt(n)) / np.sinh(stop)
    left = np.zeros(n)
    right = np.zeros(n)
    left[cuts[0] :] = factor * np.sinh(stop - times)
    right[cuts[0] :] = factor * np.sinh(times)
    cross = np.add.reduceat(left * right, cuts[:-1])
    plan = dict(left=left, right=right, rate=duration, cuts=cuts, cross=cross)
    return evaluate(x, plan)


def budget(x, v, d, d0, bank, tag):
    n, batch = x.shape
    width = batch // len(v)
    m = d // 2
    sums = np.zeros((len(RULES), d, batch))
    edges = np.full((len(RULES), len(v), m + 1), -1, dtype=np.int32)
    out = np.empty((len(RULES), batch))
    extra = np.zeros((len(RULES), 3))
    for j, g in enumerate(v):
        q = g * g
        slot = slice(j * width, (j + 1) * width)
        data = x[:, slot]
        recent = schedule(np.full(n, g / np.sqrt(n)), np.full(n, K / n), d, "recent")
        for i, rule in enumerate(RULES):
            if rule == "recent":
                cuts = recent["cuts"]
                answer = evaluate(data, recent)
            else:
                if rule == "equal":
                    cuts = np.arange(m + 1) * n // m
                else:
                    a = int(rule[1:]) if rule.startswith("a") else 8
                    start = recent["cuts"][0] if rule == "matched" else None
                    cuts = locations(n, q, d, a, d0, start)
                answer = compressed(data, g, cuts)
            count = len(cuts) - 1
            out[i, slot] = answer["out"]
            edges[i, j, : count + 1] = cuts
            sums[i, :count, slot] = answer["z_left"]
            sums[i, m : m + count, slot] = answer["z_right"]
            rank = np.minimum(2, np.diff(cuts)).sum()
            extra[i] += np.array([rank, (n - cuts[0]) / n, np.mean(cuts[1:] <= n / 100)])
    bank[tag + "_cuts"] = edges
    bank[tag + "_sums"] = sums
    bank[tag + "_out"] = out
    return out, extra / len(v)


def cases(train, p, n, bank):
    truth = G * (n * H) ** (0.5 - p)
    yield "known", 0, 0, 0, np.array([truth]), np.inf
    for span in (0.035, 0.35) if p == 0.5 else (0.35,):
        for j in (8, 16, 20, 24, 36) if p == 0.5 else (8, 32):
            avg, gain, phat, logv, _ = calibrate(train, n, p, span, 2**j)
            bank[f"fit_{span}_{j}"] = np.column_stack((avg, gain, phat, logv))
            radius = np.log(n * H) ** 2 / (2**j * span**2)
            yield "fit", span, j, 0, np.exp(logv), max(2, radius ** (-1 / 3))
    if p == 0.5:
        for j in range(1, 8):
            for direction in (-1, 1):
                yield (
                    "perturb",
                    0,
                    j,
                    direction,
                    truth * np.array([1 + direction * 10.0**-j]),
                    np.inf,
                )


def panel(z, u, train, p, seed):
    n, batch = z.shape
    sign = signals(u, K)
    x = z + G * (n * H) ** (0.5 - p) / np.sqrt(n) * sign
    bank = dict(sign=sign, x=x)
    grid = list(cases(train, p, n, bank))
    v = np.stack([np.repeat(g, batch // len(g)) for *_, g, _ in grid])
    posterior, _ = full(x, v)
    bank.update(v=v, full=posterior)
    target = posterior[0]
    rows = []

    def risk(y):
        return np.mean((y - target) ** 2)

    for i, (kind, span, j, direction, g, cap) in enumerate(grid):
        for d in BUDGETS:
            tag = f"c{i}_{d}"
            out, extra = budget(x, g, d, min(d, cap), bank, tag)
            for key, y, (rank, keep, old) in zip(RULES, out, extra, strict=True):
                rows.append(
                    dict(
                        seed=seed,
                        p=p,
                        kind=kind,
                        span=span,
                        j=j,
                        direction=direction,
                        d=d,
                        rule=key,
                        tag=tag,
                        rank=rank,
                        keep=keep,
                        old=old,
                        excess=risk(y),
                        sign_mse=np.mean((y - sign[-1]) ** 2),
                        full=risk(posterior[i]),
                        full_sign=np.mean((posterior[i] - sign[-1]) ** 2),
                    )
                )
    return bank, rows


def intervals(rows):
    groups = {}
    for r in rows:
        key = tuple(r[f] for f in ("p", "kind", "span", "j", "direction", "d", "rule"))
        groups.setdefault(key, []).append(r)
    for key, items in groups.items():
        if key[-1] != "smooth":
            continue
        for control in ("equal", "recent"):
            other = groups[(*key[:-1], control)]
            require(
                [r["seed"] for r in items] == list(SEEDS) == [r["seed"] for r in other],
                "Unpaired seed",
            )
            dif = np.array([r["excess"] - s["excess"] for r, s in zip(items, other, strict=True)])
            margin = t.ppf(0.975, len(dif) - 1) * dif.std(ddof=1) / np.sqrt(len(dif))
            record = {k: items[0][k] for k in ("p", "kind", "span", "j", "direction", "d")}
            yield dict(
                **record,
                control=control,
                mean=dif.mean(),
                low=dif.mean() - margin,
                high=dif.mean() + margin,
            )


def run():
    raw = ROOT / "results/local/spacing/raw"
    raw.mkdir(parents=True)
    files, rows = {}, []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        train = rng.normal(size=(8, 2))
        z = rng.normal(size=(N, 64))
        u = rng.random(z.shape)

        def save(name, data):
            require(all(np.isfinite(v).all() for v in data.values()), "Nonfinite arrays")
            path = raw / f"{seed}_{name}.npz"
            with path.open("xb") as f:
                np.savez(f, **data)
            files["raw/" + path.name] = file_hash(path)

        save("data", dict(z=z, u=u, train=train))
        for p in (0.5, 0, 0.25, 0.75, 1):
            data, records = panel(z, u, train, p, seed)
            save(str(p), data)
            rows.extend(records)
        print(seed, len(rows), flush=True)
    summary = list(intervals(rows))
    require(
        len(rows) == 28416 and len(summary) == 222 and len(files) == 192,
        "Incomplete spacing diagnostics",
    )
    dest = OUT / "spacing"
    dest.mkdir()
    for name, data in (("scores", rows), ("intervals", summary)):
        path = dest / (name + ".csv")
        write_csv(path, data)
        files[path.name] = file_hash(path)
    sources = (
        "scripts/bridges.py",
        "scripts/observation_blocks.py",
        "scripts/power.py",
        "notes/spacing_test.md",
    )
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={k: file_hash(ROOT / k) for k in sources},
            files=files,
        ),
    )


if __name__ == "__main__":
    run()
