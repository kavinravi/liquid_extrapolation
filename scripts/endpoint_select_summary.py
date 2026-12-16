"""Compare late-data selection with fixed and prior choices on the same test queries."""

import math
from collections import Counter, defaultdict
from itertools import product
from statistics import fmean

import numpy as np

from harness.storage import require
from scripts import endpoint_noise_summary as prior
from scripts import endpoint_tournament as tournament
from scripts.compare import holm, write_csv
from scripts.endpoint_select_run import NAME, SEEDS, TRAIN, sel
from scripts.endpoint_summary import read
from scripts.orbit_contrasts import statistics

p = sel.p
ROOT = sel.OUT / NAME
FIXED = ("drift", "narrow", "shared", "ode")
Q = range(len(p.QUERIES) + 1)
CASES = tuple(product(p.FIELDS, prior.SIZES, p.NOISE, Q))
RULES = tuple(product(sel.SCORES, sel.SIZES, sel.FACTORS))
ARMS = (*RULES, *((k, 0, 0) for k in (*FIXED, "prior")))
MAIN = ("plug", 32768, 4)
PAIR = ("pair", 32768, 4)
RAW = ("raw", 32768, 4)
COMPARISONS = (
    *((MAIN, a) for a in ARMS[len(RULES) :]),
    (MAIN, PAIR),
    (MAIN, ("halves", 32768, 4)),
    (MAIN, RAW),
    (MAIN, ("plug", 128, 4)),
    (MAIN, ("plug", 32768, 1)),
    (PAIR, RAW),
)
DIRECT = ("mean", 32768, 0)
DIRECT_RULES = tuple(product(tournament.RULES, sel.SIZES, (0,)))
DIRECT_PAIRS = tuple(
    (DIRECT, c)
    for c in (
        ("drift", 0, 0),
        ("narrow", 0, 0),
        ("shared", 0, 0),
        ("prior", 0, 0),
        MAIN,
        PAIR,
        ("three", 32768, 0),
        ("nine", 32768, 0),
        ("plain", 32768, 0),
        ("mean", 128, 0),
    )
)


def prior_choices():
    losses = defaultdict(list)
    for seed in prior.SEEDS:
        for (_, n, noise, q, method), values in prior.read(seed):
            losses[n, noise, q, method].append(math.log(values[0]))
    result = {}
    for n, noise, q in product(prior.SIZES, p.NOISE, Q):
        key = n, noise, q
        result[key] = min(p.METHODS, key=lambda k: fmean(losses[*key, k]))
    require(Counter(result.values()) == {"drift": 26, "narrow": 28, "shared": 2}, "Prior changed")
    return result


def case(r):
    return r["field"], int(r["n"]), float(r["noise"]), int(r["q"])


def select(seed, choices):
    """Each case shares a common oracle and the same adjusted maps across all rules."""
    originals = {}
    for r in read(sel.OUT / TRAIN / str(seed), "scores"):
        k = case(r), r["method"]
        require(int(r["seed"]) == seed and k not in originals, "Missing or duplicate candidate")
        originals[k] = float(r["mse"])
    require(originals.keys() == set(product(CASES, p.METHODS)), "Missing candidates")
    data = {}
    base = {}
    tables = read(ROOT / str(seed), "scores")
    tables.extend(read(sel.OUT / tournament.STUDY / str(seed), "scores"))
    for r in tables:
        key = case(r)
        _, n, noise, q = key
        t = (*p.QUERIES, n ** (-1 / 7))[q]
        a = rule, m, scale = r["rule"], int(r["m"]), int(r.get("factor", 0))
        winner = r["winner"]
        oracle, loss, raw = (float(r[x]) for x in ("floor", "mse", "raw_mse"))
        clip = float(r["clipped"])
        fixed = [float(r[v]) for v in FIXED] if scale else base[key][2:]
        common = oracle, r["best"], *fixed
        require(
            int(r["seed"]) == seed
            and float(r["t"]) == t
            and (key, a) not in data
            and int(r.get("cutoff", 0)) == scale * sel.cutoff(m, t)
            and 0 <= float(r.get("defeat", 0)) < math.inf
            and 0 < oracle <= loss < math.inf
            and 0 < raw < math.inf
            and 0 <= clip <= 1
            and r["best"] in p.METHODS
            and (winner != r["best"] or loss == oracle)
            and raw == originals[key, winner]
            and common == base.setdefault(key, common),
            "Inconsistent selection or evaluation",
        )
        data[key, a] = loss, raw, winner, clip > 0
    require(data.keys() == set(product(CASES, RULES + DIRECT_RULES)), "Missing decisions")
    for key in CASES:
        oracle, _, *fixed = base[key]
        for method in (*FIXED, "prior"):
            winner = choices[key[1:]] if method == "prior" else method
            loss = fixed[FIXED.index(winner)]
            require(oracle <= loss < math.inf, "Invalid control")
            data[key, (method, 0, 0)] = loss, originals[key, winner], winner, False
    return data, base


def label(a):
    return f"{a[0]}_{a[1]}_{a[2]}" if a[1] else a[0]


def comparisons(losses, seeds, pairs):
    rows, draws = [], []
    for a, b in pairs:
        cfg = dict(method=label(a), control=label(b))
        deltas = []
        for seed in seeds:
            delta = fmean(
                math.log(losses[seed, k, b] / losses[seed, k, a]) for k in CASES if k[-1] < 6
            )
            deltas.append(delta)
            draws.append(cfg | dict(seed=seed, log_ratio=delta, ratio=math.exp(delta)))
        v = statistics(deltas, len(seeds))
        rows.append(
            cfg
            | v
            | dict(
                ratio=math.exp(v["benefit"]),
                ratio_low=math.exp(v["low"]),
                ratio_high=math.exp(v["high"]),
            )
        )
    holm(rows)
    for row in rows:
        row["direction"] = prior.direction(row)
    return rows, draws


def aggregate(groups):
    for (field, q, a), rows in groups.items():
        losses, raws, methods, clipped, oracle, best = zip(*rows, strict=True)
        y, z, b = map(np.asarray, (losses, raws, oracle))
        counts = Counter(methods)
        yield dict(
            field=field,
            q=q,
            rule=a[0],
            m=a[1],
            factor=a[2],
            count=len(rows),
            regret=np.exp(np.mean(np.log(y / b))),
            mse=y.mean(),
            oracle_mse=b.mean(),
            maximum=(y / b).max(),
            matches=np.sum(y == b),
            same_method=sum(i == j for i, j in zip(methods, best, strict=True)),
            clipped=sum(clipped) if a[1] else "",
            adjusted_over_raw=np.exp(np.mean(np.log(y / z))),
            max_delta=max(abs(y - z)),
            **{f"chose_{k}": counts[k] for k in p.METHODS},
        )


def run():
    choices = prior_choices()
    groups, values = defaultdict(list), {}
    for seed in SEEDS:
        data, base = select(seed, choices)
        for (key, a), r in data.items():
            f, n, noise, q = key
            values[seed, key, a] = r[0]
            row = (*r, *base[key][:2])
            for field in ("all", f):
                groups[field, q, a].append(row)
                if q < 6:
                    groups[field, "fixed", a].append(row)
    means = list(aggregate({k: v for k, v in groups.items() if k[2] in ARMS}))
    direct = list(aggregate({k: v for k, v in groups.items() if k[2] in DIRECT_RULES}))
    tests, draws = comparisons(values, SEEDS, COMPARISONS)
    require(len(tests) == 11 and len(draws) == 352 and len(means) == 2080, "Missing comparisons")
    extra, together = comparisons(values, SEEDS, DIRECT_PAIRS)
    require(
        len(extra) == 10 and len(together) == 320 and len(direct) == 640,
        "Missing directional comparisons",
    )
    lookup = [dict(n=n, noise=noise, q=q, method=v) for (n, noise, q), v in choices.items()]
    for name, rows in (
        ("prior", lookup),
        ("means", means),
        ("contrasts", tests),
        ("paired", draws),
    ):
        write_csv(ROOT / f"{name}.csv", rows)
    print(len(means), len(draws), len(tests), sum(bool(r["direction"]) for r in tests))
    for name, rows in (("means", direct), ("contrasts", extra), ("paired", together)):
        write_csv(sel.OUT / tournament.STUDY / f"{name}.csv", rows)
    print(len(direct), len(together), len(extra), sum(bool(r["direction"]) for r in extra))


if __name__ == "__main__":
    run()
