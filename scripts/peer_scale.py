"""Calibrate a reversal test using other unlabeled early measurements."""

import argparse
import csv
import json
import math
import time
import numpy as np
from scipy.special import gammainc

from harness.storage import require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from shares import GROUPS, LAWS, NOISE
from study.run import file_hash

GROUP = GROUPS[:5]
N = 131072
CHUNK = 2048
SIZES = (1, 7, 31, 63, 127)
SPANS = (4, 16, 64, 256, 1024)
RULES = tuple(f"rank{k}" for k in SIZES) + ("common", "quarter", "three_quarters")
SCORES = ("late", "switch", "stable")
FOLDER = OUT / "private/peers"
RADIUS = math.sqrt(math.log(40000) / (2 * N))


def levels(k, d, s, f, c, novel):
    def profile(rate, t):
        u = rate * (t - d)
        if novel:
            z = u**k
            return z / (1 + z)
        return gammainc(k, u)

    a, b = profile(f, 0.4), profile(s, 0.4)
    g = profile(s, c) / profile(f, c)
    gap = g * a - b
    common = gap * (a + b) / (a - b)
    alternate = g * a + b
    require(
        np.all((gap > 0) & (common > 0) & (alternate > common)),
        "Unexpected response order",
    )
    return common, alternate, gap


def draw(rng, group, n):
    delayed = group in ("delay", "compound")
    shift = group in ("shift", "compound")
    shape = (n, 128)
    idx = rng.integers(0, 3 if delayed else 4, size=shape, dtype=np.int8)
    k, fixed = np.asarray(list(LAWS.values())).T
    k = k.astype(np.int8)[idx]
    d = rng.uniform(0.02, 0.18, size=shape) if delayed else fixed[idx]
    bounds = (
        ((0.8, 1.1), (4.6, 5.4), (0.57, 0.67))
        if shift
        else ((1.1, 2), (2.8, 4.6), (0.43, 0.57))
    )
    s, f, c = [rng.uniform(*pair, size=shape) for pair in bounds]
    cs, cf, gap = levels(k, d, s, f, c, group == "novel")
    e, h = rng.normal(scale=NOISE, size=(2, *shape))
    w = 2 * rng.integers(0, 2, size=shape, dtype=np.int8) - 1
    coin = rng.random((n, 127))
    return dict(
        k=k, d=d, s=s, f=f, c=c, e=e, h=h, w=w, coin=coin, cs=cs + e, cf=cf + e, gap=gap
    )


def lower(cs, cf, span):
    same = (cs * cf) > 0
    a, b = np.where(same, cs, 1.0), np.where(same, cf, 1.0)
    diff = np.abs(np.log(abs(a)) - np.log(abs(b)))
    return 0.5 * same * np.maximum(0.0, 1.0 - diff / math.log(span))


def angle(c, d):
    return np.arctan2(c, np.abs(d))


def decisions(cs, cf, ds, dp, coin):
    """No matched alternatives or labels ever enter the reference threshold."""
    common = np.where(coin < 0.5, cf[:, 1:], cs[:, 1:])
    reference = angle(common, dp)
    current = np.stack((cf[:, 0], cs[:, 0]), 1)[..., None]
    score = angle(current, ds[:, None])
    rules = {}

    def use(name, inputs, ref):
        rules[name] = inputs > np.median(ref, axis=1)[:, None, None]

    for n in SIZES:
        use(f"rank{n}", score, reference[:, :n])
    use("common", np.broadcast_to(current, score.shape), common)
    for name, p in (("quarter", 0.25), ("three_quarters", 0.75)):
        other = np.where(coin < p, cf[:, 1:], cs[:, 1:])
        use(name, score, angle(other, dp))
    return rules


def evaluate(bank):
    cs, cf, h, gap, w, coin = (bank[k] for k in ("cs", "cf", "h", "gap", "w", "coin"))
    out = {f"bound{r}": lower(cs[:, 0], cf[:, 0], r) for r in SPANS}
    out["different_sign"] = cs[:, 0] * cf[:, 0] <= 0
    orientation = np.asarray([1.0, -1.0])
    ds = gap[:, 0:1] * orientation + h[:, :1]
    dp = gap[:, 1:] * w[:, 1:] + h[:, 1:]
    require((ds != 0).all() and (dp != 0).all(), "Zero differential")
    first = ds * orientation < 0
    out["early"] = first.mean(1)
    rules = decisions(cs, cf, ds, dp, coin)
    require(tuple(rules) == RULES, "Missing peer decision")
    truth = np.array([True, False])[None, :, None]
    for name, pred in rules.items():
        late = (pred != truth) ^ first[:, None]
        joint = (first[:, None] | late).mean(-1)
        out[name + "_late"] = late.mean((1, 2))
        out[name + "_switch"] = joint[:, 0]
        out[name + "_stable"] = joint[:, 1]
    return out, rules


def summarize(group, means):
    require(len(means) == 31 and 5 * len(means) <= 200, "Wrong confidence budget")
    return [
        dict(
            group=group,
            metric=k,
            n=N,
            mean=v,
            low=max(0.0, v - RADIUS),
            high=min(1.0, v + RADIUS),
        )
        for k, v in means.items()
    ]


def run(record):
    FOLDER.mkdir(exist_ok=not record)
    hashes = {}
    rows = []
    for i, g in enumerate(GROUP):
        t = time.perf_counter()
        rng = np.random.default_rng([980921, i])
        total = {}
        for j in range(N // CHUNK):
            bank = draw(rng, g, CHUNK)
            out, answers = evaluate(bank)
            for k, v in out.items():
                require(
                    v.shape == (CHUNK,) and (v >= 0).all() and (v <= 1).all(),
                    "Invalid risk",
                )
                total[k] = total.get(k, 0) + float(v.sum())
            arrays = bank | out | answers
            file = FOLDER / f"{g}_{j:03}.npz"
            if record:
                with file.open("xb") as f:
                    np.savez(f, **arrays)
            else:
                with np.load(file, allow_pickle=False) as d:
                    require(set(arrays) == set(d), "Incomplete peer evidence")
                    for k, v in arrays.items():
                        np.testing.assert_array_equal(v, d[k], strict=True)
            hashes[file.name] = file_hash(file)
        rows += summarize(g, {k: v / N for k, v in total.items()})
        print(g, round(time.perf_counter() - t, 3), flush=True)
    require(N % CHUNK == 0 and len(hashes) == 320, "Incomplete draws")
    ledger = FOLDER / "inputs.json"
    path = OUT / "peer_scale.csv"
    if record:
        with ledger.open("x") as f:
            json.dump(hashes, f, indent=2)
        write_csv(path, rows)
    else:
        require(hashes == json.loads(ledger.read_text()), "Changed file digest")

        with path.open() as f:
            saved = list(csv.DictReader(f))
        require(
            saved == [{k: str(v) for k, v in r.items()} for r in rows],
            "Changed risk table",
        )
    print(len(rows), file_hash(path), file_hash(ledger))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    run(p.parse_args().record)
