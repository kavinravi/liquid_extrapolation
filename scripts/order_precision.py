"""Repeat the Walsh risk bounds from positive path weights in extended precision."""

import csv
from itertools import groupby
from pathlib import Path

import numpy as np

from harness.storage import require
from scripts import order_check as oc
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json


def forward(keys, a, rate):
    n = len(keys)
    p = np.exp(-rate / n)
    stay = (1 + p) / 2
    bias = np.tanh(a / np.sqrt(np.longdouble(n)))
    left = right = np.longdouble(0.5)
    for bit in keys:
        left, right = (
            (stay * left + (1 - stay) * right) * (1 + bias * bit),
            (stay * right + (1 - stay) * left) * (1 - bias * bit),
        )
    return left + right, (left - right) / (left + right), np.log(left / right) / 2


def run():
    fields = np.finfo(np.longdouble)
    require(fields.nmant > 52, "Need extended precision")
    src = OUT / "order_check/scores.csv"
    with src.open() as f:
        data = list(csv.DictReader(f))
    rows = []
    for (n, a, k), panel in groupby(
        data, lambda r: (int(r["n"]), np.longdouble(r["a"]), np.longdouble(r["rate"]))
    ):
        keys = oc.cube(n)
        h, y, z = forward(keys, a, k)
        require(abs(h.mean() - 1) < 1e-16 and (h > 0).all(), "Bad marginal")
        degree = np.bitwise_count(np.arange(2**n))
        for r in panel:
            d = int(r["degree"])
            logit = r["kind"] == "logit"
            t = z if logit else y
            ix = oc.groups(n, d + 2)
            parity = oc.cube(d + 2).prod(axis=0)
            block = oc.bound(y[ix], t[ix], h[ix], parity, logit)
            residual = oc.walsh(oc.walsh(t) * (degree > d)) / len(t)
            lower = oc.bound(y, t, h, residual, logit)
            pred = t - residual
            if logit:
                pred = np.tanh(pred)
            upper = np.mean(h * (pred - y) ** 2)
            if logit and k == 0:
                require(max(block, lower, upper) < 1e-32, "Static logit error")
                block = lower = upper = 0
            values = dict(block_lower=block, global_lower=lower, projected=upper)
            diff = max(
                abs(np.longdouble(r[key]) - val) / max(val, 1e-35) for key, val in values.items()
            )
            require(
                np.isfinite(diff) and max(block, lower) <= upper * (1 + 1e-6), "Invalid comparison"
            )
            rows.append(
                {key: r[key] for key in ("n", "a", "rate", "kind", "degree")}
                | values
                | dict(max_relative=diff)
            )
    require(len(rows) == 648, "Incomplete precision check")
    out = OUT / "order_precision"
    out.mkdir()
    write_csv(out / "scores.csv", rows)
    write_json(
        out / "manifest.json",
        dict(
            source=file_hash(Path(__file__)),
            sources={
                str(p.relative_to(ROOT)): file_hash(p)
                for p in (src, ROOT / "scripts/order_check.py")
            },
            files={"scores.csv": file_hash(out / "scores.csv")},
            mantissa_bits=fields.nmant,
        ),
    )
    print(len(rows), max(r["max_relative"] for r in rows))


if __name__ == "__main__":
    run()
