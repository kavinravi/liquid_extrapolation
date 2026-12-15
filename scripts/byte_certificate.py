"""Integer dynamics and exact, adversarially rounded one-step cap checks."""

import json
from fractions import Fraction
from pathlib import Path

from scripts.compare import write_csv
from scripts.simplex_certificate import S, distinguish, enclosed
from scripts.soft_witness import verify
from src.pilot import ROOT
from study.run import file_hash, write_json


def nearest(p, d):
    a, b = [(2 * d * v + S) // (2 * S) for v in p]
    if a != b:
        raise ArithmeticError("Ambiguous transition coefficient")
    return a


def quantize(item, bits):
    if bits not in range(4, 9):
        raise ValueError("Expected a 4- to 8-bit state")
    d = (1 << bits) - 1
    table = [
        [[nearest(v, d) for v in enclosed(row, item["scale"])] for row in a]
        for a in item["weights"]
    ]
    weights = [[Fraction(v) for v in row] for row in item["decoder"]]
    maximum = max(abs(x) for row in weights for x in row)
    if not maximum:
        raise ValueError("Empty decoder")
    readout = [[round((d // 2) * v / maximum) for v in row] for row in weights]
    return d, table, readout


def vertices(d, table, rule):
    for a, op in enumerate(rule):
        for b, mix in enumerate(table):
            rows = [
                [(d - 1) * v + w for v, w in zip(x, y, strict=True)]
                for x, y in zip(table[a], mix, strict=True)
            ]
            for i, dest in enumerate(op):
                for j, row in enumerate(rows):
                    p = [(d - 2) * v + 2 * w for v, w in zip(rows[i], row, strict=True)]
                    target = p.pop(dest)
                    yield (a, i, b, j), target, p


def choose(d, table, readout, rule, colors):
    n = len(colors)
    if (
        n < 2
        or len(readout) != n
        or len(table) != len(rule)
        or any(
            len(a) != n or any(len(row) != n or any(v < 0 or v > d for v in row) for row in a)
            for a in table
        )
    ):
        raise ValueError("Invalid integer weights")
    margin = min(
        (d - 2) * (row[c] - row[k]) + 2 * (other[c] - other[k])
        for row, c in zip(readout, colors, strict=True)
        for k in range(len(row))
        if k != c
        for other in readout
    )
    result = dict(power=None, margin=margin, corner=None)
    if margin <= 0:
        return result
    caps = list(vertices(d, table, rule))

    def violation(q):
        for corner, target, rest in caps:
            if not target or (d - 1) * sum(v**q for v in rest) > target**q:
                return corner
        return None

    if (corner := violation(64)) is not None:
        return result | dict(corner=corner)
    lo, hi = 0, 64
    while hi - lo > 1:
        q = (lo + hi) // 2
        if violation(q) is None:
            hi = q
        else:
            lo = q
    return result | dict(power=hi, corner=violation(lo) if lo else None)


def step(state, command, table, power):
    d = sum(state)
    if not d or sum(command) != d or min(*state, *command) < 0 or not 1 <= power <= 64:
        raise ValueError("Invalid integer input")
    masses = [0] * len(state)
    for weight, action in zip(command, table, strict=True):
        for v, row in zip(state, action, strict=True):
            if weight and v:
                for j, x in enumerate(row):
                    masses[j] += weight * v * x
    mass = [x**power for x in masses]
    total = sum(mass)
    if not total:
        raise ValueError("Zero response")
    h = [d * x // total for x in mass]
    for j in sorted(range(len(h)), key=lambda k: -(d * mass[k] % total))[: d - sum(h)]:
        h[j] += 1
    return h


def argmax(row):
    return max(range(len(row)), key=row.__getitem__)


def analyze(item):
    verify(item)
    rule = [[argmax(row) for row in a] for a in item["weights"]]
    colors = [argmax(row) for row in item["decoder"]]
    out = []
    for bits in range(4, 9):
        d, table, decoder = quantize(item, bits)
        result = choose(d, table, decoder, rule, colors)
        if result["power"]:
            if distinguish((rule, colors), item["target"]) is not None:
                raise ValueError("Wrong discrete rule")
            i = item["sequence"][0]
            state = [int(j == i) * d for j in range(len(colors))]
            for symbol in item["sequence"][1:]:
                command = [int(a == symbol) * d for a in range(len(rule))]
                state = step(state, command, table, result["power"])
                i = rule[symbol][i]
                if state[i] < d - 2 or sum(state) != d:
                    raise ArithmeticError("State left cap")
            z = [
                sum(x * w for x, w in zip(state, col, strict=True))
                for col in zip(*decoder, strict=True)
            ]
            if argmax(z) != item["correct"]:
                raise ArithmeticError("Unexpected decoded label")
        out.append(dict(bits=bits, **result))
    return out


def main():
    base = ROOT / "results/sweeps/sparse_pilot"
    src = base / "witnesses.json"
    rows = []
    for key, item in json.loads(src.read_text())["fits"].items():
        for result in analyze(item):
            rows.append(dict(key=key, trial=item["trial"], real_bound=item["selected"], **result))
    output = base / "integers.csv"
    write_csv(output, rows)
    meta = {
        str(p.relative_to(ROOT)): file_hash(p)
        for p in (
            src,
            output,
            Path(__file__).resolve(),
            ROOT / "scripts/simplex_certificate.py",
            ROOT / "scripts/soft_witness.py",
            ROOT / "notes/integer_execution.md",
        )
    }
    write_json(base / "integers.json", meta)


if __name__ == "__main__":
    main()
