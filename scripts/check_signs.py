"""Check recovered coefficients from just the exported sign words using the scalar pair map."""

import csv
import math
from pathlib import Path

from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from study.run import file_hash, write_json

UNIT = 1 << 288
H = UNIT // 128


def pair(d, g, eta, i):
    def integer(x):
        a, b = x.as_integer_ratio()
        if b > UNIT:
            raise ValueError("Expected dyadic parameter")
        return a * (UNIT // b)

    a = integer(g if i else d)
    other = integer(d if i else g)
    curve = math.isqrt(((UNIT + a) * integer(eta)) ** 2 * a // (other * UNIT**2))

    def endpoint(x, upper):
        if x == 0:
            return 0
        # Magnitudes decrease in b. Choose its endpoint jointly with the output sign.
        small = (x > 0) == upper
        b = curve + int(small)
        magnitude = math.isqrt((a * x) ** 2 * UNIT // (UNIT**3 + b * x * x)) + int(not small)
        return magnitude if x < 0 else -magnitude

    def step(box, code):
        lo, hi = box
        return endpoint(hi, False) + H * code, endpoint(lo, True) + H * code

    return step


def first_conflict(params, mode, x, word):
    d, g, eta = params
    if not (0.50 <= d <= 0.65 and 1.25 <= g <= 1.5 and 0.35 <= eta <= 1):
        raise ValueError("Outside parameter box")
    if len(word) != 231 or not set(word) <= {"+", "-"}:
        raise ValueError("Expected 231 sign symbols")
    if mode not in (0, 1) or x not in (0.125, 0.375):
        raise ValueError("Invalid probe")
    initial = pair(*params, mode)
    growth = pair(*params, 1)
    start = int(x * UNIT)

    def possible(box, positive):
        lo, hi = box
        if lo > hi or hi - lo > UNIT >> 110:
            raise ArithmeticError("Invalid enclosure")
        left, right = (lo, hi) if positive else (-hi, -lo)
        if left >= -H // 4:
            return True
        if right < -H // 4:
            return False
        raise ArithmeticError("Uncertain threshold")

    a, c = 0, 72
    for j, bit in enumerate(word[:7]):
        code = (a + c) // 2
        if not possible(initial((start, start), code), bit == "+"):
            return j + 1
        if bit == "+":
            c = code
        else:
            a = code
    state = initial((start, start), a)
    for j, bit in enumerate(word[7:], 8):
        if not possible(state, bit == "+"):
            return j
        state = growth(state, 1 if bit == "+" else -1)
    return None


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run():
    folder = OUT / "sign_feedback"
    files = [folder / "words.csv", folder / "scores.csv"]
    words = {}
    for r in read(files[0]):
        if r["exact"] == "True":
            key = (r["cohort"], r["seed"], r["sensor"])
            inputs = words.setdefault(key, {})
            probe = (int(r["mode"]), float(r["x"]))
            if probe in inputs:
                raise ValueError("Duplicate probe")
            inputs[probe] = r["signs"]
    estimates = {}
    for r in read(files[1]):
        if r["exact"] == "True" and r["cycles"] == "224" and float(r["disturbance"]) == 0:
            key = r["cohort"], r["seed"], r["sensor"]
            if key in estimates or r["unique"] != "True":
                raise ValueError(f"No unique estimate {key}")
            estimates[key] = tuple(float(r[n + "_mid"]) for n in ("d", "g", "eta"))
    if len(words) != 736 or words.keys() != estimates.keys():
        raise ValueError("Incorrect transcript inventory")
    results = []
    for key, group in words.items():
        cohort, seed, sensor = key
        if len(group) != 4:
            raise ValueError("Missing probe")
        alt = estimates.get(("alternate", seed, sensor)) if cohort != "alternate" else None
        found = False
        for (i, x), word in group.items():
            if first_conflict(estimates[key], i, x, word):
                raise ArithmeticError(f"Incompatible coefficient {key}")
            conflict = first_conflict(alt, i, x, word) if alt else None
            found |= bool(conflict)
            results.append(
                dict(
                    cohort=cohort,
                    seed=seed,
                    sensor=sensor,
                    mode=i,
                    x=x,
                    checked=len(word),
                    alternate=bool(alt),
                    first_conflict=conflict,
                )
            )
        if alt and not found:
            raise ArithmeticError(f"Alternate still feasible {key}")
    if sum(r["alternate"] for r in results) != 384:
        raise ValueError("Unexpected pair count")
    dest = OUT / "sign_checks"
    dest.mkdir(exist_ok=True)
    write_csv(dest / "scores.csv", results)
    write_json(
        dest / "manifest.json",
        dict(
            sources={
                str(p.relative_to(OUT.parents[1])): file_hash(p) for p in [Path(__file__), *files]
            },
            files={"scores.csv": file_hash(dest / "scores.csv")},
        ),
    )
    print(len(words), "transcripts,", sum(r["checked"] for r in results), "bits checked")


if __name__ == "__main__":
    run()
