"""Certify the fixed-probe ambiguity on an exactly representable physical slice."""

import math
from functools import lru_cache
from pathlib import Path


from scripts.compare import write_csv
from scripts.rounding import setup, trajectory
from scripts.sign_decoder import RADIUS, SCALE, STEPS
from scripts.sign_feedback import LENGTH, acquire
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

A, B = 23 << 21, 51 << 20
N = 64
H = 1 / 128


def parameters(k):
    if not A <= k <= B:
        raise ValueError("Outside parameter slice")
    t = k / (1 << 26)
    return t**2, 11 / 8, t


def constants():
    r = RADIUS / SCALE + 2**-42
    p, q = (9 * 9.04 + 5.58) / 8, 8 * (9.04 + 5.58)
    lam, sensitivity = 1.248, 0.205
    group = math.ceil((B - A + 1) / (4 * (7 + STEPS) + 1))
    gap = (group - 1) / 2**26
    bound = 12000 * 2 * r * lam ** (-STEPS) / (1 - sensitivity / (lam - 1))
    g = 11 / 8
    b = (1 + g) * math.sqrt(g)
    assert all(
        2 / x / 1.25**3 * (1 + 4.34 * x**2) ** 1.5 < limit
        for x, limit in ((1 / 8, 9.04), (3 / 8, 5.58))
    )
    assert 1.5**3 / 2 * p < 19 and 9 / 4 * (q + 4.34 * p) < 380
    assert 1.25 / (1 + 4.34 * r**2) ** 1.5 > lam
    assert 19 * r + 0.75 * 380 * r**3 < sensitivity < lam - 1
    assert bound < 4.2e-19 < 2**-54
    assert 2 * (23 / 32) * (3 / 8) / (1 + 0.65 * 1.65 * (3 / 8) ** 2 / math.sqrt(g)) ** 1.5 > 0.4
    assert g / (1 + b * 0.04) ** 1.5 > 1.17 and 0.2 * g / math.sqrt(1 + b * 0.04) - H > 0.2
    assert 0.4 * gap * 1.16**N > 0.45 and (0.2 - r) / 2 > 0.0946
    return dict(
        count=B - A + 1, guaranteed_group=group, exact_bound=bound, prediction_floor=(0.2 - r) / 2
    )


def positions(k, pulse, mode):
    fixed = setup(parameters(k), len(pulse))
    units = [int(c) * (fixed[1] // 128) for c in pulse]
    for j, q in enumerate(trajectory(fixed, units, mode)):
        if j >= 2 and not j % 2:
            if abs(q) <= 1 << (j + 9):
                raise ArithmeticError("Uncertain sign")
            yield q / fixed[1]


def scripts(k):
    data, _ = acquire(parameters(k), "clean", 0, True)
    for pulse, mode in zip(data["pulse"].reshape(4, -1), data["mode"].reshape(4, -1), strict=True):
        for start in range(0, 21, 3):
            yield pulse[start : start + 3], mode[start : start + 3]
        yield pulse[21:], mode[21:]


def readouts(k, designs):
    result = []
    for pulse, mode in designs:
        values = list(positions(k, pulse, mode))
        result.extend(values[:-1] if len(pulse) > 3 else values)
    return result


def word(values):
    return "".join("+" if x > 0 else "-" for x in values)


def groups(first, last, query):
    """Each bit is monotone on the slice, so equal endpoint words certify a whole interval."""

    @lru_cache(maxsize=None)
    def response(k):
        return query(k)

    pending = [(first, last)]
    merged = []
    while pending:
        a, b = pending.pop()
        start = response(a)
        if start == response(b):
            if merged and merged[-1][2] == start:
                merged[-1] = (merged[-1][0], b, start)
            else:
                merged.append((a, b, start))
        else:
            mid = (a + b) // 2
            pending.extend(((mid + 1, b), (a, mid)))
    return merged


def run():
    folder = OUT / "sign_witness"
    summary = constants()
    # Freeze the entire control script on the midpoint, then replay without using any new signs.
    design = list(scripts((A + B) // 2))
    assert len(design) == 32 and sum(len(x) for x, _ in design) == 1888
    classes = groups(A, B, lambda k: word(readouts(k, design)))
    assert sum(b - a + 1 for a, b, _ in classes) == B - A + 1 and len(classes) <= 925
    a, b, bits = max(classes, key=lambda c: c[1] - c[0])
    assert b - a + 1 >= summary["guaranteed_group"]
    fixed = [readouts(k, design) for k in (a, b)]
    assert len(bits) == 924 and word(fixed[0]) == word(fixed[1]) == bits

    u, m = list(scripts(a))[15]
    assert len(u) == LENGTH and u[0] == 48 and m[1] == 0
    test = u[: 3 + 2 * N], m[: 3 + 2 * N]
    left, right = (list(positions(k, *test)) for k in (a, b))
    floor = abs(left[-1] - right[-1]) / 2
    assert max(map(abs, left)) <= RADIUS / SCALE and floor > 0.0946
    summary.update(
        groups=len(classes),
        largest=b - a + 1,
        fixed_bits=len(bits),
        first=a,
        last=b,
        left=parameters(a),
        right=parameters(b),
        observed_floor=floor,
    )
    folder.mkdir(exist_ok=True)
    write_csv(
        folder / "classes.csv",
        [dict(first=i, last=j, count=j - i + 1, signs=s) for i, j, s in classes],
    )
    write_csv(
        folder / "fixed.csv",
        [
            dict(bit=i, q_a=x, q_b=y, sign=bits[i])
            for i, (x, y) in enumerate(zip(*fixed, strict=True))
        ],
    )
    write_csv(
        folder / "predictions.csv",
        [
            dict(cycle=j, q_a=x, q_b=y, half_gap=abs(x - y) / 2)
            for j, (x, y) in enumerate(zip(left, right, strict=True))
        ],
    )
    write_csv(
        folder / "commands.csv",
        [
            dict(trial=k, step=j, pulse=int(x), mode=int(y))
            for k, (pulse, mode) in enumerate([*design, test])
            for j, (x, y) in enumerate(zip(pulse, mode, strict=True))
        ],
    )
    write_json(folder / "result.json", summary)
    sources = [
        Path(__file__),
        ROOT / "notes/sign_feedback.md",
        *(ROOT / f"scripts/{k}.py" for k in ("sign_feedback", "sign_decoder", "rounding")),
    ]
    write_json(
        folder / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={p.name: file_hash(p) for p in [*folder.glob("*.csv"), folder / "result.json"]},
        ),
    )
    print(summary)


if __name__ == "__main__":
    run()
