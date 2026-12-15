"""Generate binary-feedback oscillator transcripts, then fit using only their sign bits."""

import csv
import math
from pathlib import Path

import numpy as np

from scripts.compare import write_csv
from scripts.identify_rounded import COHORTS, systems
from scripts.rounding import setup, trajectory
from scripts.sign_decoder import PROBES, STEPS, bisect, bounds, decode
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import file_hash, write_json

BUDGETS = (0, 16, 32, 64, 96, 128, 160, 192, STEPS)
SENSORS = ("clean", "bias", "uniform", "opposed")
LENGTH = 3 + 2 * STEPS
LIMIT = 2**-42
PAIRS = [OUT / (k + "_twins/scores.csv") for k in COHORTS]
FIX = OUT / "resonance_replication_recheck/attempts.csv"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def cases():
    yield from systems()
    fixes = {r["seed"]: r for r in read(FIX) if r["certified"] == "True"}
    for path in PAIRS:
        for r in read(path):
            other = r if r["certified"] == "True" else fixes[r["seed"]]
            yield (
                "alternate",
                int(r["seed"]),
                (float(r["d"]), float(other["alternate"]), float(r["eta"])),
            )


def native(params, pulses, modes):
    d, g, eta = params
    scales = (math.sqrt(d / g), math.sqrt(g / d))
    q = v = 0.0
    for pulse, m in zip(pulses, modes, strict=True):
        s = scales[m]
        r = math.sqrt(d / (1 + eta * (s * q * q + v * v / s)))
        q, v = pulse / 128 + r * v / s, -r * s * q
        yield q


def pair_error(fixed, x, mode, pulse, result):
    """Recompute one pair, starting at the actual binary64 input, with integer enclosures."""
    unit = fixed[1]

    def encode(y):
        a, b = y.as_integer_ratio()
        if b > unit:
            raise ArithmeticError("Insufficient dyadic precision")
        return a * (unit // b)

    cmds = (encode(x), 0, pulse * (unit // 128))
    _, _, q = trajectory(fixed, cmds, (0, mode, 0))
    return abs(encode(result) - q) + (1 << 11)


def acquire(params, sensor, seed, exact):
    fixed = setup(params, LENGTH)
    pair = setup(params, 3)
    unit = fixed[1]
    rng = np.random.default_rng(38_720_000 + seed)
    ticks = 1 << 22
    signs, noise, commands = [], [], []
    margins, errors = [], []

    def trial(mode, x, pulse, steps):
        # The generator consumes one command at a time. Only earlier signs set later pulses.
        codes = [int(128 * x), 0, pulse] + [0] * (steps * 2)
        modes = [0, mode, 0] + [1, 0] * steps
        if exact:
            states = trajectory(fixed, (u * (unit // 128) for u in codes), modes)
        else:
            states = native(params, codes, modes)
        observed = []
        last = x
        for j, state in enumerate(states):
            q = state / unit if exact else state
            commands.append((codes[j], modes[j], q))
            if j < 2 or j % 2:
                continue
            if not exact:
                errors.append(pair_error(pair, last, modes[j - 1], codes[j], q))
                last = q
            if steps and j == len(codes) - 1:
                continue
            delta = {
                "clean": 0,
                "bias": ticks,
                "opposed": -ticks if q >= 0 else ticks,
                "uniform": int(rng.integers(-ticks, ticks + 1)),
            }[sensor]
            if exact:
                z = state + delta * (unit >> 31)
                slack = (abs(z) - (1 << (j + 9))) / unit
                if slack <= 0:
                    raise ArithmeticError("Uncertified decision")
                margins.append(slack)
            else:
                z = state + delta / (1 << 31)
            bit = 1 if z >= 0 else -1
            observed.append(bit)
            noise.append(delta)
            if steps:
                codes[j + 2] = bit
        return observed

    for i, x in PROBES:
        bits = []
        for _ in range(7):
            lo, hi = bisect(bits)
            bits.extend(trial(i, x, (lo + hi) // 2, 0))
        pulse, _ = bisect(bits)
        bits.extend(trial(i, x, pulse, STEPS))
        signs.append(bits)
    if max(errors, default=0) > pair[1] >> 42 or len(commands) != 1888 or len(noise) != 924:
        raise ValueError("Invalid acquisition or process errors too large")
    pulse, mode, q = zip(*commands, strict=True)
    arrays = dict(
        pulse=np.array(pulse, np.int8),
        mode=np.array(mode, np.int8),
        q=np.array(q),
        signs=np.array(signs, np.int8),
        noise=np.array(noise, np.int32),
        slack=np.array(margins),
        pair_bound=np.array([e / pair[1] for e in errors]),
    )
    return arrays, dict(
        slack=min(margins, default=None), worst_dynamic=max(errors, default=0) / pair[1]
    )


def evaluate(params, bits, cycles, disturbance):
    try:
        boxes, passes = decode(bits[:, : 7 + cycles], disturbance=disturbance)
    except ArithmeticError as error:
        return dict(covered=False, recovered=False, unique=False, failure=str(error)), None
    row = dict(passes=passes, covered=True, recovered=True, unique=True)
    for name, box, value in zip(("d", "g", "eta"), boxes, params, strict=True):
        estimate, unique = box.estimate()
        row["covered"] &= box.lo <= value <= box.hi
        row["recovered"] &= estimate == value
        row["unique"] &= unique
        row[name + "_mid"] = estimate
        row[name + "_width"] = float(box.hi - box.lo)
    row["width"] = max(row[k + "_width"] for k in ("d", "g", "eta"))
    return row, [bounds(box) for box in boxes]


def run():
    folder = OUT / "sign_feedback"
    raw = ROOT / "results/local/sign_feedback/raw"
    bank = list(cases())
    if len(bank) != 184 or len({v for _, _, v in bank}) != 184:
        raise ValueError("Unexpected parameter bank")
    folder.mkdir(exist_ok=True)
    raw.mkdir(parents=True, exist_ok=False)
    scores, words = [], []
    for cohort, seed, params in bank:
        for sensor in SENSORS:
            for exact in (True, False):
                data, diag = acquire(params, sensor, seed, exact)
                spec = dict(cohort=cohort, seed=seed, sensor=sensor, exact=exact)
                for (mode, x), bits in zip(PROBES, data["signs"], strict=True):
                    word = "".join("+" if s == 1 else "-" for s in bits)
                    words.append(dict(**spec, mode=mode, x=x, signs=word))
                intervals = []
                for cycles, error in [(n, 0) for n in BUDGETS] + [(STEPS, LIMIT)]:
                    result, box = evaluate(params, data["signs"], cycles, error)
                    scores.append(
                        dict(
                            **spec,
                            cycles=cycles,
                            disturbance=error,
                            d=params[0],
                            g=params[1],
                            eta=params[2],
                            **diag,
                            **result,
                        )
                    )
                    intervals.append(box or [(0, 0)] * 3)
                np.savez_compressed(
                    raw / f"{cohort}-{seed}-{sensor}-{int(exact)}.npz",
                    **data,
                    bounds=np.asarray(intervals, dtype="S40"),
                )
        print(cohort, seed, flush=True)
    write_csv(folder / "scores.csv", scores)
    write_csv(folder / "words.csv", words)
    inputs = [
        Path(__file__),
        ROOT / "notes/bit_protocol.md",
        *PAIRS,
        FIX,
        ROOT / "resonance/__init__.py",
        *(ROOT / f"configs/{k}.json" for k in COHORTS),
        *(
            ROOT / f"scripts/{k}.py"
            for k in ("sign_decoder", "excitation", "rounding", "identify_rounded")
        ),
    ]
    write_json(
        folder / "manifest.json",
        dict(
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in inputs},
            files={p.name: file_hash(p) for p in folder.glob("*.csv")}
            | {"raw/" + p.name: file_hash(p) for p in raw.glob("*.npz")},
        ),
    )


if __name__ == "__main__":
    run()
