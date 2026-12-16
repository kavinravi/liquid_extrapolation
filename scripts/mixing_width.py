"""Finite horizon width bounds from the averaged power of the exact dynamics."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from harness.storage import require
from scripts import mixing_walk as w
from scripts.endpoint_study import Archive
from src.pilot import ROOT, environment
from study.run import configure

NAME = "mixing_width"
RADII = tuple(2**k for k in range(10))
REF = 1024
STEPS = 96
RANKS = np.array(sorted({w.width(r) for r in RADII} | {2**k for k in range(2, 21)}))


def compute(archive, radii=RADII, ref=REF, ranks=RANKS, steps=STEPS):
    history = {}
    numerical = []
    for extra in (1.0, 1.25):
        for r in (*radii, ref):

            def save(t, q):
                archive.save(f"q{int(100 * extra)}_{r}_{t}", energy=q)

            tic = perf_counter()
            curves = w.square_power(
                r, steps, archive=save, extra=extra, ranks=ranks if r == ref else None
            )
            previous = 1.0
            for row in curves:
                t = row["t"]
                require(-1e-12 <= row["survival"] <= previous + 1e-12, "Power increased")
                previous = row["survival"]
                change = 0.0
                if extra == 1.0:
                    history[r, t] = row
                else:
                    old = history[r, t]
                    change = max(
                        float(np.max(abs(row[k] - old[k])))
                        for k in ("survival", "top", "exit")
                        if k in row
                    )
                    require(change < 1e-10, "Padding-dependent result")
                numerical.append(
                    {k: v for k, v in row.items() if k not in ("top", "exit")}
                    | dict(period_factor=extra, change=change, elapsed_s=perf_counter() - tic)
                )
            print(extra, r, round(perf_counter() - tic, 2), flush=True)
    bounds = []
    for t in range(steps + 1):
        base = history[ref, t]
        for index, rank in enumerate(ranks):
            r = max((k for k in radii if w.width(k) <= rank), default=0)
            top = base["top"][index]
            lost = base["exit"][index]
            require(
                0 <= top <= base["survival"] + 1e-11 and lost <= 1 - base["survival"] + 1e-11,
                "Unaccounted power",
            )
            floor = max(0.0, 1.0 - top - lost - base["alias"])
            ceiling = min(1.0, 1.0 - top + base["alias"])
            streaming = 1.0 - history[r, t]["survival"] + history[r, t]["alias"] if r else 1.0
            require(
                floor <= ceiling + 1e-11 and ceiling <= streaming + 1e-11,
                "Inconsistent risk bounds",
            )
            bounds.append(
                dict(
                    t=t,
                    rank=rank,
                    lower=floor,
                    linear_upper=max(0.0, ceiling),
                    square_radius=r,
                    square_rank=w.width(r),
                    streaming_upper=max(0.0, streaming),
                    top=top,
                    exit_allowance=lost,
                )
            )
    return dict(bounds=bounds, numerical=numerical)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    archive = Archive(NAME, args.replay)
    tables = compute(archive)
    sources = [Path(__file__), Path(w.__file__), ROOT / f"notes/{NAME}.md"]
    if args.replay:
        import json

        env = json.loads((archive.out / "manifest.json").read_text())["environment"]
        require(
            env["scipy"] == scipy.__version__ and env["numpy_version"] == np.__version__,
            "Changed transform environment",
        )
    else:
        env = environment("cpu") | dict(scipy=scipy.__version__, numpy_version=np.__version__)
    archive.finish(tables, sources, steps=STEPS, radii=list(RADII), reference=REF, environment=env)
    print(len(tables["bounds"]), len(tables["numerical"]))
