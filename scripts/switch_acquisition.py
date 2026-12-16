"""Record entire query transcripts and paired population errors for one fresh draw."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import expm

import motifs
from harness.storage import require
from scripts import motifs_fit, switch_active, switch_clock_fit, switch_cover
from scripts import switch_measure as sm
from scripts.endpoint_study import Archive
from src.pilot import ROOT, environment
from study.run import configure

PILOT = "switch_acquisition"


def compare(predictions):
    rows = []
    for label, (p, q) in sm.PAIRS.items():
        y = predictions[p][0] - predictions[q][0]
        diff = predictions[p][1] - predictions[q][1]
        near_p = np.linalg.norm(predictions[p][1] - predictions[p][0], axis=1)
        near_q = np.linalg.norm(predictions[q][1] - predictions[q][0], axis=1)
        for j, split in enumerate(("probe", "clock", "short", "long", "reverse")):
            floor = np.linalg.norm(y[j]) / 2
            excess = (
                np.linalg.norm(
                    (predictions[p][1] + predictions[q][1] - predictions[p][0] - predictions[q][0])[
                        j
                    ]
                )
                / 2
            )
            change = np.linalg.norm(diff[j] - y[j]) / 2
            total = np.sqrt((near_p[j] ** 2 + near_q[j] ** 2) / 2)
            require(abs(total - np.hypot(excess, change)) < 1e-11, "Pair identity")
            rows.append(
                dict(
                    panel=label,
                    split=split,
                    floor=floor,
                    rmse=total,
                    midpoint=excess,
                    difference=change,
                    predicted=np.linalg.norm(diff[j]) / 2,
                )
            )
    return rows


def draw(book, seed):
    noise = {n: np.random.default_rng([57701, seed, n]).normal(0, sm.SIGMA, n) for n in sm.BUDGETS}
    book.save("noise", **{f"n_{n}": v for n, v in noise.items()})
    scores, pairs, acquisitions = [], [], []
    systems = {law: sm.plant(seed, law) for law in sm.LAWS}
    for law, (a, g, w, o) in systems.items():
        require(
            np.linalg.norm(a, ord=2, axis=(1, 2)).max() < sm.active.BOUND
            and np.linalg.norm(a, axis=(1, 2)).max() < motifs_fit.RADIUS,
            "Truth exceeded bound",
        )
        book.save(
            law,
            rates=a,
            sensor=g,
            probe=np.array(w),
            root=np.array(o, dtype=int),
            targets=sm.targets(a, g, w),
        )
    for tau, budget in product(sm.CLOCKS, sm.BUDGETS):
        versions = {m: {} for m in sm.METHODS}
        base = dict(seed=seed, clock_sweep=tau, budget=budget)
        for law, (a, g, w, o) in systems.items():
            tag = base | dict(system=law)
            goal = sm.targets(a, g, w)
            step = expm(tau * a)
            for shape in sm.SHAPES:
                data, trace, calls, t = sm.acquire(step, g, o, tau, shape, noise[budget])
                stem = f"t{int(100 * tau)}_{budget}_{law}_{shape}"
                book.save(stem, **trace)
                acq = tag | dict(
                    shape=shape,
                    queries=len(trace["directions"]),
                    orders=len(calls),
                    readings=len(trace["replies"]),
                    max_len=max(map(len, calls)),
                    measurement_s=t,
                )
                acquisitions.append(acq)
                for method, values in data.items():
                    skew = method == "rotation" or method.endswith("_skew")
                    before = perf_counter()
                    fit = sm.active.recover(values, tau, skew, o, tol=sm.TOL)
                    elapsed = perf_counter() - before
                    metrics, out = sm.score(a, g, w, tau, fit, calls, trace, goal)
                    scoring = perf_counter() - before - elapsed
                    require(
                        metrics["gap"] <= sm.TOL**2
                        and np.max(np.linalg.eigvalsh(fit["rates"] + fit["rates"].swapaxes(1, 2)))
                        < 1e-10,
                        "Uncertified solution",
                    )
                    book.save(stem + "_" + method, **values, **fit, **out)
                    scores.append(
                        acq
                        | dict(
                            method=method, skew=skew, solve_s=elapsed, forecast_s=scoring, **metrics
                        )
                    )
                    versions[method][law] = goal, out["predictions"]
        for method, forecasts in versions.items():
            require(tuple(forecasts) == sm.LAWS, "Incomplete study")
            pairs.extend(base | dict(method=method) | r for r in compare(forecasts))
    return dict(scores=scores, pairs=pairs, acquisitions=acquisitions)


def run(name, seed, replay):
    start = perf_counter()
    book = Archive(f"{name}/{seed}", replay)
    if replay:
        machine = json.loads((book.out / "manifest.json").read_text())["environment"]
    else:
        machine = environment("cpu") | dict(precision="float64", scipy=scipy.__version__)
    tables = draw(book, seed)
    require(tuple(map(len, tables.values())) == (800, 1600, 400), "Incomplete design")
    sources = [
        Path(m.__file__)
        for m in (
            motifs,
            motifs.laws,
            motifs_fit,
            switch_active,
            switch_clock_fit,
            switch_cover,
            sm,
        )
    ]
    sources.extend((Path(__file__), ROOT / f"notes/{PILOT}.md"))
    if name != PILOT:
        sources.extend((ROOT / f"notes/{name}.md", ROOT / f"scripts/{name}.py"))
    book.finish(tables, sources, seed=seed, design=name, environment=machine)
    print(
        seed,
        len(tables["scores"]),
        len(tables["pairs"]),
        round(perf_counter() - start, 3),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    run(PILOT, 57649, args.replay)
