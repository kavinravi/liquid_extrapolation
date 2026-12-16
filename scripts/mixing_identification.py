"""Read the scalar training data, calibrate the physical law and score all forecasts."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

import mixing as m
from harness import TASKS
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import mixing_fit as fit, motifs_checks
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

PILOT = "mixing_identification"
FULL = PILOT + "_replication"
SEEDS = tuple(range(59101, 59133))
METHODS = ("moment", "projected", "cold", "warm", "refined")
HEADS = ("point", "gate", "soft", "ensemble")


def cases(folder, meta, seed, amp):
    cfg = meta["config"]
    task = "mixing_" + amp
    key = f"{task}/{seed}/tied"
    record = read_record(folder / "trials" / key / "attempt-001/record.json")
    ids = record["data"]
    w, _, pred = motifs_checks.trial(folder, meta["identity"], key, ids)
    bank = open_bank(folder, ids)
    truth = TASKS[task].batches(
        seed, cfg["eval_size"], cfg["training"]["steps"] * cfg["training"]["batch_size"]
    )
    require(bank.keys() == truth.keys(), "Changed conditions")
    for name in truth:
        for d, ref in zip(bank[name], truth[name], strict=True):
            np.testing.assert_array_equal(d.numpy(), ref.numpy(), strict=True)
    for kind in cfg["models"]:
        other = f"{task}/{seed}/{kind}"
        trial = read_record(folder / "trials" / other / "attempt-001/record.json")
        require(
            trial["data"] == ids and trial["study"] == meta["identity"] and trial["key"] == other,
            "Training mismatch",
        )
    x, y = bank["train"]
    queries = bank["m96"][0].numpy()
    targets = {n: bank[k][1][:, -1, 0].double().numpy() for k, n in m.LENGTHS.items()}
    for k, n in m.LENGTHS.items():
        np.testing.assert_array_equal(m.prefix(queries, n), bank[k][0].numpy())
    # Verify the archived scalar labels on the two most sensitive paths in the harness comparison.
    angle = m.phases(seed)
    check = np.argsort(abs(m.observe(queries, angle) - targets[96]))[-2:]
    for j in check:
        require(abs(m.precise(queries[j], angle) - targets[96][j]) <= 6.1e-8, "Unreliable label")
    tied = {n: pred[k][:, -1, 0].astype(float) for k, n in m.LENGTHS.items()}
    return (
        (x.numpy(), y[:, -1, 0].double().numpy(), w["weight"].double().numpy() * 4),
        queries,
        targets,
        tied,
        {k: v["key"] for k, v in ids.items()},
    )


def angle(coeff):
    return np.arctan2(coeff[:, 1], coeff[:, 0])


def learners(train, amp):
    x, y, weights = train
    tic = perf_counter()
    raw = fit.moment(x, y, amp)
    marked = angle(raw)
    init = perf_counter() - tic

    def cost(theta):
        return fit.objective(x, y, theta)

    for method, theta in zip(
        METHODS, (marked, angle(weights), np.zeros(4), marked, angle(weights)), strict=True
    ):
        start = perf_counter()
        if method in ("moment", "projected"):
            loss, _, gram = cost(theta)
            arrays = dict(coeff=raw if method == "moment" else weights)
        else:
            theta, gram, arrays = fit.solve(cost, theta)
            loss = arrays["trace"][arrays["accepted"][-1], 4]
        cov = m.NOISE**2 * np.linalg.inv(gram)
        elapsed = perf_counter() - start
        row = dict(
            method=method,
            train_rmse=np.sqrt(loss / len(x)),
            moment_s=init if method in ("moment", "warm") else 0.0,
            fit_s=elapsed,
        )
        yield row, theta, cov, arrays


def score(pred, truth):
    err = pred - truth
    return dict(mse=np.mean(err**2), rmse=np.sqrt(np.mean(err**2)), peak=np.max(abs(err)))


def assess(archive, stem, tags, queries, targets, draws, theta, cov, full=True, *, source=None):
    start = perf_counter()
    pred = dict(fit.forecasts(queries, theta, cov, targets))
    split = perf_counter()
    if full:
        members = dict(fit.ensemble(queries, theta, cov, targets, draws))
    timing = dict(
        point_gate_soft_s=split - start, members_s=perf_counter() - split if full else 0.0
    )
    rows, outputs = [], {}
    for n, y in targets.items():
        info = pred[n]
        if full:
            info.update(particles=members[n], ensemble=members[n].mean(1))
        if source is not None:
            info.update(native=source[n])
        outputs.update({f"{k}_{n}": d for k, d in info.items()})
        keep = info["kept"]
        for key in (HEADS if full else ("point",)) + (("native",) if source is not None else ()):
            p = info[key]
            require(np.isfinite(p).all(), "Nonfinite forecast")
            rows.append(
                tags
                | dict(
                    length=n,
                    head=key,
                    zero=np.mean(y * y),
                    coverage=keep.mean(),
                    kept_mse=np.mean(keep * (p - y) ** 2),
                    dropped_mse=np.mean((~keep) * (p - y) ** 2),
                    **score(p, y),
                )
            )
    archive.save(stem, theta=theta, covariance=cov, **outputs)
    return rows, timing


def run(seed, replay, metadata):
    pilot = seed == 59091
    parent = "mixing_pilot" if pilot else "mixing_replication"
    name = PILOT if pilot else FULL
    folder = LOCAL / parent
    meta = read_manifest(folder)
    plan = OUT / parent / "plan.json"
    require(
        meta == json.loads(plan.read_text()) and seed in meta["config"]["seeds"], "Study mismatch"
    )
    archive = Archive(f"{name}/{seed}", replay)
    draws = np.random.default_rng([59021, seed]).normal(size=(16, 4))
    truth = m.phases(seed)
    archive.save("system", draws=draws, theta=truth)
    rows, stats, keys = [], [], {}
    with m.installed():
        for panel, amp in m.AMPLITUDES.items():
            train, queries, targets, tied, keys[panel] = cases(folder, meta, seed, panel)
            for r, theta, cov, arrays in learners(train, amp):
                method = r["method"]
                stem = panel + "_" + method
                tag = dict(seed=seed, panel=panel, method=method)
                archive.save(stem + "_fit", **arrays)
                scores, elapsed = assess(
                    archive,
                    stem,
                    tag,
                    queries,
                    targets,
                    draws,
                    theta,
                    cov,
                    full=method == "warm",
                    source=tied if method == "projected" else None,
                )
                error = np.angle(np.exp(1j * (theta - truth)))
                stats.append(
                    tag
                    | r
                    | elapsed
                    | dict(
                        error=np.linalg.norm(error),
                        standardized=error @ np.linalg.solve(cov, error),
                        rms_phase_sd=np.sqrt(np.trace(cov) / 4),
                    )
                )
                rows.extend(scores)
    require(len(rows) == 2 * 9 * len(m.LENGTHS), "Missing forecasts")
    sources = [
        Path(__file__),
        Path(m.__file__),
        Path(fit.__file__),
        Path(motifs_checks.__file__),
        metadata,
        plan,
        ROOT / f"notes/{PILOT}.md",
    ]
    if not pilot:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(
        dict(estimates=stats, scores=rows), sources, study=meta["identity"], seed=seed, keys=keys
    )
    print(seed, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else FULL
    seeds = (59091,) if pilot else SEEDS[args.worker :: 4]
    metadata = OUT / name / f"environment_{args.worker or 0}.json"
    if not args.replay:
        metadata.parent.mkdir(exist_ok=True)
        with metadata.open("x") as f:
            json.dump(
                environment("cpu")
                | dict(scipy=scipy.__version__, precision="float64", seed_list=seeds),
                f,
                indent=2,
            )
    for seed in seeds:
        run(seed, args.replay, metadata)
