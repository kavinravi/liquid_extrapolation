"""Freeze the trained velocity networks and test nested reductions on independent command pairs."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import impact as i
from harness import TASKS
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from scripts import impact_projection as p, mixing_response as r, mixing_twins as twins
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure, file_hash

PILOT = "impact_reduction"
FULL = PILOT + "_replication"
SEEDS = tuple(range(60101, 60133))


def frozen(folder, meta, panel, seed, kind):
    task = f"impact_{panel}"
    key = f"{task}/{seed}/{kind}"
    base = folder / "trials" / key / "attempt-001"
    rec = read_record(base / "record.json")
    cfg = meta["config"]
    path = base / "weights.pt"
    require(
        rec["study"] == meta["identity"]
        and rec["key"] == key
        and rec["attempt"] == 1
        and rec["status"] == "ok"
        and rec["updates"] == cfg["training"]["steps"]
        and file_hash(path) == rec["files"][path.name],
        "Parent fit missing or changed",
    )
    model = initialize(TASKS[task], cfg["models"][kind], cfg["training"]["width"], seed, "cpu")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.double().eval().net, rec["files"][path.name]


def options(kind):
    return ("native",) + (p.HEADS if kind in p.NETS else () if kind == "tied" else p.HEADS[3:])


def inputs(seed, theta, n=p.PAIRS):
    bank = {}
    for level, A in i.m.AMPLITUDES.items():
        samples, _ = r.sample(seed, A, n)
        x = samples.reshape(-1, 32, 12)
        bank[level] = (torch.from_numpy(x), torch.from_numpy(twins.targets(x, theta)))
    a, b = [x for x, _ in bank.values()]
    require(
        torch.equal(a[..., :6], b[..., :6]) and torch.equal(a[..., 8:], b[..., 8:]),
        "Unpaired controls",
    )
    return bank


def wide(x, weights):
    a = x.numpy()
    w = weights.numpy()
    if w.ndim == 2:
        w = w[a[:, :, 2:6].argmax(-1)]
    z = a[:, 0, :2].astype(np.longdouble)
    result = np.empty(a.shape[:2])
    row = np.arange(len(x))
    query = a[:, 0, 8:10].argmax(-1)
    for t in range(a.shape[1]):
        v = np.c_[np.cos(z), np.sin(z)]
        field = w[:, t].reshape(-1, 2, 2, 4)
        z += np.einsum("bijk,bj,bk->bi", field, a[:, t, 6:8], v) * a[:, t, -1:]
        result[:, t] = np.sqrt(np.longdouble(2)) * np.cos(z[row, query] + a[:, t, 10])
    return result


def assess(net, bank, goal, tag, arrays):
    panel = tag["panel"]
    x = bank[panel][0]
    t0 = perf_counter()
    weights = p.coefficients(net, x)
    t1 = perf_counter()
    options0 = dict(native=weights)
    if tag["model"] == "tied":
        mean = weights
        training = mean[None, None]
        source = torch.arange(4) // 2
    else:
        base, mean, training = p.collapse(net)
        extra, source = p.project(mean)
        options0.update(base, **extra)
    t2 = perf_counter()
    require(tuple(options0) == options(tag["model"]), "Incomplete reductions")
    arrays["training"] = training.numpy()
    fit = tag | dict(
        **p.local_effects(training, mean, goal, i.m.AMPLITUDES[panel]),
        missed_axes=int((source != torch.arange(4) // 2).sum()),
        coeff_s=t1 - t0,
        projection_s=t2 - t1,
    )
    scores = []
    for name, w in options0.items():
        arrays["w_" + name] = w.numpy()
        for test, (xt, y) in bank.items():
            start = perf_counter()
            pred = p.predictor(xt, w)
            elapsed = perf_counter() - start
            gap = np.abs(pred.numpy() - wide(xt, w))
            require(gap.max() < 1.0e-4, "Check trajectory arithmetic")
            if name == "native":
                orig = net(xt[:32])[..., 0]
                require(
                    (orig - pred[:32]).abs().max().item() < 1.0e-5, "Factorization disagreement"
                )
                arrays[test + "_direct"] = orig.numpy()
            arrays[test + "_" + name] = pred.numpy()
            arrays[test + "_" + name + "_gap"] = gap
            for row in p.scores(pred, y):
                t = row["t"]
                v = w[:, t - 1] if w.ndim == 3 else w[xt[:, t - 1, 2:6].argmax(1)]
                target = goal[xt[:, t - 1, 2:6].argmax(1)]
                scores.append(
                    tag
                    | dict(
                        head=name,
                        test=test,
                        **row,
                        error=p.distance(v, target),
                        max_gap=gap[:, t - 1].max(),
                        path_s=elapsed,
                    )
                )
    return fit, scores


@torch.inference_mode()
def run(folder, meta, seed, name, worker, replay):
    archive = Archive(f"{name}/{seed}", replay)
    theta = i.m.phases(seed)
    goal = p.true_table(theta)
    fits, scores = [], []
    bank = inputs(seed, theta)
    for level, (x, y) in bank.items():
        archive.save(level, x=x.numpy(), y=y.numpy())
    for panel in i.PANELS:
        level, design = panel.split("_")
        for kind in p.PARENTS:
            net, sha = frozen(folder, meta, panel, seed, kind)
            tag = dict(seed=seed, panel=level, design=design, model=kind)
            arrays = {}
            fit, rows = assess(net, bank, goal, tag, arrays)
            fits.append(fit | dict(weights=sha))
            scores.extend(rows)
            archive.save(f"{panel}_{kind}", **arrays)
        print(seed, panel, len(scores), flush=True)
    require(len(fits) == 36 and len(scores) == 1584, "Incomplete reduction")
    sources = [
        Path(__file__),
        ROOT / f"notes/{PILOT}_pilot.md",
        OUT / name / f"environment_{worker}.json",
        OUT / folder.name / "plan.json",
        *[Path(m.__file__) for m in (i, i.m, p, p.models, r, twins)],
    ]
    if name == FULL:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(
        dict(estimates=fits, scores=scores),
        sources,
        study=meta["identity"],
        seed=seed,
        pairs=p.PAIRS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else FULL
    folder = LOCAL / ("impact_pilot" if pilot else "impact_replication")
    meta = read_manifest(folder)
    require(meta == json.loads((OUT / folder.name / "plan.json").read_text()), "Plan mismatch")
    worker = args.worker or 0
    seeds = (60091,) if pilot else SEEDS[worker::4]
    if not args.replay:
        (OUT / name).mkdir(exist_ok=True)
        with (OUT / name / f"environment_{worker}.json").open("x") as f:
            json.dump(environment("cpu") | dict(seeds=seeds), f, indent=2)
    with i.installed():
        for seed in seeds:
            run(folder, meta, seed, name, worker, args.replay)
