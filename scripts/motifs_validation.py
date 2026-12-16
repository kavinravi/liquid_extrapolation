"""Evaluate the frozen proposal rules on 96 previously unused draws."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

import motifs
from harness.storage import require
from scripts import motifs_window as window
from scripts.readout_study import Archive
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

gn, rec, prev = window.gn, window.rec, window.prev
NAME = "motifs_validation"
SEEDS = tuple(range(57801, 57897))
MODELS = ("clean", "final", "mean", "projected", "proposals", "selected")
N, TEST = 32768, 256


def estimates(final, trace):
    block = np.mean(trace["residual"].reshape(16, -1) ** 2, axis=1)
    count = window.window(block[8:])
    mean, _ = window.batch.aggregate(trace | {"final": final}, False)
    projected = gn.constrain(trace["proposal"][64:].mean(0), "direct")
    proposal, data = window.batch.aggregate(trace, True)
    selected = gn.constrain(data["values"][-count:].mean(0), "direct")
    if count == 64:
        np.testing.assert_array_equal(proposal, selected, strict=True)
    return (
        dict(final=final, mean=mean, projected=projected, proposals=proposal, selected=selected),
        count,
        block,
    )


def learn(archive, stem, seed, x, t, order, y, noise):
    initial = gn.initial(seed, "direct")
    results, info = {}, {}
    for label, values in (("clean", y), ("final", y + noise)):
        tic = perf_counter()
        theta, trace = gn.fit(initial, "direct", x, order, t, values)
        results[label] = theta
        extra = {}
        if label == "final":
            estimates0, count, block = estimates(theta, trace)
            results.update(estimates0)
            extra.update(block=block, count=np.asarray(count))
        elapsed = perf_counter() - tic
        info[label] = dict(fit_s=elapsed, accepted=int(trace["accepted"].sum()))
        archive.save(stem + "_" + label + "_trace", **trace, **extra, final=theta)
    require(tuple(results) == MODELS, "Missing estimate")
    return results, info, count


def evaluate(archive, stem, tag, bank, train, results, info, count):
    x, order, basis, y, noise = train
    test = rec.features(bank)
    target = {k: bank[k][1][:, -1, 0].double().numpy() for k in prev.SPLITS}
    zero = {"zero_" + k: prev.rms(v) for k, v in target.items()}
    true, g = motifs.physical(motifs.system(tag["seed"], tag["system"]))
    scores, probes = [], {}
    for name, theta in results.items():
        tic = perf_counter()
        rates = gn.unpack(theta, "direct")[0]
        poly = rec.fit.powers(rates)
        fitted = rec.fit.trajectory(x, order, basis, poly) @ theta[:4]
        pred = {k: rec.fit.trajectory(*v, poly) @ theta[:4] for k, v in test.items()}
        seconds = perf_counter() - tic
        error = {k: prev.rms(pred[k] - v) for k, v in target.items()}
        consistency = prev.rms(pred["mixed"] - pred["fine"])
        require(
            consistency < 1e-10 and all(np.isfinite(v) for v in error.values()), "Invalid forecast"
        )
        extra, gap = {}, {}
        if name in ("clean", "selected"):
            extra, gap = prev.native(theta, "direct", bank, pred)
        archive.save(stem + "_" + name, final=theta, rates=rates, training=fitted, **pred, **extra)
        row = tag | dict(
            model=name,
            size=count if name == "selected" else 1 if name in ("clean", "final") else 64,
            train=prev.rms(fitted - (y if name == "clean" else y + noise)),
            id_ok=bool(error["id"] < 0.5 * zero["zero_id"]),
            first=True,
            generator=np.linalg.norm(rates - true),
            sensor_error=np.linalg.norm(theta[:4] - g),
            decay=window.avg_decay(rates),
            true_decay=window.avg_decay(true),
            consistency=consistency,
            eval_s=seconds,
            **info["clean" if name == "clean" else "final"],
            **gap,
            **error,
            **zero,
        )
        scores.append(row)
        probes[name] = pred["probe"]
    return scores, probes, target["probe"]


def run(seed, replay, metadata):
    archive = Archive(f"{NAME}/{seed}", replay)
    noise = np.random.default_rng([57337, seed]).normal(size=N) * 0.1
    archive.save("noise", values=noise)
    scores, pairs = [], []
    refs, inputs = {}, {}
    for design, word in motifs.ORDERS.items():
        tokens = motifs.generate(seed, word, "CAB", "train", N)
        order = motifs.letters(word)
        require((tokens[..., 4:7].argmax(-1) == order).all(), "Wrong training order")
        x, t = tokens[:, 0, :4].astype(float), tokens[..., 8].astype(float)
        basis = rec.fit.basis(t)
        for key, v in (("start", x), *((a, t[:, order == a]) for a in range(3))):
            np.testing.assert_array_equal(v, inputs.setdefault(key, v), strict=True)
        labels, params, probes, targets = {}, {}, {}, {}
        for system in motifs.SYSTEMS:
            law = motifs.system(seed, system)
            y = labels[system] = motifs.observe(tokens, law).astype("f").astype(float)
            stem = design + "_" + system
            params[system], info, count = learn(archive, stem, seed, x, t, order, y, noise)
            task = motifs.Task(f"motifs_{system}_{design}", "measured", 9, 1, "probe", "rmse")
            bank = task.batches(seed, TEST)
            length = len(law[-1])
            output = {}
            for k, (a, b) in bank.items():
                key = (design if k == "id" else str(length), k)
                if key not in refs:
                    refs[key] = a.numpy()
                    archive.save("input_" + "_".join(key), tokens=refs[key])
                np.testing.assert_array_equal(a.numpy(), refs[key], strict=True)
                output[k] = b[:, -1, 0].numpy()
            archive.save(stem + "_targets", **output)
            rows, probes[system], targets[system] = evaluate(
                archive,
                stem,
                dict(seed=seed, policy=design, system=system),
                bank,
                (x, order, basis, y, noise),
                params[system],
                info,
                count,
            )
            scores.extend(rows)
        archive.save("train_" + design, tokens=tokens, **labels)
        for (pair, (a, b)), name in product(rec.checks.PAIRS.items(), MODELS):
            blind = design == "two" or (design == "three" and pair == "damping")
            require(np.array_equal(labels[a], labels[b]) == blind, "Incorrect blind assignment")
            if blind:
                np.testing.assert_array_equal(params[a][name], params[b][name], strict=True)
            stats = rec.checks.pair_error(
                targets[a], targets[b], probes[a][name], probes[b][name], blind
            )
            pairs.append(
                dict(seed=seed, policy=design, model=name, pair=pair, blind=blind, **stats)
            )
    require(len(scores) == 108 and len(pairs) == 36, "Missing estimates")
    sources = [
        Path(m.__file__)
        for m in (
            gn,
            rec,
            prev,
            rec.checks,
            rec.fit,
            motifs,
            motifs.laws,
            prev.models,
            window,
            window.batch,
        )
    ]
    sources += [
        Path(__file__),
        metadata,
        ROOT / "notes/motifs_validation.md",
        ROOT / "scripts/motifs_validation_summary.py",
    ]
    archive.finish(
        dict(scores=scores, pairs=pairs),
        sources,
        seed=seed,
        labels=N,
        splits=list(prev.SPLITS),
        eval_size=TEST,
    )
    print(seed, len(scores), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    metadata = OUT / NAME / f"environment_{args.worker}.json"
    if not args.replay:
        metadata.parent.mkdir(exist_ok=True)
        with metadata.open("x") as f:
            json.dump(
                environment("cpu")
                | dict(
                    scipy=scipy.__version__,
                    precision="float64",
                    seed_list=list(SEEDS[args.worker :: 4]),
                ),
                f,
                indent=2,
            )
    for seed in SEEDS[args.worker :: 4]:
        run(seed, args.replay, metadata)
