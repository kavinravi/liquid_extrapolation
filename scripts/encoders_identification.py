"""Compare weak estimates and joint refinements on the archived nonlinear reset experiments."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

import encoders
import motifs
from encoders import models
from harness.storage import open_bank, read_manifest, require
from scripts import encoders_checks, encoders_fit as fit, motifs_batch as batch
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT, environment
from study.run import configure

gn, rec, rms = fit.gn, batch.rec, batch.prev.rms
PILOT = "encoders_identification"
FULL = "encoders_identification_replication"
SEEDS = tuple(range(58001, 58033))
METHODS = (
    "raw",
    "control",
    "fixed",
    "oracle",
    "warm",
    "free",
    "spectral",
    "cold",
    "warm_twice",
    "cold_twice",
)
SPLITS = encoders.SPLITS[1:]


def learn(arch, stem, seed, table, col, h, order, t, y, noisy):
    params, desc, finals = {}, {}, {}
    for key in ("raw", "control"):
        tic = perf_counter()
        match = fit.compress(table, order, key == "control", col)
        theta = gn.pack(match["sensor"], match["rates"], "direct")
        params[key] = fit.vector(match["u"], theta)
        diag = match["diagnostics"]
        desc[key] = dict(
            fit_s=perf_counter() - tic, max_steps=int(diag[:, 2].max()), max_gap=diag[:, 3].max()
        )
        arch.save(stem + "_" + key + "_solve", **match)
    u, theta = fit.unpack(params["control"])
    cold = gn.initial(seed, "direct")
    random = fit.polar(np.random.default_rng([58101, seed]).normal(size=u.shape))
    for key in METHODS[2:]:
        tic = perf_counter()
        if key in ("fixed", "oracle"):
            # Only the privileged comparison uses simulator information.
            basis = u
            if key == "oracle":
                true = encoders.projection(seed)
                basis = true @ fit.polar(true.T @ u)
            final, trace = gn.fit(theta, "direct", h @ basis, order, t, y)
            chosen = batch.aggregate(trace, True)[0] if noisy else final
            params[key] = fit.vector(basis, chosen)
        else:
            if key.endswith("_twice"):
                initial = finals[key.removesuffix("_twice")]
            elif key in ("spectral", "cold"):
                initial = fit.vector(random if key == "cold" else u, cold)
            else:
                initial = params["control"]
            free = key == "free"
            final, trace = fit.joint(initial, h, order, t, y, free)
            finals[key] = final
            params[key] = fit.average(final, trace, free) if noisy else final
        desc[key] = dict(fit_s=perf_counter() - tic, accepted=int(trace["accepted"].sum()))
        arch.save(stem + "_" + key + "_solve", **trace, final=final)
    return params, desc


@torch.no_grad()
def native(u, theta, bank, pred, free):
    cell = models.Encoder(32, "free" if free else "orthogonal").double()
    cell.weight.copy_(torch.from_numpy(u))
    cell.net = gn.inject(theta, "direct")
    arrays, gaps = {}, {}
    for typ, name, limit in ((torch.float64, "double", 1e-10), (torch.float32, "single", 2e-4)):
        cell.to(typ)
        err = []
        for split in SPLITS:
            result = cell(bank[split][0].to(typ))
            require(torch.count_nonzero(result[:, :-1]) == 0, "Nonfinal estimate")
            a = arrays[name + "_" + split] = result[:, -1, 0].contiguous().numpy()
            err.append(np.abs(a - pred[split]).max())
        gaps[name] = max(err)
        require(max(err) <= limit, f"Transfer error in {name}: {max(err)}")
    return arrays, gaps


def evaluate(archive, stem, v, free, train, test, bank):
    h, order, basis = train
    u, theta = fit.unpack(v)
    tic = perf_counter()
    poly = fit.weak.powers(gn.unpack(theta, "direct")[0])
    fitted = fit.weak.trajectory(h @ u, order, basis, poly) @ theta[:4]
    preds = {k: fit.weak.trajectory(z @ u, a, b, poly) @ theta[:4] for k, (z, a, b) in test.items()}
    elapsed = perf_counter() - tic
    arrays, gaps = native(u, theta, bank, preds, free)
    archive.save(stem, final=v, training=fitted, **preds, **arrays)
    consistency = rms(preds["mixed"] - preds["fine"])
    require(consistency < 1e-10 and np.isfinite(fitted).all(), "Bad dynamics")
    return fitted, preds, dict(eval_s=elapsed, consistency=consistency, **gaps)


def estimate(archive, seed, d, keys, banks):
    x = banks["plus"]["train"][0].numpy()
    order = motifs.letters(motifs.ORDERS[d])
    require(len(x) == 32768 and (x[..., 4:7].argmax(-1) == order).all(), "Unexpected order")
    for bank in banks.values():
        np.testing.assert_array_equal(x, bank["train"][0].numpy(), strict=True)
    h = encoders.dictionary(x[:, 0, :4].astype(float))
    t = x[..., 8].astype(float)
    clean = np.column_stack(
        [banks[n]["train"][1][:, -1, 0].double().numpy() for n in motifs.SYSTEMS]
    )
    noise = np.random.default_rng([57337, seed]).normal(size=(len(h), 1)) * 0.1
    labels = np.column_stack((clean, clean + noise))
    unique, slots = [], []
    for j in range(labels.shape[1]):
        if not any(np.array_equal(labels[:, j], labels[:, i]) for i in unique):
            unique.append(j)
        slots.append(
            next(i for i, k in enumerate(unique) if np.array_equal(labels[:, j], labels[:, k]))
        )
    tic = perf_counter()
    table = fit.moments(h, t, labels[:, unique])
    elapsed = perf_counter() - tic
    archive.save(
        d, **table, labels=labels, noise=noise, unique=np.array(unique), slots=np.array(slots)
    )
    basis = fit.weak.basis(t)
    rows, pairs, cache, probes, targets = [], [], {}, {}, {}
    truth = encoders.projection(seed)
    for j, (sigma, n) in enumerate(product(rec.NOISE, motifs.SYSTEMS)):
        bank = banks[n]
        target = {k: bank[k][1][:, -1, 0].double().numpy() for k in SPLITS}
        targets[n] = target["probe"]
        col = slots[j]
        if col not in cache:
            stem = f"{d}_{col}"
            params, desc = learn(
                archive, stem, seed, table, col, h, order, t, labels[:, j], bool(sigma)
            )
            test = {
                k: (encoders.dictionary(z), a, b) for k, (z, a, b) in rec.features(bank).items()
            }
            predictions = {}
            for key, v in params.items():
                fitted, pred, info = evaluate(
                    archive, stem + "_" + key, v, key == "free", (h, order, basis), test, bank
                )
                predictions[key] = (
                    v,
                    pred,
                    desc[key] | info | dict(train=rms(fitted - labels[:, j])),
                )
            cache[col] = (bank, predictions)
        source, predictions = cache[col]
        for k in bank:
            require(torch.equal(source[k][0], bank[k][0]), "Different inputs on equal targets")
        for key, (v, pred, info) in predictions.items():
            u, theta = fit.unpack(v)
            zz = fit.polar(u)
            true_sensor = motifs.physical(motifs.system(seed, n))[1]
            scores = {k: rms(pred[k] - y) for k, y in target.items()}
            require(all(np.isfinite(a) for a in scores.values()), "Invalid forecast")
            rows.append(
                dict(
                    seed=seed,
                    policy=d,
                    system=n,
                    noise=sigma,
                    model=key,
                    slot=col,
                    train_key=keys[n]["train"],
                    moments_s=elapsed,
                    **info,
                    subspace=np.linalg.norm(truth - zz @ (zz.T @ truth)),
                    metric=np.linalg.norm(u.T @ u - np.eye(4)),
                    sensor=np.linalg.norm(u @ theta[:4] - truth @ true_sensor),
                    id_ok=bool(scores["id"] < 0.5 * rms(target["id"])),
                    first=True,
                    **scores,
                    **{"zero_" + k: rms(y) for k, y in target.items()},
                )
            )
            probes[sigma, n, key] = pred["probe"]
    for sigma, (label, (a, b)), key in product(rec.NOISE, rec.checks.PAIRS.items(), METHODS):
        blind = keys[a]["train"] == keys[b]["train"]
        require(
            blind == (d == "two" or label == "damping" and d == "three"), "Blind order mismatch"
        )
        stats = rec.checks.pair_error(
            targets[a], targets[b], probes[sigma, a, key], probes[sigma, b, key], blind
        )
        pairs.append(
            dict(seed=seed, policy=d, noise=sigma, pair=label, model=key, blind=blind, **stats)
        )
    return rows, pairs


def run(seed, replay, metadata):
    pilot = seed == 57991
    parent = "encoders_pilot" if pilot else "encoders_replication"
    protocol = PILOT if pilot else FULL
    folder = LOCAL / parent
    meta = read_manifest(folder)
    plan = OUT / parent / "plan.json"
    require(
        meta == json.loads(plan.read_text()) and seed in meta["config"]["seeds"], "Wrong experiment"
    )
    study = meta["identity"]
    cases, _ = encoders_checks.banks(folder, study, seed)
    archive = Archive(f"{protocol}/{seed}", replay)
    scores, pairs, keys = [], [], {}
    for d in motifs.ORDERS:
        keys[d] = {n: {k: v["key"] for k, v in cases[n, d].items()} for n in motifs.SYSTEMS}
        banks = {n: open_bank(folder, cases[n, d]) for n in motifs.SYSTEMS}
        rows, decomp = estimate(archive, seed, d, keys[d], banks)
        scores.extend(rows)
        pairs.extend(decomp)
        print(seed, d, len(scores), flush=True)
    require(len(scores) == 360 and len(pairs) == 120, "Missing scores")
    sources = [Path(__file__), plan, metadata, ROOT / "notes/encoders_identification.md"]
    sources += [
        Path(m.__file__)
        for m in (
            encoders,
            models,
            encoders_checks,
            fit,
            gn,
            fit.weak,
            batch,
            rec,
            rec.checks,
            batch.prev,
            motifs,
            motifs.laws,
        )
    ]
    if not pilot:
        sources.append(ROOT / f"notes/{FULL}.md")
    archive.finish(dict(scores=scores, pairs=pairs), sources, study=study, seed=seed, keys=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    pilot = args.worker is None
    name = PILOT if pilot else FULL
    seeds = (57991,) if pilot else SEEDS[args.worker :: 4]
    metadata = OUT / name / f"environment_{args.worker if not pilot else 0}.json"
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
