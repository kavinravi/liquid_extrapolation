"""Use the same single-order observations in the weak regression estimator and its controls."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

import motifs
from harness.storage import open_bank, read_manifest, read_record, require
from scripts import motifs_checks as checks
from scripts import motifs_fit as fit
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure

NOISE = (0.0, 0.1)
METHODS = {
    "raw_skew": (False, True),
    "raw_contraction": (False, False),
    "control_skew": (True, True),
    "control_contraction": (True, False),
}
HEADS = ("peel", "refit")


def samples(folder, study, draw, design):
    records = {}
    for name in motifs.SYSTEMS:
        key = f"motifs_{name}_{design}/{draw}/swiglu"
        rec = read_record(folder / "trials" / key / "attempt-001/record.json")
        require(
            rec["study"] == study and rec["key"] == key and rec["status"] == "ok",
            "Unknown label bank",
        )
        records[name] = rec["data"]
    banks = {n: open_bank(folder, v) for n, v in records.items()}
    keys = {n: {k: u["key"] for k, u in v.items()} for n, v in records.items()}
    first = banks[motifs.SYSTEMS[0]]["train"][0].numpy()
    for bank in banks.values():
        np.testing.assert_array_equal(bank["train"][0].numpy(), first, strict=True)
    order = motifs.letters(motifs.ORDERS[design])
    require(np.all(first[..., 4:7].argmax(2) == order) and len(first) == 32768, "Unexpected design")
    clean = np.column_stack([b["train"][1][:, -1, 0].numpy() for b in banks.values()]).astype(float)
    noise = np.random.default_rng([57337, draw]).normal(size=(len(first), 1))
    labels = np.column_stack([clean + sigma * noise for sigma in NOISE])
    return keys, banks, first[:, 0, :4].astype(float), first[..., 8].astype(float), labels


def features(bank):
    data = {}
    for k, (inp, _) in bank.items():
        if k != "train":
            x = inp.numpy()
            data[k] = (
                x[:, 0, :4].astype(float),
                x[..., 4:7].argmax(2),
                fit.basis(x[..., 8].astype(float)),
            )
    return data


def forecast(archive, stem, match, train, test, tag):
    x, cmd, t, y = train
    tic = perf_counter()
    polynomial = fit.powers(match["rates"])
    z = fit.trajectory(x, cmd, t, polynomial)
    g, _, rank, sv = np.linalg.lstsq(z, y, rcond=1e-10)
    refit = g / max(1, np.linalg.norm(g))
    sensors = np.column_stack((match["sensor"], refit))
    training = z @ sensors
    pred = {k: fit.trajectory(*q, polynomial) @ sensors for k, q in test.items()}
    seconds = perf_counter() - tic
    diag = match["diagnostics"]
    info = dict(
        max_steps=int(diag[:, 2].max()),
        max_gap=diag[:, 3].max(),
        prefix_condition=max(np.linalg.cond(p) for p in match["prefix"]),
        sensor_rank=rank,
        forecast_s=seconds,
    )
    archive.save(stem, **match, refit=refit, training=training, singular=sv, **pred)
    return tag | info, training, pred, sensors


def score(info, targets, training, y, pred, sensors, match, true):
    def rms(a):
        return np.sqrt(np.mean(a**2))

    for h, head in enumerate(HEADS):
        scores = {k: rms(p[:, h] - targets[k]) for k, p in pred.items()}
        consistency = rms(pred["mixed"][:, h] - pred["fine"][:, h])
        require(
            all(np.isfinite(v) for v in scores.values()) and consistency < 1e-10, "Invalid state"
        )
        yield info | dict(
            head=head,
            train=rms(training[:, h] - y),
            id_ok=bool(scores["id"] < 0.5 * rms(targets["id"])),
            consistency=consistency,
            generator=np.linalg.norm(match["rates"] - true[0]),
            sensor_error=np.linalg.norm(sensors[:, h] - true[1]),
            **scores,
        )


def estimate(archive, draw, design, keys, banks, x, t, labels):
    commands = motifs.letters(motifs.ORDERS[design])
    tic = perf_counter()
    # Reuse a calculation only for strictly identical measurement columns.
    unique, slots = [], []
    for j in range(labels.shape[1]):
        if not any(np.array_equal(labels[:, j], labels[:, k]) for k in unique):
            unique.append(j)
        slots.append(
            next(i for i, k in enumerate(unique) if np.array_equal(labels[:, j], labels[:, k]))
        )
    data = fit.moments(x, t, labels[:, unique])
    time = perf_counter() - tic
    archive.save(design, **data, labels=labels, unique=np.array(unique), slots=np.array(slots))
    basis = fit.basis(t)
    conditions = {n: features(banks[n]) for n in motifs.SYSTEMS}
    targets = {
        n: {k: w[1][:, -1, 0].double().numpy() for k, w in b.items() if k != "train"}
        for n, b in banks.items()
    }
    rows, pairs = [], []
    for method, (cv, skew) in METHODS.items():
        cache = {}
        results = {}
        for j, (noise, n) in enumerate(product(NOISE, motifs.SYSTEMS)):
            tag = dict(
                seed=draw,
                policy=design,
                method=method,
                noise=noise,
                system=n,
                train_key=keys[n]["train"],
            )
            if slots[j] not in cache:
                tic = perf_counter()
                match = fit.fit(data, commands, cv, slots[j], skew)
                cache[slots[j]] = match, perf_counter() - tic
            match, elapsed = cache[slots[j]]
            info, training, pred, g = forecast(
                archive,
                f"{design}_{method}_{j}",
                match,
                (x, commands, basis, labels[:, j]),
                conditions[n],
                tag | dict(moments_s=time, solve_s=elapsed),
            )
            true = motifs.physical(motifs.system(draw, n))
            rows.extend(score(info, targets[n], training, labels[:, j], pred, g, match, true))
            results[noise, n] = pred
        for (label, (a, b)), noise in product(checks.PAIRS.items(), NOISE):
            p, q = results[noise, a], results[noise, b]
            blind = keys[a]["train"] == keys[b]["train"]
            if blind:
                require(all(np.array_equal(p[k], q[k]) for k in p), "Blind prediction difference")
            for h, head in enumerate(HEADS):
                error = checks.pair_error(
                    targets[a]["probe"],
                    targets[b]["probe"],
                    p["probe"][:, h],
                    q["probe"][:, h],
                    blind,
                )
                pairs.append(
                    dict(
                        seed=draw,
                        policy=design,
                        method=method,
                        noise=noise,
                        pair=label,
                        head=head,
                        blind=blind,
                        **error,
                    )
                )
    return rows, pairs


def run(parent, draw, replay, *, protocol="motifs_recovery"):
    plan = OUT / parent / "plan.json"
    meta = read_manifest(LOCAL / parent)
    require(
        meta == json.loads(plan.read_text()) and draw in meta["config"]["seeds"], "Study mismatch"
    )
    study = meta["identity"]
    pilot = protocol == "motifs_recovery"
    archive = Archive(protocol if pilot else f"{protocol}/{draw}", replay)
    scores, pairs, keys = [], [], {}
    for design in motifs.ORDERS:
        payload = samples(LOCAL / parent, study, draw, design)
        keys[design] = payload[0]
        rows, extra = estimate(archive, draw, design, *payload)
        scores.extend(rows)
        pairs.extend(extra)
        print(draw, design, len(scores), flush=True)
    require(len(scores) == 288 and len(pairs) == 96, "Incomplete recovery")
    sources = [
        Path(__file__),
        plan,
        Path(fit.__file__),
        Path(checks.__file__),
        Path(motifs.__file__),
        Path(motifs.laws.__file__),
        ROOT / "notes/motifs_recovery.md",
    ]
    if not pilot:
        sources.extend([ROOT / f"notes/{protocol}.md", ROOT / f"scripts/{protocol}.py"])
    archive.finish(dict(scores=scores, pairs=pairs), sources, study=study, seed=draw, keys=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    configure()
    run("motifs_pilot", 56991, parser.parse_args().replay)
