"""Compare prediction-loss fits and import integral estimates into the unmodified model."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import motifs
from motifs import models
from harness.storage import read_record, read_manifest, require
from scripts import motifs_curvature as gn, motifs_recovery as rec
from scripts.motifs_recovery_replication import NAME, PARENT, SEEDS
from scripts.readout_study import Archive, LOCAL
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash

METHODS = (
    "copy_skew",
    "copy_full",
    "cold_skew",
    "cold_full",
    "cold_direct",
    "twice_full",
    "warm_skew",
    "warm_full",
    "warm_direct",
)
SPECS = tuple(product(rec.NOISE, METHODS)) + ((0.0, "adam_full"),)
SPLITS = motifs.SPLITS[1:]


def rms(z):
    return np.sqrt(np.mean(z**2))


def previous(folder, key, meta):
    name = "raw/" + key + ".npz"
    p = LOCAL / folder / name
    require(file_hash(p) == meta["files"][name], "Prior solution changed")
    with np.load(p) as data:
        return dict(data)


def adam(folder, study, key, keys):
    root = folder / "trials" / key / "attempt-001"
    rec = read_record(root / "record.json")
    weight = root / "weights.pt"
    digest = file_hash(weight)
    require(
        (rec["study"], rec["key"], rec["status"], rec["files"]["weights.pt"])
        == (study, key, "ok", digest)
        and {k: v["key"] for k, v in rec["data"].items()} == keys,
        "Mismatched AdamW fit",
    )
    model = models.Shared("full")
    model.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    return torch.nn.utils.parameters_to_vector(
        model.parameters()
    ).detach().double().numpy() * 3, digest


@torch.no_grad()
def native(theta, kind, bank, pred):
    model = gn.inject(theta, kind)
    params = torch.nn.utils.parameters_to_vector(model.parameters()).numpy().copy()
    arrays = {}
    gap = {}
    for dtype, name, tol in ((torch.float64, "double", 1e-10), (torch.float32, "single", 2e-4)):
        model.to(dtype)
        errors = []
        for k in SPLITS:
            p = model(bank[k][0].to(dtype))
            require(torch.count_nonzero(p[:, :-1]) == 0, "Nonfinal output")
            values = arrays[name + "_" + k] = p[:, -1, 0].contiguous().numpy()
            errors.append(np.abs(values - pred[k]).max())
        gap[name] = np.max(errors)
        require(gap[name] <= tol, f"Native error {gap[name]} exceeds {tol}")
    gap["single_probe"] = rms(
        arrays["single_probe"].astype(float) - bank["probe"][1][:, -1, 0].double().numpy()
    )
    return dict(native=params, **arrays), gap


def score(archive, tag, bank, x, order, t, y, features, initial, start, copy):
    method = tag["method"]
    kind = method.split("_")[1]
    stamp = perf_counter()
    if copy is None:
        theta, trace = gn.fit(initial, kind, x, order, t, y)
        elapsed = perf_counter() - stamp
        poly = rec.fit.powers(gn.unpack(theta, kind)[0])
        training = rec.fit.trajectory(x, order, start, poly) @ theta[:4]
        pred = {k: rec.fit.trajectory(*data, poly) @ theta[:4] for k, data in features.items()}
        accepted = int(trace["accepted"].sum())
    else:
        theta, trace, elapsed, accepted = initial, {}, 0.0, 0
        training = copy["training"][:, 0]
        pred = {k: copy[k][:, 0] for k in SPLITS}
    native_pred, gap = native(theta, kind, bank, pred)
    rates = gn.unpack(theta, kind)[0]
    true, g = motifs.physical(motifs.system(tag["seed"], tag["system"]))
    err = {k: rms(pred[k] - bank[k][1][:, -1, 0].double().numpy()) for k in SPLITS}
    consistency = rms(pred["mixed"] - pred["fine"])
    require(consistency < 1e-10 and all(np.isfinite(v) for v in err.values()), "Invalid prediction")
    stem = f"{tag['policy']}_{method}_{tag['index']}"
    archive.save(
        stem,
        initial=initial,
        final=theta,
        rates=rates,
        training=training,
        **trace,
        **native_pred,
        **pred,
    )
    return (
        tag
        | dict(
            fit_s=elapsed,
            accepted=accepted,
            train=rms(training - y),
            id_ok=bool(err["id"] < 0.5 * rms(bank["id"][1][:, -1, 0].double().numpy())),
            consistency=consistency,
            generator=np.linalg.norm(rates - true),
            sensor_error=np.linalg.norm(g - theta[:4]),
            **gap,
            **err,
        ),
        theta,
        pred["probe"],
    )


def run(seed, replay=False):
    pilot = seed == 56991
    parent, source, name = (
        ("motifs_pilot", "motifs_recovery", "motifs_gauss")
        if pilot
        else (PARENT, f"{NAME}/{seed}", f"motifs_gauss_replication/{seed}")
    )
    plan = OUT / parent / "plan.json"
    meta = read_manifest(LOCAL / parent)
    manifest = OUT / source / "manifest.json"
    recovery = json.loads(manifest.read_text())
    study = meta["identity"]
    require(
        meta == json.loads(plan.read_text())
        and (recovery["study"], recovery["seed"]) == (study, seed),
        "Unknown study",
    )
    archive = Archive(name, replay)
    scores, pairs, hashes = [], [], {}
    for design, word in motifs.ORDERS.items():
        keys, banks, x, t, labels = rec.samples(LOCAL / parent, study, seed, design)
        require(keys == recovery["keys"][design], "Changed data")
        prior = previous(source, design, recovery)
        np.testing.assert_array_equal(prior["labels"], labels, strict=True)
        order, start, results, fits = motifs.letters(word), rec.fit.basis(t), {}, {}
        for system in motifs.SYSTEMS:
            bank = banks[system]
            features = rec.features(bank)
            key = f"motifs_{system}_{design}/{seed}/full"
            saved, hashes[key] = adam(LOCAL / parent, study, key, keys[system])
            for noise, method in SPECS:
                index = motifs.SYSTEMS.index(system) + len(motifs.SYSTEMS) * rec.NOISE.index(noise)
                mode, kind = method.split("_")
                copy = None
                if mode == "copy":
                    matrix = "skew" if kind == "skew" else "contraction"
                    copy = previous(source, f"{design}_control_{matrix}_{index}", recovery)
                    initial = gn.pack(copy["sensor"], copy["rates"], kind)
                elif mode == "cold":
                    initial = gn.initial(seed, kind)
                elif mode == "twice":
                    initial = fits[index, "cold_full"]
                elif mode == "warm":
                    if kind == "direct":
                        v = fits[index, "copy_full"]
                        initial = gn.pack(v[:4], gn.unpack(v, "full")[0], kind)
                    else:
                        initial = fits[index, "copy_" + kind]
                else:
                    require(mode == "adam" and noise == 0, "Unexpected initialization")
                    initial = saved
                tag = dict(
                    seed=seed,
                    policy=design,
                    system=system,
                    noise=noise,
                    method=method,
                    index=index,
                    train_key=keys[system]["train"],
                )
                row, theta, p = score(
                    archive,
                    tag,
                    bank,
                    x,
                    order,
                    t,
                    labels[:, index],
                    features,
                    initial,
                    start,
                    copy,
                )
                scores.append(row)
                fits[index, method] = theta
                results[noise, method, system] = p
        for (noise, method), (pair, (a, b)) in product(SPECS, rec.checks.PAIRS.items()):
            blind = keys[a]["train"] == keys[b]["train"]
            if blind:
                i, j = (
                    motifs.SYSTEMS.index(n) + len(motifs.SYSTEMS) * rec.NOISE.index(noise)
                    for n in (a, b)
                )
                np.testing.assert_array_equal(fits[i, method], fits[j, method], strict=True)
            stats = rec.checks.pair_error(
                *(banks[n]["probe"][1][:, -1, 0].double().numpy() for n in (a, b)),
                *(results[noise, method, n] for n in (a, b)),
                blind,
            )
            pairs.append(
                dict(
                    seed=seed,
                    policy=design,
                    method=method,
                    pair=pair,
                    noise=noise,
                    blind=blind,
                    **stats,
                )
            )
        print(seed, design, len(scores), flush=True)
    require(len(scores) == 342 and len(pairs) == 114, "Missing estimates")
    sources = [
        Path(p.__file__) for p in (gn, rec, rec.fit, rec.checks, motifs, motifs.laws, models)
    ]
    sources += [Path(__file__), plan, manifest, ROOT / "notes/motifs_gauss.md"]
    if not pilot:
        sources.append(ROOT / "notes/motifs_gauss_replication.md")
    archive.finish(
        dict(scores=scores, pairs=pairs),
        sources,
        seed=seed,
        study=study,
        keys=recovery["keys"],
        adam=hashes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    configure()
    for seed in (56991,) if args.worker is None else SEEDS[args.worker :: 4]:
        run(seed, args.replay)
