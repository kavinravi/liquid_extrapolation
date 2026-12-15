"""Compare command-only predictors, pulse reductions and training-only regression."""

import argparse
from pathlib import Path

import numpy as np
import torch

from aliasing import BASE
from harness import build_model
from harness.storage import open_bank
from latent import installed, predict
from scripts.alias_scores import geometry, rms
from scripts.compare import effect, holm, write_csv
from scripts.coordinates import summarize
from scripts.realize import moments, probes, realize, regression
from scripts.latent_replay import load
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def timing(net, x):
    """Reuse just the long step, or both observed steps with the same held drive."""
    if not (x[..., -1] == 2 * BASE).all():
        raise ValueError("Expected the doubled command bank")
    commands = x.repeat_interleave(2, dim=1)
    commands[:, 0::2, -1] = 31 * BASE / 32
    commands[:, 1::2, -1] = 33 * BASE / 32
    return net(commands[:, 1::2]).numpy(), net(commands).numpy()


def reduction(responses, bank, rank=2):
    w, c, s = realize(responses, rank)
    save = dict(w=w.numpy(), c=c.numpy(), singular_values=s)
    for i, data in enumerate(responses, 1):
        save[f"moment{i}"] = data
    pred = {k: predict(w, x, c).numpy() for k, (x, _) in bank.items() if k != "train"}
    return save, pred


def collect(root, cfg, records, task, seed, raw, tapes, *, timed):
    prefix = f"{task}/{seed}"
    first = records[f"{prefix}/gru"]
    bank = open_bank(root, first["data"])
    y = {k: z.numpy() for k, (_, z) in bank.items() if k != "train"}
    paths, flags, details = {}, {}, []

    def save(key, response, source, queries=None):
        diagnostics, pred = reduction(response, bank)
        if queries is not None:
            diagnostics["responses"] = queries.numpy()
        np.savez_compressed(raw / f"{task}-{seed}-{key}.npz", **(diagnostics | pred))
        paths[key] = pred
        ids = rms(pred["id"] - y["id"])
        s = diagnostics["singular_values"]
        flags[key] = bool(source and ids < 0.5 * rms(y["id"].astype(float)))
        details.append(
            dict(
                task=task,
                seed=seed,
                model=key,
                source_ok=source,
                qualified=flags[key],
                id_rmse=ids,
                s1=s[0],
                s2=s[1],
                s3=s[2],
                s4=s[3],
                estimated_rank=int(np.sum(s > 1e-5 * s[0])),
            )
        )

    save("labels", regression(*bank["train"]), True)
    for model, spec in cfg["models"].items():
        rec = records[f"{prefix}/{model}"]
        folder = root / "trials" / rec["key"] / f"attempt-{rec['attempt']:03}"
        if rec["status"] == "failed":
            flags[model] = False
            paths[model] = {k: np.full_like(t, np.nan) for k, t in y.items()}
        else:
            with np.load(folder / "predictions.npz") as data:
                paths[model] = {k: data[k] for k in y}
            flags[model] = rec["id_ok"]
        net = build_model(task, spec, cfg["training"]["width"]).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        if timed:
            x = bank["double"][0]
            longer, twice = timing(net, x)
            np.savez_compressed(
                raw / f"{task}-{seed}-{model}-timing.npz", longer=longer, twice=twice
            )
            paths[model + "_twice"] = {"double": twice[:, 1::2]}
            flags[model + "_twice"] = flags[model]
            if model == "rank2":
                if not all(torch.equal(x[..., :2], bank[k][0][..., :2]) for k in y if k != "id"):
                    raise ValueError("The duration controls need the same drives and modes")
                paths["longer"] = {k: longer if k != "id" else paths[model]["id"] for k in y}
                flags["longer"] = flags[model]
        if model == "rank1":
            continue
        for method, x in tapes.items():
            labels = torch.cat([net(part) for part in x.split(128)])
            save(model + "_" + method, moments(labels), flags[model], labels)
    return bank, y, paths, flags, details


BASELINES = ("rank3", "rank4", "rank8", "gru", "liquid", "longer")


def contrasts(rows, seeds):
    table = {(r["kind"], r["model"], r["shift"], r["seed"]): r for r in rows}
    if len(set(seeds)) != 12 or len(rows) != len(table):
        raise ValueError("Expected twelve distinct blocks")
    tests, pairs = [], []
    for kind in ("oscillator", "cascade"):
        for name in BASELINES:
            data = []
            for seed in seeds:
                row = dict(kind=kind, baseline=name, seed=seed, qualified=True)
                for shift in ("near", "half"):
                    a, b = (table[kind, m, shift, seed] for m in (name, "rank2"))
                    row["qualified"] &= bool(a["qualified"] and b["qualified"])
                    x, y = a["joint"], b["joint"]
                    row[shift] = None if x is None or y is None else x - y
                    if shift == "half":
                        row.update(control=x, candidate=y)
                data.append(row)
            pairs.extend(data)
            ok = all(r["half"] is not None and r["near"] is not None for r in data)
            test = dict(
                kind=kind,
                baseline=name,
                qualified=sum(r["qualified"] for r in data),
                complete=ok,
                p=1.0,
            )
            if ok:
                test.update(effect([r["half"] for r in data]))
                for k in ("candidate", "control", "near"):
                    test[k] = np.mean([r[k] for r in data])
            tests.append(test)
    holm(tests)
    for r in tests:
        r["passes"] = bool(
            r["complete"]
            and r["qualified"] == 12
            and r["low"] > 0
            and r["p_holm"] < 0.05
            and r["benefit"] >= 0.1 * r["control"]
            and r["near"] >= 0
        )
    return tests, pairs


@torch.inference_mode()
def run(name):
    configure()
    root, meta, records, previous = load(name)
    cfg = meta["config"]
    out = root.parent / (name + "_scores")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    tapes = {"cold": probes(False), "warm": probes(True)}
    np.savez_compressed(raw / "queries.npz", **{k: x.numpy() for k, x in tapes.items()})
    rows, details = [], []
    for seed in cfg["seeds"]:
        for kind, tasks in (
            ("oscillator", ["latent_low", "latent_high"]),
            ("cascade", ["latent_cascade"]),
        ):
            blocks = [
                collect(root, cfg, records, t, seed, raw, tapes, timed=name == "latent_replication")
                for t in tasks
            ]
            for block in blocks:
                details.extend(block[-1])
            a, ya, pa, oka, _ = blocks[0]
            b, yb, pb, okb, _ = blocks[-1]
            for k in ya:
                if not torch.equal(a[k][0], b[k][0]):
                    raise ValueError("Unpaired commands")
                for model in pa:
                    if k not in pa[model]:
                        if k == "double" or not model.endswith("_twice"):
                            raise ValueError("Missing prediction")
                        continue
                    pred, other = pa[model][k], pb[model][k]
                    if max(float(np.max(np.abs(pred))), float(np.max(np.abs(other)))) < 1e140 and (
                        np.isfinite(pred).all() and np.isfinite(other).all()
                    ):
                        values = geometry(ya[k], yb[k], pred, other)
                    else:
                        values = dict(low=None, high=None, joint=None, floor=None)
                    rows.append(
                        dict(
                            kind=kind,
                            model=model,
                            seed=seed,
                            shift=k,
                            qualified=oka[model] and okb[model],
                            **values,
                        )
                    )
            print(seed, kind, flush=True)
    if name == "latent_replication":
        tests, pairs = contrasts(rows, cfg["seeds"])
        write_csv(out / "contrasts.csv", tests)
        write_csv(out / "pairs.csv", pairs)
    for key, data in (("scores", rows), ("summary", summarize(rows)), ("diagnostics", details)):
        write_csv(out / (key + ".csv"), data)
    sources = [
        Path(__file__),
        *(
            ROOT / f"scripts/{s}.py"
            for s in ("alias_scores", "coordinates", "realize", "resumed_study", "latent_replay")
        ),
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study")
    with installed():
        run(parser.parse_args().study)
