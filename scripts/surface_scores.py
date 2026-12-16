"""Reconstruct each independently generated system, then compare sign-only estimators."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import feature
import surfaces as sf
from harness import TASKS
from harness.evaluation import score
from harness.plan import source_hashes
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts import feature_scores as obs
from scripts import signed_reference as ref
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def grid(seed, order=64):
    nodes, w, _ = obs.grid("wave", order)
    shape, _, _ = sf.system(seed)
    truth = sf.G * sf.field(shape, *nodes.numpy().T)
    np.testing.assert_allclose(w @ truth**2, sf.G**2, rtol=1e-12)
    return nodes, w, truth


def verify(seed, bank):
    truth = {"system": np.random.default_rng([36000, seed]).random(8)}
    for split, (x, y) in bank.items():
        inputs, sign, draws, flips = sf.generate(seed, len(x), split)
        target = sign if split == "train" else sf.posterior(seed, inputs)
        np.testing.assert_array_equal(x.numpy(), inputs)
        np.testing.assert_array_equal(y.numpy()[..., 0], target.astype(np.float32))
        truth[split + "_sign"] = sign
        truth[split + "_draws"] = draws
        truth[split + "_flips"] = flips
    return truth


@torch.no_grad()
def sensor(net, grid):
    nodes, w, target = grid
    net.eval().double()
    f = net.score(nodes).numpy().ravel()
    row = dict(
        power=float(net.score.power()),
        norm=np.sqrt(w @ f**2),
        score_rmse=np.sqrt(w @ (f - target) ** 2),
    )
    if isinstance(net.base, sf.Scalar):
        r, c = net.base.coefficients()
        row.update(rate=float(r), strength=float(c))
    require(np.isfinite(list(row.values())).all(), "Invalid fitted sensor")
    return row


def controls(task, seed, bank, truth, models, grid, raw):
    nodes, w, target = grid
    for k, (x, _) in bank.items():
        if k != "train":
            raw[k] = ref.predict(models, x.numpy())
    for i, (name, d) in enumerate(models.items()):
        pred = {k: raw[k][..., i : i + 1] for k in bank if k != "train"}
        check = score(TASKS[task], bank, pred)
        row, _ = obs.measure(None, task, bank, truth, pred, None)
        require(abs(row["weak"] - check.primary) < 1e-13, "Wrong endpoint")
        f = ref.field(nodes.numpy(), d["weights"])
        yield dict(
            task=task,
            model=name,
            seed=seed,
            attempt=1,
            id_ok=check.id_ok,
            score_rmse=np.sqrt(w @ (f - target) ** 2),
            power=d["power"],
            rate=d["rate"],
            seconds=d["seconds"],
            strength=1.0,
            **row,
        )


def run(name):
    configure()
    require(name in ("surface_pilot", "surface_replication"), "Unknown panel")
    root = ROOT / "results/local" / name
    out = OUT / (name + "_scores")
    raw = ROOT / "results/local" / out.name / "raw"
    raw.mkdir(parents=True)
    rows, parameters, refs, files = [], [], [], {}
    entry = index(OUT / name / "report")
    with sf.installed():
        m, records = audit(root)
        cfg = m["config"]
        require(
            source_hashes(cfg) == m["sources"] and m["identity"] == entry["id"], "Source mismatch"
        )
        require(
            entry["max_abs"] == 0 and entry["replayed"] == entry["planned"] == len(records),
            "Missing fits",
        )
        current = None
        for r in records:
            task, tag, arm = r["key"].split("/")
            require(r["status"] == "ok" and r["attempt"] == 1, "Expected first fits")
            seed = int(tag)
            if seed != current:
                ids = r["data"]
                bank = open_bank(root, ids)
                truth = verify(seed, bank)
                measure = grid(seed)
                shape, rate, power = sf.system(seed)
                tags = dict(
                    task=task,
                    seed=seed,
                    truth_rate=rate,
                    truth_power=power,
                    shape=json.dumps(shape),
                )
                models, values = ref.fit(bank["train"])
                block = list(controls(task, seed, bank, truth, models, measure, values))
                for record in block:
                    refs.append(tags | record)
                    model = record["model"]
                    weights = models[model]["weights"].tolist()
                    parameters.append(tags | dict(model=model, weights=json.dumps(weights)))
                path = raw / f"{seed}.npz"
                with path.open("xb") as f:
                    np.savez(f, **truth, **values)
                files["raw/" + path.name] = file_hash(path)
                current = seed
                print(seed, len(rows), flush=True)
            require(ids == r["data"], "Different training or evaluation banks")
            folder = root / "trials" / r["key"] / "attempt-001"
            net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], seed, "cpu")
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            fields = tags | dict(model=arm, attempt=1, trial=r["trial"], id_ok=r["id_ok"])
            if isinstance(net, feature.Learned):
                params = {
                    k: v.tolist()
                    for k, v in net.state_dict().items()
                    if k.startswith("score.") or k == "base.table"
                }
                parameters.append(
                    fields
                    | dict(weights=json.dumps(params, separators=(",", ":"), allow_nan=False))
                )
                fields.update(sensor(net, measure))
            with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
                result, _ = obs.measure(None, task, bank, truth, pred, None)
            require(abs(result["weak"] - r["primary"]) < 1e-14, "Changed score")
            rows.append(fields | result)
    require(
        len(files) == len(cfg["seeds"])
        and len(refs) == 6 * len(files)
        and len(parameters) == 26 * len(files),
        "Incomplete controls",
    )
    out.mkdir()
    for fn, data in (("scores.csv", rows), ("reference.csv", refs), ("parameters.csv", parameters)):
        write_csv(out / fn, data)
        files[fn] = file_hash(out / fn)
    deps = (Path(__file__), Path(ref.__file__), Path(obs.__file__))
    write_json(
        out / "manifest.json",
        dict(
            study=m["identity"],
            sources={str(k.relative_to(ROOT)): file_hash(k) for k in deps},
            files=files,
        ),
    )
    print(len(rows), len(refs), len(parameters))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    run(**vars(parser.parse_args()))
