"""Audit fitted attention weights, realized commands and the effect of hard reads."""

import argparse
import json

import numpy as np
import torch

import keyed
import recall
from centered import Centered
from harness import TASKS
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import LOOKUP, SIZE, commands
from routing import Projected, sparsemax
from scripts.compare import write_csv
from scripts.keyed_reads import intervene
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

PILOTS = ("keyed_pilot", "routing_pilot", "centered_pilot")
OLD = {
    "keyed_pilot": ("single_energy", "warp"),
    "routing_pilot": ("soft_basis", "projected_single", "projected_basis", "projected_warp"),
}


@torch.no_grad()
def weights(net):
    if isinstance(net, Projected):
        p = sparsemax(8 * net.score)
        return p, p
    if isinstance(net, Centered):
        return (32 / (1 + net.strength) * net.score).softmax(-1), net.weights()
    p = ((128 if isinstance(net, recall.Sharp) else 32) * net.score).softmax(-1)
    return p, p


def metrics(p, a):
    np.testing.assert_allclose(a.sum(-1), 1, atol=1e-6, rtol=0)
    true = np.eye(SIZE)[LOOKUP]
    wrong = a * (1 - true)
    span = np.linalg.norm(wrong, axis=1) / np.linalg.norm(a, axis=1)
    hits = (a.argmax(1) == LOOKUP) & ((a == a.max(1, keepdims=True)).sum(1) == 1)
    return dict(
        correct=int(hits.sum()),
        exact=int((a == true).all(1).sum()),
        negative=int((a < 0).sum()),
        leak=abs(wrong).sum(1).mean(),
        delta_rms=np.sqrt(np.mean(span**2)),
        probability=json.dumps(p.tolist()),
        effective=json.dumps(a.tolist()),
    )


def rms(a):
    return np.sqrt(np.mean(a.astype(float) ** 2))


@torch.no_grad()
def measure(net, task, bank, size, folder, hard):
    p, a = (m.numpy() for m in weights(net))
    row = metrics(p, a)
    raw = dict(probability=p, effective=a)
    x = bank["train"][0]
    ii, jj = np.where(x[..., -2].numpy() != 0)
    target = commands(x.numpy())[ii, jj, 0]
    read = net.read(x)[..., 0].numpy()[ii, jj]
    raw.update(train_read=read, train_true=target)
    if row["exact"] == SIZE:
        np.testing.assert_array_equal(read, target)
    relative = abs(read / x[ii, jj, -2].numpy())
    row.update(
        train_rmse=rms(read - target),
        min_value=relative.min(),
        max_value=relative.max(),
        outside=int(((relative < 0.35) | (relative > 0.6)).sum()),
        pulses=len(ii),
    )
    test = {k: v for k, v in bank.items() if k != "train"}
    if hard:
        interventions = intervene(net, task, test, size)
        # The original helper uses temperature 32 for weight summaries. Keep the actual matrix above.
        for key in ("probability", "score", "chosen"):
            interventions.pop(key)
        raw.update(interventions)
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        for split, (x, y) in test.items():
            row[split] = rms(saved[split][:, -1, 0].astype(float) - y[:, -1, 0].numpy())
            if hard:
                np.testing.assert_array_equal(raw["soft_" + split], saved[split])
                for mode in ("hard", "oracle"):
                    row[f"{mode}_{split}"] = rms(
                        raw[f"{mode}_{split}"][:, -1, 0].astype(float) - y[:, -1, 0].numpy()
                    )
                if row["correct"] == SIZE:
                    np.testing.assert_array_equal(raw["hard_" + split], raw["oracle_" + split])
            else:
                raw["read_" + split] = net.read(x)[..., 0].numpy()
    return row, raw


def run(pilot):
    configure()
    name = "centered_scores" if pilot else "recall_scores"
    local = ROOT / "results/local" / name / "raw"
    local.mkdir(parents=True)
    rows, banks, parents, files = [], {}, {}, {}
    sources = {
        p: file_hash(ROOT / p)
        for p in (
            "scripts/recall_scores.py",
            "scripts/keyed_reads.py",
            "centered/__init__.py",
            "routing/__init__.py",
            "recall/__init__.py",
        )
    }
    for study in PILOTS if pilot else ("routing_replication",):
        raw = ROOT / "results/local" / study
        meta, records = audit(raw)
        parents[study] = meta["identity"]
        cfg = meta["config"]
        proof = OUT / study / "replay.json"
        sources[str(proof.relative_to(ROOT))] = file_hash(proof)
        evidence = json.loads(proof.read_text())
        exact = {r["key"] for r in evidence["records"] if r.get("max_abs") == 0}
        previous = None
        for r in records:
            task, seed, arm = r["key"].split("/")
            if study in OLD and arm not in OLD[study]:
                continue
            base = dict(study=study, task=task, seed=int(seed), model=arm, status=r["status"])
            if r["status"] != "ok":
                require(not pilot and r["status"] == "failed", "Unexpected missing fit")
                rows.append(base)
                continue
            require(r["key"] in exact, "Unverified fit")
            pair = (task, seed)
            require(banks.setdefault(pair, r["data"]) == r["data"], "Different banks")
            if pair != previous:
                bank = open_bank(raw, r["data"])
                previous = pair
            folder = raw / "trials" / r["key"] / f"attempt-{r['attempt']:03}"
            net = initialize(
                TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(seed), "cpu"
            )
            net.load_state_dict(
                torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
            )
            hard = not pilot and arm.startswith(("sharp_", "soft_"))
            scores, arrays = measure(net.eval(), TASKS[task], bank, cfg["eval_batch"], folder, hard)
            require(abs(scores["change"] - r["primary"]) < 1e-12, "Wrong forecast")
            rows.append(dict(**base, attempt=r["attempt"], id_ok=r["id_ok"], **scores))
            path = local / (r["trial"] + ".npz")
            with path.open("xb") as h:
                np.savez_compressed(h, **arrays)
            files["raw/" + path.name] = file_hash(path)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    require(
        len(rows) == (75 if pilot else 2240) and len(banks) == (5 if pilot else 112),
        "Wrong coverage",
    )
    dest = OUT / name
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    write_json(dest / "manifest.json", dict(studies=parents, sources=sources, files=files))
    print(len(rows), "read checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    pilot = parser.parse_args().pilot
    with keyed.installed() if pilot else recall.installed():
        run(pilot)
