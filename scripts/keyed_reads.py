"""Re-evaluate frozen oscillators with soft, argmax and simulator memory reads."""

import json

import numpy as np
import torch

from harness import TASKS
from harness.evaluation import predict
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import LOOKUP, SIZE, commands, installed
from scripts.compare import write_csv
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


@torch.no_grad()
def intervene(net, task, bank, size):
    score = net.score.clone()
    prob = (32 * score).softmax(-1)
    chosen = prob.argmax(1)
    exact = torch.as_tensor(LOOKUP)
    arrays = dict(score=score.numpy(), probability=prob.numpy(), chosen=chosen.numpy())
    try:
        for mode, keys in (("soft", None), ("hard", chosen), ("oracle", exact)):
            if keys is not None:
                # The logit gap of 128 gives exactly zero off-key weights in binary32.
                net.score.copy_(4 * torch.eye(SIZE)[keys])
            pred = predict(net, task, bank, "cpu", size)
            for split, (x, _) in bank.items():
                read = net.read(x)[..., 0].numpy()
                if mode == "oracle" or (mode == "hard" and torch.equal(chosen, exact)):
                    np.testing.assert_array_equal(read, commands(x.numpy())[..., 0])
                arrays[f"{mode}_{split}_command"] = read
                arrays[f"{mode}_{split}"] = pred[split]
    finally:
        net.score.copy_(score)
    return arrays


def run():
    configure()
    raw = ROOT / "results/local/keyed_pilot"
    replay = OUT / "keyed_pilot/replay.json"
    meta, records = audit(raw)
    cfg = meta["config"]
    require(all(r["status"] == "ok" and not r["previous"] for r in records), "Incomplete pilot")
    evidence = json.loads(replay.read_text())
    require(
        {r["key"] for r in evidence["records"] if r["max_abs"] == 0} == {r["key"] for r in records},
        "Missing replay",
    )
    local = ROOT / "results/local/keyed_reads/raw"
    local.mkdir(parents=True)
    rows, files = [], {}
    for r in records:
        task, seed, arm = r["key"].split("/")
        if arm.startswith("raw_"):
            continue
        folder = raw / "trials" / r["key"] / "attempt-001"
        bank = open_bank(raw, {k: d for k, d in r["data"].items() if k != "train"})
        net = initialize(
            TASKS[task], cfg["models"][arm], cfg["training"]["width"], int(seed), "cpu"
        )
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        data = intervene(net.eval(), TASKS[task], bank, cfg["eval_batch"])
        truth = data["probability"][np.arange(SIZE), LOOKUP]
        base = dict(
            key=r["key"],
            law=task.split("_")[1],
            model=arm,
            id_ok=r["id_ok"],
            correct=int((data["chosen"] == LOOKUP).sum()),
            mean_probability=truth.mean(),
            min_probability=truth.min(),
            probability=json.dumps(data["probability"].tolist()),
        )
        with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
            for split, (x, y) in bank.items():
                np.testing.assert_array_equal(data["soft_" + split], pred[split])
                row = dict(**base, split=split)
                pulse = x[..., -2].numpy() != 0
                for mode in ("soft", "hard", "oracle"):
                    a = data[mode + "_" + split]
                    err = a.astype(float) - y.numpy()
                    command = data[f"{mode}_{split}_command"] - data[f"oracle_{split}_command"]
                    row[mode + "_read"] = np.sqrt(np.mean(command[pulse].astype(float) ** 2))
                    row[mode + "_full"] = np.sqrt(np.mean(err**2))
                    row[mode] = np.sqrt(np.mean(err[:, -1] ** 2))
                rows.append(row)
        path = local / (r["trial"] + ".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
        files["raw/" + path.name] = file_hash(path)
    require(len(rows) == 105 * 9, "Wrong panel size")
    dest = OUT / "keyed_reads"
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    write_json(
        dest / "manifest.json",
        dict(
            source=file_hash(ROOT / "scripts/keyed_reads.py"),
            study=meta["identity"],
            replay=file_hash(replay),
            files=files,
        ),
    )
    print(
        len(rows),
        "panels, correct argmax in",
        sum(r["correct"] == 4 and r["split"] == "id" for r in rows),
        "of 105",
    )


if __name__ == "__main__":
    with installed():
        run()
