"""Score sign loss and observed gain by coupling each record to its own pure noise."""

import numpy as np
import torch

from evidence import generate, installed
from harness import TASKS
from harness.evaluation import predict
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from scripts.compare import write_csv
from scripts.sweep_summary import OUT, index
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

COUPLED = ("id", "mild", "weak")


def rebuild(task, seed, cfg, bank):
    system = task.split("_", 1)[1]
    data, paired = {}, {}
    for k, (x, y) in bank.items():
        if k == "mirror":
            data[k + "_sign"] = -data["weak_sign"]
            continue
        draw = seed if k == "train" or cfg["case_seed"] is None else cfg["case_seed"]
        inputs, sign, noise, draws = generate(system, draw, len(x), k)
        np.testing.assert_array_equal(inputs, x.numpy())
        if k == "train":
            np.testing.assert_array_equal(sign, y[..., 0].numpy())
        data[k + "_sign"] = sign
        data[k + "_noise"] = noise
        data[k + "_uniform"] = draws
        if k in COUPLED:
            inputs[..., 4] = noise
            inputs[..., 5] = np.sqrt(inputs[..., 6]) * inputs[..., 4]
            data[k + "_pure"] = inputs
            paired[k] = torch.from_numpy(inputs), y
    return data, paired


def score(pred, bank, truth, pure):
    row = {}
    for k, (x, y) in bank.items():
        if k == "train":
            continue
        f = pred[k][:, -1, 0].astype(float)
        t = truth[k + "_sign"][:, -1]
        posterior = y[:, -1, 0].numpy().astype(float)
        row[k] = np.sqrt(np.mean((f - posterior) ** 2))
        row[k + "_zero"] = np.sqrt(np.mean(posterior**2))
        row[k + "_power"] = np.mean(f**2)
        row[k + "_sign_mse"] = np.mean((f - t) ** 2)
        row[k + "_bayes_mse"] = np.mean((posterior - t) ** 2)
        row[k + "_accuracy"] = np.mean((np.sign(f) == t) + 0.5 * (f == 0))
        row[k + "_correlation"] = np.mean(f * t)
        if k in COUPLED:
            delta = f - pure[k][:, -1, 0]
            shift = np.abs(x.numpy()[..., 4].astype(float) - truth[k + "_pure"][..., 4]).max(1)
            require((shift > 0).all(), "Missing perturbation")
            row[k + "_delta"] = np.sqrt(np.mean(delta**2))
            row[k + "_gain"] = np.sqrt(np.mean((delta / shift) ** 2))
            row[k + "_max_gain"] = np.max(abs(delta) / shift)
            row[k + "_signal"] = np.mean(delta * t)
    row["reversal"] = np.sqrt(np.mean((pred["weak"].astype(float) + pred["mirror"]) ** 2))
    require(all(np.isfinite(v) for v in row.values()), "Nonfinite diagnostic")
    return row


def run(name):
    configure()
    raw = ROOT / "results/local" / name
    base = OUT / name
    root = ROOT / "results/local" / (name + "_scores") / "raw"
    meta, records = audit(raw)
    cfg = meta["config"]
    evidence = index(base / "report")
    require(
        meta["identity"] == evidence["id"]
        and evidence["replayed"] == evidence["complete"] == evidence["planned"]
        and evidence["max_abs"] == 0,
        "Unverified filters",
    )
    root.mkdir(parents=True)
    files, rows = {}, []

    def save(tag, d):
        path = root / (tag + ".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, **d)
        files["raw/" + path.name] = file_hash(path)

    previous = None
    for r in records:
        task, s, arm = r["key"].split("/")
        seed = int(s)
        if (task, seed) != previous:
            bank = open_bank(raw, r["data"])
            truth, paired = rebuild(task, seed, cfg, bank)
            save(f"{task}_{s}", truth)
            previous = task, seed
        net = initialize(TASKS[task], cfg["models"][arm], cfg["training"]["width"], seed, "cpu")
        folder = raw / "trials" / r["key"] / f"attempt-{r['attempt']:03d}"
        net.load_state_dict(
            torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        )
        pure = predict(net.eval(), TASKS[task], paired, "cpu", cfg["eval_batch"])
        save(r["trial"], pure)
        with np.load(folder / "predictions.npz", allow_pickle=False) as pred:
            row = score(pred, bank, truth, pure)
        require(abs(row["weak"] - r["primary"]) < 1e-14, "Different terminal metric")
        rows.append(
            dict(
                task=task,
                model=arm,
                seed=seed,
                id_ok=r["id_ok"],
                attempt=r["attempt"],
                trial=r["trial"],
                **row,
            )
        )
    require(len(files) == len(records) + len(cfg["tasks"]) * len(cfg["seeds"]), "Incomplete bank")
    dest = OUT / (name + "_scores")
    dest.mkdir()
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    note = "notes/evidence_checks.md"
    write_json(
        dest / "manifest.json",
        dict(
            study=meta["identity"],
            source=file_hash(ROOT / "scripts/evidence_scores.py"),
            sources={note: file_hash(ROOT / note)},
            files=files,
            replay=file_hash(base / "replay.json"),
        ),
    )
    print(len(rows), "models,", len(files) - 1, "archives", flush=True)


if __name__ == "__main__":
    with installed():
        run("evidence_pilot")
