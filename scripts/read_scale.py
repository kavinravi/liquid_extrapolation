"""Factor the effect of changing an already correct key selection after training."""

import json

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from harness import TASKS
from harness.runner import initialize
from harness.storage import audit, open_bank, require
from keyed import SIZE
from recall import installed
from scripts.compare import write_csv
from scripts.recall_scores import weights, rms
from scripts.sweep_summary import OUT
from src.pilot import ROOT
from study.run import configure, file_hash, write_json

SPLITS = ("change", "change4", "change16", "change256", "release", "reuse_long", "id")


def parts(x, w):
    """Use only the fitted matrix and the input. Each pulse has one query."""
    m, j = w.max(-1)
    require(torch.all((w == m[:, None]).sum(1) == 1).item(), "Ambiguous winner")
    mem = x[:, :SIZE, :SIZE].transpose(1, 2) @ x[:, :SIZE, SIZE : SIZE + 1]
    q = x[..., :SIZE]
    gain = x[..., -2]
    hard = (q @ mem[:, j]).squeeze(-1) * gain
    selected = (q @ m) * hard
    full = (q @ (w @ mem)).squeeze(-1) * gain
    return hard, selected, full - selected


def motion(net, x, u):
    return net(torch.stack((u, x[..., -1]), -1))[..., 0]


def fit(net, x, y, w):
    h = parts(x, w)[0]
    trace = []

    def loss(a):
        mse = (motion(net, x, a * h) / a - y).square().mean().item()
        trace.append([a, mse])
        return mse

    result = minimize_scalar(
        loss, method="bounded", bounds=(0.9, 1.1), options={"xatol": 1.0e-8, "maxiter": 64}
    )
    require(result.success and result.nfev == len(trace), "Training scale fit")
    return result.x, np.asarray(trace)


def counterfactual(net, x, w, scale):
    h, s, b = parts(x, w)
    a = w.amax(-1).mean()
    outputs = motion(net, x.repeat(6, 1, 1), torch.cat([s + b, h, s, h + b, a * h, scale * h]))
    soft, hard, own, mixed, mean, tuned = outputs.chunk(6)
    return dict(
        soft=soft, hard=hard, own=own, mixed=mixed, mean=mean, units=mean / a, tuned=tuned / scale
    )


@torch.inference_mode()
def measure(net, bank, reference):
    w = weights(net)[1]
    np.testing.assert_array_equal(w.numpy(), reference["effective"])
    for split in SPLITS:
        x = bank[split][0]
        np.testing.assert_array_equal(
            net.read(x)[..., 0].numpy(), reference[f"soft_{split}_command"]
        )
        for k in ("soft", "hard"):
            u = torch.from_numpy(reference[f"{k}_{split}_command"])
            np.testing.assert_array_equal(
                motion(net.net, x, u).numpy(), reference[f"{k}_{split}"][..., 0]
            )
    net = net.net.double()
    w = w.double()
    x, y = [v[:512].double() for v in bank["train"]]
    scale, trace = fit(net, x, y[..., 0], w)
    row = dict(peak=w.amax(1).mean().item(), scale=scale, nfev=len(trace), mse=trace[:, 1].min())
    data = dict(w=w.numpy(), trace=trace)
    for split in SPLITS:
        x, y = [v.double() for v in bank[split]]
        for method, t in counterfactual(net, x, w, scale).items():
            pred = t.numpy()
            key = split + "_" + method
            data[key] = pred
            row[key] = rms(pred[:, -1] - y[:, -1, 0].numpy())
            if method in ("hard", "soft"):
                row[key + "_gap"] = np.max(np.abs(pred - reference[method + "_" + split][..., 0]))
    require(np.isfinite(list(row.values())).all(), "Invalid rescale")
    return row, data


def run():
    configure()
    base = ROOT / "results/local"
    parent = base / "routing_replication"
    raw = base / "read_scale/raw"
    raw.mkdir(parents=True)
    dest = OUT / "read_scale"
    dest.mkdir()
    meta, records = audit(parent)
    source = OUT / "recall_scores/manifest.json"
    proof = json.loads(source.read_text())
    require(proof["studies"]["routing_replication"] == meta["identity"], "Wrong intervention")
    cfg = meta["config"]
    rows = []
    files = {}
    prior = None
    for record in records:
        task, seed, m = record["key"].split("/")
        if not m.startswith(("soft_", "sharp_")):
            continue
        require(record["status"] == "ok" and record["attempt"] == 1, "Unchecked fit")
        if prior != (task, seed):
            bank = open_bank(parent, record["data"])
            prior = task, seed
        net = initialize(TASKS[task], cfg["models"][m], cfg["training"]["width"], int(seed), "cpu")
        path = parent / "trials" / record["key"] / "attempt-001/weights.pt"
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        fname = record["trial"] + ".npz"
        ref = base / "recall_scores/raw" / fname
        require(file_hash(ref) == proof["files"]["raw/" + fname], "Read audit failed")
        with np.load(ref, allow_pickle=False) as old:
            row, data = measure(net.eval(), bank, old)
        np.savez_compressed(raw / fname, **data)
        files["raw/" + fname] = file_hash(raw / fname)
        rows.append(dict(task=task, seed=int(seed), model=m, trial=record["trial"], **row))
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    require(len(rows) == 560, "Missing intervention")
    write_csv(dest / "scores.csv", rows)
    files["scores.csv"] = file_hash(dest / "scores.csv")
    paths = [
        "scripts/read_scale.py",
        "notes/read_scale.md",
        "scripts/recall_scores.py",
        "keyed/models.py",
        "phase/models.py",
        "routing/__init__.py",
        "recall/__init__.py",
        str(source.relative_to(ROOT)),
    ]
    write_json(
        dest / "manifest.json",
        dict(study=meta["identity"], sources={k: file_hash(ROOT / k) for k in paths}, files=files),
    )


if __name__ == "__main__":
    with installed():
        run()
