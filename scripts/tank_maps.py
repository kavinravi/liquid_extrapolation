"""Extract linear calibration maps from frozen models using pump settings alone."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from contexts import COUNT, KINDS
from harness import TASKS
from harness.plan import digest, source_hashes
from harness.runner import initialize
from harness.storage import read_manifest, read_record, require
from study.run import configure, file_hash

PUMP = "2a6da4ae0f990ad94003444ca7ac8e2a7a5c14dfab1951be1fa741260be54cf3"
START = np.arange(15, 66, 5)
GRIDS = ("hold", "split", "half", "quarter", "one", "unchanged")
RANDOM = (
    "ridge_swiglu",
    "ridge_gru",
    "ridge_liquid",
    "ridge_affine",
    "ridge_two_stage_both",
)


def pump(path):
    require(file_hash(path) == PUMP, "Unexpected pump commands")
    time, u = np.loadtxt(path, skiprows=1, delimiter=",").T
    require(
        len(u) == 80
        and np.max(abs(time - 4 * np.arange(80))) < 0.002
        and np.array_equal(np.arange(5, 80, 5), np.flatnonzero(np.diff(u)) + 1)
        and np.all((u >= 0) & (u <= 100)),
        "Unexpected timing or operating range",
    )
    return time, (u - 50) / 50


def commands(u, grid):
    require(grid in GRIDS, "Unknown clock comparison")
    size = {"half": 0.125, "quarter": 0.0625}.get(grid, 0.25)
    history = u[START[:, None] + np.arange(-COUNT, 0)]
    stride = 1 if grid == "split" else 5
    future = u[START[:, None] + np.arange(0, 15, stride)]
    if grid == "unchanged":
        future[:] = history[:, -1:]
    x = np.zeros((len(history), COUNT + future.shape[1], 3))
    x[..., 0] = np.column_stack((history, future))
    x[..., 1] = int(grid == "one")
    x[..., 2] = size
    x[:, COUNT:, 2] *= stride
    return x


def linear_map(features):
    """Fit a free offset on the observed prefix. Forecast changes relative to its end."""
    a = features[:, :COUNT]
    b = features[:, COUNT:] - a[:, -1:]
    a = a - a.mean(1, keepdims=True)
    gram = (a @ a.transpose(0, 2, 1)) / a.shape[-1]
    coef = (
        np.linalg.solve(gram + 0.001 * np.eye(COUNT), a).transpose(0, 2, 1)
        / a.shape[-1]
    )
    matrix = b @ coef
    return matrix - matrix.mean(-1, keepdims=True)


def maps(model, u):
    out = []
    for grid in GRIDS:
        x = torch.from_numpy(commands(u, grid))
        y = model.features(x).numpy()
        if grid == "split":
            y = y[:, np.r_[0:COUNT, COUNT + 4 : COUNT + 15 : 5]]
        out.append(linear_map(y))
    return np.stack(out)


def eligible(models):
    return sorted(
        k
        for k, v in models.items()
        if v["factory"] == "dwell:Interval"
        or (v["factory"] == "basisfit:Basis" and v["kwargs"]["rule"] == "ridge")
    )


@torch.inference_mode()
def extract(root, path):
    meta = read_manifest(root)
    cfg = meta["config"]
    pilot = root.name == "context_basis"
    tasks = ["context_" + k for k in KINDS] if pilot else ["commission_test"]
    methods = eligible(cfg["models"])
    require(
        root.name in ("context_basis", "commission_a", "commission_b")
        and cfg["tasks"] == tasks
        and cfg["training"]["width"] == 48
        and len(methods) == (11 if pilot else 27)
        and set(RANDOM) <= set(methods)
        and meta["sources"] == source_hashes(cfg),
        "Changed training source or model set",
    )
    _, u = pump(path)
    records = []
    outputs = []
    for t in tasks:
        for s in cfg["seeds"]:
            for m in methods:
                key = f"{t}/{s}/{m}"
                trial = root / "trials" / key / "attempt-001"
                r = read_record(trial / "record.json")
                weights = trial / "weights.pt"
                require(
                    r["trial"] == digest([meta["identity"], key, r["data"]])
                    and r["key"] == key
                    and r["status"] == "ok"
                    and r["attempt"] == 1
                    and r["files"]["weights.pt"] == file_hash(weights),
                    "Wrong fit or weights",
                )
                net = (
                    initialize(TASKS[t], cfg["models"][m], 48, s, "cpu").eval().double()
                )
                record = dict(
                    task=t,
                    seed=s,
                    model=m,
                    trial=r["trial"],
                    qualified=r["id_ok"],
                    weights=r["files"]["weights.pt"],
                )
                if m in RANDOM:
                    outputs.append(maps(net, u))
                    records.append(record | {"trained": False})
                net.load_state_dict(
                    torch.load(weights, weights_only=True, map_location="cpu"),
                    strict=True,
                )
                outputs.append(maps(net, u))
                records.append(record | {"trained": True})
    data = np.stack(outputs)
    require(
        data.shape == ((256 if pilot else 512), len(GRIDS), len(START), 3, COUNT)
        and np.isfinite(data).all()
        and np.abs(data.sum(-1)).max() < 1e-10,
        "Invalid feature map",
    )
    evidence = dict(
        source=file_hash(Path(__file__)),
        pump=PUMP,
        study=meta["identity"],
        grids=list(GRIDS),
        shape=list(data.shape),
        records=records,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    return data, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("pump", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.study.name == "context_basis":
        from contexts import installed
    else:
        from commission import installed
    configure()
    with installed():
        data, meta = extract(args.study, args.pump)
    out = args.output
    raw, mapping = out / "maps.npy", out / "receipt.json"
    if args.record:
        out.mkdir()
        with raw.open("xb") as f:
            np.save(f, data, allow_pickle=False)
        with mapping.open("x") as f:
            json.dump(meta | {"sha256": file_hash(raw)}, f, indent=2)
            f.write("\n")
    require(
        json.loads(mapping.read_text()) == meta | {"sha256": file_hash(raw)},
        "Changed maps",
    )
    np.testing.assert_array_equal(data, np.load(raw, allow_pickle=False), strict=True)
    print(out.name, data.shape, file_hash(raw), file_hash(mapping), flush=True)


if __name__ == "__main__":
    main()
