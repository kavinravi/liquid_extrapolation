"""Finite-horizon balanced truncation before extrapolation by signed composition."""

import json
from pathlib import Path

import numpy as np
import torch

from harness import build_model
from harness.storage import open_bank
from latent import installed, predict
from scripts.compare import write_csv
from scripts.latent_replay import load
from src.pilot import ROOT
from study.run import configure, file_hash, write_json


def gramians(w, c, horizon):
    a, b = w[..., :-1, :-1], w[..., :-1, -1:]
    p = q = np.zeros_like(a[0, 0])
    for _ in range(horizon):
        p = (a @ p @ a.swapaxes(-1, -2) + b @ b.swapaxes(-1, -2)).mean((0, 1))
        q = (a.swapaxes(-1, -2) @ q @ a).mean((0, 1)) + np.outer(c, c)
    return p, q


def balanced(w, c, horizon=24):
    def root(m):
        s, v = np.linalg.eigh((m + m.T) / 2)
        if s.min() < -1e-10 * max(1, s.max()):
            raise ArithmeticError("Invalid Gramian")
        return v * np.sqrt(s.clip(0))

    x, y = map(root, gramians(w, c, horizon))
    u, s, v = np.linalg.svd(y.T @ x)
    if s[0] <= 0:
        raise ValueError("Zero input-output response")
    return s, u.T @ y.T, x @ v.T


def project(w, c, factors, r):
    s, left_factor, right_factor = factors
    if not 1 <= r <= len(s) or s[r - 1] <= 1e-12 * s[0]:
        raise ValueError("Insufficient effective rank")
    scale = np.sqrt(s[:r])
    left, right = left_factor[:r] / scale[:, None], right_factor[:, :r] / scale
    np.testing.assert_allclose(left @ right, np.eye(r), atol=1e-7, rtol=0)
    m = np.tile(np.eye(r + 1), (2, 2, 1, 1))
    m[..., :r, :r] = left @ w[..., :-1, :-1] @ right
    m[..., :r, -1:] = left @ w[..., :-1, -1:]
    return m, c @ right


def error(x):
    a = np.abs(x).max()
    if not np.isfinite(a):
        return None
    return float(a * np.sqrt(np.mean((x / a) ** 2))) if a else 0.0


@torch.inference_mode()
def run():
    configure()
    root, meta, records, previous = load("latent_replication")
    replay = ROOT / "results/sweeps/latent_replication/replay.json"
    evidence = json.loads(replay.read_text())
    failures = {a["key"]: a for a in evidence["nonfinite"]}
    out = root.parent / "balancing"
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=False)
    cfg = meta["config"]
    rows, details = [], []
    for key, rec in records.items():
        task, seed, arm = key.split("/")
        if arm not in ("rank2", "rank3", "rank4", "rank8"):
            continue
        tag = key.replace("/", "-")
        folder = root / "trials" / key / f"attempt-{rec['attempt']:03}"
        source = folder / "predictions.npz"
        failed = rec["status"] == "failed"
        if failed:
            source = root / failures[key]["saved"]
            if file_hash(source) != failures[key]["sha256"]:
                raise ValueError(f"Changed failure replay for {key}")
        net = build_model(task, cfg["models"][arm], cfg["training"]["width"]).eval()
        net.load_state_dict(
            torch.load(folder / "weights.pt", weights_only=True, map_location="cpu")
        )
        w = net.matrices().double().numpy()
        c = np.eye(len(w[0, 0]) - 1)[0]
        factors = balanced(w, c)
        s = factors[0]
        bank = open_bank(root, {k: v for k, v in rec["data"].items() if k != "train"})
        with np.load(source) as archived:
            original = {k: archived[k].astype(float) for k in bank}
        args = dict(task=task, seed=seed, source=arm, source_failed=failed)
        ranks = {f"cut{n}": int(np.sum(s >= n * 0.001 * s[0])) for n in (1, 10, 50)}
        values = np.linalg.svd(w[..., :-1, :-1], compute_uv=False)
        details.append(
            dict(
                **args,
                **ranks,
                min_singular=values.min(),
                **{f"s{i + 1}": v for i, v in enumerate(s)},
            )
        )
        curves = {
            len(c): {k: predict(torch.from_numpy(w), x).numpy() for k, (x, _) in bank.items()}
        }
        save = {}
        for r in sorted({2, *ranks.values()} - {len(c)}):
            m, v = project(w, c, factors, r)
            save.update({f"w{r}": m, f"c{r}": v})
            curves[r] = {
                k: predict(torch.from_numpy(m), x, torch.from_numpy(v)).numpy()
                for k, (x, _) in bank.items()
            }
        save.update({f"r{r}_{k}": v for r, p in curves.items() for k, v in p.items()})
        np.savez_compressed(raw / f"{tag}.npz", **save)
        for method, r in dict(original=len(c), double=len(c), two=2, **ranks).items():
            for k, (_, y) in bank.items():
                a = (original if method == "original" else curves[r])[k]
                b = y.double().numpy()
                e = error(a - b)
                zero = error(b)
                rows.append(
                    dict(
                        **args,
                        method=method,
                        rank=r,
                        shift=k,
                        rmse=e,
                        zero=zero,
                        finite=e is not None,
                        unusable=e is None or e > 10 * zero,
                    )
                )
        print(tag, flush=True)
    if len(details) != 144 or len(rows) != 6048:
        raise ValueError("Incomplete reduction")
    write_csv(out / "scores.csv", rows)
    write_csv(out / "ranks.csv", details)
    sources = [
        Path(__file__),
        ROOT / "notes/balance.md",
        ROOT / "notes/conditioning.md",
        ROOT / "scripts/latent_replay.py",
        ROOT / "scripts/resumed_study.py",
    ]
    write_json(
        out / "manifest.json",
        dict(
            study=meta["identity"],
            interrupted=previous,
            replay=file_hash(replay),
            sources={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            files={str(p.relative_to(out)): file_hash(p) for p in out.rglob("*") if p.is_file()},
        ),
    )


if __name__ == "__main__":
    with installed():
        run()
