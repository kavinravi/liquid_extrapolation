"""Independent check from the compressed recordings, saved weights and sealed outputs."""

import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from harness import TASKS, build_model
from multirate import RECORDS, installed
from scripts.resumed_study import load_resumed
from scripts.sweep_summary import OUT
from study.run import configure, file_hash, write_json


def block_queries(u, times, k):
    """Construct hypothetical endpoints by appending commands to each actual prefix."""
    history = []
    for t in times:
        lead = t - t % k
        prefix = list(u[:t]) + [u[t - 1]] * (2 * k)
        history.append([prefix[e - 48 : e] for e in (t, lead, lead + k, lead + 2 * k)])
    return np.asarray(history).transpose(1, 0, 2)


def reconstruct(z, times, k):
    shifted, left, right, far = z
    r = (times % k) / k
    return dict(
        shift=shifted,
        left=left,
        linear=(1 - r) * left + r * right,
        quadratic=(1 - r) * (2 - r) / 2 * left + r * (2 - r) * right + r * (r - 1) / 2 * far,
    )


@torch.inference_mode()
def verify():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    configure()
    root, meta, records, previous = load_resumed("multirate")
    assert not previous and len(records) == 384
    cfg = meta["config"]
    forecast = root.parent / "multirate_forecast"
    folder = root.parent / "multirate_scores"
    scores = folder / "scores.csv"
    with scores.open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 5140
    by = {(r["file"], r["rule"], r["split"]): r for r in table}
    assert len(by) == len(table)
    with (forecast / "inventory.csv").open() as f:
        inventory = list(csv.DictReader(f))
    locked = json.loads((forecast / "manifest.json").read_text())
    nchecked = nvalues = 0
    peak = 0.0
    for name in cfg["tasks"]:
        _, dataset, stride = name.split("_")
        k = int(stride)
        source = Path(os.environ["DAISY_" + dataset.upper()])
        assert file_hash(source) == RECORDS[dataset][1]
        u, y = np.loadtxt(source).T[-2:]
        end, stop = len(u) * 3 // 5, len(u) * 4 // 5
        center = y[k : end + 1 : k].mean()
        scale = y[k : end + 1 : k].std()
        u = (u - u[:end].mean()) / u[:end].std()
        times = np.arange(stop + 1, len(u))
        valid = np.array([end + k * (1 + i * ((stop - end) // k - 1) // 49) for i in range(50)])
        windows = block_queries(u, times, k)

        def network(z):
            tokens = torch.tensor(z, dtype=torch.float32).reshape(-1, 48 // k, k)
            data = torch.cat((tokens, torch.full_like(tokens[..., 0:1], 0.24)), dim=2)
            out = torch.cat([model(batch)[:, -1, 0] for batch in data.split(128)]).double().numpy()
            return out * scale + center

        for r in inventory:
            if r["task"] != name:
                continue
            model_name, seed = r["model"], int(r["seed"])
            rel = "raw/" + r["file"]
            assert file_hash(forecast / rel) == locked["files"][rel]
            with np.load(forecast / rel) as saved:
                validation = saved["validation"]
                assert np.isclose(
                    math.dist(validation, y[valid]) / math.sqrt(len(valid)),
                    float(r["validation_rmse"]),
                    atol=1e-12,
                    rtol=1e-11,
                )
                if seed:
                    folder_w = root / "trials" / name / str(seed) / model_name / "attempt-001"
                    model = build_model(
                        TASKS[name], cfg["models"][model_name], cfg["training"]["width"]
                    ).eval()
                    model.load_state_dict(
                        torch.load(folder_w / "weights.pt", weights_only=True, map_location="cpu")
                    )
                    test = {"shift": network(windows[0])}
                    if model_name.startswith("block_"):
                        test = reconstruct(
                            [test["shift"], *[network(w) for w in windows[1:]]], times, k
                        )
                    assert set(test) == set(saved.files) - {"validation"}
                    for rule, p in test.items():
                        peak = max(peak, float(np.abs(p - saved[rule]).max()))
                        np.testing.assert_allclose(p, saved[rule], rtol=1e-11, atol=1e-11)
                        nvalues += len(p)
                for rule in set(saved.files) - {"validation"}:
                    p = saved[rule]
                    for condition in ["missing", "earlier", *(f"phase{j}" for j in range(k))]:
                        if condition.startswith("phase"):
                            ix = times[times % k == int(condition[-1])]
                        else:
                            ix = times[times % k > 0]
                            if condition == "earlier":
                                ix = ix[1:]
                        delta = p[ix - stop - 1] - y[ix - int(condition == "earlier")]
                        row = by.pop((r["file"], rule, condition))
                        assert len(delta) == int(row["n"])
                        v = (
                            math.sqrt(math.fsum(d * d for d in delta) / len(delta)),
                            math.fsum(abs(d) for d in delta) / len(delta),
                            max(abs(delta)),
                        )
                        np.testing.assert_allclose(
                            v,
                            [float(row[a]) for a in ("rmse", "mae", "peak")],
                            rtol=1e-11,
                            atol=1e-12,
                        )
                        nchecked += 1
        print(name, nchecked, nvalues, flush=True)
    assert not by and nchecked == 5140 and nvalues == 479040
    data = dict(
        scores=file_hash(scores),
        source=file_hash(Path(__file__)),
        rows=nchecked,
        values=nvalues,
        max_abs=peak,
    )
    write_json(OUT / "multirate_scores/independent.json", data)
    print(data)


if __name__ == "__main__":
    with installed():
        verify()
