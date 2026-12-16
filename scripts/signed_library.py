"""Read fixed scalar fits at a common reference duration and verify their deployment."""

import json

import numpy as np
import torch

from harness import TASKS
from harness.runner import initialize
from harness.storage import require
from scripts import signed_reference as ref
from scripts.feature_length import read
from scripts.signed_scores import grid
from scripts.sweep_summary import OUT, index
from signed import G, H0, SYSTEMS, generate, readings


def exports():
    report = OUT / ref.SOURCE / "report"
    entry = index(report)
    require(
        entry["complete"] == entry["planned"] == entry["replayed"] == 2496
        and entry["max_abs"] == 0,
        "Incomplete signed fits",
    )
    panels = [
        tuple(read(OUT / p, entry["id"])) for p in (ref.SOURCE + "_scores", "signed_reference")
    ]
    cfg = json.loads((report / "study.json").read_text())["config"]
    return cfg, panels, entry["id"]


@torch.no_grad()
def scalar(task, seed, arm, cfg, score, param):
    require(
        score["trial"] == param["trial"]
        and score["attempt"] == param["attempt"] == "1"
        and score["id_ok"] == param["id_ok"],
        "Wrong scalar fit",
    )
    spec = cfg["models"][arm]
    net = initialize(TASKS[task], spec, cfg["training"]["width"], seed, "cpu")
    net.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float32) for k, v in json.loads(param["weights"]).items()}
    )
    net.eval().double()
    p = float(net.score.power())
    r, c = net.base.coefficients()
    scale = getattr(net.score, "multiplier", 1)
    beta = getattr(net.score, "beta", 0)
    w = net.score.weight.detach().numpy().ravel() * (2 * scale * 2 ** (beta * (0.5 - p)))
    fitted = dict(weights=w, power=p, rate=float(r), strength=float(c))
    x = generate(task, seed, 5, "id")[0].astype(float)
    y = net(torch.from_numpy(x)).numpy()
    pred = forecasts({arm: fitted}, x[..., 4:6], x[..., -1], x[..., 0])
    np.testing.assert_allclose(pred, y, atol=1e-12, rtol=1e-12)
    nodes, mass, target = grid(task, 64)
    v = ref.field(nodes.numpy(), w)
    np.testing.assert_allclose(v, net.score(nodes).numpy().ravel(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(
        [p, float(r), float(c), np.sqrt(mass @ (v - G * target) ** 2)],
        [float(score[k]) for k in ("power", "rate", "strength", "score_rmse")],
        atol=1e-12,
        rtol=1e-12,
    )
    return fitted


def models(task, seed, cfg, panels):
    (s, p), (scores, params) = panels
    nets = {}
    for arm in cfg["models"]:
        k = task, seed, arm
        if s[k]["rate"]:
            nets[arm] = scalar(task, seed, arm, cfg, s[k], p[k])
    require(len(nets) == 16, "Wrong neural library")
    for m in ref.METHODS:
        k = task, seed, m
        d = params[k]
        require(all(d[v] == scores[k][v] for v in ("power", "rate")), "Inconsistent control")
        nets[m] = dict(
            weights=np.array(json.loads(d["weights"])),
            power=float(d["power"]),
            rate=float(d["rate"]),
            strength=1.0,
        )
    for m in ref.METHODS[3:]:
        np.testing.assert_array_equal(nets[m]["weights"], nets["corrected"]["weights"])
    return nets


def coefficients(nets):
    return np.array([[d[k] for d in nets.values()] for k in ("power", "rate", "strength")])


def fields(xy, nets):
    """Evaluate the 36 shared features once. The four local controls share the same field."""
    linear = [i for i, d in enumerate(nets.values()) if d["weights"].ndim == 1]
    local = [i for i in range(len(nets)) if i not in linear]
    weights = [d["weights"] for d in nets.values()]
    if local:
        require(
            all(np.array_equal(weights[i], weights[local[0]]) for i in local),
            "Different local fits",
        )
    matrix = np.stack([weights[i] for i in linear], 1)
    x = xy.reshape(-1, 2)
    out = np.empty((len(x), len(nets)))
    for i in range(0, len(x), 16384):
        z = x[i : i + 16384]
        block = out[i : i + 16384]
        block[:, linear] = ref.basis(z) @ matrix
        if local:
            block[:, local] = ref.field(z, weights[local[0]])[:, None]
    return out.reshape(*xy.shape[:-1], len(nets))


def sample(task, seed, dt, stream):
    rng = np.random.default_rng([stream[0], seed, list(SYSTEMS).index(task), stream[1]])
    flips = rng.random(dt.shape)
    draws = rng.random((3, *dt.shape))
    key, sign, u, v = readings(task, dt, draws, flips)
    return dict(
        flips=flips, draws=draws, key=key.astype(np.int8), sign=sign, xy=np.stack((u, v), -1)
    )


def forecasts(nets, xy, dt, keys):
    p, r, c = coefficients(nets)
    x = fields(xy, nets)
    h = dt[..., None]
    amount = keys[..., None] * np.sqrt(H0) * x * (h / H0) ** p
    return ref.path(amount, h, r, c)
