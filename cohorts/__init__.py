"""Use a reference population with frozen forecasters trained on early signals."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from extension import paths
from harness import TASKS
from harness.storage import require
from harness.tasks import Task
from scripts.peer_scale import GROUP, angle, draw
from shares import Forecast, SCALE, RATIO_SCALE, encode, population
from src.tasks import DIMS
from study.models import CLOCK

TASK = "cohort_sensor"
PEERS, TARGETS = 127, 32
SIZE = PEERS + 4 * TARGETS
ARMS = (
    "equal_swiglu",
    "equal_liquid",
    "equal_gru",
    "equal_affine",
    "equal_cfc",
    "equal_mlp",
    "local_liquid",
    "local_swiglu",
)
MODELS = tuple(k + "_" + a for k in ("signed", "folded") for a in ARMS)
RULES = ("ratio", "level", "trend", "raw", "project", "original")
CONTROL = ("angle", "common")
OUTCOMES = ("late", "switch", "stable", "ties")


def readings(rng, group, n):
    """Every independent block has 127 reference pairs followed by 32 target quartets."""
    b = draw(rng, group, n)
    ref = np.where(b["coin"] < 0.5, b["cf"][:, 1:], b["cs"][:, 1:])
    diff = (b["w"] * b["gap"] + b["h"])[:, 1:]
    b = draw(rng, group, n)
    orientation = np.array([1.0, -1.0, 1.0, -1.0])
    future = orientation * [-1.0, -1.0, 1.0, 1.0]
    c = np.stack((b["cf"], b["cs"]), -1)[:, :TARGETS].repeat(2, axis=-1)
    d = b["gap"][:, :TARGETS, None] * orientation + b["h"][:, :TARGETS, None]
    obs = np.stack((np.c_[ref, c.reshape(n, -1)], np.c_[diff, d.reshape(n, -1)]), -1)
    gain = np.exp(rng.uniform(-np.log(16.0), np.log(16.0), n))
    obs[..., 0] *= gain[:, None]
    # The peer rows contain no outcome. The last four fields support independent rescoring.
    y = np.zeros((n, SIZE, 6))
    y[:, PEERS:, :2] = np.tile(np.stack((orientation, future), 1), (TARGETS, 1))
    y[..., 2:4] = obs
    y[..., 4] = gain[:, None]
    y[..., 5] = np.arange(SIZE) < PEERS
    return obs, y


def align(obs, center):
    """Use only independent reference readings for both channel scales."""
    scale = np.median(abs(obs[:, :PEERS]), axis=1, keepdims=True)
    require((scale > 0).all() and (center > 0).all(), "Empty reference channel")
    return obs / scale * center


class Sensor(Task):
    @property
    def length(self):
        return 2

    def batches(self, seed, eval_size, train_size=0, *, case_seed=None):
        require(
            not train_size and case_seed is None and eval_size > 0,
            "Frozen evaluation only",
        )
        # Original training observations. Labels from this reconstruction are discarded.
        center = np.median(abs(population(seed, 65536, train=True)[0]), axis=0)
        x, d, r = population(seed + 1000000, max(1, eval_size))
        bank = {"id": encode(x, np.c_[SCALE * d[:, :3], RATIO_SCALE * r[:, :3]], 0.4)}
        for i, g in enumerate(GROUP):
            rng = np.random.default_rng([982601, seed, i])
            obs, y = readings(rng, g, eval_size)
            clean = align(obs, center)
            bank[g] = encode(clean.reshape(-1, 2), y.reshape(-1, 6), 0.4)
        return bank


class Frozen(Forecast):
    def __init__(self, task, width, *, arm, geometry, folded):
        super().__init__(task, width, arm=arm, geometry=geometry)
        self.folded = folded
        self.requires_grad_(False)


def rank(signal):
    """Return +1 for keeping the early sign. Exact ties are fair coins."""
    return np.sign(
        signal[:, PEERS:] - np.median(signal[:, :PEERS], axis=1, keepdims=True)
    )


def forecast(p):
    """Each learned rule uses only early predictions. No target labels enter."""
    a, b, _, r, s, _ = np.moveaxis(p, -1, 0)
    orient = np.sign(a)
    early = orient[:, PEERS:]
    trend, raw = 5 * s - 4 * r, 5 * b - 4 * a
    return early, {
        "ratio": early * rank(orient * s),
        "level": early * rank(orient * b),
        "trend": early * rank(orient * trend),
        "raw": early * rank(orient * raw),
        "project": np.sign(trend[:, PEERS:]),
        "original": np.sign(raw[:, PEERS:]),
    }


def analytic(obs):
    c, d = np.moveaxis(obs, -1, 0)
    early = np.sign(d[:, PEERS:])
    return early, {"angle": early * rank(-angle(c, d)), "common": early * rank(-c)}


def error(p, y):
    return 0.5 * (1 - np.sign(p) * np.sign(y))


def score(first, choices, truth):
    now, later = np.moveaxis(truth, -1, 0)
    a = error(first, now)
    out = {}
    for name, p in choices.items():
        b = error(p, later)
        both = (1 - (1 - a) * (1 - b)).reshape(-1, 2, 2)
        out[name + "_late"] = b.mean()
        out[name + "_switch"] = both[:, 0].mean()
        out[name + "_stable"] = both[:, 1].mean()
        out[name + "_ties"] = (p == 0).mean()
    return out


def summarize(raw, targets):
    p, y = (v["id"][:, 1].astype(float) for v in (raw, targets))
    out = {
        "id": dict(
            rmse=float(np.sqrt(np.mean((p[:, 1] - y[:, 1]) ** 2)) / SCALE),
            zero=float(np.sqrt(np.mean(y[:, 1] ** 2)) / SCALE),
            ratio_late=error(p[:, 4], y[:, 4]).mean(),
        )
    }
    for g in GROUP:
        p, y = (v[g][:, 1].astype(float).reshape(-1, SIZE, 6) for v in (raw, targets))
        require(
            p.shape == y.shape
            and np.all(y[:, :PEERS, :2] == 0)
            and np.all(y[..., 5] == (np.arange(SIZE) < PEERS))
            and np.all(abs(y[:, PEERS:, :2]) == 1),
            "Damaged cohort",
        )
        truth = y[:, PEERS:, :2]
        a, learned = forecast(p)
        b, control = analytic(y[..., 2:4])
        out[g] = dict(
            early=error(a, truth[..., 0]).mean(),
            observed=error(b, truth[..., 0]).mean(),
        )
        out[g].update(score(a, learned, truth))
        out[g].update(score(b, control, truth))
    return out


@contextmanager
def installed():
    with (
        patch.dict(
            TASKS,
            {TASK: Sensor(TASK, "paths", 3, 6, "delay", "ratio_late", 0.4)},
            clear=True,
        ),
        patch.dict(DIMS, {TASK: (3, 6)}),
        patch.dict(CLOCK, {TASK: 0.4}),
        patch.object(paths, "GRIDS", ()),
        patch.object(paths, "summarize", summarize),
    ):
        yield
