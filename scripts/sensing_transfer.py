"""Use a frozen response basis to choose one timestamp before seeing its value."""

import argparse
from pathlib import Path

import numpy as np
import torch

from commission import LAWS, simulate
from contexts import COUNT, NOISE
from harness.storage import require
from scripts import frozen
from scripts.commission_controls import features

SOURCES = (
    "sensing_transfer",
    "tank_maps",
    "commission_controls",
    "context_controls",
    "blend_controls",
)
FIXED = ("recent", "smooth", "cascade", "filters", "pool")
GRIDS = ("short", "long", "split", "far")
BLIND = 0.25
BLIND_LOSS = (1 - 2**-0.5) / 2


def turn(x):
    return x[..., ::-1] * [-1, 1]


def experiment(seed, n=128):
    rng = np.random.default_rng([960419, seed])

    def directions(shape):
        t = rng.uniform(-np.pi, np.pi, shape)
        return 0.8 * np.stack((np.cos(t), np.sin(t)), -1)

    def params():
        return (
            rng.uniform(1.3, 3.2, n),
            rng.uniform(1.1, 2.9, n),
            rng.integers(2, size=n),
        )

    p = params() + params()
    history = directions((n, COUNT))
    dt = rng.uniform(0.175, 0.325, (n, COUNT))
    first = directions(n)
    second = turn(first) * rng.choice([-1, 1], size=(n, 1))
    program = np.stack((first, second, np.zeros_like(first)), 1)
    actions = np.stack((program, -program, turn(program), -turn(program)), 1)
    query = {}
    for name, duration in zip(GRIDS, (0.25, 0.6, 0.3, 1.2), strict=True):
        u = actions.repeat(2, 2) if name == "split" else actions
        query[name] = u, np.full(u.shape[:-1], duration)
    return (history, dt), query, p, rng.normal(size=(n, 2)), rng.normal(size=(n, COUNT))


def truth(law, history, query, params):
    def system(u, dt):
        flat = u.reshape(-1, u.shape[-2], 2)
        t = dt.reshape(flat.shape[:2])
        p = tuple(x.repeat(len(flat) // len(u)) for x in params)
        # Keep the valve quadrature accurate even during a single far request.
        parts = 6 if law in ("valve", "difference") else 1
        clock = t.repeat(parts, 1) / parts
        paths = [
            simulate(law, c.repeat(parts, 1), np.zeros_like(clock), clock, p)[
                :, parts - 1 :: parts
            ]
            for c in np.moveaxis(flat, -1, 0)
        ]
        return np.stack(paths, -1).reshape(u.shape)

    h = system(*history)
    q = {}
    for g, (u, t) in query.items():
        y = system(u, t)[:, :, -1]
        a = q[g] = y[:, ::2] - y[:, 1::2]
        np.testing.assert_allclose(a[:, 1], turn(a[:, 0]), atol=1e-12, rtol=1e-12)
        require(np.all(np.linalg.norm(a, axis=-1) > 1e-12), "Undefined target")
    np.testing.assert_allclose(q["long"], q["split"], atol=1e-12, rtol=1e-12)
    q["split"] = q["long"]
    return h, q


def correlations(h, q):
    """Each row maps the same two independent unit-variance latent gains to a scalar."""
    a = h / np.sqrt((h * h).sum(-1, keepdims=True) + NOISE**2)
    b = q / np.linalg.norm(q, axis=-1, keepdims=True)
    r = b @ a.swapaxes(-1, -2)
    require(np.max(np.abs(r)) <= 1 + 1e-12, "Invalid correlation")
    return np.clip(r, -1, 1)


def error(r):
    return np.arccos(r) / np.pi


def loss(r):
    return (1 - r) / 2


def encode(net, u, dt):
    """Apply the *same* frozen encoder independently to the two input channels."""
    x = np.stack((u, np.zeros_like(u), np.broadcast_to(dt[..., None], u.shape)), -1)
    paths = x.swapaxes(-3, -2).reshape(-1, u.shape[-2], 3)
    if isinstance(net, str):
        require(net in FIXED, "Unknown reference")
        if net == "recent":
            values = paths[..., :1].copy()
            for j in range(1, values.shape[1]):
                values[:, j] = np.where(
                    values[:, j] == 0, values[:, j - 1], values[:, j]
                )
        elif net in ("smooth", "cascade"):
            from plants import advance

            y = z = np.zeros(len(paths))
            table = []
            for v, _, step in paths.transpose(1, 2, 0):
                y, z = advance("lag", y, z, v, 0, step, 2, 2)
                table.append(z if net == "smooth" else y)
            values = np.stack(table, 1)[..., None]
        else:
            values = features(paths, net == "pool").transpose(0, 2, 1)
    else:
        values = net.features(torch.from_numpy(paths)).numpy()
    return (
        values.reshape(*u.shape[:-2], 2, u.shape[-2], -1)
        .swapaxes(-3, -2)
        .reshape(*u.shape[:-1], -1)
    )


def design(x, v):
    """Return the gain in variance for each single reading and the Ridge maps."""
    reg = 0.001 * x.shape[-1]
    scale = (x * x).sum(-1)[:, None] + reg
    cross = v @ x.swapaxes(-1, -2)
    gains = cross**2 / scale
    chosen = np.argmax(gains, axis=-1)
    full = np.linalg.solve(
        x @ x.swapaxes(-1, -2) + np.eye(COUNT) * reg, cross.swapaxes(-1, -2)
    ).swapaxes(-1, -2)
    return chosen, gains, cross / scale, full


def policy(net, history, query):
    raw, dt = history
    x = encode(net, raw, dt) - encode(net, np.zeros_like(raw), dt)
    result = {}
    for grid, (u, t) in query.items():
        s = encode(net, u, t)[..., -1, :]
        v = s[:, ::2] - s[:, 1::2]
        result[grid] = design(x, v)
    return result


def risk(h, q, rule, gains, noise):
    j, _, coeff, full = rule
    r = correlations(h, q)
    oracle = np.abs(r)
    adaptive = oracle.max(-1)
    fixed = error(oracle).mean(1).min(-1)
    fixed_loss = loss(oracle).mean(1).min(-1)
    require(
        np.min(fixed) >= BLIND - 1e-12 and np.min(fixed_loss) >= BLIND_LOSS - 1e-12,
        "Invalid request-blind bound",
    )

    def take(a, ids=j):
        return np.take_along_axis(a, ids[..., None], axis=-1)[..., 0]

    effective = r * np.sign(coeff)
    selected = take(effective)
    # Weighting all readings combines their signals linearly and their noise in quadrature.
    signal = full @ h
    variance = (signal**2).sum(-1) + NOISE**2 * (full**2).sum(-1)
    denom = np.sqrt(variance) * np.linalg.norm(q, axis=-1)
    all_corr = np.divide(
        (signal * q).sum(-1), denom, out=np.zeros_like(denom), where=denom > 0
    )
    require(np.max(np.abs(all_corr)) <= 1 + 1e-12, "Invalid full-reading correlation")

    y = (h @ gains[..., None])[..., 0] + NOISE * noise
    pred = take(coeff) * take(np.broadcast_to(y[:, None, :], r.shape))
    actual = (q @ gains[..., None])[..., 0]
    raw = dict(
        error=error(selected),
        loss=loss(selected),
        # Expected forgone absolute output, without normalization.
        cost=np.linalg.norm(q, axis=-1) * np.sqrt(2 / np.pi) * loss(selected),
        oracle=error(adaptive),
        oracle_loss=loss(adaptive),
        choice=error(take(oracle)),
        fixed=fixed,
        fixed_loss=fixed_loss,
        other=error(take(effective, j[:, ::-1])),
        uniform=error(effective).mean(-1),
        last=error(effective[..., -1]),
        all=error(np.clip(all_corr, -1, 1)),
        changed=j[:, 0] != j[:, 1],
        empirical=(1 - np.sign(pred) * np.sign(actual)) / 2,
    )
    values = {k: float(x.mean()) for k, x in raw.items()}
    return values, dict(pred=pred, actual=actual, correlation=selected)


def evaluate(seeds, net):
    scores, arrays = [], {}
    for seed in seeds:
        history, query, params, gains, noise = experiment(seed)
        systems = {law: truth(law, history, query, params) for law in LAWS}
        if net is None:
            for i, arr in enumerate((*history, *params, gains, noise)):
                arrays[f"{seed}_input_{i}"] = arr
            for grid, (u, dt) in query.items():
                arrays[f"{seed}_{grid}_u"] = u
                arrays[f"{seed}_{grid}_dt"] = dt
            for law, (h, q) in systems.items():
                arrays[f"{seed}_{law}_history"] = h
                for grid, delta in q.items():
                    arrays[f"{seed}_{law}_{grid}"] = delta
        for method in FIXED if net is None else ("net",):
            maps = policy(method if net is None else net, history, query)
            for grid, rule in maps.items():
                key = f"{seed}_{method}_{grid}"
                for name, arr in zip(
                    ("index", "gain", "map", "full"), rule, strict=True
                ):
                    arrays[f"{key}_{name}"] = arr
                for law, (h, q) in systems.items():
                    values, trace = risk(h, q[grid], rule, gains, noise)
                    scores.append(
                        dict(
                            case_seed=seed, control=method, law=law, grid=grid, **values
                        )
                    )
                    for name, arr in trace.items():
                        arrays[f"{key}_{law}_{name}"] = arr
    return scores, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    seeds = frozen.BLOCKS[args.study.name]
    src = [Path(__file__).with_name(k + ".py") for k in SOURCES]
    frozen.run(
        args.study,
        args.output,
        args.record,
        src,
        lambda seed, net: evaluate([seed] if seed else seeds, net),
    )


if __name__ == "__main__":
    main()
