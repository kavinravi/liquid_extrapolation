"""Two pairs agree now and at the short horizon. Only one pair reverses order."""

import numpy as np

from chains import hold, read
from harness.storage import require

CHANNELS = {"third": (0, 0, 1), "average": (0.5, 0, 0.5), "difference": (0, 1, -1)}
TASKS = tuple(f"responsecurve_chain_{view}" for view in CHANNELS)
GRIDS = ("ordinary", "longer", "equal")


def cases(view, seed, tail, count=128):
    """Order axes as deadline, problem, reversing/stable, member, token, feature."""
    require(tail in (0, 1) and count > 0, "Invalid common ending")
    rng = np.random.default_rng([477315, seed])
    k = np.random.default_rng([89502, seed]).uniform(2, 4)
    dt = rng.uniform(0.175, 0.325, (count, 8))
    short = rng.uniform(0.2, 0.3, count)
    long = rng.uniform(0.56, 0.64, count)
    c = np.stack((rng.uniform(0.392, 0.485, count), rng.uniform(0.91, 1.3, count)), 1)
    order = rng.choice([-1, 1], count)
    # Linear map from eight command levels to the state at the last measurement.
    M = np.zeros((3, count, 8))
    for i, impulse in enumerate(np.eye(8)):
        M = hold(M, impulse, dt[:, i, None], k)
    C = np.asarray(CHANNELS[view])
    N = np.eye(3, k=-1)
    observable = np.stack((C, C @ N, C @ N @ N))
    d = (
        np.stack((np.zeros_like(c), -k * c / 2, np.ones_like(c)), 2)
        / (c - short[:, None])[..., None]
    )
    state = d @ np.linalg.inv(observable).T
    perturb = np.zeros((count, 2, 8))
    reach = M.transpose(1, 0, 2)[:, :, : 8 - tail]
    perturb[:, :, : 8 - tail] = state @ np.linalg.pinv(reach).transpose(0, 2, 1)
    np.testing.assert_allclose(
        perturb @ M.transpose(1, 2, 0), state, atol=1e-10, rtol=0
    )
    scale = 0.84 / np.max(abs(perturb), axis=(1, 2))
    perturb *= (scale * order)[:, None, None]
    base = rng.uniform(-1, 1, dt.shape) * (1 - abs(perturb).max(1))
    u = base[:, None, None, :] + perturb[:, :, None, :] * np.array([1, -1])[:, None]
    require(
        np.isfinite(u).all() and np.max(abs(u)) <= 1, "Command outside training range"
    )
    x = np.empty((2, count, 2, 2, 9, 3))
    x[..., :8, 1] = u
    x[..., :8, 2] = dt[:, None, None, :]
    z = np.zeros((3, count, 2, 2))
    for j in range(8):
        x[..., j, 0] = read(z, view)
        z = hold(z, u[..., j], dt[:, j, None, None], k)
    y = read(z, view)
    common = y.mean((1, 2))[:, None, None]
    require(np.max(abs(y - common)) < 1e-12, "Initial readings differ")
    x[..., 8, 0] = common
    x[..., 8, 1] = rng.uniform(-1, 1, (count, 1, 1))
    x[..., 8, 2] = h = np.stack((short, long))[:, :, None, None]
    truth = read(hold(z[:, None], x[..., 8, 1], h, k), view)
    s = k * h[..., 0]
    contrast = np.exp(-s) * s * k * (h[..., 0] - c) / (c - short[:, None])
    contrast *= scale[:, None] * order[:, None]
    np.testing.assert_allclose(
        truth[..., 0] - truth[..., 1], contrast, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(truth[0, :, 0], truth[0, :, 1], rtol=0, atol=1e-12)
    require(np.min(abs(contrast)) > 1e-8, "Ambiguous ranking")
    return dict(x=x, truth=truth, roots=c, rate=np.array(k), state=z)


def measure(truth, prediction):
    require(
        truth.shape == prediction.shape
        and truth.shape[1:] == (2, 2)
        and np.isfinite(prediction).all(),
        "Invalid paired forecasts",
    )
    delta = truth[..., 0] - truth[..., 1]
    gap = prediction[..., 0] - prediction[..., 1]
    require(np.all(delta != 0), "Ambiguous target")
    loss = (1 - np.sign(delta) * np.sign(gap)) / 2
    return dict(
        wrong=loss.mean(),
        reverse=loss[:, 0].mean(),
        stable=loss[:, 1].mean(),
        either=(1 - np.prod(1 - loss, axis=1)).mean(),
        regret=np.mean(abs(delta) * loss),
        rmse=np.mean((truth - prediction) ** 2) ** 0.5,
        distance=(np.mean((delta - gap) ** 2) / np.mean(delta**2)) ** 0.5,
        size=np.mean(abs(delta)),
    )


def report(truth, forecasts):
    return [
        dict(grid=g, **measure(truth[min(i, 1)], pred))
        for i, (g, pred) in enumerate(zip(GRIDS, forecasts, strict=True))
    ]
