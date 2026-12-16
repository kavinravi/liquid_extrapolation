"""Hold the full terminal state fixed while changing each item's earlier commands."""

import numpy as np

from chains import hold, read
from harness.storage import require
from scripts.deadlines import CHANNELS

PATHS = ("large", "large_noise", "small", "small_noise", "shared", "shared_noise")


def histories(view, seed, count=128):
    """Each stimulus includes two matched pairs. All variants use the same clocks."""
    require(count > 0, "Empty set")
    k = np.random.default_rng([89502, seed]).uniform(2, 4)
    rng = np.random.default_rng([913820, seed])
    dt = rng.uniform(0.175, 0.325, (count, 8))
    short = rng.uniform(0.20, 0.30, count)
    long = rng.uniform(0.56, 0.64, count)
    roots = np.stack(
        (rng.uniform(0.392, 0.485, count), rng.uniform(0.91, 1.3, count)), 1
    )
    order = rng.choice([-1, 1], count)
    future = rng.uniform(-1, 1, (count, 1, 1))
    # Difference the three step responses to obtain the eight impulse responses.
    age = k * np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    e = np.exp(-age)
    steps = np.stack((1 - e, 1 - e * (1 + age), 1 - e * (1 + age + 0.5 * age**2)), 1)
    reach = -np.diff(steps, axis=-1, append=0)
    C = np.asarray(CHANNELS[view])
    N = np.eye(3, k=-1)
    obs = np.stack((C, C @ N, C @ N @ N))
    target = np.stack((np.zeros_like(roots), -0.5 * k * roots, np.ones_like(roots)), 2)
    target *= (order[:, None] / (roots - short[:, None]))[..., None]
    target = target @ np.linalg.inv(obs).T
    inverse = np.linalg.pinv(reach)
    free = target @ inverse.transpose(0, 2, 1)
    fixed = np.zeros_like(free)
    fixed[:, :, :7] = target @ np.linalg.pinv(reach[:, :, :7]).transpose(0, 2, 1)
    high = 0.62 / np.max(abs(free), axis=(1, 2))
    low = np.minimum(high, 0.62 / np.max(abs(fixed), axis=(1, 2)))
    require(np.all(high > low), "No reduction in separation")
    # A different change for each member of each pair, identical across variants.
    noise = rng.normal(size=(count, 4, 8)) @ (np.eye(8) - inverse @ reach)
    noise *= 0.32 / np.max(abs(noise), axis=2, keepdims=True)
    np.testing.assert_allclose(noise @ reach.transpose(0, 2, 1), 0, rtol=0, atol=1e-12)
    noise = noise.reshape(count, 2, 2, 8)
    paths = []
    for shape, s in ((free, high), (free, low), (fixed, low)):
        u = (shape * s[:, None, None])[:, :, None, :] * np.array([1, -1])[:, None]
        paths.extend((u, u + noise))
    radius = 1 - np.max(np.abs(paths), axis=(0, 2, 3))
    center = radius * rng.uniform(-1, 1, dt.shape)
    require((radius > 0).all(), "Invalid stimulus")
    for i, (tag, p) in enumerate(zip(PATHS, paths, strict=True)):
        u = center[:, None, None, :] + p
        x = np.empty((2, count, 2, 2, 9, 3))
        x[..., :8, 1] = u
        x[..., :8, 2] = dt[:, None, None, :]
        state = np.zeros((3, count, 2, 2))
        for j in range(8):
            x[..., j, 0] = read(state, view)
            state = hold(state, u[..., j], dt[:, j, None, None], k)
        s = high if i < 2 else low
        expected = (reach @ center[..., None])[..., 0].T[:, :, None, None]
        expected = expected + (target * s[:, None, None]).transpose(2, 0, 1)[
            ..., None
        ] * np.array([1, -1])
        np.testing.assert_allclose(state, expected, atol=1e-12, rtol=0)
        if i == 0:
            common = read(state, view).mean((1, 2))[:, None, None]
        np.testing.assert_allclose(read(state, view) - common, 0, rtol=0, atol=1e-12)
        x[..., 8, 0] = common
        x[..., 8, 1] = future
        x[..., 8, 2] = wait = np.stack((short, long))[:, :, None, None]
        y = read(hold(state[:, None], x[..., 8, 1], wait, k), view)
        if i in (0, 2):
            truth = y
        np.testing.assert_allclose(y, truth, atol=1e-12, rtol=0)
        np.testing.assert_allclose(y[0, :, 0], y[0, :, 1], atol=1e-12, rtol=0)
        gap = y[..., 0] - y[..., 1]
        require(
            np.all(
                np.sign(gap) * order[None, :, None]
                == np.array([[-1, -1], [1, -1]])[:, None, :]
            )
            and np.min(abs(gap)) > 1e-8
            and np.max(abs(u)) <= 1,
            "Invalid pairing",
        )
        yield (
            tag,
            dict(x=x, truth=truth, roots=roots, state=state, rate=np.array(k), scale=s),
        )
