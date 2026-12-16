"""Evaluate the odd three-dimensional example, including its exact training second moment."""

from mpmath import mp

from scripts.compare import write_csv
from scripts.sweep_summary import OUT


def planes(alpha):
    """Two physical dimensions per rotating plane and two stationary directions."""
    c = mp.sqrt(1 - alpha**2)
    j = mp.diag([-1, -1, 1, 1, -alpha, alpha])
    j[4, 5] = j[5, 4] = c
    z = mp.matrix([0, 0, 0, 0, 0, 1])
    w = mp.matrix(3, 6)
    w[0, 4], w[1, 5] = 1, alpha / 4
    for i, (s, derivative) in enumerate(((1, -3), (4, 3))):
        r = 1 / (s * mp.sqrt(abs(derivative) * (1 + alpha / (4 * s))))
        z[2 * i] = alpha * r
        w[1, 2 * i] = 1 / (s * r * derivative)
        w[2, 2 * i + 1] = 1 / (mp.sqrt(s) * r * derivative)
    w[0, :] += mp.sqrt(alpha) * w[2, :]
    w[1, :] -= c * mp.sqrt(alpha) / 4 * w[2, :]
    w = w[:2, :]
    d = mp.cholesky(w * w.T) ** -1 * w
    assert mp.norm(d * j * d.T) < mp.eps * 256 and mp.norm(z) < 2
    return mp.sqrt(2) * d, z / 2, j


def errors(h, alpha):
    d, z, _ = planes(alpha)
    # Complex coefficients of the real output at frequencies -2 to 2.
    modes = {0: d[:, 5] * z[5]}
    for k in (1, 2):
        i = 2 * k - 2
        modes[k] = (d[:, i] - 1j * d[:, i + 1]) * (z[i] / 2)
        modes[-k] = modes[k].conjugate()

    # Each of five independent command durations is uniform on [.1, .3].
    theta = {j: mp.exp(mp.j * j / h) * mp.sinc(mp.mpf(j) / (10 * h)) ** 5 for j in range(-4, 5)}
    mean = mp.fsum(mp.fdot(a, b) * theta[i + j] for i, a in modes.items() for j, b in modes.items())
    probe = sum((a * mp.exp(1j * j / 2) for j, a in modes.items()), mp.zeros(2, 1))
    assert mean.real > 0 and abs(mean.imag) < 512 * mp.eps
    return mp.sqrt(mean.real), mp.norm(probe)


def examples():
    with mp.workdps(145):
        for h in (10**4, 10**5, 10**6, 10**7):
            for j in range(-12, 13):
                alpha = mp.power(10, mp.mpf(j) / 2) / h**2
                delta, gap = errors(h, alpha)
                reference = alpha ** mp.mpf("1.5") / h**3 + alpha / h**4
                yield dict(
                    horizon=h,
                    half_power=j,
                    alpha=float(alpha),
                    training=float(delta),
                    test=float(gap),
                    scaled_training=float(delta * h**6),
                    scaled_test=float(gap * h**2),
                    training_ratio=float(delta / reference),
                    test_ratio=float(gap / alpha),
                )


if __name__ == "__main__":
    rows = list(examples())
    assert len(rows) == 100
    write_csv(OUT / "switch_multiscale.csv", rows)
    for key in ("training_ratio", "test_ratio"):
        print(key, min(x[key] for x in rows), max(x[key] for x in rows))
