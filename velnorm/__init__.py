"""A factorial intervention on the velocity head. The contextual network stays unchanged."""

from itertools import product

import torch

from curves import Task, models

MODES = {
    f"{'cross' if cross else 'full'}_{'cap' if cap else 'free'}_{'slow' if slow else 'base'}": (
        cross,
        cap,
        slow,
    )
    for cross, cap, slow in product((False, True), repeat=3)
}
NAMES = tuple(f"{mode}_{cell}" for mode, cell in product(MODES, models.CELLS))
NEW = tuple(name for name in NAMES if not name.startswith("full_free_base"))


def energies(w, freq):
    """Integrated squared magnitude and spatial derivative under the uniform state law."""
    harmonic = w[..., 1:].unflatten(-1, (2, len(freq), 2))
    power = 0.5 * harmonic.square().sum((-5, -4, -3, -1))
    derivative = power.sum(-1)
    amplitude = w[..., 0].square().sum((-1, -2)) + (power / freq.square()).sum(-1)
    return amplitude, derivative


class Bounded(models.Velocity):
    def __init__(self, width, mode, cell):
        super().__init__(width, "series", cell)
        cross, self.cap, self.slow = MODES[mode]
        mask = torch.ones(2, 1, self.count)
        if cross:
            mask[0, :, 1:15] = 0
            mask[1, :, 15:] = 0
        self.register_buffer("mask", mask)

    def weights(self, x):
        w = super().weights(x) * self.mask
        if self.slow:
            w = w / 8
        if self.cap:
            a, d = energies(w, self.freq)
            w = w * torch.maximum(a, d).clamp_min(1).rsqrt()[..., None, None, None]
        return w


def model(task, width, kind):
    if not isinstance(task, Task) or kind not in NAMES:
        raise ValueError(kind)
    return Bounded(width, *kind.rsplit("_", 1))
