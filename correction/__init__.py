"""Scalar parallel Newton updates, with an independent bound from transition defects."""

import torch

from observedfit import Sensor, coefficients, recover, scan, shift, transition


def iterate(m, a, b, gain, dt, law, *, steps, target=None, bound=False):
    if type(steps) is not int or steps < 1:
        raise ValueError("At least one correction required")
    coeff = coefficients(a, b, dt)
    if target is None:
        h = torch.zeros_like(m)
    else:
        h = shift(m + recover(target / gain - m, coeff, law))
    for _ in range(steps):
        end, _, jac = transition(h - m, coeff, law)
        h = h + scan(shift(jac), shift(m + end) - h)
    end, mean, _ = transition(h - m, coeff, law)
    prediction = gain * (m + mean)
    if not bound:
        return prediction
    decay, phi = coeff[2], coeff[4]
    defect = shift(m + end) - h
    error = scan(shift(decay), defect.abs())
    return prediction, h, error, gain * phi * error


class Probe(Sensor):
    """Use a fixed positive iteration count. The public forward method stays exact."""

    def supervised(self, x, y):
        if not self.training or self.objective == "roll":
            return super().supervised(x, y)
        start, steps = self.objective.split("_")
        if start not in ("mean", "zero"):
            raise ValueError(start)
        return iterate(*self.physical(x), steps=int(steps), target=y if start == "mean" else None)
