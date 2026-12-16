"""Recalibrate one scalar reading at a time using only past order comparisons."""

from bisect import bisect_left
from heapq import merge
from itertools import islice
from math import exp, isfinite, log, log1p

LOG2 = log(2)


def mixture(a, b):
    return max(a, b) + log1p(exp(-abs(a - b))) - LOG2


class RankTree:
    """Map a channel with unknown increasing calibrations to its uniform coordinate.

    The horizon sets the dyadic tree depth. Construct a new instance for a new record.
    The optional power-of-two cap compresses sorted reference samples at each scale.
    """

    def __init__(self, horizon, *, cap=None, likelihood=False):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("Expected a positive horizon")
        if cap is not None and (type(cap) is not int or cap < 1 or cap & (cap - 1)):
            raise ValueError("Expected a power-of-two cap")
        self.horizon = horizon
        self.cap = cap or horizon
        self.likelihood = likelihood
        self.depth = (horizon - 1).bit_length()
        self.n = 0
        self.previous = None
        self.samples = [[] for _ in range(self.depth + 1)]
        self.loss = [[[0.0, 0.0] for _ in range(self.depth + 1)] for _ in range(2)]
        self.forecasts = [0.5] * (self.depth + 1)

    def _observe(self, z):
        # Finish the preceding comparison before moving to a new leaf.
        change = 0.0
        for k, pair in enumerate(self.loss[(self.n - 1) % 2]):
            q = self.forecasts[k]
            own = log(q if z else 1 - q) if self.likelihood else -0.5 * (z - q) ** 2
            if k:
                before = mixture(*pair)
                pair[0] += own
                pair[1] += change
                change = mixture(*pair) - before
            else:
                change = own

    def _advance(self):
        last = (self.n & -self.n).bit_length() - 1
        block = [self.previous]
        for k in range(last + 1):
            left, self.samples[k] = self.samples[k], block
            for parity in self.loss:
                parity[k] = [0.0, 0.0]
            if k < last:
                both = merge(left, block)
                block = list(islice(both, 0, None, 2) if len(block) == self.cap else both)

    def step(self, x):
        if self.n == self.horizon:
            raise ValueError("Record exceeds horizon")
        x = float(x)
        if not isfinite(x):
            raise ValueError("Expected a finite reading")
        if self.n:
            self._observe(int(x <= self.previous))
            self._advance()
        estimate = 0.5
        for k, block in enumerate(self.samples):
            # One count in each tail smooths the probability of the next comparison.
            p = (bisect_left(block, x) + 1) / (len(block) + 2)
            self.forecasts[k] = p
            if k:
                own, split = self.loss[self.n % 2][k]
                stop = exp(own - mixture(own, split) - LOG2)
                estimate += stop * (p - estimate)
            else:
                estimate = p
        self.n += 1
        self.previous = x
        return 2 * estimate - 1
