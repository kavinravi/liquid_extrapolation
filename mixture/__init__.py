"""An observation model that averages color probabilities across latent states."""

import torch

from consensus import vote
from research.policies import Simplex, sharpen


class Mixture(Simplex):
    def __init__(self, task, width, *, rounds=0, square=False, early=False, rows=False):
        super().__init__(task, width)
        if (
            type(rounds) is not int
            or rounds not in (0, 1, 2, 4)
            or any(type(v) is not bool for v in (square, early, rows))
            or (square and rounds)
            or (early and not (square or rounds))
            or (rows and (early or not rounds))
        ):
            raise ValueError("Invalid state update or observation")
        self.rounds, self.square, self.early, self.rows = rounds, square, early, rows

    def forward(self, x):
        h = x[:, 0, : self.n]
        states = [h]
        actions = x[:, 1:, self.n : -1]
        table = self.coefficients()
        if self.rows:
            table = vote(table, self.rounds)
        matrices = (actions @ table.flatten(1)).unflatten(-1, (self.n, self.n))
        for matrix in matrices.unbind(1):
            p = torch.bmm(h[:, None], matrix).squeeze(1)
            h = sharpen(p, 2) if self.square else vote(p, 0 if self.rows else self.rounds)
            states.append(p if self.early else h)
        colors = (self.decoder * 8).softmax(-1)
        return (torch.stack(states, 1) @ colors).clamp_min(torch.finfo(colors.dtype).tiny).log()
