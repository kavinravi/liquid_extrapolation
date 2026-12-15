"""Apply the exact distribution of a three-sample majority to states or transition rows."""

import torch

from research.policies import Simplex


def vote(p, rounds):
    for _ in range(rounds):
        # With three distinct draws the first wins. Renormalize only to limit float drift.
        p = p * ((1 - p.square().sum(-1, keepdim=True)) + p)
        p = p / p.sum(-1, keepdim=True)
    return p


class Majority(Simplex):
    def __init__(self, task, width, *, rounds=1, rows=False):
        super().__init__(task, width)
        if type(rounds) is not int or not 1 <= rounds <= 4 or type(rows) is not bool:
            raise ValueError("Use one to four votes on either transition rows or states")
        self.rounds, self.rows = rounds, rows

    def coefficients(self):
        rows = super().coefficients()
        return vote(rows, self.rounds) if self.rows else rows

    def forward(self, x):
        if self.rows:
            return super().forward(x)
        h = x[:, 0, : self.n]
        states = [h]
        actions = x[:, 1:, self.n : -1]
        matrices = (actions @ self.coefficients().flatten(1)).unflatten(-1, (self.n, self.n))
        for matrix in matrices.unbind(1):
            h = vote(torch.bmm(h[:, None], matrix).squeeze(1), self.rounds)
            states.append(h)
        return torch.stack(states, 1) @ (self.decoder * 8)
