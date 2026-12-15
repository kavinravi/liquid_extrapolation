"""Read the current distribution directly and correct only what the next token receives."""

import torch

from consensus import Majority, vote
from research.policies import sharpen


class Carry(Majority):
    def __init__(self, task, width, *, rounds=1, square=False):
        super().__init__(task, width, rounds=rounds)
        if type(square) is not bool or (square and rounds != 1):
            raise ValueError("Use one square update or one to four votes")
        self.square = square

    def forward(self, x):
        h = x[:, 0, : self.n]
        states = [h]
        actions = x[:, 1:, self.n : -1]
        matrices = (actions @ self.coefficients().flatten(1)).unflatten(-1, (self.n, self.n))
        for matrix in matrices.unbind(1):
            p = torch.bmm(h[:, None], matrix).squeeze(1)
            states.append(p)
            h = sharpen(p, 2) if self.square else vote(p, self.rounds)
        return torch.stack(states, 1) @ (self.decoder * 8)
