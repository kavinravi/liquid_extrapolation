"""Bound a teacher's time feature or query it to obtain a signed affine predictor."""

import torch

from aliasing import BASE, JITTER, controls
from scripts.transport_scores import fit_steps
from src.evaluate import rollout
from time_input import Embedding, standardize
from transport import Transport


class Bounded(Embedding):
    def forward(self, x):
        dt = x[..., -1:].clamp(self.clock * (1 - JITTER), self.clock * (1 + JITTER))
        return super().forward(torch.cat((x[..., :-1], dt), -1))


def clipped(task, width, *, model):
    net = standardize(task, width, model=model)
    net.embed = Bounded(net.embed.original, task.dt_scale)
    return net


@torch.no_grad()
def calibrate(task, teacher):
    """Query a frozen CPU predictor on the oscillator command distribution."""
    if teacher.training or task.dt_scale != BASE or task.observed != 2 or task.input_dim != 5:
        raise ValueError("Expected an eval-mode teacher and two observed oscillator coordinates")
    u, m, t = controls(32, 113891)
    x = torch.stack((u * 0, u * 0, u, m, t * BASE), -1).float()
    y = rollout(teacher, x, 2)
    if y.shape != (*x.shape[:2], 2) or not torch.isfinite(y).all():
        raise ValueError("Invalid synthetic trajectories")
    x[:, 1:, :2] = y[:, :-1]
    w = fit_steps(x, y)
    student = Transport(task, 32).eval()
    student.raw.copy_((w[..., :2, :] - student.eye[..., :2, :]) / 6)
    torch.linalg.inv(student.matrices().double())
    return student, w
