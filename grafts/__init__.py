"""Insert time and memory into the existing SwiGLU channels without adding weights."""

import torch
from torch import nn

from harness import build_model
from retime import gain
from src.models import CfC


class TimedSwiGLU(CfC):
    """Inherit the trunk's duration-aware dispatch and keep the original two projections."""

    def __init__(self, ffn, clock, timed, carry, feedback):
        nn.Module.__init__(self)
        self.up, self.down = ffn.up, ffn.down
        self.clock, self.rule = clock, "power" if timed else "unit"
        self.carry, self.feedback = carry, feedback

    def forward(self, x, dt):
        logit, value = self.up(x).chunk(2, -1)
        proposal = logit * value
        t = dt / self.clock
        if not self.carry:
            return self.down(gain(-logit, t, self.rule) * proposal)
        h = torch.zeros_like(proposal[:, 0])
        history = []
        for a, q, s in zip(logit.unbind(1), proposal.unbind(1), t.unbind(1), strict=True):
            if self.feedback:
                a = a + h.tanh()
            h = h + gain(-a, s, self.rule) * (q - h)
            history.append(h)
        return self.down(torch.stack(history, 1))


def model(task, width, *, timed, carry, feedback=False, placement="last"):
    if (
        task.family != "core"
        or placement not in ("first", "last", "both")
        or (feedback and not carry)
    ):
        raise ValueError("Invalid SwiGLU graft")
    net = build_model(task, "swiglu", width)
    for slot in ("first", "last"):
        if placement in (slot, "both"):
            block = getattr(net, slot)
            block.sub = TimedSwiGLU(block.sub, task.dt_scale, timed, carry, feedback)
    return net
