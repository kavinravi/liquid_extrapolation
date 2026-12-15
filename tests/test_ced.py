import os

import numpy as np
import pytest
import torch

from ced import Drive, encode, estimation, installed, TASK, TRAIN, VALID, validation
from harness.tasks import validate_bank


def test_constant_command_blocks_and_sign_reversal():
    torch.manual_seed(113)
    u = torch.randn(3, 7).repeat_interleave(5, dim=1)
    x = encode(u)
    assert x.shape == (3, 7, 2)
    u[2, 4] += 0.01
    with pytest.raises(ValueError):
        encode(u)
    neg = x.clone()
    neg[..., 0].neg_()
    for kind in ("gru", "liquid", "swiglu", "damped"):
        net = Drive(TASK, 12, kind=kind, readout="odd")
        torch.testing.assert_close(net.signed(x), -net.signed(neg))
        torch.testing.assert_close(net(x), net(neg))
        assert net(torch.zeros_like(x)).abs().max() == 0


def test_validation_excludes_training_data():
    a = np.ones((5, VALID, 1))
    b = a.copy()
    b[:, :TRAIN] = 5
    assert validation({"id": a}, {"id": b})["id"]["rmse"] == 0


@pytest.mark.skipif("CED_ZIP" not in os.environ, reason="public drive data not configured")
def test_training_split_and_reuse():
    x, y = estimation()
    assert x.shape == (5, 68, 2) and y.shape == (5, 68, 1)
    with installed():
        bank = TASK.batches(13, 5, 10)
        validate_bank(TASK, bank)
    for train, dev in zip(bank["train"], bank["id"], strict=True):
        assert torch.equal(train[:5], dev[:, :TRAIN])
        assert torch.equal(train[:5], train[5:])
