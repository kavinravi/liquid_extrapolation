import torch

from scripts.word_probes import score
from scripts.witnesses import words


def test_witness_earliest_prefix_and_reproduction():
    x, y = words("permutation")
    logits = torch.nn.functional.one_hot(y, 5).float()
    wrong = logits.clone()
    wrong[20, 11, (int(y[20, 11]) + 1) % 5] = 3
    wrong[0, 65, (int(y[0, 65]) + 2) % 5] = 3
    check = score(x, y.numpy(), dict(fp32=wrong.numpy(), fp64=logits.double().numpy()))
    bad = check["fp32"]["first"]
    assert bad["length"] == 12 and len(bad["action"]) == 11 and bad["example"] == 20
    assert check["fp64"]["exact"] == 1 and not check["reproduced"]
    assert score(x, y.numpy(), dict(fp32=wrong.numpy(), fp64=wrong.double().numpy()))["reproduced"]
