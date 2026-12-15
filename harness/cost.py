"""Cost probes use one full ID example. Backward, optimizer and elementwise FLOPs are excluded."""

import time
from copy import deepcopy
from statistics import median

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.pilot import sync


@torch.inference_mode()
def latency(model, example, device):
    for _ in range(5):
        model(example)
    sync(device)
    samples = []
    for _ in range(25):
        start = time.perf_counter()
        model(example)
        sync(device)
        samples.append(1000 * (time.perf_counter() - start))
    return dict(ms=median(samples), latency_ms=samples)


@torch.inference_mode()
def operations(model, example):
    """Count supported operators on CPU, disabling the opaque fused oneDNN LSTM."""
    original = torch.backends.mkldnn.enabled
    try:
        torch.backends.mkldnn.enabled = False
        copy = deepcopy(model).cpu().eval()
        with FlopCounterMode(display=False) as counter:
            copy(example.cpu().clone())
        counts = {str(k): int(v) for k, v in counter.get_flop_counts()["Global"].items()}
        return dict(forward_flops=int(counter.get_total_flops()), counted_ops=counts)
    finally:
        torch.backends.mkldnn.enabled = original
