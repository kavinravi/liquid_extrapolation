"""Check sensitivity to row permutations without looking at target errors or retraining."""

from itertools import permutations
from copy import deepcopy

import torch

from contexts import COUNT, META
from differentials import installed
from harness import TASKS
from harness.evaluation import check_model
from harness.plan import load_config
from harness.runner import initialize
from study.run import configure


def maximum_order_change(net, x):
    def features(x):
        past = x[:, 0, :META].reshape(len(x), COUNT, 4)
        return net.features(torch.cat((past[..., [0, 1, 3]], x[..., META:]), 1))

    def change(fn):
        y = fn(x)
        return max(
            float((fn(x[list(p)]) - y[list(p)]).abs().max())
            for p in permutations(range(len(x)))
        )

    return change(net), change(features)


@torch.inference_mode()
def main():
    configure()
    print(torch.backends.cpu.get_cpu_capability())
    with installed():
        cfg = load_config("configs/gap_b.json")
        task = TASKS["gap_transfer"]
        seed = cfg["seeds"][0]
        net = initialize(
            task, cfg["models"]["ridge_standalone_liquid"], 48, seed, "cpu"
        ).eval()
        double = deepcopy(net).double()
        for name, (x, _) in task.batches(seed, 4, 4).items():
            x = x[:4]
            try:
                check_model(net, task, x)
                result = "ok"
            except ValueError as exc:
                if "row_order" not in str(exc):
                    raise
                result = str(exc)
            f = maximum_order_change(net, x)
            d = maximum_order_change(double, x.double())
            print(name, tuple(x.shape), result, "float", *f, "double", *d)
            if max(d) > 1e-12 or max(f) > 2e-6:
                raise ValueError("Larger than observed rounding discrepancy")


if __name__ == "__main__":
    main()
