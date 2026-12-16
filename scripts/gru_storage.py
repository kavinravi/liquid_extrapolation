"""Check where PyTorch reports a GRU storage warning during a commissioning preflight."""

import socket
import warnings

import torch

from commission import installed
from harness import TASKS
from harness.cost import latency
from harness.evaluation import check_model, check_training
from harness.plan import load_config
from harness.runner import initialize
from harness.storage import require
from study.run import configure


def probe(stage, call):
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        call()
        torch.cuda.synchronize()
    flagged = sum("single contiguous chunk" in str(w.message) for w in messages)
    print(stage, "GRU warnings", flagged, "all warnings", len(messages), flush=True)


def main():
    require(
        socket.gethostname().split(".")[0] == "fowler-lpw-ml-2"
        and torch.cuda.device_count() == 1
        and "RTX PRO 6000 Blackwell" in torch.cuda.get_device_name(),
        "Use an allocated ML2 accelerator",
    )
    configure()
    with installed():
        cfg = load_config("configs/commission_a.json")
        task = TASKS["commission_test"]
        seed = cfg["seeds"][0]
        bank = task.batches(seed, 4, 32)
        x, y = (v.cuda() for v in bank["train"])
        for name in ("ridge_gru", "ridge_standalone_gru"):
            model = initialize(task, cfg["models"][name], 48, seed, "cuda")

            def storage():
                return [
                    len({p.untyped_storage().data_ptr() for p in m.parameters()})
                    for m in model.modules()
                    if isinstance(m, torch.nn.GRU)
                ]

            print(name, torch.__version__, storage())
            probe("copy in training check", lambda: check_training(model, task, x[:4]))
            probe("original in preflight", lambda: check_model(model, task, x[:4]))
            probe(
                "original in backward",
                lambda: (model.train()(x) - y).square().mean().backward(),
            )
            probe(
                "original in latency",
                lambda: latency(model.eval(), bank["id"][0][:1].cuda(), "cuda"),
            )
            require(
                storage() and all(n == 1 for n in storage()), "Unexpected GRU layout"
            )


if __name__ == "__main__":
    main()
