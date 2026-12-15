"""Replay each failed trial on its original GPU and record the complete trace up to failure."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from extension.structured import model
from scripts.continue_grid import numerical
from study.run import configure, file_hash, fit, resource_check, utc, write_json


def analyze(net, batch, cfg, out):
    try:
        fit(net, batch, cfg, "cuda", out)
    except RuntimeError as exc:
        if not numerical(str(exc)):
            raise
        # Recover buffers from the unchanged training loop at the exception, before AdamW steps.
        tb = exc.__traceback__
        while tb.tb_frame.f_code is not fit.__code__:
            tb = tb.tb_next
        state = tb.tb_frame.f_locals
        step = state["step"]
        losses = torch.stack([*state["losses"], state["per_token"].detach()])
        x, y = state["features"], state["target"]
        grads = {n: p.grad.detach().cpu() for n, p in net.named_parameters()}
        norm = torch.cat([p.double().flatten() for p in grads.values()]).norm()
        bad = [k for k, v in grads.items() if not v.isfinite().all()]
        torch.save(net.state_dict(), out / "before.pt")
        np.savez(out / "gradients.npz", **{k: v.numpy() for k, v in grads.items()})
        assert len(losses) == step and len(state["norms"]) == step - 1
        np.savez(
            out / "prefix.npz",
            token_loss=losses.cpu().numpy(),
            grad_norm=[p.item() for p in state["norms"]],
            lr=state["lr"],
            failed_lr=state["opt"].param_groups[0]["lr"],
            host_s=state["times"],
        )
        start = cfg["batch_size"] * (step - 1)
        assert torch.equal(batch[0][start : start + len(x)], x.cpu())
        params = dict(
            step=step,
            tokens=losses.numel(),
            bad_grads=bad,
            finite_loss=bool(torch.isfinite(losses).all()),
            grad_norm_double_sum=str(norm.item()),
        )
    else:
        raise RuntimeError("The original failure did not recur")
    net = net.double()
    net.zero_grad(set_to_none=True)
    loss = (net(x.double()) - y.double()).square().mean()
    loss.backward()
    norm64 = torch.cat([p.grad.flatten() for p in net.parameters()]).norm().item()
    return params | dict(double_replay_loss=str(loss.item()), double_replay_norm=str(norm64))


def run(base, out):
    t0 = time.monotonic()
    device = os.environ["CUDA_VISIBLE_DEVICES"]
    for failure in sorted(base.rglob("error.json")):
        r = json.loads(failure.read_text())
        assert numerical(r["error"])
        if r["device"]["gpu_index"] != device:
            continue
        folder = out / r["key"] / r["arm"]
        if (folder / "diagnostic.json").exists():
            continue
        resource_check("cuda", base)
        folder.mkdir(parents=True, exist_ok=False)
        cfg = r["config"]
        item = r["data"]["train"]
        source = base / "data" / (item["key"] + ".npz")
        assert file_hash(source) == item["sha256"]
        with np.load(source) as f:
            batch = torch.from_numpy(f["x"]), torch.from_numpy(f["y"])
        torch.manual_seed(cfg["seed"])
        net = model(r["arm"], cfg).cuda()
        clock = utc()
        result = analyze(net, batch, cfg, folder)
        print(r["key"], r["arm"], result, flush=True)
        write_json(
            folder / "diagnostic.json",
            dict(
                **result,
                start=clock,
                end=utc(),
                gpu=device,
                failure=file_hash(failure),
                driver=file_hash(Path(__file__)),
                files={p.name: file_hash(p) for p in folder.iterdir()},
            ),
        )
    print("DONE", device, time.monotonic() - t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    configure()
    run(**vars(parser.parse_args()))
