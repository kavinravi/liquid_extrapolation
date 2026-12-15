"""A model's only observation is x. The evaluator supplies no future state during rollout."""

import random
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from extension import composition, measured, paths, structured
from scripts.witnesses import witness
from src.evaluate import references, rollout
from study.run import metrics as core_metrics
from supplement import transfer
from .tasks import get_task, validate_bank

REFINEMENTS = {"dt1": 2, "dt2": 3}


@dataclass
class Evaluation:
    metrics: dict
    predictions: dict
    cases: dict
    references: dict
    checks: dict
    id_ok: bool
    primary: float
    degradation: float
    diagnostic: dict


def output(model, x, task, dtype=torch.float32):
    y = model(x)
    shape = (*x.shape[:2], task.output_dim)
    if (
        not isinstance(y, torch.Tensor)
        or y.shape != shape
        or y.device != x.device
        or y.dtype != dtype
    ):
        raise ValueError(f"{task.name} expects one {dtype} tensor of shape {shape} on {x.device}")
    return y


@contextmanager
def inference(model):
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for m, training in modes:
            m.training = training


def interventions(x, task):
    """Change neighbors or the suffix without changing the shape or the tested prefix."""

    def change_tokens(tokens, initial=False):
        if task.classification:
            if initial:
                fields = slice(0, task.output_dim)
            elif task.name == "register":
                fields = slice(0, -1)
            else:
                fields = slice(-4, -1)  # The three operation symbols, excluding initial states.
            tokens[..., fields] = tokens[..., fields].roll(1, -1)
        elif task.name == "pendulum":
            tokens[..., 2] = torch.where(tokens[..., 2] > 0, -0.5, 0.5)
        elif task.family == "measured":
            tokens[..., 0] += 0.01
        else:
            tokens[..., -2] = 1 - tokens[..., -2]

    changed = x.clone()
    changed[1:] = x[:1]
    if torch.equal(changed, x):
        change_tokens(changed[1:, 0], initial=True)
    yield "row_independence", changed, slice(1)
    for t in sorted({1, x.shape[1] // 2, x.shape[1] - 1}):
        changed = x.clone()
        changed[:, t:] = x[:, t:].roll(1, 0)
        if torch.equal(changed, x):
            change_tokens(changed[:, t:])
        yield "future", changed, (slice(None), slice(t))


def check_training(model, task, x):
    """Catch training-only leaks such as batch statistics over time. Reuse the same dropout masks."""
    task = get_task(task)
    x = x[:4]
    devices = [x.device.index] if x.is_cuda else []
    py_state, np_state = random.getstate(), np.random.get_state()

    def run(data):
        try:
            with torch.random.fork_rng(devices=devices):
                copy = deepcopy(model).train()
                sample = data.clone()
                y = output(copy, sample, task).detach()
                if not torch.equal(sample, data) or not y.isfinite().all():
                    raise ValueError("Invalid output or input mutation in training mode")
                return y
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    errors = {}
    expected = run(x)
    for name, changed, subset in interventions(x, task):
        a, b = run(changed)[subset], expected[subset]
        errors[name] = max(errors.get(name, 0.0), float((a - b).abs().max()))
        if not torch.allclose(a, b, atol=1e-6, rtol=1e-6):
            raise ValueError(f"Model failed {name} probe in training mode")
    return errors


def check_model(model, task, x):
    """Falsification probes, not a proof of causality. Use separate copies to detect input mutation."""
    task = get_task(task)
    x = x[:4]
    if x.ndim != 3 or len(x) < 2 or x.shape[1] < 2 or x.shape[-1] != task.input_dim:
        raise ValueError(
            "Need two independent sequences with at least two tokens and the task features"
        )
    if x.dtype != torch.float32 or not torch.isfinite(x).all():
        raise ValueError("Expected finite float32 inputs")
    with inference(model):
        errors = {}
        suspect = set()

        def run(data, net=model):
            sample = data.clone()
            y = output(net, sample, task, data.dtype)
            if not torch.equal(sample, data):
                raise ValueError("The model modified its inputs")
            if not torch.isfinite(y).all():
                raise FloatingPointError("Nonfinite output during preflight")
            return y.clone()

        expected = run(x)

        def compare(name, a, b, *, shape=False, tol=1e-6):
            diff = (a - b).abs()
            errors[name] = max(errors.get(name, 0.0), float(diff.max()))
            flips = 0
            if task.classification:
                flips = int((a.argmax(-1) != b.argmax(-1)).sum())
                if flips:
                    errors[name + "_flips"] = errors.get(name + "_flips", 0) + flips
            if flips or (diff > tol * (1 + b.abs())).any():
                if shape:
                    suspect.add(name)
                    return
                raise ValueError(f"Model failed {name} probe, max error {errors[name]:.4g}")

        compare("reset", run(x), expected)
        compare("row_order", run(x.flip(0)), expected.flip(0))
        for name, changed, subset in interventions(x, task):
            compare(name, run(changed)[subset], expected[subset])

        # Different GEMM kernels can accumulate different roundoff through a long recurrence.
        cuts = sorted({1, x.shape[1] // 2, x.shape[1] - 1})
        compare("batch_shape", run(x[:1]), expected[:1], shape=True, tol=1e-4)
        for t in cuts:
            compare("prefix", run(x[:, :t]), expected[:, :t], shape=True, tol=1e-4)
        if suspect:
            reference = deepcopy(model).cpu().double()
            sample = x.cpu().double()
            full = run(sample, reference)
            if "batch_shape" in suspect:
                compare("batch_shape_fp64", run(sample[:1], reference), full[:1], tol=1e-9)
            if "prefix" in suspect:
                for t in cuts:
                    compare("prefix_fp64", run(sample[:, :t], reference), full[:, :t], tol=1e-9)
        return errors


def refined(x, folds):
    """Each control and mode is held constant, with one true initial state only."""
    fine = x.repeat_interleave(folds, 1)
    fine[:, 1:, 0] = 0
    fine[..., -1] /= folds
    return fine


def predict(model, task, bank, device, batch_size):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    with inference(model):
        raw = {}
        for name, (x, _) in bank.items():
            if name == "train":
                continue

            def forward(inputs):
                return output(model, inputs, task)

            def run(inputs):
                return rollout(forward, inputs, task.observed)

            def collect(fn):
                return torch.cat(
                    [fn(part.to(device).clone()).cpu() for part in x.split(batch_size)]
                ).numpy()

            raw[name] = collect(forward)
            if task.observed:
                raw[name + "_path"] = collect(run)
            if task.name == "switching" and name in REFINEMENTS:
                raw[name + "_fine"] = collect(lambda a: run(refined(a, REFINEMENTS[name])))
    return raw


def rmse_per_case(pred, y):
    error = pred.astype(np.float64) - y
    return np.sqrt(np.mean(error**2, axis=(1, 2)))


def score(task, bank, raw, checks=None):
    """Recompute all metrics and ID gates using just the case bank and recorded predictions."""
    task = get_task(task)
    validate_bank(task, bank)
    targets = {name: y.numpy() for name, (_, y) in bank.items() if name != "train"}
    expected = {k: (*y.shape[:2], task.output_dim) for k, y in targets.items()}
    if task.observed:
        expected.update({k + "_path": y.shape for k, y in targets.items()})
    if task.name == "switching":
        for k, folds in REFINEMENTS.items():
            n, t, _ = targets[k].shape
            expected[k + "_fine"] = (n, t * folds, 1)
    if set(expected) != set(raw):
        raise ValueError(f"Unexpected prediction keys {sorted(set(expected) ^ set(raw))}")
    for name, shape in expected.items():
        p = raw[name]
        if p.shape != shape or p.dtype != np.float32:
            raise ValueError(f"Invalid prediction array for {name}, expected float32 {shape}")
        if not np.isfinite(p).all():
            raise FloatingPointError(f"Nonfinite predictions for {name}")

    refs, metrics, cases, diagnostic = {}, {}, {}, {}
    if task.family == "core":
        for k, y in targets.items():
            path = torch.from_numpy(raw[k + "_path"]) if task.observed else None
            metrics[k] = core_metrics(torch.from_numpy(raw[k]), torch.from_numpy(y), path)
            refs[k] = references(task.name, *bank[k])
            if task.name == "switching" and k in REFINEMENTS:
                folds = REFINEMENTS[k]
                fine = raw[k + "_fine"]
                fine_error = rmse_per_case(fine[:, folds - 1 :: folds], y)
                cases[k + "_fine"] = fine_error
                metrics[k]["fine_rollout"] = float(np.sqrt(np.mean(fine_error**2)))
                metrics[k]["fine_peak"] = float(np.max(np.abs(fine)))
        if task.name == "register":
            a, b = "len64_g40", "len64_g40_flip"
            pa, pb = (raw[k][:, -1].argmax(-1) for k in (a, b))
            if not np.array_equal(targets[a][:, -1], 1 - targets[b][:, -1]):
                raise ValueError("Invalid counterfactual bit pair")
            both = (pa == targets[a][:, -1]) & (pb == targets[b][:, -1])
            metrics["paired"] = dict(both=both.mean(), flip=(pa != pb).mean())
            cases["paired"] = both
    else:
        module = dict(
            actions=composition,
            transfer=transfer,
            paths=paths,
            structured=structured,
            measured=measured,
        )[task.family]
        metrics = module.summarize(raw, targets)

    if task.classification:
        for k, y in targets.items():
            correct = raw[k].argmax(-1) == y
            metrics[k]["exact"] = float(correct.all(1).mean())
            cases[k] = correct[:, -1]
            cases[k + "_exact"] = correct.all(1)
            if k.startswith(("act", "end")):
                cases[k + "_prefix"] = correct[:, task.length - 1]
        if task.family == "actions":
            names = [k for k in targets if k.startswith("rewrite_")]
            if names:
                joint = np.stack([cases[k] for k in names]).all(0)
                metrics["equivalent"] = dict(all_four=joint.mean())
                cases["equivalent"] = joint
            if "motifs" in bank:
                tokens = bank["motifs"][0][..., :-1].argmax(-1).numpy()
                diagnostic["first_error"] = witness(
                    tokens, targets["motifs"], raw["motifs"], task.output_dim
                )
        id_ok = metrics["id"]["final"] >= 0.95
        refs["chance"] = 1 / task.output_dim
    elif task.observed:
        for k, y in targets.items():
            cases[k] = rmse_per_case(raw[k + "_path"], y)
            cases[k + "_one"] = rmse_per_case(raw[k], y)
        base = refs["id"]["persistence"]
        id_ok = (
            metrics["id"]["one"] < 0.8 * base["one_step_rmse"]
            and metrics["id"]["rollout"] < 0.8 * base["rollout_rmse"]
        )
    else:
        warm = measured.WARM if task.family == "measured" else 0
        for k, y in targets.items():
            cases[k] = rmse_per_case(raw[k][:, warm:], y[:, warm:])
            if k.endswith("_fine"):
                coarse = k.removesuffix("_fine")
                folds = y.shape[1] // targets[coarse].shape[1]
                cases[k + "_endpoints"] = rmse_per_case(
                    raw[k][:, folds - 1 :: folds], targets[coarse]
                )
        if task.family == "structured":
            cases["jitter_endpoints"] = rmse_per_case(raw["jitter"][:, 7::8], targets["x8"])
            cases["zero_jump"] = np.abs(
                raw["zero"][:, -1, 0].astype(np.float64) - raw["zero"][:, -2, 0]
            )
        id_ok = metrics["id"]["rmse"] < 0.5 * metrics["id"]["zero"]
    primary = float(metrics[task.primary][task.metric])
    degradation = (float(metrics["id"][task.metric]) - primary) * (1 if task.classification else -1)
    return Evaluation(
        metrics, raw, cases, refs, checks or {}, bool(id_ok), primary, degradation, diagnostic
    )


def probe_bank(model, task, bank, device):
    checks = {}
    seen = set()
    for name, (x, _) in bank.items():
        if name != "train" and x.shape[1] not in seen:
            checks[name] = check_model(model, task, x[:4].to(device))
            seen.add(x.shape[1])
    return checks


def evaluate(model, task, *, seed=0, eval_size=64, batch_size=128, bank=None):
    """Evaluate an already initialized nn.Module on its own device. Does not fit or save weights."""
    task = get_task(task)
    if bank is None:
        bank = task.batches(seed, eval_size)
    params = next(model.parameters(), None)
    first = params if params is not None else next(model.buffers(), torch.empty(0))
    device = first.device
    checks = probe_bank(model, task, bank, device)
    raw = predict(model, task, bank, device, batch_size)
    return score(task, bank, raw, checks)
