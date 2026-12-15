"""Paired development scores. A positive paired difference always favors CfC."""

import torch

from .tasks import pendulum_field


@torch.inference_mode()
def rollout(predict, x, observed):
    history = x.clone()
    history[:, 1:, :observed] = 0
    predictions = []
    for t in range(x.size(1)):
        next_state = predict(history[:, : t + 1])[:, -1]
        predictions.append(next_state)
        if t + 1 < x.size(1):
            history[:, t + 1, :observed] = next_state
    return torch.stack(predictions, 1)


def rmse(pred, target):
    return (pred - target).square().mean().sqrt().item()


@torch.inference_mode()
def score(task, predict, x, target, probe=False):
    """Return aggregate metrics and one contribution per trajectory for pairing."""
    out = predict(x)
    if probe:
        changed = x.clone()
        feature = slice(0, 10) if task == "register" else target.size(-1)
        changed[..., feature] = x[..., feature].roll(1, 0)
        permuted = predict(changed)
        if not torch.isfinite(permuted).all():
            raise FloatingPointError("Nonfinite predictions on permuted inputs")
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite one-step predictions")

    if task == "register":
        correct = (out.argmax(-1) == target).float()
        metrics = {
            "final_accuracy": correct[:, -1].mean().item(),
            "accuracy": correct.mean().item(),
        }
        if probe:
            metrics["permuted_final_accuracy"] = (
                (permuted[:, -1].argmax(-1) == target[:, -1]).float().mean().item()
            )
        return metrics, correct[:, -1].cpu()

    path = rollout(predict, x, target.size(-1))
    if not torch.isfinite(path).all():
        raise FloatingPointError("Nonfinite rollout")
    errors = (path - target).square().mean((1, 2))
    metrics = {
        "one_step_rmse": rmse(out, target),
        "rollout_rmse": errors.mean().sqrt().item(),
        "terminal_rmse": rmse(path[:, -1], target[:, -1]),
        "max_abs": path.abs().max().item(),
    }
    if probe:
        metrics["permuted_one_step_rmse"] = rmse(permuted, target)
    return metrics, errors.cpu()


def euler(x):
    return x[..., :2] + x[..., -1:] * pendulum_field(x[..., :2], x[..., 2], x[..., 3])


def references(task, x, target):
    if task == "register":
        return {"chance_final_accuracy": 0.5, "last_write_accuracy": 1.0}
    persistence = score(task, lambda data: data[..., : target.size(-1)], x, target)[0]
    result = {"persistence": persistence}
    if task == "pendulum":
        result["euler"] = score(task, euler, x, target)[0]
    return result


def paired_interval(task, cfc, baseline):
    """Paired 95% percentile interval conditional on these trained weights."""
    n = cfc.numel()
    indices = torch.randint(n, (2000, n), generator=torch.Generator().manual_seed(2026))
    a, b = cfc[indices].mean(1), baseline[indices].mean(1)
    if task == "register":
        difference = a - b
    else:
        difference = b.sqrt() - a.sqrt()
    return difference.quantile(torch.tensor([0.025, 0.975])).tolist()
