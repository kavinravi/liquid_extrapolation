# Plugging a model into the extrapolation benchmarks

Start with [the five-task example](../configs/harness_smoke.json). It trains a Transformer, a standalone GRU and a custom recurrent cell for four updates on two seeds. Its scores test the wiring. Use the [research results](study_results.md) for evidence about extrapolation.

## First run

Use Linux or WSL, run from the repository root and install [the tested versions](../requirements.txt) with a PyTorch build for your device. This runner uses Linux advisory file locks. Synthetic tasks are generated locally. The default device is CPU.

```sh
export CUDA_VISIBLE_DEVICES=""
python -m harness list
python -m harness plan configs/harness_smoke.json
python -m harness check configs/harness_smoke.json
python -m harness run configs/harness_smoke.json --out results/local/harness-smoke --resume
python -m harness audit results/local/harness-smoke
python -m harness report results/local/harness-smoke
```

`plan` validates the configuration and computes a study ID, work counts and the number of training tokens. `check` uses four examples, the first seed and all distinct evaluation lengths on each task. It exercises the forward pass, input isolation, causality and a backward pass for trainable models. It does no optimizer updates and writes no run directory. Individual trials redo preflight checks at their own seed. `list` shows output dimensions, primary endpoints and every supported built-in per task.

**Already have a network in memory?** The Python evaluator uses its device, restores each module's train/eval flag and returns all arrays in memory. It does no parameter fitting. Use a single case bank for all models in a comparison.

```python
from harness import build_model, evaluate, get_task

task = get_task("switching")
bank = task.batches(seed=8001, eval_size=64)
net = build_model(task, "examples.plugins:recurrent", width=32)
result = evaluate(net, task, bank=bank, batch_size=32)
print(result.id_ok, result.primary, result.degradation)
print(result.metrics["dt2"])
print(result.predictions["dt2_path"].shape, result.cases["dt2"].shape)
```

This example uses untrained weights. Substitute a fitted module for `net`. Use the CLI for a durable study with weights, hashes and raw logs.

## Two ways to bring a model

**Standalone network.** Write a trusted local Python factory with the signature `factory(task, width, **kwargs)` returning a `torch.nn.Module`. The harness calls `forward(x)`. It passes only the observations and controls. The [external GRU](../examples/plugins.py) illustrates the residual readout for a physical state. A minimal direct predictor could look like this in `examples/mine.py`.

```python
from torch import nn


class Model(nn.Module):
    def __init__(self, task, width, layers=1):
        super().__init__()
        self.body = nn.GRU(task.input_dim, width, layers, batch_first=True)
        self.head = nn.Linear(width, task.output_dim)

    def forward(self, x):
        states, _ = self.body(x)
        return self.head(states)
```

Add a named entry to the JSON `models` object. A class that follows the factory signature works directly. Keep this custom example in a separate study. If you add files under `examples/` after a run, the source hash for plug-ins in that package will change. Complete the checkpoint replay first or use a clean copy of the recorded sources for it.

```json
{
  "tasks": ["switching", "dihedral"],
  "models": {
    "control": "gru",
    "candidate": {"factory": "examples.mine:Model", "kwargs": {"layers": 2}}
  },
  "baseline": "control",
  "seeds": [11, 29, 47],
  "case_seed": 88447,
  "eval_size": 64,
  "training": {"width": 32, "steps": 64, "warmup": 4, "batch_size": 32}
}
```

**Replace a feedforward sublayer.** Use `{"cell": "examples.plugins:Decay", "placement": "last", "kwargs": {"rate": 2.0}}`. The factory takes `width` and keyword arguments. Its module receives `forward(hidden, dt)` with shapes `[B, T, width]` and `[B, T, 1]`. Return the transformed hidden tensor with unchanged shape, dtype and device. The trunk supplies normalization, the attention path, the residual addition and the output head. The cell gets the **raw** interval. For the same scaling convention as a built-in, consult the task's `dt_scale` and the actual recurrence. `first`, `last` and `both` choose the two available blocks. `both` constructs two independent cells. `position` can be `alibi` or `none`. Removing the offset leaves the causal mask intact. Built-in override options are restricted to the original three tasks. Full-network factories own all such choices.

The six portable native names are `swiglu`, `gru`, `cfc`, `liquid`, `affine` and `delta`. On other families these select the corresponding full-context token model. In particular, `gru` keeps attention. The standalone GRU has a different architecture and usually many fewer parameters. Native attention requires width divisible by four. A standalone network may use any positive width.

### Tensor contract

- Inputs are finite float32 tensors `[batch, time, task.input_dim]`. The last feature is elapsed time. Predict the post-step target at each position, including the first. Return one float32 tensor `[batch, time, task.output_dim]` on the input device. Classification outputs are unnormalized logits. Continuous outputs are physical predictions. A model that emits increments must integrate them inside its own readout.
- Support varying batch sizes and prefixes of length one. Reset state at the start of each sequence. The harness never concatenates separate examples along time. There is no padding or cross-example memory. A recurrent model may scan a row or use a causal vectorized implementation. The standalone forward interface returns only predictions. An adapter can unpack a library model's output tuple.
- On `pendulum` and `switching`, `task.observed` leading input channels contain measured pre-step state. The free rollout erases observations after the first one and feeds back the model's own outputs. Each rollout step reruns the prefix. Other inputs remain the supplied exogenous controls. A fine rollout splits each interval and holds the control fixed. The evaluator scores only the original endpoints. Control-only tasks start from the task-defined initial condition and receive no measured response.
- Keep learned tensors in the state dict. Forward calls must not mutate the input or depend on order of evaluation. The evaluator checks repeatability, permuting examples, replacing neighbors, changing future tokens at fixed shape and truncating prefixes. Every tested output position up to the cut must agree. A separate training-mode check uses cloned modules with matched random draws, so ordinary dropout is allowed. Models using normalization across future positions can fail here even if inference is causal.
- Same-shape comparisons use absolute and relative tolerances of 0.000001. For changed kernel shapes, errors exceeding 0.0001 absolute plus 0.0001 relative, or **any change of class**, trigger a CPU float64 repeat with 0.000000001 absolute and relative tolerances. The original errors and flips remain visible. A plug-in with no double-precision implementation can fail this fallback. A small set of probes cannot prove causality or invariance for every input.
- Use only trusted model code, configuration and checkpoints. Planning imports configured Python callables. The runner needs copyable modules for training probes. It uses the standard tensor-only PyTorch state dict loader. The offline audit verifies bytes and rescores predictions without importing the configured plug-in. Checksums detect inconsistency. They do not authenticate an untrusted archive.

### Check every row for sensitivity to batching

The quick checks use a small sample. On long recurrences, tiny numerical differences early in a trajectory can grow enough to change an individual answer. For a new model or a high-sensitivity task, check every test input, including the free rollouts. The [Strong Field experiment](sweeps.md#the-same-path-in-a-different-batch) shows a case where this changes the interpretation.

```sh
python -m scripts.batch_audit results/local/harness-smoke configs/harness_smoke.json \
  register/11/baseline --out results/local/register-batches
```

Use a fresh destination, the original trusted config and a key of the form `task/seed/model`. The default is attempt 1. Choose a specific saved attempt with `--attempt`. The [audit](../scripts/batch_audit.py) checks the recorded sources, case bank, weights and attempt. It runs two separate CPU evaluations at float32, one row at a time and with the configured evaluation batch size (minimum two). A final singleton includes the preceding row as a partner. For any split with a numerical discrepancy above tolerance or a class change it repeats the full split in CPU float64. The check exits nonzero when any row is flagged at both precisions. Earlier trial statuses stay unchanged.

The new directory contains `audit.json` and `predictions.npz` with the paired outputs, per-position masks and class flips. A count of failed split rows sums across tests. It can count one input multiple times. These comparisons may be slow for free rollouts and do not test a GPU implementation. A reproducible prediction at a single batch size can still be sensitive to changing batch size.

For an in-memory copy, call `scripts.batch_audit.audit(model, task, bank, batch_size=128)` to return the split table and raw arrays. Inspect both the single-precision and double-precision flags where available. A discrepancy that vanishes in double precision can still matter to a single-precision deployment.

### Score an existing checkpoint

Use `"checkpoint": "weights/{task}/{seed}.pt"` in a model entry. Either placeholder is optional. The loader constructs the configured architecture, checks the original file digest, loads the state dict strictly and skips optimization for that model. Save a state dict directly with `torch.save(model.state_dict(), path)`. Any checkpoint provenance, training exposure or previous validation choices outside this run are the experimenter's responsibility.

The [checkpoint example](../configs/harness_checkpoint.json) consumes the ten standalone models from the smoke run above. It uses the same cases and does zero training updates.

```sh
python -m harness run configs/harness_checkpoint.json --out results/local/harness-checkpoint --resume
python -m harness report results/local/harness-checkpoint
python -m harness replay results/local/harness-checkpoint --config configs/harness_checkpoint.json --out results/local/harness-checkpoint/replay.json
```

A replay requires the corresponding trusted configuration and matching source hashes. It reloads the run's own copies of the weights and compares every saved prediction, discrete decision and metric. The output path must be new. To replay a historical study from its original raw archive, omit `--config` and pass the study root under `runs/` using its matching source bundle. That mode checks the old schema separately.

## Task and score map

All 23 entries are development conditions. H1 and H2 from the [locked study](confirmation.md) are excluded. The original held-out bank has now been inspected and is unsuitable for a new claim of independent confirmation.

| Tasks | Primary endpoint | What else gets tested |
| --- | --- | --- |
| [register](benchmark_protocol.md) | Final bit accuracy after 24 additional distractors | Shorter gaps, fixed length and variable gaps, IID controls and a paired bit flip |
| [pendulum](benchmark_protocol.md) | Free rollout RMSE at stiffness 2.00–2.25 | One-step, terminal, peak, longer paths and a milder stiffness shift |
| [switching](benchmark_protocol.md) | Free rollout RMSE at intervals 0.55–0.65 | Milder intervals, longer dwell, long paths and endpoint-aligned finer inference |
| [dihedral and permutation](composition.md) | Final accuracy at 192 tokens | Active operations, trailing waits, spaced operations at lengths 48, 96 and 192, equivalent words and periodic counterexamples |
| [grid_cascade, grid_oscillator, grid_relay](grids.md) | RMSE at eightfold intervals | Same physical endpoints on coarse and subdivided grids, threefold intervals and longer horizons |
| [cascade, oscillator, relay, duffing](structured.md) and their four `hold_` variants | RMSE at eightfold intervals | Repeated training controls in half the `hold_` examples, zero time, tiny intervals and input jitter |
| [square8, vertex8, even12](transfer.md) with `dense_` or `single_` | Final accuracy at 192 tokens | All-token correctness, waits, spacing, fixed periodic inputs and changed training supervision |
| [parwh](measured.md) | Output RMSE in volts at nominal 1.0 V RMS drive | Five levels, held phases, 32 warm-up and 32 scored samples in each 64-sample window |

For `parwh`, point `PARWH_ZIP` to the original [Parallel Wiener–Hammerstein archive](https://doi.org/10.4121/12950081). The loader verifies the file digest. Use an evaluation size divisible by four and at most 992. The separate [circuit validation](circuit.md) bank is outside the harness. On the core `long` condition evaluation is capped at 32 rows. Equivalent-word tests use at most 128 ID cases. Periodic tests enumerate a fixed set of starts and motifs. The saved array shapes give the actual denominator for every score.

Each classification trial passes the ID gate at final accuracy of at least 95%. For observed dynamics both one-step and rollout RMSE must beat 80% of the corresponding persistence errors. For other continuous tasks ID RMSE must be below half the zero-predictor RMSE. A failed ID gate means the long-range result cannot isolate extrapolation. All finished models remain in the table.

## Pairing and compute

Run `python -m harness plan configs/harness_screen.json` to price the [larger development template](../configs/harness_screen.json) in tokens. It defines eight tasks, six architectures and five seeds, including a replaceable sample cell. The full screen is **unlaunched**. Its default treatment of all models fixes examples and updates. Check parameter counts and elapsed time before drawing a mechanism conclusion. Five seeds are for screening. The smallest two-sided sign-flip probability with five pairs is 0.0625.

- The training seed controls examples, initialization and stochastic layers. Within a task and seed, all models see the same data in the same order. Model order is shuffled deterministically. An explicit `case_seed` fixes evaluation cases across fitting seeds. With the field omitted each fit seed also selects its evaluation cases. Some sets, such as measured validation phases and the enumerated motifs, are fixed by definition.
- Defaults are width 64, 512 updates, batch size 64, 32 warm-up updates, peak learning rate 0.003, AdamW weight decay 0.01 and gradient norm clipping at 1. The learning rate warms up linearly and then decays by cosine to a tenth of its peak. Training uses float32 and deterministic PyTorch operations. The runner retries an overflowing global gradient norm in float64 only if all its components have a finite norm there. The trace flags every fallback.
- Classification uses cross-entropy and continuous prediction uses mean squared error. Both retain per-token losses. The single-label tasks use one marked position from steps 12–24. Other labels are `-100` with zero loss. The mean still spans all positions, preserving the original training rule. This changes loss scale as well as available supervision. Check both `labels` and `tokens` when comparing schedules.
- Evaluation batches default to 128. Batches move to the selected device separately. The full bank still has to fit in host RAM. The runner stores full predictions for every timestep and all raw examples. Plan for the storage cost before making long series or large seed grids.

### Multiple GPUs

On an allocated Linux machine, use one process per free card. Change the indices and worker count to match the allocation. Each process needs the same source tree, configuration, environment and shared output directory. This example exercises the small smoke test. For a full integration check, [the catalog fixture](../configs/harness_catalog_check.json) uses 23 tasks, eight models, two seeds and only three updates. Set `PARWH_ZIP` first for that fixture.

```bash
cfg=configs/harness_smoke.json
out=results/local/four-gpu-smoke
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$i" python -m harness run "$cfg" --out "$out" --device cuda --shard "$i" --shards 4 --minutes 10 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
python -m harness report "$out" || failed=1
test "$failed" = 0
```

The shard function assigns an entire task and seed to one worker. The countdown defaults to 30 minutes per worker and is checked **between** trials. Use a scheduler or external timeout if a strict end time is required. The runner checks for at least 5 GiB free and yields before a trial if another compute process appears on the selected GPU. This check cannot reserve a device.

### Interruptions and retries

Run the same command with `--resume` after a preemption. It checks identities, bytes and scores, skips finished attempts and starts interrupted fits from the original seed. Use `--retry-failed` to retry a recorded failure once as a new attempt. Successes are never rerun by this flag. Changing the study, code, package versions or input weights requires a new output root. The number of workers can change between invocations.

The training trace is memory mapped. Phases 0–4 mark unused slots, attempted updates, losses copied, gradients clipped and optimizer updates completed. Abrupt termination may leave the final step partial. `updates` counts completed updates. `tokens` and `labels` count observed losses, even on a step whose optimizer update failed. Interrupted timing is a lower bound through the last completed update. A machine or filesystem failure can still lose unflushed bytes. A process-kill test checks this accounting.

## What to inspect

```text
run/
  manifest.json                 resolved configuration, code, packages, weights and study ID
  sources.zip                   source snapshot
  data/<digest>.npz             shared input and target arrays
  trials/<task>/<seed>/<model>/attempt-001/
    started.json                identity and hardware before compute
    training.npy                per-update trace for fits
    weights.pt                  final state dict
    predictions.npz             all raw predictions
    cases.npz                   per-example scores and paired diagnostics
    record.json                 checks, measurements, hashes and result or failure
  report/
    study.json                  study ID and resolved configuration
    trials.csv                  latest result per planned job
    attempts.csv                every recorded attempt, including interruptions and retries
    summary.csv                 seed means, variability, denominators and spent compute
    metrics.csv                 per-seed metrics for every split
    curves.csv                  primary metric across shift levels
    pairs.csv                   per-seed primary benefit and reduction in degradation
    paired.csv                  paired uncertainty and multiplicity correction
    shared_prefix.csv           common-example comparisons for active and end waits
```

Empty tables are omitted on a fresh export. If a previously populated table becomes empty during a partial rescan, its header remains and all old rows are removed. The report command audits first and exits nonzero on failed, running or missing jobs. It can still produce a partial report. Neither a report nor a successful integrity audit establishes that a model learned the task.

- Higher primary scores are better for classification. Lower errors are better for regression. Positive `degradation` always means a loss relative to ID. Positive paired `benefit` always favors the challenger. `joint_id` counts seeds where both networks met the ID gate. Inspect this before interpreting a difference.
- Paired intervals are 95% Student intervals across training seeds. With a common case bank they are conditional on that bank. Paired sign flips test a symmetric null, exactly through 16 seeds and by 100,000 fixed random draws above that. Holm correction covers every planned primary treatment–baseline comparison together. The report withholds p-values if a comparison is incomplete, has fewer than two pairs or has prior attempts. If either model reuses an input checkpoint across seed labels, that comparison is descriptive. The report flags `reused_checkpoint`, keeps every row and the mean benefit, omits its interval and withholds p-values for the family. The guard compares hashes of the supplied files and the state dictionaries saved by the runner. Distinct hashes cannot establish independent training. Always retain negative and unqualified seeds. The descriptive secondary columns are outside that family.
- The overlap table restricts each Act or End comparison to the exact rows both models classified correctly at token 24. It records both individual denominators and the intersection. Space and periodic inputs have different prefixes. The raw compatibility scores preserve the historical fields, and the report omits inapplicable conditional columns.
- The median of 25 synchronized, warmed-up forward passes at batch one is in `ms`. All latency samples are in the record. The CPU FLOP probe counts supported PyTorch matrix, attention and convolution operations for one ID example at the actual model width. See `counted_ops` or `flop_error` for coverage. Nonlinear gates, unsupported kernels, backward propagation and optimizer work are excluded. CPU-only runs leave GPU memory fields empty. Timings include synchronization in the new logging path and should be compared within a common runner.
- The manifest hashes the native packages, relevant drivers, dependencies file and local plug-in package. List helpers from other directories and external resources under project-relative `extra_sources`. Installed distributions are inventoried by name and version. An installed plug-in can depend on other files or native kernels. Keep the corresponding environment available. Checkpoints are excluded from the code ZIP and retained per attempt.

**Why checkpoint reuse matters.** In a [deliberate stress test](../results/study/harness/reuse/study_config.json) we scored two fixed models on the same cases under eight seed labels. The [old result](../results/study/harness/reuse/paired_before.csv) gave a two-sided p-value of 0.0078125 from a single repeated difference. The [corrected report](../results/study/harness/reuse/paired.csv) displays the difference and marks inference unavailable. If a fixed reference is intentional, this conservative rule still applies to these training-seed intervals. Case-level uncertainty requires a separate analysis using the appropriate sampling units.

The [CPU example](../results/study/harness/smoke/summary.csv), [checkpoint reload](../results/study/harness/checkpoint/summary.csv) and [ml2 integration records](../results/study/harness/ml2/) are wiring tests. The [historical replay](../results/study/replay.csv) checks older scientific jobs against their original arrays. Read the [reproduction guide](reproduction.md) for the separation between development and the original locked outcomes.
