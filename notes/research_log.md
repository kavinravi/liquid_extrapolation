# Research log

## 2026-12-13 · Before fitting

**Brief.** The supplied [plan](../plan.md) prioritizes a falsifiable initial experiment. Its byte-identical copy has SHA-256 `996b95471420bdac7a1c6a0cb4ec1cd41abb89658d45dd18e82a5264f55e80be`. This is a local exploration. No push, collaborator contact or school resource request.

**Observed.** The repository started empty on an unborn main branch. There is no commit ID yet. Runs record that fact, hash the source and store the resolved config. The local host is WSL2, Ryzen 9 9950X, 32 logical CPUs, about 27 GiB RAM and 1.3 TiB free disk. Python 3.12.3, PyTorch 2.13.0+cu130 and pytest 9.0.3 were already installed. CUDA was unavailable in the ordinary sandbox. An approved host inspection reported one RTX 5090, 32,607 MiB total, no active GPU jobs at inspection, driver 620.70.03. No local Slurm/PBS or quota commands were found. School access, policy, quotas, scheduler and availability are unverified. No remote job is planned.

**Evidence.** The [literature review](literature.md) identifies an earlier direct CfC replacement, established affine sequence models, nonlinear parallel solvers, mixed LTC results and recurrent baselines with genuine extrapolation successes. Published CfC and the authors' default implementation differ in gate parameterization. The pilot targets the code. No comparison here establishes a new architecture.

**Choice.** Freeze [development v1](benchmark_protocol.md) before training. Replace just the final FFN, use relative attention bias for all arms and compare both SwiGLU and GRU. These are screening choices, not results. Use the [minimal implementation plan](implementation.md). Leave severe shifts, speculative two-pass/depth designs and larger budgets untouched.

**Hypotheses.** A persistent state may help over long gaps. The hidden-filter task could benefit from an explicit interval. A fully observed system may offer little reason to recur. With constant intervals a CfC gain cannot identify a time-law effect. All three outcomes, including nulls, matter.

**Open.** Obtain the direct replacement paper's methods before claiming a new comparison. The term `LTC4` remains unverified. Check whether any pilot effect survives independent initialization, GRU and selective-affine controls before planning parallelization.

## 2026-12-13 · Verification and first screen

- The development document hashed to `5441ef4f4bc59dcce726ce7b837708fef48a8d42ac5b047e710623806c8b72df` before running. This is a local freeze, without an external preregistration or a Git commit. The digest is in every completed run.
- Independently ran the inspected [author CfcCell](https://github.com/raminmh/CfC/blob/main/torch_cfc.py#L55-L145) (file blob `9c445c2c532a7cb3400881ec9055cf897bceb5fe`) on CPU. Seed 19, float64, $B=7,T=24,d=13$, one SiLU layer, same weights split into four heads. Max absolute discrepancies were $1.39\times10^{-16}$ in output and $3.56\times10^{-15}$ or less across a random vector-Jacobian product for inputs, intervals and all weights. Tests retain an independent four-head calculation.
- CPU smoke passed. The first CUDA attempt stopped at the first loss because spatial NLL lacked a deterministic implementation. Flattened the batch and time dimensions for the same mean cross-entropy, retained deterministic mode and reran CPU and GPU smoke. All 25 tests passed. The two completed smoke runs have identical data hashes. The short GPU measurement projected 242 seconds for the first comparison if extrapolated linearly, below its 300-second cap.
- The three register fits took 19.53 seconds including evaluation. All reached 100% ID final accuracy, and CfC had the fewest D2 errors. This justified finishing the two predeclared comparisons within budget. A check of SHA-256 digests of **individual input rows** found no duplicate whole sequences within or across splits for any pilot task. This includes train and the 96-step diagnostics.
- The entire one-seed pilot consumed 65.39 s as timed by the runner, excluding process startup. **One of three families qualified.** The two harder physics shifts favored the Transformer. Dwell alone favored GRU. Neither the broad signal gate nor the robustness gate passed. No extra fitting or access to reserved shifts.

## Post-hoc audit plan

Freeze those conclusions. Reload all nine checkpoints on CPU and compare metrics and digests. To probe the two most conspicuous outcomes on existing development cases only, remove recurrent carry in the trained register GRU and CfC while preserving attention, and supply the training mean interval (0.25) to the switching CfC gate alone. Keep real intervals in the common model inputs and residual head. Compare errors before and after. These are inference interventions on trained models. They may move activations off support and cannot replace retrained ablations or change the screen.

## 2026-12-13 · Replay, limitations and next decision

- [CPU](../results/pilot/audit_cpu.json) and [GPU](../results/pilot/audit_cuda.json) replay verified all nine checkpoints and the code, protocol and data hashes. All register token decisions agreed across devices. The largest primary metric discrepancy was 0.00000792 or less on CPU and below 0.00000008 on CUDA.
- Earlier checks flagged secondary statistics. CPU vs GPU GRU peak absolute predictions differed by up to 0.0000706. Even CUDA replay differed from the original by 0.00000167 on a 96-step GRU peak. After inspection we used the local PyTorch float32 absolute tolerance of 0.00001 for primary scores and allowed 0.1% relative error for secondary GRU scores on CPU. These are post-hoc numerical tolerances, separate from the performance thresholds. The host permits TF32 in cuDNN recurrent operations. Kernel-level attribution is unresolved. No ranking changed.
- [Frozen-weight interventions](pilot_results.md#post-hoc-checks-on-frozen-weights) support a role for recurrent carry in register retention. Suppressing the direct CfC time input made the interval error larger. This makes a simple explanation in which the extra input alone caused the loss less plausible. It does not establish why a model trained without that input would perform differently.
- Added three tests for those interventions, bringing the total to 28. The original 25 tests preceded training. The [cost record](implementation.md) and [pilot update](pilot_update.md) include the negative results and the scope of the evidence. Nothing was sent externally.

**Decision at the end of the pilot.** Keep the main hypothesis unresolved and the final shifts sealed. If a second screen is justified, change one factor at a time. Separate last-write distance from absolute length and use multiple paired seeds with an input-conditioned affine control. For physical timing, match elapsed horizon and forcing duration as well as step count in complementary tests. Revisit the hypothesis if ordinary gating explains the result. No larger campaign or kernel work is justified by this pilot.

## 2026-12-14 UTC · Follow-up on ml2

The owner authorized the school machine and requested a broader, fully logged study while reserving the local GPU. See the [chronology](cluster_log.md) and [complete findings](study_results.md) for the transition from development to the [locally frozen comparison](confirmation.md). We evaluated the two original final levels once, after the checkpoint audit. Both levels and the separate circuit validation bank have now been inspected.

The broad hypothesis missed its threshold. The coarse switching result survived every planned primary control on that task. Subdivision, the timing controls and the larger action systems limit its interpretation. The [numerical invariant calculation](real_certificate.md) is an exploratory result with explicit assumptions.

After the request for reusable evaluation, we finished the running transfer study and concentrated on [one model interface](harness.md), independent task checks, restart behavior and exact replay. The larger development template remains unlaunched. The next scientific decision is how to establish short-task learning under sparse labels, then challenge the models on new representations and new actions. Further comparisons require new held-out cases for any independent confirmation.

## 2026-12-16 UTC · Which applications would value the change?

See the [collaborator brief](capabilities.md), [chronology](sweep_log.md) and [full sweep report](sweeps.md). Local checkpoint 641c779 preserves the code, registered follow-ups, and summaries through the first 128 studies. All new neural training and timing use the four ML2 RTX PRO 6000s. Local work is CPU-only.

The most repeatable architectural result concerns the number of updates available within one held command. [One feedback update](sweeps.md#a-clock-and-state-feedback-in-the-transformer) reduced error on the original switching simulation by 65% against the plain Transformer. A second ordinary Transformer update erased much of this distinction, at higher latency. Additional tests now check hidden state in a delayed sensor and a concrete decision about the order of commands. A fitted equation can solve several of the simulations exactly given knowledge of their governing family. We require comparisons to that alternative before suggesting application value.

[Recorded sensor arrays](sweeps.md#can-the-simulator-result-predict-a-recorded-response) falsified the original one-step transfer prediction. A different training target and a two-stage sublayer exposed a narrower positive result. Holding everything else fixed, using the real duration in the recurrent update helped consistently on both schedules. A fixed regression on the same limited command format was still better.

The next question is whether a **single trained model** can use a short calibration on a new device. We are testing what happens when both its command durations and its observable change. The [control experiments](voltage_confirmation.md) include 24 unseen battery devices and simpler system-identification methods. The [combined sensor experiment](blend_forecasts.md) makes a prediction about differential readouts that no training example showed. All claims about a liquid graft require stronger controls within the same method for adapting to measurements. Reinforcement learning remains outside these experiments.

## 2026-12-16 UTC · Resource tracking and choices with several controls

The [compute ledger](../results/telemetry/README.md) includes all available ML2 trials and replays plus separate estimates for benchmark and preflight workers. [Sampling coverage](gpu_usage.md) begins during the second command-order cohort. No historical electricity estimate is inferred from the new hardware readings.

The [water tank pilot](tank_transfer.md) motivates two independent transfer tests from a single model. The [industrial test](rig_transfer.md) keeps all the sensors in the calculation by scoring each on its own scale. In the [paired channel test](crossover_transfer.md), two devices give exactly the same first pulse response but require opposite choices at a longer deadline. The test asks whether a second reading can inform that choice before we have observed the response up to that deadline. A predictor with a known linear prior and a simple pulse sum are important comparisons. Neither uses trained neural parameters.

The [training-time control](training_budget.md) uses the ledger to budget longer training for SwiGLU and GRU. Repeating the original histories can test whether they needed more optimization. Giving the same extra updates fresh histories also tests the benefit of additional data. Both arms keep the original systems and evaluation paths. In a [second water-level dataset](stair_transfer.md), the question is whether a brief initial response identifies which of two anonymous records will come closer to the requested level. Since the existing controller is closed loop, the future pump settings are excluded from this test.

In addition to matching the training time, the [continuous request study](requests.md) uses the six forecasts from each original decision to score a continuum of requests. It distinguishes a constant error in the level from a mistake about the effects of choosing different orders. One analysis changes the forecast mean to the true level to diagnose the distinction. This is an oracle intervention and cannot be used in deployment.
