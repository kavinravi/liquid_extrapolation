# Liquid Extrapolation — Research Plan

## Objective

Investigate whether replacing the position-wise feedforward sublayer of a Transformer with a liquid neural network (LNN) improves genuine out-of-distribution extrapolation. The goal is a scientifically defensible research paper, not a universally superior Transformer or a new state of the art at any cost.

**Primary hypothesis:** State-dependent continuous-time dynamics provide an inductive bias that improves extrapolation across multiple forms of distribution shift relative to conventional Transformers and alternative recurrent architectures.

This is a hypothesis, not an established result. Identify where it holds, where it fails, and why. Do not cherry-pick tasks or assume that liquid dynamics are intrinsically superior to gated recurrence.

## Constraints and priorities

- Repository: `liquid-extrapolation`.
- Target: substantial manuscript and results by January 15, 2027.
- Initial exploration: December 13–19, 2026; provide collaborator with direction and preliminary findings, without requiring work during their vacation.
- Available hardware: four RTX PRO 6000 Blackwell GPUs at school, subject to continued authorized access and actual availability; local RTX 5090 as fallback. Verify hardware, scheduler, environment, quotas and access before launching jobs.
- Predictive extrapolation performance is the primary objective. Training speed, inference latency and memory are measured trade-offs, not required improvements. Avoid optimizing kernels before establishing a scientific signal.
- RL is optional and out of scope for the first paper unless a clear experimental need emerges. A later project could investigate RL post-training and specialization on a relevant benchmark.
- Prefer small controlled experiments over expensive language-model pretraining. Scale only when justified by preliminary results.

## Phase 0 — Investigate before committing to an architecture

Start with a literature and mathematical investigation. Read primary papers and official implementations for:

- Liquid Time-Constant Networks (LTC): https://arxiv.org/abs/2006.04439
- Closed-form Continuous-time Neural Networks (CfC): https://www.nature.com/articles/s42256-022-00556-7
- Liquid Structural State-Space Models (Liquid-S4): https://arxiv.org/abs/2209.12951
- Linear Recurrent Units (LRU): https://proceedings.mlr.press/v202/orvieto23a.html
- Mamba: https://arxiv.org/abs/2312.00752
- LrcSSM: https://arxiv.org/abs/2505.21717
- Relevant nonlinear parallelization work, including DEER/ELK and ParaRNN; verify exact titles, publication status, algorithms and code.
- Prior liquid/continuous-time Transformer hybrids, direct FFN replacements, recurrent-depth Transformers, and recent work on OOD generalization. Search current primary literature, not just these starting references. Resolve the previously mentioned term `LTC4` rather than assuming it denotes Liquid-S4.

For every relevant paper, record the exact recurrence, input vs hidden-state dependencies, numerical integration method, location of the recurrent component, evaluation tasks, OOD splits, reported results, compute costs, code availability and implications for novelty. Distinguish peer-reviewed papers from preprints. Do not claim novelty based on titles or abstracts alone.

Explain the following from first principles in `notes/foundations.md`, with equations, worked examples and references:

1. Discrete RNNs, GRUs and LSTMs; what their gates actually do.
2. Continuous-time hidden states, ODEs, time constants, discretization, stability and solver overhead.
3. Original LTC equations, effective state/input-dependent time constants, and CfC approximations. Distinguish dynamic activations from online weight updates.
4. Linear/affine recurrences, associative prefix scans, Mamba's input-conditioned transitions and why generic nonlinear hidden-state dependence breaks compact scan composition.
5. Existing methods for parallelizing nonlinear recurrence, their assumptions, approximation errors and limitations.
6. Which mathematical properties could plausibly improve extrapolation, and which are already available to standard gated RNNs or SSMs.

Do not equate a continuous-time parameterization with guaranteed OOD generalization.

## Candidate architectures (provisional)

Keep the attention mechanism, residual paths, normalization, positional encoding and task heads consistent across hybrid models. Initially use small causal sequence models where appropriate; choose bidirectional setups only for tasks that legitimately permit future context.

- **Baseline:** conventional Transformer with SwiGLU FFN.
- **Recurrent controls:** Transformer with a conventional RNN, GRU or LSTM sublayer; Transformer with a Mamba-style or gated affine recurrent sublayer. Also consider standalone recurrent/SSM models and task-specific strong baselines.
- **Candidate A:** input-conditioned liquid-inspired integrator, with positive rate `r_t`, decay `a_t = exp(-r_t * dt_t)`, and update `h_t = a_t * h_(t-1) + (1-a_t) * v_t`. This is affine in the previous state and scan-compatible when coefficients depend only on available inputs. Treat it as a control, not automatically a novel LTC.
- **Candidate B (primary initial experiment):** genuine LTC or CfC-inspired sublayer with state-dependent rates, evaluated sequentially first. Reproduce a published cell before proposing modifications. Consider bounded or low-rank state feedback as an ablation. Verify stability, gradient behavior and discretization fidelity.
- **Candidate C:** two-stage recurrence. A first affine scan produces context summaries `s_t`; these determine the second scan's liquid-inspired rates. Both scans can be parallelized independently. Compare against generic stacked recurrent layers; two scans alone are not a novelty claim.
- **Candidate D (exploratory):** per-token continuous-depth dynamics instead of recurrence across tokens, compared with weight-tied iterative FFNs. Keep this distinct from temporal liquid recurrence.

Do not implement every candidate immediately. Begin with the simplest faithful architecture and matched controls, then expand based on evidence. Document exact equations, shapes, parameter counts and causality. A direct liquid FFN graft may already exist; the intended contribution is a rigorous characterization of extrapolation and, if warranted, a distinct mechanism.

## Benchmark suite — define before looking at results

Generate reproducible train/validation/test splits with mathematically explicit distribution shifts. Include multiple independent task families rather than minor variations of one task. Tune on in-distribution validation and designated development shifts only; hold back final OOD conditions until model selection is complete.

| Axis | Candidate tasks / split | Main question |
| --- | --- | --- |
| Length extrapolation | Permutation/state tracking or finite-state computation; train on short sequences, test at several multiples of training length | Does the model learn a reusable update rule? |
| Temporal extrapolation | Driven dynamical systems at held-out speeds and sampling intervals; irregular timestamps | Does the learned dynamics model transfer across timescales? |
| Parameter extrapolation | Oscillators, nonlinear ODEs or other controlled physical systems with held-out coefficients outside training ranges | Does it learn underlying dynamics rather than interpolate parameters? |
| Regime generalization | Switching dynamical systems with unseen dwell times, transition schedules or combinations of known regimes | Can it adapt to changing dynamics? |
| Compositional generalization | State transformations or operation sequences with held-out combinations and nesting depths | Can it recombine learned operations systematically? |

Start with three cheap, meaningfully distinct tasks: discrete state tracking, continuous nonlinear dynamics, and switching/irregular-time dynamics. Add a compositional task and an external real-world benchmark if time permits. A single win is not evidence of broad extrapolation. Real financial time series may be a later validation domain, but noisy historical stock prices alone are not a clean test of extrapolation; use chronological splits and prevent look-ahead leakage.

For each task, specify the data-generating process, training support, OOD severity levels, input/output format, noise, oracle or analytical baseline where possible, loss and metrics. Verify the task is solvable from the supplied inputs and that the target does not leak through normalization, padding, metadata or generator artifacts. Extrapolation in a controlled variable is not a claim of universal OOD generalization.

## Experimental protocol

- Train on identical examples/token budgets with matched parameter counts where practical. Report actual parameters and FLOPs, runtime, peak memory and inference latency; include selected compute-matched comparisons to distinguish architectural effects from extra training compute.
- Give all baselines comparable hyperparameter-tuning budgets. Do not deliberately weaken the vanilla Transformer. Check that each model learns the in-distribution task before interpreting OOD failures.
- Keep positional encoding and attention fixed for the primary hybrid comparisons. Include appropriate length-generalizing positional encoding controls if necessary.
- Primary outcome: task-appropriate OOD accuracy/error and degradation curves across predefined shift severity levels. Report in-distribution results alongside them; for dynamical systems distinguish one-step prediction from autoregressive rollout error and measure long-horizon stability.
- Use pilot seeds for screening, then at least three independent seeds for final comparisons where affordable. Report individual seeds and uncertainty, paired comparisons where appropriate, and negative results. Do not select only favorable benchmarks or seeds.
- Ablate recurrence itself, fixed vs input-dependent vs hidden-state-dependent rates, continuous-time/discretization structure, feedback strength, and replacement fraction/location. Compare with ordinary gated recurrence and parameter-matched alternatives.
- Establish a meaningful predictive benefit with exact/sequential recurrence before considering scan approximations, structured Jacobians, chunking or custom kernels. If parallelization becomes relevant, measure fidelity of forward states and gradients as well as speed.

### Decision gates

1. **Feasibility:** implementations pass correctness tests; baselines train; small runs finish within measured budget.
2. **Signal:** a liquid variant improves predefined OOD metrics over a well-trained Transformer on more than one meaningful task/shift, without relying on a broken baseline.
3. **Mechanism:** improvements survive comparison with ordinary recurrent/SSM alternatives, or ablations reveal a specific, reproducible benefit of liquid dynamics.
4. **Robustness:** replicate on held-out shifts and seeds; characterize failures and computational trade-offs. If the effect is limited to dynamical systems, narrow the paper's claim accordingly. If no advantage survives controls, report that honestly and reconsider the hypothesis rather than cherry-picking.

## Engineering and reproducibility

Use PyTorch, configuration-driven experiments and versioned scripts. Inspect the existing repository before creating files or choosing dependencies. Keep a lightweight local workflow that can also run on the school cluster; do not assume Slurm, network interconnects or unrestricted GPU access.

Suggested structure:

```text
plan.md
README.md
notes/
  foundations.md
  literature.md
  research_log.md
  benchmark_protocol.md
configs/
src/
  models/
  tasks/
  training/
  evaluation/
scripts/
tests/
results/
```

- Unit tests: tensor shapes, causality, packed-sequence resets, deterministic generation, train/test support separation, solver correctness on simple analytical ODEs, finite gradients and serial/scan equivalence where applicable.
- Each run records config, seed, git commit, dependency versions, hardware, parameter count, elapsed time, tokens/examples, metrics and checkpoint location. Keep large datasets/checkpoints out of Git.
- Start with a CPU smoke test and one small GPU pilot; benchmark measured throughput before projecting larger runs. Use independent GPUs for parallel experiments before considering distributed training.
- Avoid unbounded sweeps, large downloads, expensive jobs or infrastructure changes without an explicit budget. Preserve existing repository files and do not push remotely unless asked.

## Timeline

- **Dec 13–19:** literature review, foundations, task definitions, correctness tests, tiny baseline/liquid pilots. Produce a concise collaborator update with candidate mechanisms, evidence and open questions.
- **Dec 20–26:** matched preliminary experiments, refine candidate architecture, eliminate unsupported directions, establish reproducible training/evaluation pipeline.
- **Dec 27–Jan 5:** collaborator joins deeper analysis; freeze primary hypothesis and held-out protocol, run main comparisons and ablations.
- **Jan 6–15:** replicate, analyze uncertainty/failures, finalize figures and manuscript. If results are insufficient, deliver an honest draft rather than forcing a positive result.

## Instructions for the initial Codex session

Do not immediately launch a full experimental campaign. First inspect the repository and environment, establish the mathematical and literature foundations, and propose a concrete, falsifiable initial experiment. If internet access is unavailable, mark literature claims requiring verification instead of inventing references.

Initial deliverables:

1. `notes/literature.md`: source-backed related-work/novelty matrix.
2. `notes/foundations.md`: mathematical explanation and candidate recurrence equations.
3. `notes/benchmark_protocol.md`: explicit generators, splits, metrics, baselines and success/failure criteria for three initial tasks.
4. A minimal implementation plan, with estimated costs based on a measured smoke test when hardware is available.
5. `notes/research_log.md`: decisions, unresolved questions and next actions, clearly separating evidence from speculation.

Once these foundations are in place, implement the smallest faithful baseline and liquid variant with tests, run a bounded pilot, and report results before expanding scope. The objective is to discover a specialized capability that conventional Transformers lack, not to manufacture a favorable result.
