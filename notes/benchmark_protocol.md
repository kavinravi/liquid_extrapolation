# Development protocol v1

Written 13 December 2026 before inspecting any trained outputs. The [plan](../plan.md) motivates a *screen*, not a final test. The primary question is whether a sequential CfC sublayer improves over a well-trained SwiGLU Transformer on at least two distinct task families and retains a benefit over a GRU. The expected weak case is a fully observed Markov system. A result confined to memory retention or timing is a narrower finding.

## What changes

All three models are trained **separately per task**. A batch has shape $[B,T,F]$, $T=24$ during training. A linear input map projects to $d=64$. Two pre-normalized causal blocks do

$$
X'=X+\mathrm{Attn}(\mathrm{LN}(X)),\qquad X^+=X'+S(\mathrm{LN}(X')).
$$

Four heads use [ALiBi](https://arxiv.org/pdf/2108.12409#page=5) with slopes $1/4,1/16,1/64,1/256$. Add $-m(i-j)$ to the scaled dot product for $j\le i$ and mask all future positions. There are no learned absolute positions or dropout. The first block always uses [SwiGLU](https://arxiv.org/abs/2002.05202). **Only the second block's $S$ changes.** Each module maps $[B,T,d]$ back to the same shape.

| Arm | Sublayer and state | Parameters in the changed sublayer |
| --- | --- | ---: |
| `swiglu` | $W_o[\mathrm{SiLU}(W_g x)\odot W_v x]$, inner width $2d$, all maps include bias | $6d^2+5d$ |
| `gru` | One unidirectional PyTorch GRU of width $d$, zero initial state, every hidden output | $6d^2+6d$ |
| `cfc` | [Author gated CfC](foundations.md#3-ltc-and-the-published-cfc-cell), one width-$d$ SiLU backbone, sequential $h_0=0$, physical $\Delta$ supplied to the gate | $6d^2+5d$ |

Final LayerNorm and a linear map output $Q$ values. All models receive the **same** $\Delta$ as the last input coordinate. On regression the common head predicts $s_{t+1}=s_t+\Delta_t\,\mathrm{head}_t$ for the observed coordinates $s$. This gives every arm a persistence path and explicit time scaling. CfC also sees $\Delta$ in the gate. At fixed intervals this gate adds no identifiable clock effect.

Shared weights start identically at a given seed. Each sequence is a separate batch row with a fresh initial state, no padding, packing or carry between calls. If packing is introduced later, require an attention boundary, reset state and restart positions at each segment. The generators use fixed physical units and no data-dependent normalization or noise beyond the stated random draws. A sample never includes split IDs, future inputs, hidden generator state or actual future observations. Integer bounds below are inclusive. Continuous uniforms are half-open.

## Shift schedule

Each row changes only the specified generator control. ID validation samples training support with an independent stream. D1 and D2 are development severities. **H1 and H2 are reserved for a future frozen evaluation.** The pilot runner has no test mode. The two switching rows count as *one* task family.

| Family and variable | Train / ID | D1 | D2 | H1 | H2 |
| --- | --- | --- | --- | --- | --- |
| Register, extra ignore tokens after 24 | 0 | 12 | 24 | 72 | 168 |
| Pendulum, stiffness $\kappa$ | 0.75–1.25 | 1.50–1.75 | 2–2.25 | 2.5–3 | 3.5–4 |
| Switching, interval $\Delta$ | 0.15–0.35 | 0.40–0.50 | 0.55–0.65 | 0.75–0.85 | 0.95–1.05 |
| Switching, complete dwell in samples | 2–4 | 5–6 | 7–8 | 9–11 | 12–14 |

### 1. Register with distractors

A binary register receives a fair write at the first step. Each following training step independently writes a fresh fair bit with probability 0.2, otherwise gives a uniform one of eight ignore symbols. The state becomes the written bit or retains its previous value. The learner gets a one-hot event and unit interval $(F=11)$ and predicts the **post-event** bit at every position $(Q=2)$ with cross-entropy. There are no read tokens containing labels. Uniform guessing gives 50% and a last-write rule gives 100%.

Development extends a fresh 24-step prefix with only random ignores. Every D2 example must retain its last bit for at least 24 steps, beyond the training maximum of 23. **Final-token accuracy** is primary. Also report all-token accuracy to expose dilution by easy prefixes. This intervention combines length and time since last write. It does not measure arbitrary permutation composition or pure IID length scaling. The distinction follows the [flip-flop evidence](literature.md#transformer-placement-and-extrapolation).

### 2. Driven pendulum

Draw $q_0\sim U[-1,1)$ radians, $v_0\sim U[-0.7,0.7)$, one $\kappa$ per sequence and independent piecewise-constant torques $u_t\sim U[-1,1)$. For each $\Delta=0.1$ evolve

$$
\dot q=v,\qquad \dot v=u_t-0.15v-\kappa\sin q.
$$

Use float64 classical RK4 with four equal substeps per interval and cast the resulting dataset to float32. Compare against eight substeps and a zero-stiffness analytical limit. Input $(q_t,v_t,u_t,\kappa,\Delta)$ and target $(q_{t+1},v_{t+1})$ provide a fully observed Markov step. There is no angle wrapping or parameter inference. The generator is the numerical oracle. Explicit Euler with the true equation provides a strong physics reference alongside persistence. It has information unavailable to the neural models. A pointwise predictor has all the required inputs here.

### 3. Switching system with a hidden filter

Start at $z_0=y_0=0$. Choose a fair initial binary mode and alternate after independent uniform integer dwells. Only the last segment can be truncated. With independent $u_t\sim U[-1,1)$ and independent intervals from the table, hold the current input and mode fixed throughout each interval. Let $k$ be 0.5 in mode 0 and 4 in mode 1, and $c=2$.

$$
\dot z=k(u-z),\qquad \dot y=c(z-y).
$$

The exact solution with $a=e^{-k\Delta}, b=e^{-c\Delta}$ is

$$
z^+=u+(z-u)a,\qquad y^+=u+(y-u)b+\frac{c(z-u)(a-b)}{c-k}.
$$

The observation is $(y_t,u_t,m_t,\Delta_t)$ and the target is $y_{t+1}$. The model must infer the effect of $z$ from the causal history. Its initial value and full driving schedule up to the prediction are sufficient to compute the oracle. An unobserved future switch is never required. $k\ne c$ throughout. Both states stay in $[-1,1]$ in the noiseless system.

The interval shift keeps the dwell distribution in **samples** fixed. It changes total physical horizon and the duration of each input hold. The dwell shift keeps the interval distribution fixed and changes schedule frequency. These are separate interventions. Dwell support refers to latent complete runs, since the final censored run can be shorter. Both direct effects and accumulated errors matter.

## Metrics and leakage checks

- Train regression by MSE on observed next states, averaging all coordinates, times and sequences. Report **24-step free-rollout RMSE** as primary, in the fixed units above. Start with the real initial observation, replace subsequent observations with predictions and recompute on causal prefixes. Keep known controls, mode, coefficient and intervals. Never reuse future observations. Report teacher-forced one-step RMSE, terminal RMSE and maximum absolute predicted value separately.
- The persistence baselines use the current true observation at each teacher-forced step and repeat the initial state in rollout. Euler also feeds back its own predictions in rollout. A diagnostic 96-step rollout under ID parameter and interval laws uses 32 fresh examples to expose drift. It is a length stress test, outside the 24-step primary metric. Report nonfinite predictions as a failure. Do not clip or discard bad paths.
- Report the ID, D1 and D2 curve for each axis. For an ID sensitivity check, permute a whole exogenous trajectory across batch rows by one cyclic shift (register event vector or torque/drive). Keep other coordinates and labels fixed. Report final accuracy or teacher-forced RMSE. These deliberately inconsistent inputs test reliance on the feature, without a causal interpretation.
- Test input shapes, deterministic independent streams, support separation, correct dynamics, clock broadcasting, finite derivatives, state reset and future-token invariance. Poison all future true observations to verify rollout integrity. Exact input prefixes can recur by design, especially in a finite alphabet. Compare whole sequences, never split overlapping trajectory windows.
- Pair examples and initialization across methods. Use a CPU generator seeded independently from the model to produce the same stream on CPU and CUDA. Record data digests. ID and development evaluation sets are fixed across arms. Never use H1 or H2 for tuning, stopping, calibration or smoke testing.

## Budget and decision rules

1. **Feasibility.** Pass CPU tests and a tiny optimization smoke run, then measure throughput on the local GPU. Pilot seed 17, one fixed setting per arm, 512 updates of 64 fresh sequences, 786,432 training tokens per fit. Train the final iterate without early stopping. AdamW, weight decay 0.01, 32-step linear warmup to 0.003 then cosine decay to 0.0003, global gradient clipping at 1. Record pre-clip norms. Use 512 evaluation sequences per standard condition. The upper bound is nine fits and 7,077,888 tokens. Run the register comparison first and review it before the physical tasks. Stop for numerical failure or a forecast above 10 local GPU minutes. No cluster or distributed job.
2. **ID gate.** Each interpreted arm must achieve at least 95% ID final accuracy on the register. On each dynamics task, require both one-step and rollout RMSE below 80% of the corresponding persistence error. If a comparator fails, mark the comparison inconclusive. Preserve the failed run and revisit training with equal tuning budgets before making an OOD claim.
3. **Signal.** At D2 require at least +2 percentage points in final accuracy or at least 10% lower rollout RMSE against SwiGLU. Require no reversal at D1 and ID degradation no larger than 1 percentage point or 10% relative RMSE, respectively. Interval is the preselected primary shift for switching. Dwell is a diagnostic and cannot substitute for an interval loss. Count qualifying families, including failures in the denominator. Two of three justify more study.
4. **Mechanism.** Repeat those comparisons against GRU. A shared recurrent win supports a memory hypothesis. Before attributing any residual effect to continuous time, compare fixed vs input-only affine decay, a constant CfC gate interval with true $\Delta$ still in the inputs and common head, and a selective SSM. Follow with feedback, location and discretization ablations only on justified tasks. A single seed can never establish mechanism.
5. **Robustness, later.** Freeze settings on ID and development, then run at least three paired training seeds with new data streams and identical final cases across methods. Report each seed, mean, seed SD and paired differences with uncertainty over independent seeds. A trajectory bootstrap measures conditional example uncertainty only. Evaluate both held-out levels once, include all endpoints and failures, and report matched-update and selected matched-wall-time comparisons. A null or domain-specific finding should narrow the paper.

Parameter counts, dense forward matrix FLOPs, synchronized throughput, peak allocator memory and inference timing are tracked separately. Token matching does not imply wall-time matching. [Implementation and cost record](implementation.md) gives the counting convention.
