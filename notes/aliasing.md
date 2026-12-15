# Identical training data, incompatible futures

Recorded before fitting either cohort on 14 December 2026 UTC. The [earlier duration results](sweeps.md) motivated asking when the correct clock is identifiable at all. System aliasing is an established obstacle in learning continuous-time dynamics from sampled trajectories. See [Yue, Thunberg and Gonçalves](https://arxiv.org/abs/1605.06973) on nonunique matrix logarithms and [González et al.](https://arxiv.org/abs/2410.19629) on sampling and input conditions. This controlled diagnostic uses exact twins and isolates a change to the sampling schedule.

## Generating law

Interpret the two observed coordinates as a complex state $z$, initially zero. Each of 24 commands sets a real center $u$ uniform in $[-1,1)$, and a mode $m$ uniform in $\{0,1\}$, independently. For elapsed time $\Delta$ put $d=\Delta/0.25$, $r_m=0.18+0.20m$ and $\omega_m=0.55+0.57m$. An entire world has a single unknown index $b\in\{0,1\}$ shared across modes. Over each command,

$$
 z'=u+(z-u)\exp[(-r_m+i(\omega_m+2\pi b))d].
$$

Here prime denotes the endpoint. With constant $u,m$, each world composes under any subdivision. Even full state observations at every integer $d$ cannot distinguish them. By induction this holds for **any sequence of commands**, even with changes between every observation. For the same noninteger time, the two endpoints can differ greatly. [The generator](../aliasing/__init__.py) removes whole turns from the additional phase before evaluating trigonometric functions and uses float64 before casting to float32. [Tests](../tests/test_aliasing.py) check equality, gradients, bank isolation and the reference solution against an independent matrix exponential.

Use a [regular cohort](../configs/alias_regular.json) with $d=1$, and two [varied cohorts](../configs/alias_varied.json) with $d$ equal to $1-1/32$ or $1+1/32$ independently and equiprobably at each step. The latter use a low or high branch, identical mode and center sequences, identical durations, shared initializations and the same number of tokens. All three share training commands within each seed. All evaluation sets use the same draws across training seeds. The two-coordinate teacher input is the true previous state in training. Record one-step predictions and also free rollouts which have only the initial state, modes, controls and times. No model receives the branch or a test label in its inputs. The two informed controls each hard-code one branch throughout every cohort.

Use 192 common paths for evaluation. For each case test both worlds at $d=1.125$ (mild), $1.5$ (primary) and $2$ (equivalent grid). The same center and mode draws occur at all three severities. Time extrapolation does not necessarily get harder as the gap grows. Check that paired free predictions agree across worlds for the same checkpoint. One-step scores can use a different measured state, so this check only applies to rollouts.

## The unavoidable error

Let $L,H$ be the two stacked target arrays and $\|\cdot\|$ denote root mean square over all entries. A learner given the same training set and same rollout inputs in the two worlds gives the same $P$, conditional on any realized random seed. Then

$$
(\|P-L\|^2+\|P-H\|^2)/2
=\|P-(L+H)/2\|^2+\|L-H\|^2/4.
$$

The common-prediction lower bound on the root of the mean of the two MSEs is $D=\|L-H\|/2$. It also bounds the worse RMSE from below. The midpoint attains both bounds if the two trajectories are known. Averaging the endpoints of two full rollouts differs from iterating an averaged one-step map. Check this identity numerically with every regular model. The bound is zero at the doubled interval. It is conditional on the paired tasks and same prediction, and places no restriction on a learner given different observations in the two worlds.

## Comparators

Fit 12 fresh seeds and 384 updates at width 32 and batch 64. Use SwiGLU, standard GRU in the [matched implementation](time_gates.md), affine, feedback and two-stage Transformer sublayers. For the varied cohorts add GRU power and odds. On the regular cohort evaluate these last two only as frozen changes to the standard GRU at inference. They have mathematically identical updates on the training grid. A model with exactly the correct form is a deliberately informed control. The two Phase modules predict the update above with separate trainable $r=\mathrm{softplus}(2a)$ and $\omega=\pi\tanh(c)$ per mode, initialized at $a=-0.5,c=0$. They share the true center, parameterization and command structure. Check that the regular-grid loss traces and trained weights agree exactly across branch assumptions. Also evaluate a rule picking the branch with smaller final teacher-forced **training** mean squared error. For an exact tie, average their free trajectories.

Use a second, closed-form reference. For each mode and observed duration fit the complex multiplier by least squares of $z'-u$ on $z-u$ with no intercept. For regular samples use each possible phase lift separately and average their predicted paths for a prior with equal branch probabilities. For the two durations estimate the frequency from the principal argument of the longer multiplier times the conjugate of the shorter, divided by $2/32$. The true phase difference is in $(-\pi,\pi)$ for both worlds. Estimate damping by minus the mean log magnitude. This exploits the known center, mode and rotation structure. It uses no test observation to fit parameters. Two rational intervals cannot resolve all unconstrained frequencies. This reference checks that these two particular branches are distinguishable with the varied data.

## Primary inference

For the varied cohorts take **different fits** for the two worlds, pairing by seed. Measure the joint RMSE as the square root of the mean of the low fit's MSE on low and high fit's MSE on high. Compare it with $D$ at the same duration. Positive difference $D-\mathrm{RMSE}$ indicates the model has used information unavailable on the regular grid. This is a stringent criterion, since the midpoint oracle knows both possible futures. Falling short does not imply that the outputs are identical. Record the predicted separation as well. Exclude no seed. Test the nine model names plus the training-selected branch rule in one Holm family of ten two-sided exact sign-flip tests across 12 paired differences. Individual 95% Student intervals measure fitting variation conditional on the common systems and case bank.

A positive decision requires a positive lower bound, adjusted p below 0.05, at least a 10% improvement against $D$ at $d=1.5$, no mean reversal at $d=1.125$, and all corresponding low and high fits qualified on ID. For training-selected results require the selected fits to qualify (both in case of a tie). Log failure of an assumption explicitly. The closed-form reference is descriptive and excluded from the ten tests. Ordinary harness comparisons and the control at $d=2$ are diagnostics. The regular cohort's default summary is low only. Its primary analysis always pairs both worlds. Do not claim that recovering the phase of a known oscillator establishes a generic sequence-model advantage.
