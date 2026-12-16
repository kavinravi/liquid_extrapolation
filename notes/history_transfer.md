# When two different histories produce exactly the same reading

16 December 2026 UTC · [Paired inputs and scores](../scripts/history_probe.py) · [Intervention](../scripts/history_transfer.py) · [Controls](../scripts/history_controls.py) · [Contrasts](../scripts/history_contrasts.py) · [Checks](../tests/test_history_probe.py)

**Status.** This is a mechanistic follow-up to the [32-draw experiment](schedule_confirmation.md). We already know its forecasts, ordering results and controls. We also know the choices made by the training-only selector. We fix the following before inspecting any trained model on these **new histories**. Use all 18 Transformer configurations in the four hidden conditions of that experiment. We change the question and the histories. The systems and fitted models are reused. This cannot serve as an independent replication across training.

## A decision for which a single observation can be inadequate

Observe eight ordinary commands and their true end readings on a [Lag, Valve, Exchange or Spring system](plant_pilot.md). At time eight take a last measurement $y$. Either decrease or increase the setting by .25 from $y$ clipped into $[-.75,.75]$. The goal is to keep the next reading close to the current $y$. Compare the two predicted readings after one further hold, with ties going to the smaller command. No refitting. Measure absolute loss in sensor units in excess of the better of the two possible actions, and the fraction choosing a strictly worse action.

Two different histories end in exactly the same reading. Call them a pair. They have the same clock, modes, new commands and goal. The two candidate actions use the same duration drawn uniformly from [.175,.325] or [.56,.64], using the same quantile. Use stream [783910, seed] and 128 pairs per system and training seed. The last command of the **history** can be different in the two cases (tail 0, primary). In the harder control, tail 1, require that command and its duration and mode also to be identical. The previous reading may still differ. A strategy looking at the latest command and current measurement can now never distinguish the pair. Both settings are evaluated. The original eight-command sequence and the current question are identical across settings before reflection.

These are one-step forecasts with measured history. The original comparison instead rolls the model forward without intermediate observations. Paired action outcomes in one problem are dependent. Keep all 32 training draws 71327–71358 paired across methods. Use the same weights and strict original ordinary eligibility check. Draw 910321, used to check the generator, bounds, simple actions and initialization cost, and the separate test seeds are excluded.

## Matching without choosing implausible commands

Start with independent uniform commands on $[-1,1]$ and ordinary times. Fix everything except two successive commands $u,v$, ending at step eight in tail 0 and step seven in tail 1. Include any common tail in the map $Y(u,v)$ to the final reading. This map increases in both arguments.

* Lag has a positive impulse response. The linear Exchange system has positive off-diagonal entries and a positive input to the actuator. Adding a sufficiently large multiple of the identity makes the system matrix nonnegative. Expanding its exponential as a series then shows that a positive change of drive produces a positive change in each coordinate after positive time.
* In Valve the actuator stays in $[-1,1]$. Its derivative with respect to a constant command solves a scalar linear variational equation with positive forcing $a(1+.8z)$. The response through the sensor is a positive integral, also for the positive quadrature used here. The derivative with respect to the starting actuator is positive as well.
* In Spring the impulse response is a positive multiple of $\exp(-ab t)\sin(a\sqrt{1-b^2}t)$. It stays positive through the largest affected duration, $3(.325)=.975<\pi/2.8$.

At a fixed reading $y=Y(u,v)$ find the interval $[l,r]$ of feasible $u$ by solving $Y(l,1)=y$ and $Y(r,-1)=y$, clamping the inverse to $[-1,1]$. Reflect to $u'=l+r-u$ and solve $Y(u',v')=y$. Use 53 bisections. Check the two readings agree within $10^{-12}$ and copy their mean into both final observations. The queries must be bit-for-bit identical. Compute everything in double precision, including inference with the original trained weights.

Reflection in $(u,y)$ has unit absolute Jacobian. Let $J$ and $J'$ be the positive partial derivatives of $Y$ with respect to the final varied command, at the two histories. Conditional on the observed level, density in $u$ is proportional to $1/J$. Given the unordered pair, the weights for the original and reflected history are therefore

$$
w = \frac{J'}{J+J'}, \qquad 1-w=\frac{J}{J+J'} .
$$

To see why this preserves the marginal law, the reflection $T$ is an involution in the original command coordinates with absolute Jacobian $J/J'$. In the integral of $w(x) f(x)+(1-w(x)) f(Tx)$, change variables to $Tx$ in the second term. Its new weight is $w(x)J/J'=1-w(x)$. Thus the integral equals that of $f(x)$ under the original uniform law. This is a population identity for continuous commands. Numerically use complex-step derivatives of the simulator at step $10^{-18}$. The three linear laws give equal weights. The construction preserves the distribution of a *history*. The corrective actions and the dependence within a pair are deliberate changes.

## Information limits and a memory intervention

A predictor without distinguishing history must give the same answer to each member of a pair. For a given action the true endpoints are $Y_0,Y_1$. The best common forecast is their weighted mean. The lower bound on mean squared error is

$$
 B^2 = \mathbb E[w(1-w)(Y_0-Y_1)^2] .
$$

Average over problems and both actions before taking a square root. For errors $e_i=P_i-Y_i$, the same decomposition gives

$$
 \mathrm{MSE}=\mathbb E[(w e_0+(1-w)e_1)^2] + \mathbb E[w(1-w)(e_0-e_1)^2].
$$

Report square roots of the common and contrast terms separately divided by $B$, as well as total RMSE, $B$ and their ratio. Any predictor ignoring history has contrast ratio one. A ratio below one for the total beats the optimal common answer even if that answer knows the pair. For decisions, let $L_{ij}$ be regret for history $i$ and action $j$. The lowest blind expected loss is the mean over pairs of $\min_j (w L_{0j}+(1-w)L_{1j})$. Use the corresponding expression with a binary loss for the error rate. These are exact lower bounds on this paired evaluation. They do not establish a universal threshold for other observations.

In both Transformer blocks, transplant the **incoming feedforward memory** from the other history at the query. At each feedforward sublayer exchange just the two normalized query inputs, apply the original sublayer, then exchange just the two query outputs back. The preceding outputs are unchanged by causality. Every duration is identical across histories. This implements the current computation using the partner's incoming state. In block two the query already reflects the first block intervention. Keep each block's cached attention history with the original case. Test against directly passing a partner's GRU state and explicitly joining a partner prefix to a two-stage query. The positionwise SwiGLU control must be unchanged exactly. No weight changes.

Let $D=P_0-P_1$, and $S$ be the corresponding difference with transplanted memory. Attribute $(D-S)/2$ to the incoming recurrence and $(D+S)/2$ to the rest of the history reaching the query through attention. These are symmetric two-factor contrasts of the four history combinations. Project each onto the true difference $\Delta$ using $\mathbb E[w(1-w)\Delta\,\cdot\,]/B^2$. Report both signed coefficients and their sum, the slope of the forecast contrast. Coefficients need not lie in $[0,1]$. Attention can read prior recurrent outputs and recurrent state can encode past attention. Mixing histories can create implausible internal combinations. This intervention tests dependence at the query, with no claim about statistical independence of the two memories.

## Comparisons before probing weights

Use the same learned linear and quadratic filters and fitted second-order equation as on the original hidden systems. The latter was selected over the first-order equation on every hidden fit. Apply these fixed coefficients to the nine commands from rest. As simple action controls, Trend raises the setting if the last reading fell, and Last raises it if the last command is below the current reading. Otherwise they lower it. The two action rules have no forecast metric. The Last rule worked well on design data with tail 0 and motivated the common final command in tail 1.

For each of four systems and each tail, test each Transformer at each duration against the blind limits on total ratio, contrast ratio, regret and error rate. Compare normal and swapped total ratio, and the incoming recurrence coefficient against the attention coefficient. A positive last contrast means a larger signed projection through the recurrence. This gives $8\cdot2\cdot18\cdot6=1728$ tests.

Compare feedback and two-stage in both blocks to SwiGLU, GRU, power GRU, affine, fixed-clock feedback, low rank and the three fitted numerical references. Also compare feedback with two-stage, and two-stage with its fixed-clock and no-carry variants. For these 21 pairs test RMSE, total ratio, common and contrast ratios, regret and wrong action rate at ordinary and longer durations and on the change. Add both grafts against the two action controls on both decision metrics on the same three comparisons. In total $1728+8\cdot3(21\cdot6+4\cdot2)=4944$ tests form one Holm family. Require all 32 draws qualified, adjusted two-sided sign probability at most .05 (omit ties), strict majority in the direction of the mean and unadjusted paired 95% Student interval on that side of zero. Require at least 10% of the absolute worse mean and .001 for raw RMSE, .05 for ratios, .0005 for raw regret or .02 for error fraction. For the coefficient comparison require .1 absolute difference alone in addition to the statistical criteria.

The primary question is whether the timed feedback Transformer at tail 0 beats both blind RMSE and regret on long commands on Lag, Valve and Exchange. Require all six to claim the full capability. Independently require smaller long RMSE and smaller increase from ordinary versus SwiGLU for an extrapolation advantage on a system. Require corresponding tests on both decision metrics for a general decision advantage. Check whether the benefit survives sharing the final drive and comparison with the numerical references. Attribute a preferential role to the incoming recurrent state only if its signed coefficient is larger than attention's and swapping it worsens normalized RMSE. Do not infer necessity of liquid feedback without comparisons to ordinary and timed GRUs, affine and low-rank controls.

## Records and resources

Run the two [source](../configs/schedule_confirm_a.json) [cohorts](../configs/schedule_confirm_b.json) with CUDA hidden in their original environment. Verify checkpoints, source archive, configuration and trial hashes. Use up to 40 minutes on one low-priority ML2 CPU thread per pass, twice per cohort, sequentially. Cap scratch at 3 GiB and compressed storage at 2 GiB. Keep every input, prediction, swap, timing and score. Recompute the numerical references twice locally on one CPU thread, at most 20 minutes per pass and 2 GiB. Require exact agreement and matching blind limits. Do not inspect trained comparisons until both cohorts and controls are complete.

~~~sh
python -m scripts.history_transfer sweeps/schedule_confirm_a sweeps/history_a --record
python -m scripts.history_transfer sweeps/schedule_confirm_a sweeps/history_a
python -m scripts.history_transfer sweeps/schedule_confirm_b sweeps/history_b --record
python -m scripts.history_transfer sweeps/schedule_confirm_b sweeps/history_b
python -m scripts.history_controls --record
python -m scripts.history_controls
python -m scripts.history_contrasts
~~~

Run the controls and contrasts from the checkout containing the compact receipts and verified private coefficients. The compact contrast script expects history_a_scores.csv, history_a_receipt.json and the matching b files in results/sweeps.
