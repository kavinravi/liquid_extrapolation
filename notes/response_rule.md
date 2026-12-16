# Choosing a feedforward sublayer before fitting either network

16 December 2026 UTC. [First delayed-sensor experiment](plant_pilot.md) · [Four-seed intervention](command_memory.md) · [New generator](../chains/__init__.py) · [Predictor](../scripts/response_rule.py)

## Why the second command?

For an instrument sampled while successive independent commands are applied, fit a short linear filter to the training readings. If an input tends to affect the *next* reading more than the one immediately following the input, a forecast based only on the current reading may miss a substantial response still in motion. An internal state that updates on the physical clock may help. Oscillatory or opposing delayed responses could instead favor a different form of memory.

The mechanism is visible in a special case. In [Lag with $a=2b$](command_memory.md) write $p=\exp(-b\,t)$ and $w=d y+(1-d)z$. A hold of duration $t$ gives

$$
 w^+ = u+p(w-u)+(2d-1)p(1-p)(z-u).
$$

The immediate coefficient of a new command is $(1-p)(1-(2d-1)p)$. At $d=1$ it is quadratic in short time. Below one it has a first-order component. At $d=.5$ the hidden actuator drops out. Under full reset at each switch the immediate command coefficient is unchanged but $z=w$ at the start of each hold.

For the pure sensor $d=1$, issue a unit command from rest followed by zero for an equal time. The first reading is $h_0=(1-p)^2$ and the actuator reaches $1-p^2$. Let $q$ denote the fraction of the gap between actuator and sensor retained at the switch. Then the second reading is

$$
h_1 = p h_0 + p(1-p)\left[h_0 + q(1-p^2-h_0)\right],
\qquad \frac{h_1}{h_0}=2p-p^2+2qp^2 .
$$

For independent continuously distributed commands, switches occur almost surely. At equal intervals these two impulse coefficients are also the first two command effects. The ratio is $2p+p^2$ under continued dynamics, $2p$ under half reset and $2p-p^2$ under full reset. The first exceeds one for $p>\sqrt{2}-1$, and exceeds 1.25 for $p>1/2$. The last never reaches one for $0<p<1$. For example, $p=.5$ gives 1.25, 1 and .75 respectively. Irregular intervals, nonlinear cases and finite data motivate measuring the ratio directly. No knowledge of $a,b,d$ goes to the rule.

**Correction, 16 December at 08:36 UTC.** The [registered copy](../results/sweeps/response_rule.md.txt) subtracted an extra one in the continuous-state ratio and consequently gave the wrong crossing. A [two-command test](../tests/test_chains.py) checks the corrected identity against all three simulator settings. The code estimates the coefficients from training data directly. The selector, thresholds, predictions, analysis and both staged training studies are unchanged. The archived version remains the source used for the registered study hashes and exact replay.

## Fixed rule

Take the first 2,048 independent **training** paths, 24 commands each, from the ordinary one-step supervision data. Each path has one measured output and starts at rest. The current command is the scalar immediately after the measured state in the feature vector. Ignore command mode and duration in this diagnostic. Center both commands and outputs at each position across paths. Use least squares without a penalty to predict each end-of-interval reading from the current command and the previous fifteen commands, padding missing earlier commands by zeros. Use all 49,152 rows. Call the fitted coefficients $h_0,\ldots,h_{15}$, current first.

Choose **feedback** (liquid) if all of the following hold. Choose **SwiGLU** otherwise.

* $h_0>0$.
* $h_1>1.25h_0$.
* $\min_i h_i \ge -.10 \max_i h_i$.

The thresholds are heuristic and deliberately use the three pilots. In those pilots the ratio exceeded 1.5 on the fully delayed relaxing systems and was below 1.04 for the direct, reset and less delayed readings. Spring had a negative tail. No pilot contrast counts as confirmation. Reject a singular design. Save all coefficients, the training slice hash, choices and held-out study identities **before** looking at any of their new fit results. There is no response-driven change to the chosen models. Success would justify testing the rule on unfamiliar types of systems with independent, randomly excited commands.

## Two prospective tests

1. **Schedule.** Use the six scalar-input-and-output observation designs of the [locked confirmation](schedule_confirmation.md), excluding the four cases with two measured state coordinates. Exchange also gets its known command mode. Evaluate the six predictions per draw from the unmodified studies on 32 draws. This is a separate diagnostic fixed before either study trained. It cannot alter those original decisions.
2. **Chain.** Test 18 measurement conditions with eight choices of feedforward sublayer, the same reference Transformer and optimizer settings, 768 updates, identical histories within draws and the original [controlled evaluation grids](plant_pilot.md). Use new draws 96985–97000 and 106189–106204. They are the first two disjoint blocks of sixteen starting at or above 90001 with the task and seed assignments exactly balanced across four GPUs.

For each of Lag and Valve, repeat Keep at 75% and 100% sensor and full reset at 100%. Add 85% and 95% readings with continuous evolution. In Half, observe the delayed coordinate only. At each actual change of command replace the actuator by the midpoint of its value and the observed reading. The [same law and rate distribution](command_memory.md) applies to all six, including the dependence $a=2b$.

The remaining six conditions use a **new law**. Draw $k$ uniformly on $[2,4]$. Set $\dot x=k(u-x)$, $\dot y=k(x-y)$ and $\dot z=k(y-z)$ with all initial coordinates zero. Integrate the repeated pole analytically. Observe a scalar selected from $x$, $y$, $z$, $(x+z)/2$, $y-z$ or $y$ with all three states set to $y$ at actual switches. The difference measurement has zero steady response to a constant input. The extra lag and the sign reversal stress different parts of the rule. No reset changes anything at an artificial subdivision of a hold.

## Decision criteria

The primary unit is a fresh training draw. Aggregate tasks **within** each draw before computing uncertainty. Report four panels (all six Schedule designs, all eighteen Chain designs, the twelve Lag and Valve designs alone, and the six new three-stage designs alone). Preserve every task, including large errors. Check the forecast rule against each of the eight fixed choices (SwiGLU, GRU, power GRU, affine, liquid, fixed-clock liquid, low-rank and two-stage in both blocks), the better of SwiGLU and liquid by final training batch loss, the better of those two by ordinary rollout RMSE and the lowest ordinary rollout RMSE of all eight. Resolve ties in this list order. The last two controls use the ordinary paired test bank and require training the alternatives. They have more information. Their performances do not train the rule.

Use three summaries over equally weighted tasks, the mean log Longer RMSE, arithmetic mean Longer RMSE and arithmetic mean of Longer minus ID. The first is the main measure because exponentiating gives a geometric mean and a single runaway rollout cannot dominate the comparison as strongly. A recommendation requires the rule to beat both always choosing feedback and always choosing SwiGLU by at least 10% geometrically on **both** full panels. Call the improvement specific to extrapolation only if the arithmetic change from ID also wins. A claim of transfer to a new law requires the corresponding wins on that six-design panel. Compare the other methods and scope any result accordingly. Separately report the confusion matrix against the event that feedback beats SwiGLU on Longer by at least 10% and .001, and on Longer minus ID by .001, per draw and task. These labels describe realized paired fits. Report false positives and negatives with no independence assumption across tasks.

For the 18 Chain conditions compare all unordered pairs of eight methods on ID, Longer, Longer minus ID, Longer divided by the RMS signal, Equal, Uneven and one-step error at Longer with correct prior readings supplied. Compare the feedback advantage over each other method on the first five measurements between Keep 100 and each of the other five conditions within each family. For the three-stage family use the second stage as the anchor. A memory effect requires both the Longer and Longer minus ID advantages to be larger on the continuing hidden sensor than after full reset in both Lag and Valve. Report the comparison with each mixture and the intermediate reset regardless.

Apply Holm at .05 across all $4\cdot11\cdot3+18\cdot28\cdot7+15\cdot7\cdot5=4,185$ contrasts. Use two-sided exact sign tests omitting ties on 32 paired draws, unadjusted two-sided paired mean 95% Student intervals and a strict majority of all draws consistent with the mean. Require a strictly signed interval and a corrected probability at most .05. Use probability one for any comparison with any required fit missing the ordinary validation gate. No exclusions. Require geometric reduction at least 10%, arithmetic changes of at least .001 and 10% of the absolute mean of the worse method, or interactions at least .005. For errors divided by signal replace the absolute thresholds by .005 for single-condition comparisons and .01 for interactions. Use the same tests for losses. The original Schedule family of tests remains separate.

## Resources

Use only free RTX PRO 6000 GPUs on ML2. Run the [first](../configs/chain_a.json) and [second](../configs/chain_b.json) groups of 2,304 fits with four workers, at most 125 training minutes and 35 verification minutes each per group. Reserve 38 GiB scratch and 25 GiB compressed. Retain all measurements, per-update losses, inputs, forecasts, weights, failures and attempts. Require exact replay. Stop on contention. Estimate the filters and reproduce their coefficients twice with GPUs disabled, at most 40 minutes on one local CPU thread.
