# Can a model anticipate a reversal it has never observed?

16 December 2026 UTC · [Two-channel construction](crossover_transfer.md) · [Generator and models](../early/__init__.py) · [Linear limit and controls](../scripts/early_controls.py) · [Tests](../tests/test_early.py) · [Analysis](../scripts/early_contrasts.py)

A device has two input channels. Which one produces more response if held until a deadline? Sometimes the faster input saturates at a lower level. We want to predict the resulting change of preference before it happens. Every training trajectory ends at .40 or earlier. The earliest possible change of preference in any example is at .43. Supervise only early levels and backward differences. Include neither a decision loss nor any late observation in fitting or validation.

This follows a [frozen transfer test](crossover_transfer.md) whose neural results are still unknown. Here the distribution of the two-channel experiment is part of training. We ask whether extrapolating beyond every training time can give access to an action pattern absent from training. The experiments have different information budgets.

## Why this test

For fixed commands the [calibrated Ridge Transformer](context_basis.md) makes a prediction linear in all readings. The attention and its feedforward sublayer can be arbitrarily expressive. The final contrast of two forecasts still acts like a fixed linear classifier on this particular two-reading task. This suggests testing a different use of neural computation. Let the network see the readings directly.

**Design exploration.** On one independent development draw (4,096 parameter triples, seed 959201 in the earlier crossover generator), a one-degree grid of linear decisions gave a minimum of about 26.34% expected errors on the long question. A binned calculation with the known distribution gave about 22.3% for a nonlinear classification rule. Estimating the mean long response and taking its sign gave about 28.6%. Extending the conditional mean at .40 by its slope from .375 to .40 gave about 23.4%. Those are approximate design calculations using privileged information. We chose the projection, measurement range and practical difference with that information. This draw and the earlier test draws are excluded. No result here makes the design itself blind to late outcomes. The training information for the new predictors is the quantity under test.

## What the learner sees

Use the physical channels, gains, four equally frequent laws and two orders in the [crossover specification](crossover_transfer.md#a-matched-first-response). Reverse the wiring with probability 1/2. Write $D(t)$ for the true difference between the channel step responses under that wiring. Apply one differential pulse of length .2. Make only two observations, at .20 and .40. These are $D(.20)$ and $D(.40)-D(.20)$ with independent normal noise of standard deviation .005. Reset the device. The prediction concerns the difference between two possible actions from rest, one unit on one channel alone, or one unit on the other. Neither a channel label nor an order label is given. The device is simulated throughout.

Use two tokens, each with its corresponding noisy observation, a flag (0 then 1) and the length of its part of the **query** (first .20, then $T-.20$). Calibration times are fixed. The device has already been reset when this query starts. The model uses only the first observation to make an auxiliary prediction at .20. At the final token both calibration observations are available. Supervise both tokens at their respective cumulative times $t$ with

$$
 D(t),\qquad V(t)=.10\,\frac{D(t)-D(t-.025)}{.025}.
$$

Multiply both the readings and the targets by 20 before using ordinary mean squared training loss. Undo this scaling for reporting. A negative derivative during training is possible. A reversal of the sign of a nonzero level is impossible. Training chooses $T$ uniformly from (.25, .30, .35, .375, .40, .40, .40, .40) with duplicates as weights, independently of the device. This is a supervised simulation problem. Access to clean early response slopes is a substantive assumption.

For each fitted network, compare two rules for longer questions.

* **Direct** supplies the requested duration $T$ to the network and uses its level estimate.
* **Projected** evaluates the same network at .40 and returns $\widehat D(.40)+(T-.40)\widehat V(.40)/.10$. This explicitly imposes a constant continuation of the last estimated slope. It uses one call even for an unfamiliar deadline. The network itself sees a familiar timestamp in this rule.

Forecast at .30 (Short), .40 (ID), .80 (Long) and 1.6 (Far). Negative forecast means choose channel two. Count tied decisions as independent fair choices. Measure level RMSE, decision error and mean absolute output lost against the better decision. Compare the signs on Short and Long to predict if the preferred channel changes. Record error on this prediction, error on at least one of the two actions, and the latter separately for the switching and stable devices.

## Limits and alternatives

For the balanced orders, the first observation alone cannot give less than .5 Long error. Even two readings cannot beat .5 on Transport because the first response is delayed. More generally any observation-independent policy faces a .5 error floor at each deadline by the wiring symmetry. A policy committed to one action for both deadlines must make at least one mistake on a switching device.

**Exact empirical linear limit.** Consider any rule using the sign of $w_1 x_1+w_2 x_2$ on the two measurements for a specified deadline. Allow the weights to be chosen after seeing *every* test label. Put $(a,b)=\mathrm{sign}(D(T))(x_1,x_2)$ per test row. Except for vertical and zero directions, the signed score has the sign of either $a+ub$ or its negative. Sweep $u$ from negative to positive infinity. The loss changes at $-a/b$ by $-\mathrm{sign}(b)$ when $b\ne0$. Group identical cuts exactly as rational numbers of the stored floating point values. Tied loss is the average of the adjacent losses, including across the vertical direction. A zero row always costs half. Minimize over the intervals and both orientations. This gives the actual minimum fraction of mistakes for the finite inputs offered. No probability approximation or angular discretization is needed.

The bound covers all these homogeneous linear rules, including the command-only Ridge approach for this experiment. A score with a free intercept or a measurement-dependent feature map is outside the class. For the original frozen test, error is integrated over a noise distribution. Do not directly compare that value with this empirical minimum on other draws.

Include four controls. **Sum** estimates the .40 level by the sum of the two measurements and holds it. **Slope** uses the latest increment divided by .20 to extrapolate that sum. Both linearly interpolate the earlier question. **Least squares** fits the two supervised targets at .30 and .40 separately to the measurements without an intercept. **Neighbors** estimates each from the 64 closest training pairs at that deadline in Euclidean distance. Include the paired sign-reflected copies in these fits. Both fitted controls use the projected rule for extrapolation. No reference fits a long outcome except the explicit decision limit.

## Generalization and criteria

For every draw test 512 independent triples of rates and crossover times, crossed with law, order and wiring. Share noise, nuisance parameters and calibration observations wherever appropriate. Require exact matching of the first observation across orders (both observations on Transport). Evaluate three additional conditions. Multiply all measurements, their noise and the true output by .5 or 2 on the same problems. A homogeneous sign rule cannot change its choice. In a separate population, use disjoint slow rates [.8,1.1], fast rates [4.6,5.4] and crossover times [.57,.67], with gains recalculated as before. Recompute the attainable linear minimum on that population. Training and evaluation seed namespaces are 959203, 959204 and 959205.

Use all sixteen networks, Transformer with SwiGLU, GRU, CfC, liquid feedback, affine, fixed-clock feedback or delta in the final feedforward slot, plus an MLP given the previous observation directly. Cross these with enforced odd symmetry present or absent. The odd output is half the difference of predictions with the two observation signs as given and reversed, holding times and flags fixed. This doubles network work within one batched call and forces the two wiring orientations to be treated symmetrically.

* Primary test the odd feedback Transformer with projection. Require beating .5 on Short and Long decision error, on error predicting a switch, and on the chance of at least one mistake across the two deadlines separately on both switching and stable devices. Also require Long error below the exact empirical linear minimum. Apply each test to each alternative. Confirm robustness on shifted rates or rescalings only if their own linear comparisons pass. A change only in the aggregate, with no ability to choose correctly on both kinds of devices, is insufficient.
* A claim specific to feedback also requires wins over odd SwiGLU, odd timed GRU, odd affine and the odd MLP on Long and Long minus Short. Beating a practical nonneural competitor requires the same pair of wins against Neighbors. Assess the direct rule separately. A win only with projection is evidence for the combined rule. A correct classification need not yield a good level estimate.

Use one family of 3,832 comparisons. All 190 pairs on 14 measures, all 120 neural pairs on six additional direct measures, 13 individual checks per method and twelve more per neural method. The [analysis script](../scripts/early_contrasts.py) lists each measure, including scale sensitivity. Require all contributing fits and controls to have final-token ID level RMSE below half the RMS true level. Use two-sided exact sign tests over the 32 paired draws ignoring exact ties, assigning one for all ties or any failure of qualification. Require Holm probability at most .05, a strict majority of all draws, an unadjusted paired 95% Student interval for the mean strictly on that same side, and at least .01 change against the linear bound or .02 on all other error rates or changes. For RMSE and output lost require .001 and 10% of the larger mean. Apply the same criteria to negative outcomes. Report the full grid.

## Fixed resources

Use width 32, batch 64 and 1,024 AdamW steps with 64 warmup steps. Each training bank contains 65,536 examples. Choose the common rate .001 or .003 by lower mean joint RMSE of the level and the scaled finite difference over Short and ID on four development draws, breaking ties to .001. Retain all models. Use 4,096 validation cases and 8,192 test cases per condition. The seeds are the first balanced consecutive blocks of four starting at or above 128001, then sixteen at or above 128101 and 128601. Combine the two test groups before examining scores.

Use only available ML2 RTX PRO 6000 boards. Cap each group of 64 calibration fits at 15 minutes per worker plus ten for replay. Cap each group of 256 test fits at 40 minutes plus 15 for replay. Stop on contention. Retain configuration, source and input digests, models, every update, predictions, timing and board logs and all four replay reports. Allow 20 GiB scratch and 15 GiB compressed total. Require exact replay. Compute and verify the fixed controls twice on one CPU thread with no GPU, within 30 minutes and 3 GiB. Preserve each forecast. Run the sign tests only after exact agreement.
