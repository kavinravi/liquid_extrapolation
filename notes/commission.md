# Can one forecaster choose a command order for an unfamiliar device?

16 December 2026 UTC · [Generator and scores](../commission/__init__.py) · [Checks](../tests/test_commission.py) · [Low rate](../configs/commission_dev_low.json) · [High rate](../configs/commission_dev_high.json) · [Interval weighting](interval_attention.md)

A technician can obtain a short record when a device is commissioned. After it returns to rest, the device must process three commands. Their order is flexible. Can the technician use that one record to get closer to a required final reading? The forecaster gets no new observations while the commands run. Every prediction is for a simulated system. This is an open-loop choice.

The earlier [ordering study](schedule_confirmation.md) refits a model for each physical system. The [calibration study](context_basis.md) shares weights within a family. Here one model trains across four families, receives no family identifier and must select actions on three kinds of device absent from training. This protocol is fixed before fitting any of the interval attention models or the new shared models. A separate generator check on draw 312313 evaluated the exact targets, the blind limit and the cost of swapped targets. That draw is excluded from all inference.

## What the learner sees

Each of 65,536 training examples has twelve calibration commands with noisy end readings, then twelve new commands from rest with targets at each endpoint, as in the [paired identification test](context_pilot.md). Train equally often on Exchange, Valve, Lag and Direct. Mix the examples randomly. Draw rates, commands and orientations afresh for every example. Train only on random queries of duration .175 to .325. The loss is mean squared forecast error. No model gets action labels, a reward or a goal during training.

Use the same command and binary setting distribution and calibration noise of standard deviation .005 at test time. For every system generate two versions whose mode labels have opposite physical meanings. Flip the orientation in calibration and in the query. Share the true rates, command sequences, durations and noise draws across each pair. Only the twelve measured calibration readings distinguish the two possible devices. Randomize which orientation comes first. Do not provide the sample index. All six candidate orders use the same initial state and history.

### Unseen systems

* **Chain** has three successive first-order stages. In a hold each has the same rate $(a+1)(.65+.7|m-s|)$, where $m$ is the setting and $s$ is the hidden orientation. The first stage follows the command and the others follow their predecessor. Read the third. Use the [exact three-stage update](../chains/__init__.py).
* **Delay** measures the Direct actuator at physical time $t-L$. Use zero for nonpositive times. The fixed transport delay $L=.12+(b-1.1)/12$ is uniform on [.12,.27]. Integrate each past command only until the delayed endpoint, even when that endpoint is inside another command. This law is different from adding another relaxation.
* **Difference** measures half the difference between a Valve and a Lag system with independently drawn rates, orientations and calibration noise. The two receive the same commands. Flip both bits for the twin. The sensor reports only the combined measurement. At test time neither the constituent histories nor the reporting rule are provided.

Use independent uniform $a$ in [1.3,3.2] and $b$ in [1.1,2.9] throughout. Test all seven systems on the same underlying random draws where possible. The seven conditions are dependent.

### A choice the model has never seen

After calibration, start again at rest. Order the three levels $-A,0,+A$ in one of six ways. Draw $A$ uniformly from [.55,1]. The setting at the three consecutive positions alternates 010 or 101 with equal probability, independent of the order. Use all five goals $g\in\{-.25,-.125,0,.125,.25\}$, fixed independently of the device, actions and readings. Predict each endpoint and choose the order whose predicted final reading is closest to $g$. Ties go to the first lexicographic order. This selection never sees a true query reading.

All three positions have the same duration. Draw a common quantile for Short [.175,.325], Longer [.56,.64] and Extreme [1.12,1.28]. Round Longer to multiples of $2^{-20}$ for exactly representable eighths and double it for Extreme. Split Longer in half for Equal or into one eighth and seven eighths in random order for Uneven. Match the split across candidate orders at a given position. Score only the three original endpoints. Verify numerical agreement before assigning a common target on split paths. A calibration path is never subdivided.

The ID check uses twelve ordinary independent random query commands per device. Short already changes the order structure and sequence length. Longer minus Short isolates the additional change in duration for the same action problem.

## An exact limit for a planner that ignores calibration

For orientation $i$, action $j$ and goal $g$, let $c_{ij}=|y_{ij}-g|$, using the final reading. Define

$$
 L_{ij}=\frac{c_{ij}-\min_k c_{ik}}{\max_k y_{ik}-\min_k y_{ik}}.
$$

For zero span let every loss be zero and report the tie. This is excess absolute error divided by the attainable span. Zero is always achievable by a fully informed planner, even if the requested value is physically out of reach. Record absolute error, the irreducible absolute distance and the span as well.

Without the calibration readings the same action must be selected in both versions of each problem. Even an oracle given both outcome tables without the identity of the true version has expected loss at least

$$
 B(g)=\min_j (L_{0j}+L_{1j})/2.
$$

Randomization cannot help because averaging over actions gives a convex combination of their paired costs. Average this bound over goals and pairs. For failure outside a tolerance replace $L$ by $\mathbf 1[L>.05]$ **before** minimizing. The best blind action may differ between these losses. The forecast RMSE floor is the RMS half difference of paired ground truth trajectories. A result below a bound certifies useful information from the calibration on this distribution. It cannot establish a specific internal inference algorithm.

Measure the cost of giving the wrong calibration by swapping predicted decisions within pairs. Record how often the selected order changes, exact misses with ties allowed, and expected loss under a uniform choice. For each set of six outcomes also remove its mean and report the RMS observed spread, predicted spread and error in this centered response. This distinguishes a bad forecast of the common level from a bad forecast of the effect of changing the order.

## Methods and validation

Compare all 32 configurations from the two validation files. They include direct prompting, a prompt with the readings removed, the original residual trunk with alternative [basis models](context_basis.md), standalone recurrence, a nonlinear selector and [time-aware attention with and without recurrence](interval_attention.md). Use 48 channels in both Transformer blocks, batch 32, 2,048 AdamW updates with 128 warmup steps. The query head and solver stay fixed within each Ridge comparison. Only two optimizer settings differ. Train each model at .001 and .003 on four validation draws 113005–113008. Each gets 256 ID examples per training family and no order queries. Choose one rate for all neural models by the lowest geometric mean of ID RMSE over all models and draws, with ties to .001. Report every validation result. No change to participants is allowed after selection.

Test on 115019–115034 and 115067–115082, the first two disjoint contiguous blocks of sixteen starting at or above 115001 with equal worker counts. Use the same new training examples and device draws for every method on a given seed. Use 128 evaluation examples per family, giving 64 independent pairs, six actions and five requests per pair and grid. The **32 paired training draws** are the experimental units. Combine both cohorts before reading comparisons. Require exact replay and ID RMSE below half the RMS target on every contributing draw. Retain the results of all failed gates for inspection.

Four physical controls see the same histories and commands. **Dictionary** selects the closest of [180 fixed responses](context_controls.md) by calibration error. **Filters** uses those responses with the [Ridge solver](context_basis.md). **Prior** averages the predictions of all $4\cdot98=392$ models from the four training families' midpoint quadratures with equal prior weight and Gaussian likelihood at .005. **Pool** uses those 392 responses as Ridge features. Both latter controls know the training laws. None receives the test family, mode orientation, reporting rule or true parameters. No reference uses the test pair relation in its prediction. The paired lower bound is a separate oracle.

## Decisions

The primary hypothesis is that the Ridge two-stage Transformer with recurrence in both blocks beats the blind regret bound at Longer on the three familiar delayed sensors together and the three unseen systems together. A claim of transfer to a particular unseen system requires its own bound result. A benefit from the graft also requires beating Ridge SwiGLU on Longer regret and on its increase over Short. A claim of an advantage over time-aware attention or other methods requires the corresponding two comparisons against those methods. Check the equivalent forecasting results and tolerance failure independently. Treat Direct as a separate diagnostic. A win by GRU, time-aware attention alone or the physical controls narrows the interpretation. A specific claim about state feedback needs the comparison with a matching affine or frozen control. Two-stage dynamics alone do not establish this.

Use nine panels. Each of seven laws stands alone. The familiar delayed panel averages Exchange, Valve and Lag. The unseen panel averages Chain, Delay and Difference. Average errors and bounds **within each draw** with equal weight per law. Compare all 36 methods in unordered pairs on Short RMSE, Longer RMSE, Longer minus Short RMSE, centered Longer contrast error, Short regret, Longer regret, Longer minus Short regret, Longer tolerance failure, Extreme regret, Equal regret and Uneven regret. For each method compare to the matching blind bound on all five regret measurements, Longer RMSE and Longer tolerance failure, and to the wrong calibration on Longer regret. Add every pair on the single mixed ID check. This gives $9(630\cdot11+36\cdot8)+630=65,592$ comparisons.

Use one Holm correction at .05 over two-sided exact sign probabilities ignoring ties, assigning one for all ties or any ordinary gate failure. Require a strict majority of all draws and an unadjusted two-sided paired 95% Student interval for the mean on the same side of zero. Require an absolute change at least .002 for forecast errors, .005 for regrets and .02 for failure fractions, and at least 10% of the absolute mean of the worse method. Apply the same criteria to reverse results. Do not drop large errors or inconvenient controls.

## Relation to other work and resources

The problem builds on [class-level system identification](context_prior.md) and [Rufolo et al., 2026 preprint](https://arxiv.org/abs/2610.13411). [Won, 2026 preprint](https://arxiv.org/pdf/2610.08118#page=2) tests the response to alternative future inputs and shows why a matched classical model is important. [Smith et al., 2026 preprint](https://arxiv.org/abs/2611.07291) investigate control under unknown dynamics using context. Here supervised forecasts are passed to a fixed decision rule, with an explicit lower bound for the information removed. There is no interaction with the device during the decision and no reinforcement learning.

Run on available ML2 RTX PRO 6000s only. Limit each validation group of 128 fits to 40 minutes plus 15 minutes replay per worker. Limit each main group of 512 fits to 110 minutes plus 35 minutes replay. Allow 50 GiB scratch and 32 GiB compressed in total. Stop for contention. Preserve source and data hashes, inputs, per-update numbers, predictions, weights, latency, errors, study receipts and every attempt. Compute the references twice using one low-priority CPU thread with GPUs disabled, at most 60 minutes per cohort and 5 GiB of private records.
