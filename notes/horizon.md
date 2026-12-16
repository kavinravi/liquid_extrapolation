# Does a decision require the deadline?

16 December 2026 UTC · [Prior test](pause_transfer.md) · [Extract](../scripts/horizon_endpoints.py) · [Integrate](../scripts/horizon_scores.py) · [Tests](../tests/test_horizon.py) · [Compare](../scripts/horizon_contrasts.py)

## Why this distinction matters

The spring model learned to correct its position after a wait. The best direction can be invariant to time. We noticed this after seeing the corrected error rates in the Pause and Splice experiments. The following is a secondary analysis reusing Pause forecasts and the same systems and draws. We checked true actions for the original Hold and Zero goals before writing this analysis. We have not looked at performance for varying targets.

For the [spring equations](../plants/__init__.py) write $w=\sqrt{1-b^2}$ and let $y$ be position, $z$ scaled velocity, and $u$ the setting. Define

$$
 A=e^{-bat}\left[\cos(wat)+\tfrac{b}{w}\sin(wat)\right],\qquad B=e^{-bat}\sin(wat)/w.
$$

The next position is $Ay+Bz+(1-A)u$. On both horizons, $0<wat<\pi$, so $B>0$. Since $A(0)=1$ and $A'=-aB$, we also have $1-A>0$. Suppose the settings are $y\pm.25$ and the goal is $y$. At the midpoint of the two future outcomes the displacement from the target is exactly $Bz$. The optimal action is therefore to lower the setting for positive velocity and raise it for negative velocity. On a tie either works. This proof covers all unclipped Hold questions. It does not assume the model sees velocity.

In the 4,096 histories from eight ordinary commands, Hold changed its true answer between deadlines on 8 cases, all clipped. On the same inputs aiming for Zero with fixed commands ±.5 changed it on 616. A model can do better on Hold at both horizons simply by estimating velocity more accurately. To isolate deadline sensitivity, keep the fixed command alternatives and vary the objective.

## A bound for a policy that cannot use the deadline

Let the target be uniform on [−1,1]. It changes the choice only. The model forecasts the outcomes of both settings before consulting it. Each of two possible deadlines, ordinary and long, occurs with equal probability. A policy can use the full history, both possible durations, the target and even both true pairs of outcomes. What if it has to choose the **same** setting for both durations?

All true responses are increasing across the two settings, a condition checked directly. For deadline $i$, the optimal upper setting is selected exactly when the target exceeds the midpoint $m_i$ of the two outcomes. Write $c$ for clipping to [−1,1]. On one history, the probability the optimal choice changes between deadlines is

$$W=|c(m_1)-c(m_0)|/2.$$

Where the two actions differ, a fixed answer must be wrong once. Where they agree, it can be right both times. Thus the smallest possible average error is $W/2$ and the smallest possible probability of any error in a pair is $W$. Both are attained by using the true short-deadline answer twice. A policy mixed over fixed answers cannot beat them. The bound on any error requires one shared choice. With fresh random coins for each query only the average-error bound is guaranteed. Average each limit over the 128 histories per training draw.

Compute integrals exactly up to floating point. Sort the two true and two predicted clipped midpoints with the two boundary values. On each nonempty interval, weight its midpoint decision by half its width. Respect inverted forecast orders and resolve exact ties by taking the lower setting. Compare this method to direct integration on a fine grid in the tests. In addition to errors on each horizon, their difference, their average, and the probability of missing either, give the probability of any error conditional on a changed optimum and on an unchanged optimum. Take conditional averages within draws, including the full mass of each region.

## Models, controls and decisions

Use the eight frozen Transformers and the same three fitted numerical methods. Include a diagnostic that knows the exact short responses and linearly extrapolates the displacement of each from the current level by the ratio of hold times. Also compare each Transformer to a version that uses its short predictions that way. Ordinary inputs and long inputs have the same duration quantile. The short time for this calculation is a deterministic function of the long one. Only the diagnostic receives the true short outcomes. For the numerical controls, forecasts are identical under a split of the last command because only settings and times are used.

Test all four hidden systems after eight ordinary commands, eight long ones, and eight long ones with the most recent split at a predicted midpoint. Use all 32 paired training draws and require every neural measurement used here to have passed its original ordinary check. **Main question.** After ordinary observations, can the timed feedback Transformer on Spring beat both deadline-blind limits? Apply the same test to every method and condition. For an advantage over SwiGLU also require lower long error and a smaller increase from ordinary. For a specific sublayer effect require both comparisons to timed GRU and to timed affine, and report physical controls. For value beyond extrapolating a short response require both long and paired errors to improve on scaling the model's own short forecast.

For each of 20 methods test both bounds. For the 66 pairs among the first 12 methods, and the eight pairs with their scaled controls, compare all seven measurements. Correct $4\cdot3\cdot(20\cdot2+74\cdot7)=6696$ tests together with Holm at .05. Use two-sided sign probabilities without ties, a majority of all draws, and a two-sided unadjusted 95% paired Student interval with the same sign. Require at least .002 absolute change and at least 10% of the absolute higher mean. Do not pool the simulated histories as independent replications.

## Replay

Use a single CPU thread with GPUs hidden and no new fits. The ML2 extraction checks every original raw array file against its Pause receipt and runs twice at low priority, at most five minutes per cohort and pass. Keep the compact endpoints in private storage. Check the study, extraction code and original receipt hashes locally. Reproduce the previous Zero decisions before computing new ones. Limit new files to 250 MiB and local processing to ten minutes per pass. Rebuild comparisons from the compact scores.

~~~sh
python -m scripts.horizon_endpoints sweeps/pause_a horizon_a.npz
python -m scripts.horizon_endpoints sweeps/pause_b horizon_b.npz
# After verifying and placing the two endpoint files under results/sweeps/private
python -m scripts.horizon_scores
python -m scripts.horizon_contrasts
~~~
