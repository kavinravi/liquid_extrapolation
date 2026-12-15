# Replicating the intervention on measurement timing

15 December 2026 UTC. [Pilot](innovation_pilot.md) development scores visible. On Turn, late Feedback gave .0606 terminal RMSE on Weak, early Feedback .3697, late Linear .1176 and late Disk .1123. On Still the two late models Feedback and Linear were much closer with .0280 and .0230. The earlier [replication](evidence_replication.md) of direct replacement versus a supplied scalar head is still in progress. Use fresh banks.

Keep the [pilot design](innovation_pilot.md), 24 original arms and all four systems. Add four further tests of the scaling in late Feedback. Here $h_0=1/16$. Replace $\sqrt h X$ with
$$
 \sqrt{h_0}(h/h_0)^p X.
$$
Use fixed $p=0$ and $p=1$. Also fit a global power from each start $p_0\in\{0,1\}$ using $p=.5+\tanh(8w+\operatorname{atanh}(p_0-.5))$, with $w$ initially zero. Keep duration available to the trunk in every case. Any such power can be confounded with time-dependent gains. The value of the fitted parameter alone need not identify the effective scale. At $h=h_0$ these architectures have identical responses and the gradient in $w$ vanishes. The training distribution covers [.04,.085].

Draw [16 seeds](../configs/innovation_replication.json) from NumPy default_rng(1591601) uniformly without replacement from 24000 through 24999. Every seed supplies new training and evaluation histories. Use 768 updates of 32 sequences of length 16 for each of 1,792 fits. Score 128 histories per split excluding the paired reflection from the count of independent histories. Archive and replay all outputs, verify the original data and recompute the pure-noise intervention. Save the learned exponents. Use two low-priority, single-thread CPU workers with GPUs hidden and 28 and 36 system–seed combinations determined by the harness. Allow 88 minutes per worker for training, a further 45 minutes for replay, one hour for diagnostics and 16 GiB of private storage. Keep any incomplete records and failures distinct.

## Planned comparisons

Use terminal RMSE to the optimal posterior on Weak with Mild as the direction guard. Within each system compare the following 46 directed pairs.

* Late Feedback against every other late arm, including the three polygons and excluding the four scaling variants (12).
* Each of the ten implementations available in both places, late against early (10).
* Late Disk against late Linear, late Bounded and the three polygons. Late Linear against late Bounded. Polygon 128 against 32 and 32 against 8 (8).
* Early Disk against each other early replacement (9).
* The SwiGLU controller with a scalar feedback head against late Feedback (1).
* Late Feedback with supplied exponent against the four alternative scalings. Each learned power against its fixed initialization (6).

For each pair examine both benefit on Weak and benefit on Weak **minus** benefit on ID, using terminal errors throughout. Benefit is control RMSE minus candidate RMSE within seed. Use a single Holm adjustment over $4\times46\times2=368$ tests. Require all 16 pairs complete and passing the full ID criterion on the first attempt, including both models. Give the two tests of an ineligible comparison probability one for adjustment. Report two-sided paired sign-randomization probabilities over all sign patterns under a symmetric null and marginal paired 95% Student intervals.

Count a Weak win if eligible, adjusted probability below .05, lower confidence endpoint above zero, mean benefit at least .01 and 10% of the control mean, and mean benefit on Mild nonnegative. Count it as a **larger advantage on Weak** if also the paired difference of benefits has adjusted probability below .05, lower endpoint above zero and mean at least .01. Report all comparisons with Long, Uneven, Coarse and realized sign losses as secondary outcomes. The second criterion distinguishes a transfer-specific increase in the absolute advantage from a comparable benefit in training-range predictions. It does not measure the cause of that increase.
