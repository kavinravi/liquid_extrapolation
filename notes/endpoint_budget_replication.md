# A fixed total of long observations

15 December 2026 UTC. Replicate the [fixed-budget pilot](endpoint_budget.md) on 48 fresh draws 50201 to 50248 inclusive. Keep all six systems, two noise levels, three available sample sizes, three query times and ten candidates. The data generating processes use independent fixed random streams as in the pilot. Exclude 47991. On that single draw, the refitted Direct, Guard and Roll procedures had geometric MSE ratios of 2.70, 1.24 and 1.37 against the best of the ten full-sample fits. Guard used Drift in 76 of 108 cases, sometimes at considerable cost. Roll did well on the three previous families and poorly on Ripple. Retain both the unguarded selector and the replay competitor.

## Claims and checks

The main selector is Guard followed by refitting the selected method with the entire budget. Include every case and report squared errors and relative errors. A comparison involving refitting uses **no additional observed examples**. A claim about using a half with a refit does not validate the accuracy of a particular refitted model directly. All selectors, including Roll, evaluate the original maps on the held-out half. Comparison budgets count measurements. The candidate gallery and computations are much more expensive than training a single method.

Test with equally weighted logarithmic MSE ratios, one vote per draw, as in the [noisy study](endpoint_noise_replication.md). Separate three populations for the calculations. The primary one has all 108 settings. The prior families have Smooth, Small and Large with 54 settings. The new families have Ripple, Mixture and Equilibrium, also with 54. For each population compare the following ten pairs, candidate first.

* Guard with a refit against Drift, Narrow, Shared, ODE, Prior, Direct and Roll, all with the full sample or a refit. These are seven pairs.
* Each of Guard, Direct and Roll refitted versus its selected half-sample prediction, three more pairs.

Apply Holm over **all 30** two-sided sign tests. Count a directional result only with adjusted $p\le.05$, a majority of the 48 paired draws, a 95% paired Student interval on the mean logarithmic scale excluding zero in that direction, and geometric ratio of at least 1.10 in that direction. Report the per-draw log ratios. Report descriptive results by law, budget, noise and time with all query scores and method choices retained, including maxima and the fraction of cases worse than ten times the full candidate minimum. Include both the arithmetic mean MSE and geometric mean relative error so small denominators are visible. A half-sample method can beat the best full-sample fit. No threshold, test arm, or stopping change in response to the results.

Use four single-thread low-priority CPU workers with every GPU disabled and consecutive seeds assigned round-robin. Based on the 49-second two-pass pilot, allow up to 35 minutes per worker including an independent replay and 30 GiB private storage overall. Preserve all repeated observations and decisions including equal-scoring maps. Stop on unexpected failure or non-finite numbers.
