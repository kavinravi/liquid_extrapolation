# Which short observations recover a forecast under noise?

16 December 2026 UTC · [Reference grid and sensor class](probe_curve.md) · [Eight noise draws](probe_pilot.md) · [Fitting code](../scripts/probe_physical.py) · [All fitted rates](../results/sweeps/probe_rates.csv) · [Verified curves](../results/sweeps/probe_physical_curves.csv)

The three exact early readings supported a classical exponential continuation. Their accuracy made a difference. Even with the same 150 elementary references, adding independent uniform errors of magnitude at most .005 gave some inadmissible roots in every one of eight draws using the measurements at .325, .65 and .975. At least one such channel prevents this implementation from returning an experiment. This is a limitation of that reconstruction procedure.

For an alternative, directly fit a physical system per channel. Use either the original three readings or three independent short step traces with sampling intervals .125, .225 and .325. This gives nine readings, all by .975. In the noisy condition each of these nine values has its own fixed error. Fit a single exponential and a two-stage cascade separately. Start from the closest predictions on a 17-rate geometric grid for each coordinate, then use bounded nonlinear least squares. Choose whichever of the two models has smaller training error for that channel. Both try to predict the same 150 channels. Neither fit knows the type, rates or position in the reference grid.

The wide fit permits any rate between .05 and 20. The restricted fit gets the actual **population limits**, .4 to 6 for the first stage and 1 to 3.6 for the second. No long observations are available to either. Use the fitted step curves in the [same robust linear programs](probe_curve.md#learn-the-measurements-and-readout) to choose commands, a decision threshold and weights at all 65 time points. The new sensor still receives exactly four commands of length .325. The separate, bounded measurement errors on that sensor remain arbitrary across all the checks below.

| Early labels per reference | Population limits supplied | .05 at time 2.4 | .05 on the full curve |
|---|---|---:|---:|
| 3 clean | No or yes | Both pass | Both pass |
| 9 clean | No or yes | Both pass | Both pass |
| 9 noisy | No | 3/8 | 3/8 |
| 9 noisy | Yes | 8/8 | 8/8 |

All twenty fits picked fifteen direct sensors. With nine noisy observations and the population limits, all eight learned rules guarantee error below .049027 over every possible mixture or half difference at all times from zero to 2.4. The five wide-fit failures have lower bounds above .05 on error at 2.4 itself. This comparison was added after observing the classical method's difficulty, before training the neural teachers. The guarantees concern these specific returned rules. Eight sets of errors drawn during training do not imply robustness to all possible training errors.

## Checking near-threshold cases

The [first check](../results/sweeps/probe_physical.csv) left one of the wide fits open because its error at 2.4 was between .049127 and .050073. To resolve this, apply the following refinement equally to all twenty fits. Preserve both checks.

1. As in the [first certificate](probe_curve.md#verify-the-entire-curve), prove the gain test on the step .02 rate grid and use the same criterion for the bounded errors. For the time-varying readout use a finer .01 grid, giving 146,982 direct and two-stage vertices. This divides the earlier curvature cost by four. A lower bound comes from subtracting the maximum rounding uncertainty on a grid value from the largest enclosed error, then adding the exact worst measurement error. That sign of the measurement error is possible at a fixed device and time because the gain decision is correct for every allowed error. An upper bound on the worst case also includes interpolation across rates.
2. On an interval starting at positive time $t$, the true step curvature is at most $\min(36,6/t)$. The direct bound follows from $a e^{-at}\le1/(et)$ and $a\le6$. The derivative of a cascade is the convolution of two exponential densities. On either half of its integral one density is evaluated at time at least $t/2$, hence is at most $2/(et)$. The other integrates to at most one. Thus $F'(t)\le4/(et)$. In $F''(t)=b(a e^{-at}-F'(t))$ both subtracted terms are nonnegative and $4b/e<6$. Use 36 at zero. Apply linear interpolation as before. This covers all times, including those at which the step is still changing rapidly.

The formerly unresolved draw 156430 has an upper bound below .049365 at time 2.4 and passes the full curve criterion too. [All interval bounds](../results/sweeps/probe_physical_intervals.csv) are integer multiples of $10^{-16}$. [Every emitted rule](../results/sweeps/probe_physical_rules.json) stores commands in thousandths and threshold and weights in hundred-thousandths. The [additional tests](../tests/test_probe_bounds.py) simulate 4,096 off-grid and equal-rate cases with adversarial measurement signs at all knots and midpoints.

Rebuild with `python -m scripts.probe_physical` and `python -m scripts.curve_panel physical`. The latter accepts `--compact` to verify the stored rules independently of the solver. Both commands run on CPU.
