# Finite-budget comparison of three training designs

15 December 2026 UTC. Retain all methods and data definitions in the [pilot](transport_pilot.md). Fix seeds 41001 through 41096 inclusive. The excluded pilot seed 40991 took 2.25 seconds for 1,134 scores and 107,485,304 array bytes. It showed substantial variance in the spline fits on all three sensors. On the pilot Smooth draw the odd polynomial with Spread and the estimated integral gave mean MSE .000456 over the nine lengths, compared with .000640 using Ends with whole steps and fractional interpolation. On the pilot Stress draw the simplest estimators were strong. This single case was used to choose the primary comparisons below.

For every system fit **all** methods on the same simulated training bank and retain every test history. Check matching curves for identical data, whole-step identities and all recomputed endpoints before using the summaries. The two random laws are independent within their respective families across seeds. Each draw on Linear repeats the same law with new data. All observations within a seed are a paired block. Retain timing on the single CPU worker, system settings, data, functions, estimates, sign and posterior scores. All GPUs hidden. Budget 45 minutes for the study, 14 GiB for storage and another 45 minutes for replay. Include a marginal 95% Student interval for each design and method, each length, each family and both mean losses. Record the per-sensor response diagnostic as well. Also average the nine lengths equally, average the four whole steps and the five requiring a fraction separately.

Use the average of each seed's nine posterior MSEs as the primary metric. Compare **Spread with odd polynomial integral** against these five controls on each of Smooth, Stress and Linear.

1. Ends with odd power basis and interpolated Steps.
2. Middle with the same basis and use of the additional half-step map.
3. Middle with the same basis and Simpson integral.
4. Ends with the slope control.
5. Ends with the same basis and trapezoid integral.

Report the mean control loss minus candidate loss with a paired interval, exact two-sided binomial sign test on non-ties, counts of wins and ties, and Holm adjustment of these 15 probabilities. Call a comparison favorable only if the adjusted probability is below .05, a majority of the 96 pairs improve, the lower paired mean interval is positive and the mean loss falls by at least 10% of the control mean. These are empirical tests of the particular algorithms. No claim that the minimax rate implies a favorable comparison here.

For interpretation, include all the same pairs over subsets and at individual lengths descriptively. Also compare Spread integral and the other two quadrature formulas, Spread pulled and unmodified integral, and Spread integral versus Ends Steps in all three bases. Report these same contrasts even if the primary comparisons fail. This test deliberately does not fit a general-purpose high-dimensional model to this one-coordinate prior.
