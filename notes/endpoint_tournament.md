# Comparing two proposed short transitions in their direction of disagreement

15 December 2026 UTC. [Selection proof](endpoint_selection.md) and [previous validation protocol](endpoint_select_replication.md). Use the pilot 47491 to test implementation. Reuse all 32 validation draws 47601–47632 for a new, separate experiment. The previous training and validation measurements are already recorded. No outcome-based changes to the previous protocol. The choice below was made before aggregating its 32 draws. Treat this as a secondary study. A fresh external check is desirable if it works.

## Implementation

Every adjusted map is an increasing degree-one lift represented by linear interpolation on 256 uniform sites. For each pair use the displacement difference $f=Q-P$, unnormalized since its norm cannot change the sign. Estimate the sum of their two [scalar residuals](endpoint_selection.md#directional-comparisons) against $f$. Integrate products of known displacements exactly on the linear segments. Evaluate the inverse and the change of density on each random validation start. Subtract the common drift fitted on training data from the validation labels and the known integrals as in the pilot. Store the directional results for every pair.

Choose the lower index on an exact score tie. For each candidate find the largest integrated squared distance to any candidate that beat it, zero if unbeaten. Choose the candidate with smallest such distance in the original order. No ground truth, statistical decision threshold, bandwidth, duration-specific density estimate or field identifier enters the choice. Score it on the original 256 grid probes and archive the oracle regret. Use the same nested samples at the same five sizes. No repeat of validation with a new randomization.

The main rule takes an ordinary mean of the complete sample for each pair. For sensitivity take three and nine disjoint, nearly equal consecutive blocks and use the median of the within-block means. Repeat the ordinary mean without drift removal. Use the same candidates and data throughout. The bounded-derivative conditions in the selection proof do not directly apply to piecewise linear candidates. The finite block numbers and ordinary mean are practical variants. Treat the results as experiments on the specified distributions.

## Evaluation

At 32,768 records compare the main method with

1. fixed Drift,
2. fixed Narrow,
3. fixed Shared,
4. the same prior choice per size, noise and horizon,
5. the previous centered plug-in with four times the nominal cutoff,
6. the previous centered unequal-pair rule with that cutoff,
7. the three-block comparison,
8. the nine-block comparison,
9. the corresponding comparison without centering, and
10. the same method at 128 records.

Use the [previous error ratios, pairing and decision rules](endpoint_select_replication.md) with Holm across these ten comparisons. Report all controls and regimes including errors when the validation sample is small. Separate comparison for each size and field is descriptive. Keep crossover queries out of tests. Independently check pair signs and distances against explicit scalar calculations and a noiseless known optimum. Log pair matrices, every decision and loss, timings, source hashes and a separate replay with numerical equality required. Allow two low-priority single-thread CPU workers for up to 35 minutes each and 4 GiB private storage. Hide all GPUs.
