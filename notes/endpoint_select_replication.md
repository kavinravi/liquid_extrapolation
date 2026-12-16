# Can an independent sample of long transitions pick a short prediction?

15 December 2026 UTC, after the [selection pilot](endpoint_select.md) and prior to generating any of the following draws. Lock a comparison over 32 draws at 47601 through 47632. Regenerate both training and independent validation measurements for each, retaining the original ten [candidate methods](endpoint_noisy.md), three laws, four sizes, two noise levels, seven horizons, validation prefixes, frequencies, scores, clipping and evaluation code. Preserve all 53,760 candidate evaluations and all 322,560 decisions. These are repeated measurements within draw. No data from the new draws influence the rule.

## Main comparison

Use the **plug-in score with drift control, four times the nominal cutoff and 32,768 validation observations**. This is the best overall setting from the pilot by geometric mean relative error for the six fixed queries at the largest validation size. Its diagonal term can bias model comparisons, so include the unbiased estimate at the same cutoff as a control. This experiment assesses selection, a separate problem from testing one fixed candidate. Do not interpret a minimum score as an unbiased risk estimate. The validation measurement budget is extra data. At the smaller training sizes it can exceed the training budget.

Compare the main rule separately against the following ten choices.

1. The fixed constant Drift.
2. Narrow.
3. Shared.
4. Integration by the ODE method.
5. The best prior method specific to training size, noise and query index, with no access to field type. Minimize the mean log of published unadjusted MSE over all three fields and all 32 earlier draws 47501 through 47532 among the ten estimators. Break ties by original candidate order. I checked these choices before locking. They used Drift 26 times, Narrow 28 times and Shared twice across 56 settings including the extra horizon. Evaluate the chosen method with the same monotone adjustment as every other control.
6. Pair.
7. Halves.
8. Pair without drift control.
9. The same plug-in method with just 128 validation examples.
10. The same plug-in method at the nominal projection size.

Except where specified, keep the same cutoff multiplier and validation size as the main rule. Also compare Pair with Pair without drift control at four times nominal and full size. Adjust together over **eleven** tests. Apply the [same sign, Holm, interval and factor 1.10 criteria](endpoint_noise_replication.md). Each draw contributes its average of log(control MSE / candidate MSE) across the three fields, four training sizes, two noise levels and six fixed queries. Give each of these 144 conditions equal weight. Publish the paired contrasts and direction counts. For each rule and field, also report geometric mean regret relative to the best adjusted candidate at each query, frequency multiplier and validation size, and for fixed controls, including the prior method. Include the extra crossover queries separately, selection frequencies, oracle matches, clipping and the impact of the adjustment on realized errors. Report negative findings and noisy regimes. Oracle scores are diagnostic only. No claims of a universal ranking or of adaptation beyond these settings.

## Execution

Use alternating parity of seeds across two single-thread CPU workers with all GPUs hidden. Each worker may use up to 35 minutes including a second pass to check every observation, coefficient, decision and prediction, excluding wall time from equality. Allow 8 GiB of private storage in total. Stop on nonfinite or missing outcomes. Keep all completed seed archives and hashes.
