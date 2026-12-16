# Replicating the two random shear strengths

15 December 2026. [Pilot and model definitions](mixing_pilot.md) · [Configuration](../configs/mixing_replication.json) · [Decision code](../scripts/mixing_summary.py)

The pilot on 59091 replayed all 36 results exactly, 23 passing ID. At 16 commands under Mild, Liquid and SwiGLU gave .7375 and .7379 RMSE. Tied and Frozen gave .0100 and .3974. Under Strong, only Tied, Free, Second, Field and Substeps passed ID. All five had RMSE above 1.3 at 64. Zero has expected squared error one. The latter comparison motivates a separate investigation of predictive uncertainty.

Keep the same protocol, including noisy labels, on draws 59101–59132. Compare the following 27 pairs within each amplitude, first model as candidate.

1. Liquid versus all eight other general models. Learned shear versus translation.
2. Tied versus all eight other physical models. Field versus Static. Substeps versus Tangent.
3. Tied and Field versus each of SwiGLU, Liquid, GRU and learned shear.

For each pair test mean RMSE difference across matched draws (control minus candidate) on 16 (primary), 8, 32, 64, 96, Other, Joint, Fine and Fine discrepancy. Also test the 16-command difference after subtracting the ID difference. Use the [matched-order decision rules](motifs_replication.md). Correct all 540 two-sided paired sign tests with one Holm adjustment. Require first-attempt ID qualification on every underlying system, a strict majority of 32, same-direction marginal paired Student 95% interval excluding zero, Holm-adjusted probability at most .05, magnitude at least .001 and for regular errors and discrepancies a gain of at least 10% of the larger mean. Require agreement with the primary decision for a gain beyond ID. Report reverse directions by the same rules. All scores remain visible even when a comparison is unqualified. A rejected generic model at ID gives evidence about fitting at this budget.

All 1,152 fits are on CPU. The pilot took 47 s including evaluation for 36 fits. Use four low-priority single-thread workers for up to 25 minutes each, allowing another 35 minutes total to check and replay. Allow up to 3 GiB privately. No GPU or original holdout. Each fit sees 32,768 noisy scalar labels. The token count and harness field for supervised tensor positions also include the three masked positions per trajectory.
