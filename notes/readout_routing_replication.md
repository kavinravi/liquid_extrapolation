# Testing the frozen Transformer on switched histories

15 December 2026. [Pilot](readout_routing.md) · [Readout study](readout_replication.md) · [Planar study](planar_replication.md)

The eight evaluation rules in the pilot reproduced every original output on held histories. None brought the mean Switch error below one when averaged over all cases of the corresponding pilot. Increment looked promising for ordinary SwiGLU on the planar cases, and the shear-based variants had smaller errors with several interventions. Keep the full comparison, including controls that may be algebraically redundant on some architectures.

## Comparison family

Keep every method, draw and task from the two original Transformer replications. Use twelve Transformers on the ten simple laws, grouping them into the [seven original panels](readout_replication.md) over 24 independent draws. Use seven Transformers on the eight planar laws, reporting the [eleven original panels](planar_replication.md) over 32 independent draws. This is a separate additional analysis on the same records. No formal interaction across the two sets. Verify the equality of ID scores and original prediction files for every exported model. Keep the point predictions for every split.

Test each alternative against Base at Switch. Additionally compare every version, including Base, against the zero predictor at Switch. For this scale comparison the ID gate applies to the trained model alone. The zero predictor is a reference value with no fit. No excess-over-ID hypothesis since ID is fixed by construction within each model. These give $(12\cdot7+7\cdot11)(7+8)=2415$ comparisons. Take RMS within a panel on each draw before differencing. One Holm adjustment across both sets for the two-sided paired sign probabilities, probability one if a fit lacks first-attempt ID on any underlying system, dropping exact ties only for the sign count and using one if all tied. To reach a decision in either direction require Holm probability at most .05, a strict majority of all draws, a same-sign marginal 95% Student interval, and mean effect at least .001 and at least 10% of the larger mean. Report every direction and unqualified comparison. The draws, rather than individual starts, are the paired units.

## Budget

Use two low-priority single-thread CPU workers. Allow 40 minutes per worker combined across the two datasets including exact non-timing replay. Archive all modified predictions, together with the study, source, checkpoint and prediction hashes. Allow 2 GiB storage. No GPU.
