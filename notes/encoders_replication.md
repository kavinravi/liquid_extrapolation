# Learning to extrapolate in an unknown coordinate system

15 December 2026. [Models and data](encoders_pilot.md) · [Configuration](../configs/encoders_replication.json) · [Comparison logic](../scripts/encoders_summary.py)

## Prior information

On draw 57991 the 17 models finished 306 fits with 244 ID passes. All 51 blind pairs had bitwise matching weights, non-timing traces and predictions. The Linear input map failed throughout. All nine direct, Lift and Head variants of SwiGLU, GRU and Liquid passed on every pilot task. Head looked favorable at ordinary commands with changed starts and unfavorable when both changed. On Four, equal-weight mean RMSE across the three panels for Head Liquid was 1.07 on Outer and 6.65 on Joint. Direct Liquid gave 2.62 and 4.16. This motivates a test across fresh draws. The units of Probe and Joint can differ considerably in scale. Compare methods at a common test condition.

## Replication

Keep the pilot unchanged and use draws 58001–58032. Each draw pairs physical systems and the unknown input projection, times, raw starts and training seeds across all models and training policies. Every fit gets its own initialized model. Run the same artifact checks and replay. Report all trials, both failed qualifications and successful fits, including times, counts, costs and accuracy by condition. Use the three panels, within-draw RMS pooling, separate reporting of both paired systems and the [decision rules](motifs_replication.md) of the matched-order study.

For each of the three order pairs and all 17 architectures compare better coverage with worse. For each of the three orders include these additional ordered comparisons.

* Liquid versus CfC on raw starts. Liquid versus SwiGLU and GRU for raw, Lift, Head and Orth. Nine comparisons.
* All six pairs of Head, Orth, Lift and raw in that order for each of SwiGLU, GRU and Liquid. Eighteen comparisons.
* All six pairs of the physical model with Orthogonal, Free, MLP and Linear in that order. Also compare Orthogonal with each raw and Head version of SwiGLU, GRU and Liquid. Twelve comparisons.

This gives 168 pairs per panel. Test Probe as primary, benefit on Probe beyond the change on ID, Swap, Chain, Outer and Joint, plus half-difference error on Sign and Damping. Within a model the ID and Outer queries follow the order used for training. Their command orders therefore change across coverage designs. All other tested predictions use the same inputs across the three policies. For each of the 17 models add [the same five threshold locations and three blind bounds](motifs_recovery_replication.md). Correct the entire family of $168\cdot20+17\cdot8=3496$ two-sided paired sign tests once with Holm.

Require first-attempt qualification and ID for every underlying case across all 32 draws, an adjusted probability of at most .05, a strict majority, a same-direction marginal paired Student 95% interval excluding zero, a minimum mean magnitude of .001 and for ordinary RMSE comparisons 10% of the larger mean as well. Require agreement with the primary result for a gain beyond ID. Use .01 for threshold locations. Report directions symmetrically. The extrapolation tests are independent of the original project's held-out examples.

## Resources

9,792 gradient fits. The pilot mean time per fit was 3.53 seconds with other single-thread CPU jobs active. Allow four low-priority CPU workers up to 90 minutes each and one resumption up to 90 minutes per incomplete worker, stopping between fits. Allow another 60 minutes each for replay and verification. Private storage up to 29 GiB. No GPU.
