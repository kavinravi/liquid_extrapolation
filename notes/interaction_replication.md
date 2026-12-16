# Learned interactions under changes of scale

15 December 2026 UTC. The [single-seed pilot](interaction_pilot.md) used 48 fits and provided no data for the 16-seed comparisons. At 256 readings, Series 8 had terminal RMSE .0338, .0286, .5894 and .0418 on Twist, Even, Single and Poly. Adding the two marginal series gave .0380, .0339, .0350 and .0433. Some standard models did not qualify on ID. Changing both scales with shifts constant over four segments and processing the new readings directly greatly increased RMSE in many pilot cases. Applying within-segment ranks often recovered much of the loss. On Poly the best pilot degree was three. Report all four systems with Single as a negative control and Poly as development data.

## Data, methods and replication

Keep all twelve models and all interventions from the pilot. Freeze [this configuration](../configs/interaction_replication.json). For each of 16 fresh seeds, use independent training and validation draws, 768 updates of 32 sequences, and 128 independent evaluation histories per split. Evaluate sign loss, terminal posterior RMSE, ID qualification, feature alignment under independent uniform noise, and the same sensor transformations as the pilot. Retain all 768 attempts, every training loss, every checkpoint, every evaluation history, all signs and draws, transformed coordinates, terminal predictions from each intervention and the full ordinary outputs. Use binary32 inputs. Rank before rounding. Compare the CPU intervention with its own unmodified predictions and report differences from GPU predictions. Replay the original fits on the same type of device.

Use NumPy default_rng(1929145), repeatedly drawing 16 distinct integers between 30100 and 31099 inclusive, sorting each set. Accept the first set balancing the [hash placement](feature_replication.md) with 16 system–seed combinations per worker and between three and five from any system per worker. That is draw 19,720. No outcomes determine allocation.

## Comparisons

Use exactly 19 ordered pairs per system.

1. Series 8 against every other arm. Reverse the direction against Full 8 on Single (11).
2. Full 8 against Cosine and direct SwiGLU (2).
3. Late degree-eight Feedback against its late Linear, GRU and liquid counterparts and against direct Feedback and direct SwiGLU (5).
4. Late degree-eight liquid against late degree-eight GRU (1).

For each, test the gain in terminal posterior RMSE on Weak, this gain minus the gain on ID, and the gain after applying within-segment ranks at four equal segments on Weak. Apply the transformation to both models of the latter comparison. Use the corresponding Mild condition at 64 readings as the direction check. Reference targets are the original posterior means. Only the terminal query may use all available readings. Ranking in a complete segment for an earlier prediction within that segment would reveal future observations. Recompute that segment at each such query.

For each arm also compare within-segment ranks with direct use of the changed readings, pooling ranks across all four segments, and freezing the ranks at arrival. These are three comparisons per model at four segments. They measure adaptation conditional on the same weights. No change-point information is hidden from the within-segment method. The other corrections have different information or computational costs. Use one and 16 segments only descriptively.

Use one Holm family of $4(19\times3+12\times3)=372$ tests. Follow the [previous criteria](innovation_replication.md#planned-comparisons) for ID qualification, first attempts, absolute and relative RMSE thresholds, direction on Mild, paired marginal 95% Student intervals and exact two-sided sign randomization. Give unqualified tests probability one. The additional threshold for an advantage larger than on ID applies to the canonical grids. Report all failed comparisons and ID counts. In particular, high error after a change of scale can make even a modest recovery look like a large gain. Report absolute errors under the original and changed scales.

## Resources

This is the last stage of [four additional GPU-worker hours](feature_replication.md#resources). The two earlier panels used about 7,401 worker-seconds over fit spans and at most 1,012 further seconds for replay. Allow for startup and preflight. Use a 16-minute fit limit and four-minute replay limit per device. Require the same hardware and occupancy checks. Previous archives total 6,927,826,333 bytes. Stay under 10 GiB compressed and 15 GiB additional scratch in total across these three panels. Run terminal interventions with one CPU thread on ML2. Keep GPUs disabled locally.
