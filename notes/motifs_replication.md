# Does revealing the missing pattern improve prediction?

15 December 2026. [Pilot design](motifs_pilot.md) · [Replication grid](../configs/motifs_replication.json) · [Identification theorem](switch_orders.md)

On the pilot, 234 of 270 fits passed ID. Fixed and standalone GRU failed on every task. All 45 blind pairs had matching weights, training traces except time, and test predictions. The pairwise information floors were .576 for sign and .196 for damping in probe RMSE. Revealing the needed pattern appeared insufficient for accurate predictions in many cases, even for architectures that could represent the true process. The heads linear in the initial state appeared to help ID and often hurt Probe.

## Design

Repeat all 18 tasks and 15 models with 32 independent draws 57101–57132. Preserve every pilot definition and budget per fit. Each draw includes world, observations and training randomness. Pair the full draw across alternatives. No training on mixed orders. Verify training input matching, symmetry, all output replays and the error decomposition from the pilot for every fit.

Report each original system and three pooled panels, Sign (Plus and Minus), Damping (Lossless and Lossy) and Dense (Rotation and Decay). Each draw's aggregate is the RMS of the constituent scores. Each primary statistical unit is a draw. For pairs of worlds also report the discrepancy in their predicted **difference**, which can expose a missing signal even if errors in the mean predictions are large. On blind orders the floor is exact for the predictor equal to the midpoint of the two targets. It is a reference using both worlds, unavailable to an ordinary learner.

## Tests

Use the three pooled panels. Compare every pair of designs at fixed model (45 comparisons per panel, candidate in order Four over Three over Two). For each of the three designs compare these 22 ordered pairs, with candidate first.

1. Liquid versus each other direct architecture and standalone GRU (six).
2. Read Liquid versus Read SwiGLU and Read GRU (two).
3. One versus Skew, Full versus Skew and One and Fixed and Midpoint (five).
4. For each of Liquid, SwiGLU and GRU compare Read with direct, Full with Read and Full with direct (nine).

For the resulting 111 pairs per panel test Probe RMSE as primary, Probe improvement beyond the improvement in ID RMSE, Swap RMSE and Chain RMSE. For Sign and Damping also test RMSE in the **half difference** between the two worlds. Interpret this last test as a measure of response to changed training information. There are no tests for differences across panels. Keep all other quantities descriptive.

One Holm correction across $111(3\cdot 4+2)=1554$ two-sided paired sign tests. Exclude exact ties in the sign count. All ties or any underlying case without first-attempt and ID qualification give test probability one. Keep disqualified estimates visible. Require a strict majority across 32 draws, adjusted probability at most .05, a marginal paired Student 95% interval excluding zero in the same direction, and a mean difference of at least .001. For all RMSEs also require at least 10% of the larger mean. For the comparison beyond ID require a same-direction decision on Probe. Apply these rules in both directions. The bound when information is absent holds independently of any decision.

## Resources

8,640 fits. Pilot mean training time was 2.08 seconds on one CPU thread plus execution overhead. Use four low-priority single-threaded CPU workers. Allow 90 minutes per shard followed by a single resumption of up to 45 minutes on incomplete shards. Allow a further 50 minutes for report, replay and independent checks. Private storage up to 23 GiB. No GPU. Keep the earlier held-out cases untouched.
