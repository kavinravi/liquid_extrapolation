# Can prediction loss recover the physical model?

15 December 2026. [Pilot procedure](motifs_gauss.md) · [Original protocol](motifs_replication.md) · [Integral controls](motifs_recovery_replication.md) · [Runner](../scripts/motifs_gauss.py)

All 342 pilot scores at 56991 passed ID. For Cold Full the clean Probe RMSE on Four was about $3\times10^{-7}$ for each hidden pair and below $10^{-7}$ on Dense. Under training noise .1 those three errors were .070, .033 and .036. On the blind orders Sign and Damping still had substantial error. Direct and the second pass did not consistently improve the pilot under noise. The initial results motivate challenging the interpretation of our prior gradient comparison. The integral procedure may help by solving an estimation problem that another optimizer on prediction loss could also solve.

## Paired design

Use the existing 32 draw development banks, seeds 57101–57132, without changing any settings. Keep all 15 new fits and four Copy checks for each task. Use the same matched-order error metrics, RMS pooling, ID qualification, first-attempt rule, practical and statistical decision criteria and pairing as before. Comparisons with previously scored models use precisely the same draw. The initial motivation came from these banks, so these are follow-up development comparisons.

1. For all 15 fitted methods compare all three pairs of training orders at fixed method, higher coverage first. This gives 45 pairs.
2. Within each order and noise setting compare each Cold and Warm method to Copy of the corresponding matrix class (six). Compare Warm to Cold for each of Skew, Full and Direct (three). Compare Direct to Full and Full to Skew at fixed Cold or Warm (four). Compare Twice Full to Cold Full, Warm Full and Cold Direct (three). This gives 16 pairs per setting.
3. Within each clean order also compare Cold Full and Cold Skew to the corresponding original AdamW fits. Compare Adam refinement to original AdamW Full, Cold Full and Warm Full. This adds five pairs per order.
4. For these 156 pairs test Probe, gain beyond ID, Swap and Chain on all three panels and error in the half difference on Sign and Damping. These are 2,184 tests. For each of the 15 fitted methods add the five location statistics and three comparisons with the blind bound from the integral protocol, another 120 tests.

Apply a single Holm correction across all 2,304 tests. Require absolute change at least .01 on location statistics and the original practical rules elsewhere, including the .001 floor on improvement. Record very small errors descriptively. Count by eligible draws and report tail failures including all cases with Probe error over .1 on exposed pairs and Dense. Do not treat a large number of scores as more independent systems.

## Resources

8,640 additional fits and 2,304 direct copies. Replay every fit, copy and associated prediction, archive all histories and match the data and source digests. Allow four low-priority single-thread CPU workers up to 65 minutes each including replay, plus 15 minutes to check summaries. Limit private storage to 12 GiB. No GPU and no new evaluation data.
