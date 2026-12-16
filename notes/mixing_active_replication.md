# Replicating the adaptive forecast experiment

15 December 2026. Keep the [pilot](mixing_active.md) unchanged on 64 new draws 59301–59364. Each shares the system, noise and test words across policies. The unit of comparison is an independent draw. This is a development replication of a specially constructed task.

The pilot on 59291 recorded 34 estimates and 1,530 scores. At the larger label budget, length cap 16 and horizon 128, Adaptive scored .0281 against Spread .5705 and Once .7483 with the Soft rule. The count of commanded training tokens matched at 379,328. The smaller budget with Adaptive gave .0566. The largest mean absolute difference in Soft loss from using double instead of extended precision was below $2\times10^{-7}$, yet a single unattenuated Point loss differed by over two. Keep Point and Gate descriptive. The numerical comparison concerns forecast evaluation. Both use the same calibration calculation in double precision.

## Decisions fixed before the first replication fit

Use the following pairs. A difference in loss is control minus candidate.

1. At each label budget and cap compare Adaptive with Fixed, Spread, Once and Single. Also compare Spread with Fixed, and Once with Spread. Six pairs at each of eight settings. Only Single uses fewer commanded steps.
2. Compare each adjacent pair of length caps (higher first) for Spread and for Adaptive at each budget, 12 pairs. Token costs change.
3. Compare Adaptive at 4,096 labels with Spread at 32,768 at each of the four caps. Both resource costs favor Adaptive.
4. Test Adaptive against the known population risk one of zero at every budget and cap, eight comparisons per forecast length.

The first 64 pairs have a parameter diagnostic and prediction tests. For the diagnostic use the difference of base-ten log phase errors, flooring Euclidean wrapped error at $10^{-16}$. Require mean magnitude .10 in these units. For prediction use mean squared error of Soft at each of 48, 64, 80, 96, 112, 128, 144, 160, 176 and 192 controls. Require mean absolute effect at least .01 and at least 10% of the larger mean. Both predictors must have Soft test MSE below .25 on the short four-command test drawn from the same random test law, on every draw, to qualify. Zero is exempt. This check is a short random probe, since the training starts and commands are deliberately designed. No ID generalization assumption is being made. Require each fitted predictor's mean absolute Soft loss discrepancy between precisions to be below .001 on each draw at the tested length. Otherwise report the numbers without qualifying that prediction comparison.

All decisions require a two-sided exact paired sign test, Holm-adjusted probability at most .05 over $64+72\cdot10=784$ tests, a strict majority of all 64, and a marginal paired 95% Student interval for the mean in the same direction excluding zero. Set the probability of any unqualified comparison to one for correction. Apply the same rules in either direction. The **primary comparison** is Adaptive versus Spread at 32,768 measurements, length cap 16, horizon 128. Neither is assumed optimal. Record all attempts regardless of qualification.

## Resources

2,176 distinct fitted forecasts, 97,920 scores. The pilot used 60,405,868 private bytes. Each pass took about 7 seconds including imports. Use four low-priority single-thread CPU workers up to 25 minutes each including replay, then 15 minutes for verification and summary. Allow 5 GiB privately. No GPU or original holdout.
