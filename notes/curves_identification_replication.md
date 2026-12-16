# Replication of terminal identification with unknown command roles

16 December 2026 UTC. [Estimator and pilot procedure](curves_identification.md) · [Data design](curves_replication.md) · [Program](../scripts/curves_identification.py)

System 61092 gave zero wiring errors and 702 scores. At 16 Strong commands the Smooth, Select and parent Cross7 errors on Circle were .278, .143 and .770. On Ripple they were .339, .200 and .643. On Loops they were .497, .504 and .616. All 48 fits replayed and the maximum arithmetic discrepancy was below $7\times10^{-9}$. Select used 40 parameters on both Circle panels, 100 on both Ripple panels and at least 190 on Loops.

Replicate the eight estimation procedures and five uncertainty adjustments on draws 61101–61132. Use the exact [parent](curves_replication.md) banks. The parent is already training. Freeze the following comparisons before fitting any new estimates. The primary comparison is Select versus Smooth on Strong Ripple at 16 commands. The corresponding Loops test asks if the same simplification helps when the true field requires more frequencies.

For each of the six tasks make 20 comparisons.

* Moment versus First and Filtered versus Moment.
* Smooth versus Filtered, Low, Cold and Warm. Select versus Smooth and Low.
* Each of Low, Cold, Warm, Smooth and Select versus Cross7.
* Soft versus point prediction for each of the five fitted methods. Soft Select versus Soft Smooth and versus Cross7.

Measure RMSE and response at four and 16, RMSE at 24, Other and Joint, and the increase in RMSE from four to 16. Use the [paired training decision rules](impact_replication.md#decisions) including exclusion after a failed fit or a single short qualification failure. Apply one Holm correction across all 960 two-sided tests. Use all systems for descriptive means. Retain estimates with wrong wiring in all comparisons, scoring the resulting forecasts. Count those mistakes at the panel level. Also report field and tangent errors, dimensions, computation time and accuracy of float64 arithmetic. The estimated models make stronger geometric assumptions about motion than Cross7 and use a different optimization method. These comparisons alone cannot attribute differences to either change.

A full pilot including all scores and replay took 221 seconds. Use four low-priority one-thread CPU workers, each with eight draws. Allow up to 75 minutes per worker including replay, ten additional minutes to verify and aggregate, and 14 GiB private storage. No new observations, no GPU.
