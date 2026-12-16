# Replication of active calibration with a hidden velocity

16 December 2026 UTC. [Procedure](curves_active.md) · [Data](../scripts/curves_active.py)

Pilot 62991 completed and replayed all 228 designs and 1,368 scores. No missed axes. On Loops at 32,768 labels and 64 nodes, 16-step RMSE was .320 for Repeat 4 and .0715 for Stretch 4. Two comparisons suggest a limit to amplification. At 32 nodes and 131,072 readings the grid error for Stretch 8 was below $10^{-5}$ but 16-step Loops RMSE remained .170. At 128 nodes the latter was .0040. At 256 it increased to .0952.

The arithmetic check matters. The largest gap between double and extended predictions on the pilot was below $2.5\times10^{-8}$ at 16. It was 2.45 at 48 on the unrefined 256-node Circle model. In total 2,664 scalar predictions across 23 fit and length combinations differed by over $10^{-5}$, all at 24 or longer. We keep those results and require a separate arithmetic gate at each compared forecast horizon in the replication. All gate failures stay in the tables.

## Design fixed before fresh draws

Replicate every design on draws 62101–62132. The primary comparison is Stretch 4 versus Repeat 4 at 64 nodes and 32,768 labels on Strong Loops at horizon 16. Both use 69,272 commands and paired noise. The two other laws test transfer across geometry. For every law include these 134 pairs.

* At fixed budget and grid compare Stretch to Repeat at every available cap. Compare Stretch 4 to Base, Single and Stretch 2. Compare Repeat 4 to Repeat 2 and Single to Base. At cap 8 compare to cap 4 within Stretch and within Repeat. This gives 94 pairs.
* Within Stretch and Repeat at caps 4 and 8 compare adjacent grid sizes at the same budget, larger first, whenever both are available (24).
* At those same four designs compare adjacent budgets at equal grid size, larger first, whenever both are available (16).

Measure field, tangent and final node RMSE, all six forecast RMSEs, replacement response at four and 16, and the increase in RMSE from four to 16. This gives 4,824 two-sided paired sign tests under one Holm correction. Systems are the independent units. Use the [previous forecast decision rules](impact_replication.md#decisions). For field and grid quantities use all systems and require at least 10% and $10^{-6}$ absolute effect, the same interval and sign requirements, with no forecasting gate. For any compared horizon the maximum arithmetic gap across the test predictions under both policies, plus the separate maximum across all truth horizons, must each be at most $10^{-5}$ on all draws. Longer comparisons also require both short tests at four, including arithmetic, on every draw. Excess RMSE requires the gains at both 16 and on the increase to be in the same direction for a claim beyond the short fit. Include all descriptive means even for disqualified pairs.

No reselection of grid, cap or budget. On the pilot a complete system took 18 seconds, about .55 GiB privately. Allow four low-priority single-thread CPU workers 25 minutes each including exact replay and 24 GiB of storage. No GPU or earlier holdout.
