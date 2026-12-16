# State feedback versus paired training across 32 systems

16 December 2026 UTC. [Pilot and definitions](impact_pilot.md) · [Configuration](../configs/impact_replication.json) · [Decisions](../scripts/impact_summary.py)

In the pilot all 162 fits completed and 18,911,232 saved values replayed exactly. On Mild IID data Liquid explained .006 of the four-command response with Raw, .405 with Reset, .910 with Cross and .997 with Live. At 16 commands its Fixed and Live RMSEs were .461 and .059. The same Live construction for SwiGLU had .060 RMSE while the Live table attained .030. On Strong the corresponding three Live RMSEs were .693, .671 and .427. Focus training did not bring Raw Liquid above .10 four-command response on either amplitude.

Use identical procedures on draws 60101–60132, fully paired across all six panels. The primary decision is the 16-step RMSE difference between Live and Fixed Liquid after Mild IID training. For this mechanism to give evidence about the specific Liquid cell, Live Liquid should also beat the three other Live hybrids and the table in qualified comparisons. Report the results either way. The table has the same factorization of velocities with no mechanism for conditioning its weights on command history.

## Decisions

In each amplitude and training design make the following 48 comparisons.

* Compare Liquid with each of SwiGLU, GRU and CfC at all six levels.
* For each cell compare adjacent levels in order from Raw, Reset, Cross, Sum, Fixed through Live, placing the later level first.
* For every cell compare Fixed and Live with the respective small table. Compare the Live table with the Fixed table and with Tied.

Within each amplitude pair all three training designs for each of 27 models, in order IID, Paired and Focus with the later design first. For all 450 pairs compare short RMSE, short response, 16-step RMSE and response, 32-step RMSE, Joint RMSE, Fine discrepancy and the excess 16-step error over short RMSE. Adjust all 3,600 two-sided paired sign tests by one Holm correction. Treat the system as the unit of replication.

Short outcomes require all 32 first attempts on each side to complete. All other decisions additionally require both models to pass both short criteria on every system. Rejected trials get no credit and disqualified comparisons enter the adjustment with probability one. Require adjusted probability at most .05, a strict majority, same-direction paired mean and marginal paired 95% Student interval excluding zero. Require absolute effect at least .01 for response and .001 for errors. Except for the excess error, require at least 10% of the larger mean error. For improved extrapolation beyond ID also require the corresponding 16-step decision in the same direction. Apply all rules in reverse too.

## Resources

The longest pilot worker fit 108 models in 168 seconds. Run 5,184 fits with five low-priority one-thread CPU workers, with at most 60 minutes each and up to 30 further minutes per worker to check reports and replay. Allow 9 GiB privately. No GPU or original holdout. Preflight all combinations first. Preserve every input, terminal reading, loss trace, weight, prediction, failure and case score.
