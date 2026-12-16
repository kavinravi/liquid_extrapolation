# Learning a velocity rule under unknown coupling

16 December 2026 UTC. [Original pilot](curves_pilot.md) · [Velocity restrictions](velnorm_pilot.md) · [Original roster](../configs/curves_replication.json) · [Additional roster](../configs/velnorm_replication.json)

Repeat both pilots on identical fresh draws 61101–61132. Preserve the 32,768 noisy four-command readings, optimizer, paired test inputs and controls, source checks, seed matching, terminal projection and evaluation. Each system is one independent unit. Compare three families of velocity curves with the same local stretch law under each of two amplitudes. Fixed before either replication. The pilot is for design only. At this writing the second pilot is in progress.

## Decision rules for both studies

Pool all 49 architectures by task. The unchanged Series cases from the original roster supply the Full Free Base corner of the second experiment. Within **each** of six tasks make 139 pairs.

* Across Raw, Plane and all eight Series settings, compare Liquid with each of SwiGLU, GRU and CfC (30).
* Within each cell compare Plane with Raw and Full1, then original Series with Plane, Full7 and Local7 (20). Compare all eight Series settings for each cell against Cross7 (32).
* At each fixed choice of the other two factors and cell, compare Cross against Full, Cap against Free and Slow against Base (48).
* Compare Full7 with Full1 and Static7, Cross7 with Full7, Cross1 and Neural, Cross1 with Full1, Gate7 with Cross7, Local7 with Full7, and Neural with Frozen (9).

The primary extrapolation comparison is Cross7 against Full7 on Strong Loops at 16 commands. For numerical reliability use Full Cap Base versus Full Free Base with Liquid on Strong Circle. Both are part of the same correction. No task selection or tuning on the 32 draws.

Compare the proportion of numerical failures, four-command RMSE and response, 16-command RMSE and response, 24-command RMSE, Joint RMSE, Fine discrepancy and the increase in RMSE from four to 16 commands. Use one Holm family over all **7,506** two-sided tests. For failures use the exact paired sign test on discordant cases (exact McNemar), adjusted probability at most .05 and absolute rate difference at least .10. Both directions count. Include every first attempt regardless of short fit.

For the remaining metrics use the [paired training criteria](impact_replication.md#decisions), including the .10 response gate, paired 95% Student intervals and effect thresholds. Four-command comparisons require successful completion on both sides on every draw. All longer, joint, consistency and excess-error comparisons also require passing both short gates on all 32 paired systems. For descriptive summaries include the original batch predictions from supplementary failure checks. Reject a failed fit for all forecast comparisons even if it has a favorable diagnostic score. Keep the first failure and reproduce its diagnostic with both double and single precision.

## Resources

Train 4,032 original fits in four low-priority single-thread workers for at most 60 minutes each, and 5,376 additional fits in four workers for at most 85 minutes each. Allow up to 45 minutes per worker for verification on each study and 20 GiB of private storage for each. Preflight each task and model. Retain all inputs, predictions, weights, traces, per-seed errors and failures. All runs CPU only.
