# Checking the effect of projection and late movement

15 December 2026. [Original fits](motifs_gauss.md) · [Batch comparisons](motifs_batch.md)

On the same 32 development draws the last-64 proposal average had three large errors on Rotation (57114 Two and 57128 Two and Four). Their cold optimizer trajectories still had pre-update RMSE above .30 on observations 24,577–26,624. They fell below .13 near the end. The warm trajectory had much more consistent losses. These observations motivated the following **descriptive** diagnostics, with no new significance claims. The rule was chosen after examining failed examples. A fresh test would need to leave this rule fixed.

Use the saved fits on the same observations with additive noise .1, and all the original test conditions. No new training. For both initialization methods calculate these three final estimates.

1. Average every projected candidate from the final 64 steps, including rejected candidates. This differs from Mean by retaining the proposals even on rejection. It differs from Proposals by applying the feasibility constraint before averaging as well as afterwards.
2. Average the corresponding capped proposals before projection. The cold version must reproduce the existing Proposals result exactly.
3. Split the last 64 pre-update batch losses into eight groups of eight batches. Take the longest suffix of 8, 16, 32 or 64 proposals for which every group has mean **squared** loss at most twice that of the best group in that suffix. Average capped proposals within the selected suffix before projection. This uses only scalar losses on the training stream. A late change within the last eight batches may still be missed.

For each method project the final average once. Keep each weight vector, all test predictions, every block loss and the chosen count. Measure the empirical damping via the negative mean trace over the three commands divided by four. This is nonnegative for any feasible solution and zero under pure rotation. A bias towards damping is plausible when each candidate estimate has a symmetric estimation error around a true zero eigenvalue. The actual updates can also be biased in other ways.

3,456 forecast sets on two low-priority single-thread CPU workers. Allow 15 minutes each including exact replay and 1 GiB of private space. No GPU.
