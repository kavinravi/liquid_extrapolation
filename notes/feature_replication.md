# Replication with unknown evidence from two channels

15 December 2026 UTC. The [one-seed pilot](feature_pilot.md) is development data. In Axes, terminal Weak RMSE was .0396 for Stein Feedback, .0838 for Raw Feedback and .0303 for the table with Stein Feedback. On Wave the first two reached .329 and .536 and the table reached .288. Rotated table Feedback had .579 on Radial. Test these choices with independent training and evaluation histories. The four tests are four observation models of the **same** latent process, including one change of coordinates. The mechanism proposed in [the derivation](feature.md) predicts a growing effect of a nonzero intercept with finer grids. It does not guarantee a particular result at 256 observations.

## Protocol

Retain all 20 arms of the pilot, identical data laws, training, ID checks and loss definitions. Use 16 [new seeds](../configs/feature_replication.json). Repeatedly draw 16 distinct integers from 26700 through 27699 with NumPy default_rng(2407604), sorting each set. Accept the first set with 16 system–seed combinations per worker and three through five per system on every worker (draw 56,183). This only balances the harness hash allocation. Use 128 independent test sequences per split within each seed. Fit and retain the histories, labels, checkpoints, predictions, update losses, time and peak allocation for all 1,280 trials. Verify independent replay of every output. Run paired comparisons only once training data, posterior labels and replay are checked.

Use terminal posterior RMSE on Weak, with Mild for direction. Also report ID, Uneven, Long and Coarse and the sign loss separately. In each of the four systems compare the following 36 candidate–control pairs.

1. Late Stein Feedback against every other arm (19).
2. Direct Feedback against the other five early replacements (5).
3. Table Stein Feedback against table Raw Feedback, table Rotated Feedback and table Stein Linear (3).
4. In each of late Feedback, late Linear and table Feedback compare Rotated against Raw (3).
5. Late Stein Linear against Raw Linear and Rotated Linear (2).
6. Late Raw Feedback against early Feedback and late Raw Linear (2).
7. Late Stein Disk against late Stein Linear and late Stein Liquid against late Stein GRU (2).

Use the [placement family criteria](innovation_replication.md#planned-comparisons), replacing the 46 pairs by these 36. Benefit is control minus candidate. Apply one Holm correction to 288 two-sided tests of Weak benefit and of Weak benefit minus ID benefit across four systems. Ineligible pairs get probability one. Require both models to pass ID for all 16 seeds on first attempts, positive lower marginal paired 95% Student bound, corrected probability below .05, at least .01 and 10% improvement and no reversal on Mild. Require the additional test, its positive lower endpoint and at least .01 difference for a larger advantage on Weak.

## Mechanism diagnostics

For each learned score, measure its null mean, standard deviation and correlation with the standardized generating score by product quadrature, using 64 nodes per coordinate and checking against 48. Evaluate using the floating-point weights promoted to double. Inspect the absolute correlation because the training loss is invariant to reversing both the score and the applied gain. For each table also save gains, rates and combined direction, root mean square score error and standardized bias. Save the learned score parameters with the compact diagnostic records to permit checks on other noise laws.

For the three Raw models repeat the ID, Mild and Weak predictions with **only** the fitted intercept removed. Use the population expectation of the fitted nonlinear function under the known noise law, estimated by the same quadrature. Check against the unmodified model in the same arithmetic and save both before comparing with the original predictions. This test uses the noise law even though the pilot Raw model trained without that information. These within-model checks are descriptive.

## Resources

The [original GPU architecture program](sweep_protocol.md) has used about 23 of its 24 GPU-worker hours. Close it with the recorded filter timings. This separate follow-up is motivated by the pilot effect and covers all pilot arms, including adverse cases and inexpensive controls. Set a further limit of **four GPU-worker hours total**, 15 GiB scratch and 10 GiB compressed. Allow up to 46 minutes for fitting on each of four available ML2 RTX PRO 6000 cards, with the balance for preflight, replay and contention checks. Earlier 768-update panels suggest several seconds per fit. Check measured throughput in this panel. Use one low-priority CPU thread with GPUs hidden for the diagnostics. Check the archive and every exported file. No local GPU work.
