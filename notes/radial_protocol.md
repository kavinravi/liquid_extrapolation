# Do safe fractional updates survive learning?

14 December 2026 UTC. Prospective comparison following the [root calculation](roots.md), the [fixed-rate study](fractional_replication.md) and the [implicit numerical check](implicit.md). The four synthetic tasks have already been used for development. This tests mechanisms on the **same training and evaluation cases**. No new access to previous final sets or measured test sets. Use a single low-priority CPU thread with a 120-minute limit and allow up to 8 GiB of additional storage.

## Cells

Use [the same shared encoder and state-only linear head](structured.md), width 32, 384 updates of batch 64, warmup 24, 192 evaluation sequences and the 12 fitting seeds already used in the fixed-rate study. Verify the input and target hashes of every case bank. Log every loss, checkpoint and prediction. The [new models](../configs/radial.json) have the [radial map](roots.md) as the last recurrent component and never ingest a target. With orthogonal change of coordinates $Q$ and center $c$, the new state is $c+Q^\top F(Q(h-c))$. Implement as a displacement to avoid a basis round trip at zero time.

Context generates the center (tanh), pair frequencies ($2\tanh$), inner and outer slopes ($0.02+0.96\sigma(x+1.75)$), radius ($0.02+0.98\sigma(x-1)$) and a [Householder reflection](contractive.md). The two-layer SiLU network adjusts hidden size to approximately six times squared width in weights. The order constraint swaps the two slopes after projection, so no free parameters are discarded. Compare six models, 288 fresh fits.

* **Free** has independent slopes for every pair.
* **Fast** has $q\le p$ so the regular semigroup is nonexpansive.
* **Slow** has $q\ge p$ so its exact roots can expand. The full step remains a contraction.
* **Linear** sets $q=p$ and drops the threshold channel while resizing the hidden layer.
* **Fixed** uses the free law in a fixed basis.
* **Local** uses free pairs with the shared pointwise encoder and no attention.

The identical one-step implementation is used for all training and original-grid scoring. For every fitted model save predictions under six rules. Regular uses the semigroup differentiable at the center. Polygon uses the piecewise linear orbit clock. Implicit uses the direct formula for the collocation solve. Compare the two-call staged rule, ordinary Newton quadratic, and linear blend. Apply the appropriate number of full transitions first, and use the rule only for the remainder. At a mixed duration the batch may execute an unused branch. All alternatives share the exact endpoint code at the training grid. Compute in binary32, retaining actual predictions for replay. Require exact ID agreement with the saved checkpoint and root mean square mismatch below $10^{-4}$ on the double grid against two consecutive unit commands with the same input. A failed check invalidates interpretation.

## Criteria

Primary endpoint is open-loop RMSE under **0.5 nominal duration**. This isolates the regime of the [root theorem](roots.md). Also measure ID, mixed intervals, four times the number of mixed commands, double duration and 1.5 steps. The main paired family has 32 tests, eight per task.

1. Implicit free versus each of blend, staged, quadratic and regular free.
2. Polygon free versus regular free.
3. Regular free versus regular linear.
4. Regular fast versus regular slow.
5. Implicit free versus the earlier feedback model with Newton quadratic, after digest checks.

For each use all 12 matched training and evaluation seeds, control minus candidate RMSE, a 95% paired Student interval and two-sided exact sign reversals with Holm correction. Require all fits qualified on ID with no failed or retried comparison, finite scores and passed agreement checks, at least 10% reduction, a positive lower bound, adjusted $p<0.05$ and no mean reversal on either mixed split. Keep any invalid test in the family at $p=1$. Include the earlier event GRU, feedback and damped references. Interpret gains only alongside those controls. Training timing and full evaluation timing are descriptive.

Record the proportion of parameters with $q>\sqrt p$ on actual contexts and how often an actual half-step radius enters a differentiable expansion region. For this diagnostic the center and basis remain fixed. The root result is about the worst perturbation in one plane, and says little by itself about typical predictive accuracy or errors in the encoder. Use learned pairs, commands, positions and initial conditions as repeated observations, never as independent statistical seeds.
