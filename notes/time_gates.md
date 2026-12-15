# Does changing a standard GRU gate suffice?

Frozen 14 December 2026 UTC before a [fresh 12-seed run](../configs/time_gates.json). The preceding [switching study](stage_check.md) and its [fixed-count timing check](partition.md) motivated this specific comparison. We know this synthetic law and its earlier results. The new bank tests reproduction under new draws. It cannot establish generality across systems.

## Four ways to expose the update gate to time

For a PyTorch GRU with pre-sigmoid update logit $z$, write $p=\sigma(-z)$. The old state gets weight $1-p$ and the proposal gets weight $p$. Let $t$ be the duration divided by 0.25. Use exactly the same trunk, GRU initialization, reset gate, proposal and readout, in every case embedding the actual duration and multiplying the residual output by it. Change only the mix in $h'=h+g(n-h)$.

| Rule | Proposal weight $g$ | Property |
| --- | --- | --- |
| Unit | $p$ | Standard GRU, sees time in the embedding |
| Power | $1-(1-p)^t$ | Exponential with rate softplus($-z$) |
| Odds | $tp/(1-p+tp)$ | Scale the proposal odds linearly, bounded |
| Linear | $tp$ | Scale the proposal linearly, permits overshoot |

All agree at unit duration, including gradients with respect to weights. Power alone composes under arbitrary subdivisions with logit and proposal **held fixed**. These depend on the evolving GRU state and Transformer context in the actual model. No exact composition claim applies to the complete network. [Unit tests](../tests/test_retime.py) compare forward and backward to PyTorch. [Implementation](../retime/__init__.py).

## Decision rule

Fit all four and five existing controls using 384 updates at width 32, common within-seed training examples, no refits or post-selection. Use 192 ordinary evaluation examples (case seed 913871). The harness reports its standard coarse dt2 comparisons to unit separately. In addition, generate four fresh 48-example banks under the original [partition protocol](partition.md), seeds 913901, 913911, 913921, 913931. Concatenate them before computing RMSE. Each example scores eight endpoints with 24 updates. The unordered durations per command are (0.20, 0.24, 0.28) on narrow and (0.04, 0.24, 0.44) on wide. Each example uses the same command sequence, ordering indices and reference under both grids. Include reversed orderings as before. No observed intermediate values.

Primary per-seed estimand for an ordered pair A, B is (wide − narrow) for A minus (wide − narrow) for B, in RMSE. A positive number favors B. Compare **unit vs power, unit vs odds, unit vs linear, linear vs power, odds vs power, constant vs two stage, power vs two stage, two stage vs no carry, liquid vs affine**. Use two-sided exact sign flips over 12 paired seeds with Holm correction over these nine tests, and unadjusted paired 95% Student intervals. A directional improvement must have all fits qualified on ID, adjusted p below 0.05, a lower bound above zero, a mean difference of at least 0.005, and lower absolute mean wide error. Also show raw narrow and wide errors to expose a poor, flat model. Do not interpret a nonsignificant gap as equivalence.

For diagnosis only, replace unit with power and vice versa at inference using the frozen fitted weights. Save all trajectories, including intermediate predictions. Report the ordinary long, dwell and coarse/fine time shifts as secondary. Never treat cases or the two orderings as independent training seeds. All original study final cases remain closed.
