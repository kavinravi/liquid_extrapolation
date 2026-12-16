# Projection convergence and mean drift

15 December 2026 UTC. A development check after [the resolution run](endpoint_resolution.md). The four largest projection spaces reached the iteration cap. The bandwidth-twelve fits on oblique flows were particularly affected. The leading constant drift in displacement is proportional to time and belongs to the regression space. Its estimation should have no influence in exact ordinary least squares if included again after regression. It can matter when the system is ill-conditioned and the solution is approximate.

Use only seed 45991. Reuse all four spaces reaching the cap, the same variable observations, the same pointwise solver on 64 by 64 sites and the same query groups. Use two velocity bandwidths, four and eight. Test three changes to the regressor.

* Increase the cap from 96 to 512, keeping the original relative threshold.
* Fit a constant drift at training times by least squares on those observations. Regress on the residual, restore that contribution exactly and retain the original 96 steps.
* Apply both changes.

No change in the scientific estimand. The finite-iteration methods can yield different coefficients even when the normal residuals are similar. Record trajectory pairs, timing, coefficients and residual paths. Two exact passes on CPU with GPUs hidden, one single-thread worker, 15 minutes and 2 GiB.
