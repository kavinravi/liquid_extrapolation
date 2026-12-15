# Varying state dimension and noisy labels

14 December 2026 UTC. This development follow-up uses new random draws after seeing the [two-state projection](balance.md). We found that the 1% rule selected two states on every two-state case. The central question is whether a common dimension rule can help **without being told the order**. Also test an alternative to inverting estimated matrices and a directly fitted continuous generator.

## Cases

For every seed draw four laws with dimensions 1, 3, 4 and 6. Each law has two modes. Within mode $m$ the system has the exact solution

$$x'=c_m u+\exp(t G_m)(x-c_m u),\qquad y'=x'_1.$$

Here $u$ is a constant drive, $t$ is duration in nominal intervals, $x_0=0$, and the output is the first coordinate only. The [law generator](../orders/__init__.py) starts with blocks that contract at a random rate between 0.16 and 0.49 and rotate at a random speed from a band for that mode and pair. An odd remaining scalar just decays. The first pair in the second mode has a further full turn per nominal interval. Each mode has its own orthogonal change of basis and center, so switching need not commute. Draws vary with seed and dimension. Check all time grids against composition of the **true** maps. Retain the explicit matrices and parameters in the result archive.

Repeat with clean labels and with independent zero-mean Gaussian measurement error of standard deviation 0.01 on **training labels only**. Both share commands, initialization and clean evaluation. Inputs are bitwise identical. All commands, clocks and scores use [the earlier scalar convention](latent.md). Training grids use 31 and 33 ticks and the nominal duration is 32. Score ID, 1×, 1.125×, 1.5×, 2×, 4.5× and mixed times, using 192 paths per endpoint, 24 commands per path. Each seed draws the common inputs, the system parameters and the initial weights. We train separately for each law and label setting. This study has 12 blocks, not 96 independent draws.

## Methods

Fit the [standardized-time Transformer](time_input.md) with SwiGLU, GRU and full feedback. Compare the learned [discrete switched maps](latent.md) at dimension eight and at the true dimension, the latter a privileged baseline. Fit an eight-dimensional continuous alternative using $G_m=K_m-K_m^\top-B_m B_m^\top$ with independent centers, exact matrix exponentials and the same scalar readout. This enforces contraction in a common coordinate system and a common clock within each mode. Initialize $K_m$ and deviations of $B_m$ from $0.65I$ at three times independent normal weights of standard deviation 0.005. Initialize the centers around 0.4 plus four times such weights. This is a strong prior with a slow initialization. Optimizing at two close measurement times need not discover the fast branch. Use 384 updates of 64 examples each, common schedule. Archive every trace and verify successes and numerical failures.

Starting from the **same fitted eight-dimensional discrete weights**, apply the unchanged [24-step reduction](balance.md) with a relative threshold of 1%. For comparison retain all eight, force two, keep the exact dimension or use 0.1% or 5%. Score in float64 and retain the original float32 outcomes separately. Record the full singular spectrum. Keep every failure, including those with a usable model on disk.

Explore a joint spectral fit to the two durations as well. Diagonalize the mean transition of each mode. In that basis use the paired diagonal entries at 31 and 33. Estimate a common complex log per tick by least squares on log magnitudes and phases after choosing the two integer turns for minimum disagreement, restricting growth to be nonpositive. For the slow control use no turn correction. Give single real directions positive exponential retentions. Fit each equilibrium in this basis to both projected input columns. Predict all intervals directly in the original common state basis. Record numerical failures, basis condition numbers, residuals, raw and reduced controls. This uses a diagonalizability and stability bias. As a separate data-based baseline estimate a realization at the known dimension by short word regression on training labels through length five.

## Decisions before training

For comparison across different scales and diverging predictions use $e=\min(1,\mathrm{RMSE}/\mathrm{RMS}(y))$ per bank. Nonfinite predictions or missing coefficients score one. A fit that fails the original rollout but has weights is still eligible for weight-based repair. Require the resulting method to qualify on its own ID predictions in all 48 cases per label condition, using the same half-zero threshold as the harness. Show the unclipped RMSE distribution, maximum, count above ten times zero or nonfinite, number of ID failures and rank recovery separately. No claim of a reduction in average uncapped error follows from this score.

Average the four dimensionalities within each seed, then pair the twelve block means. Use two-sided exact sign reversals with Holm within each family, and individual paired 95% Student intervals on control minus candidate. Require lower limit above zero, adjusted p below 0.05, at least 10% improvement over control mean, no reversal on the mixed endpoint, and no affected restarts. Report comparisons with weak or failed controls as diagnostic.

1. At **1×**, test 1% reduction before signed composition against retaining all eight and forcing two, separately for clean and noisy labels. Four comparisons. This is an interpolation on time and a stability test. Count correct orders and unusable cases before and after reduction.
2. At **1.5×**, test the two-duration phase fit after 1% reduction against the same reduction with signed composition, the slow control, and the directly fitted continuous model. Six comparisons. The latter has a different architecture. The slow comparison isolates branch choice.

Everything else is descriptive. No hyperparameter selection from the test banks. Earlier high/low oscillator results and the two-state projection motivated this design. No claim of independent final confirmation.
