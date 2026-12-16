# Selecting a model when the requested time has no labels

15 December 2026 UTC. Development seed 47491, after the [32 noisy draws](endpoint_noise_replication.md). Continue with their ten estimators because different data regimes favored the constant velocity, narrower spatial fits and integration. Train no new candidates in this pilot. Use only the [original pilot](endpoint_noisy.md) archive, excluding its short-time targets from scoring. Test the [late-data validation identity](endpoint_validation.md), including finite projection and numerical effects. The finite test approximations here are not calibrated hypothesis tests.

## Candidate maps

Take each method's displacement values at the 256 fixed grid points. Define a periodic piecewise linear displacement. To obtain an increasing degree-one map, clip discrete slopes of the full transition to $[.25,4]$, divide those slopes by their mean and integrate them. Choose the intercept to preserve mean displacement. Record how much each candidate changes, including its score before and after this operation using the exact motion **for evaluation only**. All selectors see the same adjusted maps. The derivative exists except at the sites, a null set for inversion on random starts. These maps need not obey the higher smoothness assumptions of the minimax result.

## Independent measurements

For each experiment size $2^j$ generate 32,768 new starts, durations and standardized normal errors as in the original pilot with default_rng([47641,seed,j]). Share the records across methods, fields and query times, and use the same base normal at the two noise levels. Take nested prefixes of lengths 128, 512, 2,048, 8,192 and 32,768. Each validation transition has one start and one observed displacement at a time in $[1,2]$. No rollout or true query result is supplied to a selector.

## Scores

Use the compact quadratic time weight from the original pilot. In [equation (2)](endpoint_validation.md#a-residual-with-observable-coefficients) use complex Fourier tests $e^{-2\pi i k x}$, summing both signs by doubling contributions from positive frequencies. Compute the known displacement coefficient by the discrete Fourier transform of the nodal values divided by 256, multiplied by $\operatorname{sinc}^2(k/256)$ for linear interpolation. The common drift $b$ fitted on training data supplies a control. Replace $Y$ by $Y-bT$ and subtract $bt$ from the zero-frequency deterministic coefficient. The changes cancel in expectation since $\int P_Q\phi=\int\phi$. Evaluate the candidate inverse and change of density exactly on its linear segments. Try three projection sizes, the ceiling of $\max(m^{1/6.5},(m t^2)^{1/4.5})$ at validation size $m$, twice it and four times it.

1. **Plug-in**. Use the squared norm of the empirical mean of $Z$.
2. **Pair**. Average inner products across all unequal records via the squared sum minus the diagonal, divided by $m(m-1)$. This estimates the squared norm of the expectation without a diagonal variance term.
3. **Halves**. Take the inner product between the means of the first and last halves. The two unbiased estimators may be negative.
4. **No drift control**. Repeat Pair with $b=0$.

Pick the minimum separately for every query, validation size and frequency cutoff with ties broken by the fixed [method order](../scripts/endpoint_noisy.py). Record the four scores for every candidate and the forecasts and squared errors of all selected maps. Compare the constant, full shared, narrow and integrated predictions and the selection with the best adjusted candidate by true query error. The oracle is used only to measure regret. Keep coefficient sums and squared moduli sufficient to reconstruct each score and all validation observations. Reproduce everything except timing in a separate pass on CPU. Budget one worker for up to 20 minutes and 3 GiB. Retain failures and change the design for new data only after checking this draw.
