# Inferring both motion and measurement

15 December 2026. [Readout pilot](readout_pilot.md) · [Weak equation](endpoint_identity.md) · [Implementation](../scripts/readout_fit.py)

Training-only control for the ten sensor tasks, using the archived inputs and their sole final reading, with the same ID and Switch cases. Never supply any other sensor value, any simulator trajectory, system name, initial speed or seed to the fit. The experimenter's code can use those values after fitting to score forecasts. This is a second estimation algorithm, with priors on periodic smoothness and the family of flows. All numerical work here is binary64. Test whether the velocity can be learned without using the correct sensor family, and separate this question from accuracy on the requested reading. Pilot only.

## Procedure

For each command take its 16,384 independent start, time and scalar triples. Sum the four time steps and discard all masked positions. Find the least squares projection of the scalar response on the product of spatial waves through 6 on each axis and normalized shifted Legendre polynomials through degree 13. Use the shared design Gram matrix, Cholesky and separate right hand sides. Only the sampling locations are shared between fits. Also test the corresponding raw moments. Use eight time weights $6(r-1)(2-r)\sqrt{2j+1}P_j(2r-3)$, $j=0,\ldots,7$. Weights of integral zero are allowed here because the linear part of the sensor and the centering velocity are zero. Take spatial tests with frequencies up to 4 per coordinate. The real and imaginary parts of the following equation give a real least squares problem,
$$
 \sum_p 2\pi i (k-p)^\top v_p
 \int w_j(r)\widehat F(k-p,r)\,dr
   =-\int w'_j(r)\widehat F(k,r)\,dr .
$$
Both integrals can be extracted exactly from the polynomial expansion. On the left use a constant drift plus an optional shear along $m=(-n_2,n_1)$ with one or two harmonics in $n\cdot x$. These are the two drift coordinates and up to four real cosine and sine coefficients per command. In the informed case $n=(1,0)$ for A and $(0,1)$ for B. In the unknown case choose for each command from these two directions plus $(1,1),(1,-1)$ by minimum residual before clipping. Retain singular values greater than .001 times the largest, set other components to zero and clip the coefficient vector per command to a ball of radius 3. Record the candidates, singular values, selected axes, clipping, training residuals and all estimates.

Evolve every start for its assigned command by the exact analytic integral at the **estimated** coefficients. Regress a common reading on the resulting coordinates. The usual span contains the first harmonics of $x,y,x+y$ (six coefficients). Wide permits arbitrary real Fourier modes through two per axis including a constant (25 coefficients). One keeps only the first harmonic of $x$ and is generally misspecified.

## Variants

| Label | Field and measurement |
| --- | --- |
| Sample | Empirical moments, two harmonics, informed axes, usual span |
| Single | Projected moments, only the first time weight, otherwise like Sample |
| Drift | Eight weights as usual, no shears |
| First | One shear harmonic |
| Project | Both harmonics and eight weights, informed axes, usual span |
| Discover | Choose each axis by the equation, otherwise as Project |
| Wide | Discover with the wide reading |
| One | Discover with only one coordinate in the fitted reading |
| Raw update | Project with subsequent corrections using empirical moments |
| Free rank | Project, but use a relative singular cutoff of $10^{-12}$ |

Record updates zero through three for Project, Discover, Wide, One and Raw update. Refit the reading each time. With the same original inverse and axes, form a weak system on the residual of the late sensor prediction. If $A_r,b_r$ denote the new columns and right hand side, add $A_0^\dagger(b_r-A_r\theta)$ and clip again. Use projected residuals except for Raw update. This is a reused-sample analogue of the [sensor cancellation identity](endpoint_identity.md#fitting-an-unknown-sensor-at-every-iteration). Finite-sample error, imperfect rank and a projected response invalidate any presumption of recovery from the population identity.

Save final sensor values, lifted coordinates, training errors at every stage, all fit inputs or verified input keys, and exact same-device replay. Score all nine evaluation conditions including ID. Report root mean squared scalar error and per-coordinate RMSE of the unobserved **lift**. Unwrapped displacements are additional diagnostics on what the field recovered. A periodic reading need never disambiguate these. Measure held-out sensor accuracy on a square grid of 32 by 32 starts independent of the observed times, and velocity there on both commands. For the two Blind worlds verify equality of every estimate and distinguish the two-world lower bound on paired RMSE from the unobservable error in the field. No confirmatory test is based on this seed.

Use at most 15 single-thread CPU minutes plus 15 to verify and 3 GiB. These are diagnostics of the existing pilot with no additional observations. The same observations are reused across algorithms. Timings for the design matrix and the simultaneous right hand sides must be reported separately from per-law work.
