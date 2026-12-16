# Numerical checks for the noisy late-observation bounds

15 December 2026 UTC. The [proof](endpoint_rates.md) concerns expected integrated **squared** error and a supremum over smooth periodic velocities. A fixed finite-dimensional pilot need not exhibit the worst exponent. Check its underlying mechanisms separately in dimension one. Use only analytic or tightly inverted coordinate changes. Record all rates as numerical diagnostics. Independent draws and plotted slopes do not substitute for the proof.

## A pair of hard alternatives

Set $d=1$, $s=2$. For one cube (interval) use a localized bump $\psi(z)=z^4(1-z)^4(z-1/2)256$ for $0<z<1$ and zero outside. Its first three derivatives extend continuously. Use the identity displacement as control and the coordinate change $H(x)=x+\lambda\psi(kx)/(c k^3)$ in the first of $k$ intervals, with a periodic extension. Set $c=.10\min(1,1/(kt))$, $\lambda=.003$ and fixed per-coordinate Gaussian standard deviation $.01$. These scales control the prefactor in the information bound and the derivative of the coordinate change. Check its minimum slope and the inverse residual. Log the average relative entropy for a single flipped bit, and the total velocity and query separation obtained by multiplying the one-bit integrated squared distances by $k$. The other $k-1$ intervals are left unperturbed in this check.

Use sample sizes $2^j$ for $j=7,10,\ldots,40$, and queries $t=2^{-m}$ for $m=0,\ldots,13$, plus the predicted transition $t=n^{-1/7}$. Include the continuous exponents and round $k$ as in the lower bound. Compute all integrals using the periodic support of the bumped coordinate and its inverse. Average over the unit duration range. Compare with a refined quadrature. For every configuration report the normalized separation and information, including the full range. The enormous sample sizes here enter only as scalars in an information integral. No samples of those sizes are drawn.

## Evaluating the upper bound

Use a separate experiment specification before collecting any noisy training examples. Keep these data distinct from the deterministic integration checks. The [shifted-weight pilot](endpoint_shift.md) establishes an implementation check on nearly exact two-dimensional flows with a stronger finite regression prior.

## Budget

For the deterministic calculation, two passes with all GPUs hidden on one low-priority CPU, at most ten minutes, 512 MiB. Save both grids, all computed summaries, timing, source hashes and exact per-site integrands or factorizations needed to recompute them. Compare the refined and coarse results, and check by direct quadrature on a subset.
