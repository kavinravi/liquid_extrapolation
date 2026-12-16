# One noisy late observation per initial state

15 December 2026 UTC. Statistical development pilot, seed 47491. No neural training. Test a direct estimate of a missing short transition from the [shifted weight identity](endpoint_rates.md). The rate theorem concerns the worst case over functions. A particular smoother and a finite collection of fields need not exhibit those exact exponents. In particular, the velocities below depend on the problem size in two families and the fitted constant is a useful practical control.

## Data

Take $n=2^{10},2^{13},2^{16},2^{19}$. For each $n$ draw fresh independent uniform starts $x$ on the unit circle, durations $r$ uniform on $[1,2]$, and standard normals using NumPy default_rng([47473,seed,log2 n]). Observe $G_r(x)-x$ plus independent Gaussian noise at standard deviation either 0.01 or 0.05. Share starts, durations and standardized noise across fields and noise levels. Retain the standard normals. Each measured response is used only for its own system and noise level. Score squared displacement error on 256 equispaced new points using analytic motion with no added noise. Query at $1/1024,1/128,1/32,1/8,1/4,1/2$ and at the predicted change of regime $n^{-1/7}$. Retain any repeats with labels.

Use $G_r(x)=H^{-1}(H(x)+cr)$ with the increasing lift of $H$. Check every inverse residual. Instantaneous speed is $c/H'(x)$.

* **Smooth**. Use default_rng([47479,seed]) for three uniform phases then speed uniform on $[.20,.32]$. Set $H(x)=x+\sum_{j=1}^3 a_j\sin(2\pi(jx+p_j))/(2\pi j)$ with $a=(.25,.12,.07)$. The field is fixed across sizes.
* **Small** and **Large**. Use the [polynomial bump](endpoint_rate_check.md) in every interval of a partition of size $k$. Set $H(x)=x+.08\,b_j\psi(kx-j)/(ck^3)$ in interval $j$, with independent equiprobable signs from default_rng([47483,seed,log2 n,case]) where case is zero for Small and one for Large. Take $k=\lceil n^{1/7}\rceil,c=.10$ for Small and $k=\lceil(n/4)^{1/5}\rceil,c=.20/k$ for Large. These are smooth disturbances near the two scales used in the lower bound. They are **not** a simulation of the exact one-bit testing argument, which uses a different amplitude and zero-or-one bits.

## Estimation

Fit one scalar drift $b=\sum rY/\sum r^2$ per field and noise level. Remove $br$ and restore the corresponding $bt$ at each query time $t$. Build Fourier series from empirical moments in the starting point using the normalized weight $w(r)=12z(1-z)$ with $z=2(r-1)$ in $[0,1]$, zero outside, and its shifts $w(r-t)$. The derivative at zero uses $-w'(r)$. No observations exist outside the late interval. For integer cutoff $K$ retain full weights up to $K$, taper linearly to zero at $2K$. Use
$$
 K(t)=\operatorname{round}\big(\max(n^{1/7},(nt^2)^{1/5})\big).
$$
Also test half and twice the scale before rounding, minimum one, and the query-independent $K=\operatorname{round}(n^{1/5})$. Do not select a cutoff separately by task or seed.

1. Compute the two Fourier fits on the **same** observations. Invert the base average on a uniform 4,096-point grid. Clip its finite-difference slopes to $[.25,4]$ and renormalize the slopes to unit mean, with zero intercept. Add the estimated average difference plus $bt$ to this adjusted coordinate and use the lifted piecewise linear inverse. The common intercept cancels. Record the fraction of clipped intervals. Repeat at all four cutoffs.
2. At the default cutoff, use the first half of observations for both fits. Also keep that base fit and use only the second half for its shift. These use the same number of examples per mean. The split control loses cancellation from reusing the observations. Both use the same drift from all records.
3. At the default zero-time cutoff, estimate velocity by dividing the derivative-weighted mean plus $b$ by the centered finite-difference derivative of the adjusted base coordinate. Compare $t$ times that velocity and the integrated velocity via periodic piecewise linear interpolation and RK4 with maximum step 1/128. Repeat with half the step to diagnose solver error.
4. Use the training-fitted constant and the zero displacement as controls. Keep the underlying estimate, velocity error and queries in the same physical units throughout.

Evaluate all 1,680 panels, including duplicate cutoffs when rounding gives the same result. Preserve raw labels and exact targets, frequency and time settings, weights or sufficient moments, per-point predictions, solver refinement, timing, scores and hashes. Replay everything except wall times. Budget two single-thread CPU passes, GPUs disabled, up to 15 minutes and 2 GiB private storage. Inspect this excluded seed before designing a separate replication.
