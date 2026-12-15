# How many calibration readings support a longer test record?

15 December 2026 UTC. Compare the [power bound](signal_power.md) and the [extension to all powers between zero and one](irregular_filter.md#uniform-training-and-deployment-bound) with a known Gaussian calibration experiment. No network fitting here. Keep the model checks separate.

## Design

Let $h_0=1/16$, $\kappa=2$, $g=2$. At duration $h$, a signed calibration measurement is $g\sqrt h(h/h_0)^{p-1/2}+Z$. Use the two endpoints $h_\pm=h_0 e^{\pm D}$ and $N/2$ training measurements at each. After dividing by $\sqrt{h_\pm}$, generate the **two sufficient statistics directly** as
$$
 \overline X_\pm=g e^{\pm D(p-1/2)}+\sqrt{2/(Nh_\pm)}\,Z_\pm.
$$
This uses two Gaussian draws per calibration, including for large nominal $N$. Clip the means to $[e^{-.175},3 e^{.175}]$. Estimate log gain at $h_0$ by the average of the logarithms clipped to $[0,\log 3]$ and $p$ by $.5+$ the difference over $2D$, clipped to $[0,1]$. Test at $n$ readings in time one. Write $L=\log(nh_0)$, $v=g\exp((.5-p)L)$. Generate $X_i=v\theta_i/\sqrt{n}+Z_i$ with the [usual independent flips](evidence.md#experiment). The reference is the terminal posterior mean under the true law.

Use 32 independent seeds 26001 to 26032. Each draws eight independent pairs of calibration noises and eight independent test histories per pair, 256 calibrations and 2,048 histories per setting. Share each calibration noise across all settings, and each test noise and uniform within length. Retain inputs, signs, statistics, parameter estimates, predictions and reference derivatives. For compressed methods keep the measured sums and block boundaries. The known design and fitted parameters determine the weights. Raw records stay private.

* Primary grid at $p=1/2$. Use $n=256,1024,4096,16384$, $D=.035,.35$ and $N=2^j$ with $j=8,12,16,20,24,28,32,36$. At $n=16384$ also evaluate powers $0,.25,.75,1$ at $D=.35$, $j=8,16,24,32$.
* At each setting compare the fitted full posterior using all observations to two compressed versions with 8, 32 or 128 measurements, equal blocks or the [recent allocation](irregular_filter_test.md). Also evaluate these with known parameters. Use the whole record for the full posterior. The recent form uses the specified finite-budget truncation. These choices probe the two sources of error. They need not use the exact cutoff of the asymptotic existence proof.
* At true $p=.5$ also use the true $g$ and fixed deployment powers $0,.25,.375,.45,.49,.5,.51,.55,.625,.75,1$ at each length. For each prediction record mean squared distance to the full posterior, mean squared error on the actual sign, mean squared output and covariance with the sign estimated using the known zero mean of the sign.

## Predictions and checks

At $p=.5$ and large $N$, the first-order log gain variance is
$$
 V=\frac{(1+L/D)^2/h_-+(1-L/D)^2/h_+}{2Ng^2}.
$$
The expected full-filter excess MSE to first order is $V$ times the mean square of the terminal log-gain derivative. Check both predictions at $j=36$ for both spans and all lengths, using ratios of estimates to predictions. For comparisons between spans use paired differences. Also compare the MSE of the fixed deployment powers .49 and .51 to the same derivative factor times $(.01L)^2$. Compute marginal Student 95% intervals over seed averages for the ratios and the paired effects of shortening the span and of using the recent allocation. Save every estimate including adverse cases. Report fixed-grid behavior without interpreting a finite-length check as a minimax proof. Test the derivative by finite differences and the measured forecasts against independent full and compressed implementations.

Use one low-priority temporary CPU thread with all GPUs hidden. Allow 25 minutes and 8 GiB of private files.
