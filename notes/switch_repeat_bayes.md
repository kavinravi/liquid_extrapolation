# Measuring the value of repeated initial conditions

15 December 2026. [Risk calculation](switch_repeats.md) · [Exact posterior](../scripts/switch_repeat_bayes.py)

## Two possible dynamics

Use $d=2$, $p=1$, $\beta=1/8$. The initial raw input $x$ is uniform on $[0,1]$. Put a positive sine half-wave of height $\sqrt6$ on each of the first two thirds, zero elsewhere, to get $\phi_1,\phi_2$. Split the last third into $J$ equal cells. On each put the same wave rescaled to its cell, with independent fair sign $\theta_j$. Denote the sum of signed waves by $\psi_\theta$. All three functions have norm one and disjoint support. For example on the middle third $\phi_2(x)=\sqrt6\sin(\pi(3x-1))$.

Use $n$ labels, repeating each independently drawn starting value $R$ times in identical blocks. Independently pick a direction uniformly in $\{-1,1\}$ and a duration uniformly on $[.5,1]$ for each observation. Write $t$ for the signed duration. Add independent unit Gaussian measurement noise. The two systems are equally likely.

$$
 f_0(x,t)=\phi_1(x)\cos(\omega t)+\phi_2(x)\sin(\omega t),
$$
$$
 f_1(x,t)=\phi_1(x)\cos(\omega t/c)+
       (c\phi_2(x)+\nu\psi_\theta(x))\sin(\omega t/c),\qquad c=\sqrt{1-\nu^2}.
$$
These are the sensor readings for two opposite skew generators. The latent coordinates are orthonormal in either world. Use the following numerical parameters with $K$ a **design parameter of the two worlds**, separate from the actual repeat count.
$$
 J=n/K,\quad\omega=.75 n^{-1/8}K^{-3/8},\quad
 \nu=.8 J^{-1/8},\quad H=n^{3/8}K^{1/8}.
$$
The Hölder norm stays bounded because $\nu J^{1/8}$ is fixed. Report two comparisons.

* **Same pair.** Set $K=1$ while changing $R$. This tests whether observations at the same raw inputs help recognize the difference that is difficult at one reading per input.
* **Moving pair.** Set $K=R$. As the repeat count grows, test a different alternative at the horizon and speed for its measurement budget. Now $H\omega\nu^2=.48$ and $nR(\omega\nu)^4=.6^4$. This illustrates the lower-bound construction. The learner knows the two possible systems and their parameter values, including $K$. Only the bit and signs are hidden. This experiment does not train a neural model or prove minimax optimality.

Pair the base and alternative for each independent draw. Share the input stream, times and noise across designs at a fixed $n$, using the first $n/R$ raw inputs and repeating each $R$ times. Share the first $J$ latent signs. The two comparisons reuse the same calculation at $R=1$.

## Calculating the best forecast for the prior

Outside the sign cells use the Gaussian log likelihood ratio of the two known means. Inside a cell write $b_i$ for the alternative mean with positive sign. The base mean is zero. Let $z_j=\sum_{i\in j} b_i y_i$. Integrating out the sign contributes $\log\cosh(z_j)-\sum_{i\in j}b_i^2/2$ to the log likelihood ratio. The conditional sign mean in the alternative is $\tanh z_j$. The posterior probability $P$ of the alternative is the logistic transform of the summed log ratio.

**Bayes** uses this probability and these conditional sign means. **Prior** has no observations. **Common** only sees readings outside the sign region. **Bit** knows the correct world but must learn the signs. **Signs** is given the sign vector even in the base model and must learn the world. Both privileged methods are diagnostics. Report errors in predicting the two noiseless systems at signed time one and at $H/2,H,2H$. Compute the exact integral of squared prediction error over the whole input domain. The coordinates for the first two waves have unit weight. Each local sine wave has squared norm $1/J$.

Use as a primary diagnostic $4P(1-P)$. It is the fraction of prior squared error remaining for the part of the forecast on the first two waves, conditional on the readings, when those two forecasts differ. It is also the posterior variance of a sign coding the world. This normalization avoids a division by a small change when the two angles almost coincide. A low value means that a learner knowing the family can usually tell the worlds apart. A high mean implies irreducible uncertainty for any predictor on this prior. On the full input interval also report posterior squared error, actual errors, world classification errors and raw log likelihoods. Keep individual scores for all methods.

## Pilot

Use 16 draws 58081–58096. For $n=4096,16384$ use $R=1,4,16,64,256,1024,4096,n$ without duplication. No tests on these draws. Save the input variables, signs, noise, both sets of scalar observations, sign scores and each result, then replay. The first dry run at 58079 took about .10 seconds per draw of all three example sizes through 65,536 before file writes. Allow a single low-priority CPU thread for five minutes, and 256 MiB private storage for the two-size pilot. No GPU.
