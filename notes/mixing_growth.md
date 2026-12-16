# Calibrating the growth law directly from the command distribution

16 December 2026 UTC. [Growth proof](mixing_spectrum.md) · [Calculation](../scripts/mixing_growth.py) · [Reset-noise comparison](mixing_sensitivity.md)

The half-error point from the start noise calculation moved five steps every time the standard deviation was halved for $2\le D\le1024$. Obtain the long-run slope independently of any forecast errors. Specifically, the theorem implies a leading horizon of $(\log 2)/\lambda$ commands per extra binary digit of precision **per angle**. It allows order-one departures in the increment from any particular doubling.

## Two Poisson equations

On the projective circle write $T$ for a random shear's direction map, $P$ for averaging under that map, $\xi$ for log expansion and $\pi$ for the invariant law. Solve
$$
 h-Ph+\lambda=\mathbb E\xi,\qquad
 g-Pg+\nu^2=\mathbb E\left[\xi+h(T)-h-\lambda\right]^2 .
$$
The second equation uses the full one-step correction to account for temporal correlation. Both solutions may be chosen invariant under reflections and exchanges of coordinates by averaging their transforms. Use trial functions with terms $\cos(4j\theta)$ for $1\le j<k$, arbitrary constants set to zero. The reserved coefficient at $j=0$ in each system is the scalar $\lambda$ or $\nu^2$. Evaluate each equation at $k$ midpoint angles between 0 and $\pi/4$. Use $8k$ Gegenbauer nodes with parameter 2 for the weight proportional to $(1-z^2/9)^{3/2}$ on the shear interval $[-3,3]$. Solve the two square systems in that order without needing an invariant density. Test on a second grid with endpoints and 33 more nodes.

## An independent numerical error estimate

Write $h_0,g_0,\lambda_0,v_0$ for the trial results. Let $\epsilon_1,\epsilon_2$ bound the two **uniform** residuals when the same trial values are used throughout. Averaging against $\pi$ gives $|\lambda-\lambda_0|\le\epsilon_1$. In one step the direction kernel dominates a common measure of mass at least
$$
 \delta=(1.25-.8)\cdot .5\cdot .64\cdot\frac8{9\pi}(1-.75^2)^{3/2}.
$$
Indeed hold a largest coordinate. The outgoing slope in that chart has density given by translating the control marginal by at most one. For slopes in $[.8,1.25]$ in a common chart the reciprocal also lies in that interval and its Jacobian is at least .64. The required control is at most 2.25 in absolute value. The oscillation seminorm contracts under $P$ by at least this common fraction. Thus the oscillation of $h-h_0$ is at most $2\epsilon_1/\delta$ by the first equation. Averaging the second and using the reverse triangle inequality in joint $L^2$ gives
$$
 |\nu-\sqrt{v_0}|\le \epsilon_1(1+2/\delta)+\epsilon_2/\sqrt{v_0}.
$$

To estimate the residuals by a different calculation substitute $z=3\cos\phi$ with uniform $\phi$ on a full period and weight $(8/3)\sin^4\phi$. Average on $p$ equally spaced nodes. Evaluate the two residuals at $n+1$ equally spaced angles on $[0,\pi/4]$ via Chebyshev recurrence using the identity $\cos(4\theta)=1-8x^2y^2/(x^2+y^2)^2$. Recover cosine coefficients by a type-I transform. The sum of their absolute values bounds the interpolant's supremum.

The following allowances account for unsampled angles and integration in exact arithmetic. Each series including its reserved constant has coefficient absolute sum less than one, checked in the code. Treat **one variable at a time** as complex. Use strip width .01 for $\theta$ or .036 for $\phi$. Each of the two numbers $w_\pm=x'\pm i y'$ for the outgoing vector changes by a fraction below .12 relative to its modulus at the real argument. For the first strip the bound is $s^2(e^{.01}-1)$ by decomposing the imaginary-angle perturbation into the original direction and its perpendicular, with $s=(3+\sqrt{13})/2$. For the second strip it is $3(e^{.036}-1)$ since the held coordinate has magnitude no greater than the outgoing norm. Thus $w_\pm$ stay nonzero, $\tfrac12\log(w_+w_-)$ extends with modulus at most $\log s-\log(.88)$, and each fourth harmonic of order $j$ is a half sum of the two reciprocal ratios raised to $2j$. Its modulus is at most $(1.12/.88)^{2j}$. This also bounds each incoming harmonic. A common upper bound on either integrand including the weight is therefore
$$
 M=128(1.12/.88)^{4(k-1)} .
$$

Translate the Fourier integral to the appropriate edge of the strip. In $\phi$ a coefficient of index $j$ has absolute value at most $M e^{-.036|j|}$. Only nonzero multiples of $p$ alias to the mean, costing at most $2M/(e^{.036p}-1)$ at each angle. The coefficient absolute sum of the resulting interpolation error is bounded by twice that amount times $n+1$. The exact averaged residual in $\theta$ has period $\pi/2$ and is even, so its $j$th cosine coefficient is bounded by $2M e^{-.04j}$ for $j>0$. Each omitted cosine aliases to one retained cosine on the grid. The uniform difference from exact interpolation is at most $4M e^{-.04(n+1)}/(1-e^{-.04})$. Add both allowances to each computed coefficient absolute sum.

This is a numerical accuracy check, with no formal bound for floating-point arithmetic. The linear solves themselves need no separate condition number guarantee if the resulting residuals are small. A three-test check covered one-step moments, the independent residuals and reconstruction, and invalid coefficients.

Use $k=4,8,16,32,64,96,128,192$ and the independent check at $64,128,192$ with $n=36k+512,\ p=40k+512$. On 128 terms the timing run took about six seconds. Save all fitted coefficients and residuals. Allow one low-priority CPU process ten minutes including replay and 5 MiB of private arrays.
