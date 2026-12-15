# Fitting a common clock from two measured steps

The [discrete construction](transport.md) composes signed powers of two matrices. For exact invertible maps it also works when eigenvectors cannot be separated. With fitted maps it can severely amplify small errors. Here is a different calculation for the narrower case of diagonalizable linear systems. It is applied **separately within each mode**. There is no assumption that different modes commute.

For background, [Yue et al.](https://arxiv.org/pdf/1605.06973) analyze ambiguity in continuous-time system identification through matrix logarithms. [VEXPA](https://arxiv.org/pdf/1709.04281#page=13) uses coprime subsampling and shifts to estimate exponential components and discusses noise amplification with large Bézout coefficients. Coprime sampling, complex phase unwrapping and the use of more than one rate to resolve aliases all have prior art. What we test is their role in extrapolation after fitting a possibly oversized switched state model with a single observed output.

## Getting a stable representative

Consider the same fixed-mode map for two durations $d=31,33$ measured in ticks,

$$x'=A_d x+b_d u,\qquad A_d=\exp(dG),\quad b_d=(I-A_d)c.$$

The scalar drive $u$ is held fixed for each whole command. With exact maps and a simple spectrum of $(A_{31}+A_{33})/2$, its matrix of right eigenvectors $V$ diagonalizes both transitions. This follows because both commute with the mean and each eigenspace of the mean is one-dimensional. In the fitted case diagonalize the mean once and use the diagonal of $V^{-1} A_d V$. This is an approximation and a poor eigenbasis can make it inaccurate. It pairs the two samples of each inferred mode without an assignment step.

Write a corresponding pair of multipliers $z_{31},z_{33}$, their principal angles $\phi_d$, and $N=31^2+33^2=2050$. For a single complex eigenmode estimate the growth per tick as

$$a=\min\left(0,\frac{31\log|z_{31}|+33\log|z_{33}|}{N}\right).$$

The limit of zero growth is a modeling assumption. For rotation, minimize

$$\sum_{d\in\{31,33\}}(\phi_d+2\pi n_d-d\omega)^2$$

over the two integers and real $\omega$. For fixed integers the minimizer is the weighted projection $\hat\omega=\sum_d d(\phi_d+2\pi n_d)/N$. The residual sum of squares is
$$\frac{[33\phi_{31}-31\phi_{33}-2\pi(31 n_{33}-33 n_{31})]^2}{N}.$$
Every integer is attainable in parentheses. Round $(33\phi_{31}-31\phi_{33})/(2\pi)$ to $k$, choose $n_{31}=-16k$ modulo 31 in $[-15,15]$, then $n_{33}=(k+33 n_{31})/31$. Any other solution for this $k$ shifts $\hat\omega$ by a whole turn per tick. This is immaterial on the tick lattice. A tie can give two distinct solutions. The slow comparison fixes both integers to zero. An isolated real mode cannot rotate and gets frequency zero. A negative real observation in that case is incompatible with this assumption. We count it and use its magnitude for decay.

Let $\alpha_d=1-\exp(d(a+i\hat\omega))$. For that component estimate $c$ in modal coordinates by complex least squares on $(V^{-1}b_d)_j=\alpha_d c_j$. If both coefficients are zero use the minimum-norm solution zero. Transform the resulting maps back through $V$ before changing the mode or the drive. That last step maintains a common state basis over the whole trajectory. See the [implementation](../scripts/modal.py).

## What the conditional noise guarantee says

Suppose the two estimated phases in **one correctly paired mode** differ from the true phases, modulo $2\pi$, by $\epsilon_{31}$ and $\epsilon_{33}$. The intended integer wins if

$$|33\epsilon_{31}-31\epsilon_{33}|<\pi.$$

Thus a sufficient worst-case bound is $\max|\epsilon_d|<\pi/64$, about 0.0491 radians. On that event the frequency error modulo $2\pi$ is $(31\epsilon_{31}+33\epsilon_{33})/2050$. At 32 ticks the phase error from the estimated frequency is at most $(2048/2050)\max|\epsilon_d|$. At the same time, direct signed powers with exponents 17 and −15 have worst-case gain 32 on unwrapped phase error. Conditional on correct pairing this gives a concrete stability advantage in a small-noise regime. Crossing the branch boundary can cost almost half a turn at 32 ticks even for phase perturbations of about 0.05 radians with opposite signs.

These bounds concern phase samples. They **do not bound** eigenvector estimation, discarded directions, input maps, hidden-state reconstruction or error after many switches. Multiple stable mode matrices can have unstable products. A repeated eigenvalue of the mean, an ill-conditioned basis, very small sampled eigenvalues, or a drift without an equilibrium can all invalidate the assumptions. The [tests](../tests/test_modal.py) cover phase wrapping, a branch failure above threshold, exact changes of basis, and an independent length-five scalar realization.

## A training-data control

The [short-response method](realization.md) generalizes to higher order. Estimate all 1,364 moments of length one through five by regression. Use 20 prefixes of lengths one and two and 21 suffixes of lengths zero through two. The common matrix is 21 by 20. Four inserted-action versions of this matrix need at most five labels per training example. Truncate its SVD to the true dimension for a privileged comparison. This is the same common-basis argument when the matrix has the required rank. Noisy labels spread singular mass onto the remaining coordinates. Measure its prediction accuracy both with signed composition and after phase estimation.
