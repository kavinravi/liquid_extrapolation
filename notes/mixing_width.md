# Finite-length error bounds for a linear state

16 December 2026 UTC. [Prediction problem](mixing.md) · [Power recursion](mixing_spectrum.md) · [Computation](../scripts/mixing_width.py) · [Checks](../tests/test_mixing_walk.py)

We grant the learner the true equations and all four phases. There is no fitting noise. Use strong controls ($A=3$) with the exact continuous test distribution. What is the smallest possible average error after a **finite** number of commands?

## Two different linear predictors

Let $T$ be the transition of the signed Fourier walk and let $p_t$ be its law. For a vector of nonnegative masses $p$, write $S_r(p)$ for the sum of its $r$ largest entries. The best affine readout of any $r$ fixed features of the starting point, with coefficients depending freely on all subsequent inputs, has risk
$$
 1-S_r(p_t).
$$
Indeed the random target has diagonal second moment with entries $p_t$ and every target has mean zero. Centering the feature space removes the intercept for free. Even if some features are not square integrable, intersect their affine span including constants with $L^2$ before centering. The trace bound on the explained power is attained by taking the leading modes. In real coordinates each conjugate pair gives two orthonormal sine and cosine features of the same power.

An affine state machine of width $r$ with command-dependent transitions and affine output is a subclass, provided the starting vector depends on the initial point and the learned law only. Thus the same figure is a **lower bound** for the state machine. Also, a streaming machine with $B$ bits has only $2^B$ indicators of the initial code. Its risk is at least the lower bound for $r=2^B$ even with unrestricted later updates and output. The same argument does not constrain a model that reads the initial angles again later using attention.

The linear machine can be constructed with $r_R=(2R+1)^2-1$ real coordinates by keeping the nonconstant frequencies of the square $[-R,R]^2$ and projecting there after every command. This [particular construction](mixing.md#from-growth-to-risk) has risk equal to the probability of leaving the square by time $t$. It gives an **upper bound** on optimal streaming affine risk when $r\ge r_R$. The linear machine may need large matrices, which are not part of this state-size accounting.

## Bounding the unknown infinite tail

Use a larger reference square of radius $D$. Start with mass $1/4$ on each signed unit axis. Let $a_t$ be the surviving subprobability vector and $b_t$ be the mass newly discarded at time $t$ with its landing locations intact. The identity
$$
 p_t=a_t+\sum_{i=1}^t T^{t-i}b_i
$$
follows by splitting paths at their first exit. Every transition is doubly stochastic. For every $p\ge0$, $S_r(Tp)\le S_r(p)$ by applying the transpose to a set indicator. The new weights are in $[0,1]$ and sum to $r$. Subadditivity thus gives
$$
 1-S_r(a_t)-\sum_{i=1}^t S_r(b_i)
 \ \le\ 1-S_r(p_t)\ \le\ 1-S_r(a_t).
$$
The sum of all discarded mass would usually be a poor replacement for the sum of leading discarded powers. The latter can be small even after most paths leave the reference square.

## Numerical implementation

For a held integer mode $l$ the shift characteristic function at $u$ is
$$
 \frac{8J_2(z)}{z^2},\qquad z=2Al\sin(u/2),
$$
with limiting value one. This follows by integrating the six-dimensional sphere marginal or expanding its even moments. Apply an even discrete Fourier convolution separately in each row, keeping only nonnegative indices. For one orientation the result at held magnitude $l$ and moving magnitude $k$ is $q_{lk}$ per signed mode. Averaging its retained square with the transpose gives the next $a$. Since $a_{00}=0$ and the square is symmetric, each value among the positive-index rows, including column zero, counts four times. For the exits $l>0,k>D$ each $q_{lk}/2$ counts eight times after the two orientations. The last column at half the transform period is its own negative so counts four times.

The period $2H$ satisfies $H\ge D+2AD+64$ with $D$ replaced by the actual square radius at each calculation. The probability of an affected bin in a step is at most
$$
 \epsilon_D=\frac{2(e/4)^{2(H-D)}}{1-(e/4)^2}.
$$
To see this, condition on radial magnitude and note that the signed-shift probabilities are $J_n(z')^2$ with $|z'|\le AD$. For integer $n\ge1$, $|J_n(z')|\le (|z'|/2)^n/n!$, from the integral representation as this factor times the characteristic function of a probability density proportional to $(1-u^2)^{n-1/2}$ on $[-1,1]$. Equivalently expand this integral and use even beta moments to get the Bessel series. For $n\ge H-D$ the bound is at most $(e/4)^n$. Couple the periodized and infinite first-exit processes. The probability of differing by step $t$ is at most $t\epsilon_D$. This controls any collection of retained and first-exit location events, including the optimizing selection of $r$ bins in each category. Subtract it on the risk lower side and add it on the upper side. The value can underflow at large radii. The tabulation is numerical, without interval certification of floating-point errors.

Use radii $1,2,4,\ldots,512$ and reference 1,024. Report their ten widths, plus all powers of two from four to $2^{20}$, at every length zero through 96. Also repeat all calculations with at least 25% extra requested padding before fast-length rounding. Require differences in aggregate masses, sorted powers and exit allowances below $10^{-10}$. Save every one-orientation array, signed-mass defect, clipped roundoff and elapsed time. The independent tests integrate the squared Bessel functions by radial quadrature and enumerate signed modes and exits directly at small radii. This is deterministic. There is no sampling interval or seed selection.

A timing run at radius 1,024 took 1.85 seconds including setup for three steps without output. Allow one low-priority CPU thread for up to 30 minutes including full replay, 15 minutes to verify all hashes and 21 GiB privately. No GPU.
