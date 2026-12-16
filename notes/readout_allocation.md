# When are many short terminal changes better than a few long ones?

15 December 2026. The [rate calculation](readout_suffix.md) controls the effect of $m$ changes of length $b$ up to constants. At a common $m b^2$ even the direction of a finite-sample comparison needs a separate argument. Here is an exact result for the equal-probability sign experiment with $\rho=0$, known nuisance parameters and Gaussian noise of variance $\sigma^2>0$. The perturbation lengths are chosen before seeing the random starts and times.

Allow $L$ A records to have preassigned terminal B durations $b_i\in[0,1/2]$ including zeros. The rest of the data do not depend on the sign. Fix a budget $\sum_i b_i^2=K\le L/4$. Then the **unique** minimum of the Bayes sign error is attained at
$$
 b_i=\sqrt{K/L}\quad\text{for every eligible record}.
$$
The same is true for squared error of the posterior mean sign or any forecast that distinguishes the two signs on an independent test set. All these statements average over the random training designs. They do not assert that the same choice is optimal conditional on observed starts or under a total **linear** duration constraint.

## Proof

Condition on the design. Let $\Delta_i$ be the difference between the two possible noiseless readings and put $S=\sum_i\Delta_i^2/(4\sigma^2)$. The sufficient observation for the sign is a scalar Gaussian channel $Z=\sqrt S D+N$ with $D=\pm1$ equally likely and $N$ standard normal. Center by the midpoint of both mean vectors and project on their difference, using an independent normal when that difference is zero. The optimal probability of error is $\Phi(-\sqrt S)$. The posterior mean is $\tanh(\sqrt S Z)$. Its squared risk is the expected conditional variance. Multiplying $\operatorname{sech}^2(\sqrt S z)$ by the mixture density gives
$$
 B(S)= e^{-S/2}\mathbb E_{N\sim N(0,1)}\operatorname{sech}(\sqrt S N).
$$
Both losses are strictly decreasing and convex in $S$. For the first use its derivative for $S>0$ and continuity at zero. For the second the integrand including the exponential is log convex for each $N$, since $\tanh(u)/u$ is decreasing for $u>0$ and hence $\log\cosh(c\sqrt S)$ is concave. The optimal forecast is the posterior mixture of the two target readings. Its conditional squared risk multiplies $B(S)$ by a positive constant equal to the independent test mean of one quarter the squared gap. The Gaussian sign calculation is standard. [Guo, Wu, Shamai and Verdú](https://arxiv.org/pdf/1004.3332#page=10) emphasize that convexity in signal-to-noise ratio cannot be assumed for arbitrary input distributions. The equal binary prior matters here.

For a terminal change of length $b$, let $\ell_b=a\sin(\pi k b)/(\pi k)$. The two possible shear phases measured in cycles are
$$
 y+(T-b)+kb/2-\phi,\qquad y-(T-b)+kb/2-\phi.
$$
Modulo one these are independent uniforms. Indeed $(y,T-1)$ is Haar uniform on the two-torus and the integer matrix producing the two coordinates has determinant $-2$. Equivalently all nonconstant joint Fourier coefficients vanish. The common observation phase including the midpoint of the two shear increments remains independent uniform because it adds the independent initial $x$. Therefore, writing $U,V$ for independent cosines of uniform angles and $Z_0$ for an independent uniform angle,
$$
 \frac{\Delta^2}{4\sigma^2}
 \ \stackrel{\rm law}{=}\
 \frac{\sin^2 Z_0}{\sigma^2}
 \sin^2\left(\frac{a|U-V|}{k}\sin(\pi k\sqrt{z})\right),
 \qquad z=b^2.                                                 \tag{1}
$$
The law on the right can use the same three random variables for every $z$. This is a coupling of the marginal experiments, which suffices for the ordering of their risks. A paired simulation holding initial starts fixed need not preserve this ordering on individual records.

For $\lambda>0$, the function $z\mapsto\sin^2(\lambda\sqrt z)$ is increasing and strictly concave on $0\le\lambda\sqrt z\le\pi/2$. Its derivative is $\lambda^2\sin(2\lambda\sqrt z)/(2\lambda\sqrt z)$. The inner and outer arguments of (1) lie in that range since $\pi k b\le .205\pi$ and $\pi a|U-V| b\le .44\pi$. Compose the two increasing concave functions. This proves strict concavity almost surely of each contribution to $S$ as a function of $z_i$. Independent copies for each record make $S$ strictly concave in the budget vector. Composing with either decreasing convex risk gives a strictly convex risk. Its expectation is symmetric in the coordinates. Averaging over all permutations therefore minimizes it strictly at the constant vector unless it is already constant. This proves the result.

## Consequences and checks

The conditional relative entropy is $2S$. Its **unconditional** expectation, also allowing $\rho>0$ and $n$ total A records including terminal changes, is
$$
 \boxed{\displaystyle
  \mathbb E\,{\rm KL}=
  \frac{n\rho^2+\sum_i[1-J_0(2\pi\ell_{b_i})^2]}{2\sigma^2}.}      \tag{2}
$$
The cross term vanishes by averaging over $x$. The two $y$ phases are independent uniforms as above, contributing $\rho^2$ per A record. For the shear term average the cosine of the phase difference, obtaining the product of two copies of the real characteristic function $J_0$ of a uniform-angle cosine. Formula (2) concerns the signs $\pm1$, not arbitrary real-valued speeds.

For $\rho=0$, fixed $K$ and $L\to\infty$ with equal allocation, (1) and independence give $S\to\pi^2 a^2 K/(2\sigma^2)$ in squared mean. The summands are bounded by $C K/L$, with means given by (2) and $1-J_0(z)^2=z^2/2+O(z^4)$. Thus both Bayes losses converge to their values at that scalar. Equal expected divergence alone would not prove the finite ordering. The proof uses the entire coupled distribution. It also makes no ordering claim for a fitted nuisance model, continuous speeds, an unbalanced sign prior, $\rho>0$ or optimized choices after inspecting the starts.

This calculation was developed while the [noisy replication](readout_noisy_replication.md) was in progress. Its empirical checks are descriptive. The pilot had already been inspected, and the registered 64 tests are unchanged.
