# When the learner has to discover the whole velocity law

16 December 2026 UTC. Research draft. [Adaptive estimator](curves_adaptive.md) · [Lower bound](curves_lower.md) · [Sensitivity and noisy inputs](curves_robust.md) · [Transformer depth](curves_depth.md) · [Past input access](curves_reads.md) · [Four-phase case](mixing.md)

The four-phase example gives the learner all but four numbers in the equation of motion. Here even the **shape** of the equation is unknown. There is a sharp cost to finding that shape. It persists with unlimited model size, a noiseless test input, and the ability to design training experiments sequentially.

## Model

Use two angles on the $2\pi$-torus and four command types $k$. Each type holds one coordinate $i=i(k)$ fixed and changes $j=3-i$. Two types hold each coordinate. The assignment can be unknown. A control $u\in\mathbb R^5$ satisfies $\|u\|\le A=3$. The exact update for duration one is
$$
 x_j \ \leftarrow\ x_j+u^\top v_k(x_i).
$$
Each unknown $v_k$ is periodic and takes values in $\mathbb R^5$, with
$$
 \|v_k(x)\|=\|v'_k(x)\|=1.
$$
Fix an integer $p\ge2$ and a constant $H>1$. Take $p-1$ continuous derivatives, all of orders two through $p-1$ bounded by $H$ in Euclidean norm, with derivative $p-1$ Lipschitz of constant at most $H$. This is a full class of curves under the stated restrictions. It contains the earlier sine and cosine in the first two channels, also rotated versions and signals with no representation by a fixed finite trigonometric basis. The norm and speed assumptions ensure that velocity and tangent stretching have known **marginal distributions**. A prediction still requires the right response to the actual commands.

Use the same uniform starts, independent terminal query $(I,\gamma)$ and scalar $f=\sqrt2\cos(x_{m,I}+\gamma)$ as [before](mixing.md#a-switched-system-with-two-angles). For each of the $m$ independent test commands draw a uniform type and the **first five** coordinates of a uniform point on the sphere of radius three in six real dimensions. The test criterion is expected squared error. The baseline predicting zero has risk one. All training precedes the fresh test. In $N$ experiments a learner can choose the initial point, at most $L\ge1$ commands and one terminal query each time. Replies are corrupted by independent centered Gaussian noise with fixed standard deviation $\sigma>0$. Only the final scalar is returned, never the intermediate states. Choices within one experiment are fixed before its answer arrives. Later experiments may depend on earlier answers.

## Proposed minimax result

Let $s=(\sqrt{A^2+4}+A)/2$. Use natural logs and the same positive constants $\lambda,\nu$ as in the [derivative limit](mixing_spectrum.md#1-continuous-derivative-products). They are independent of all the curves. Write
$$
 b_{\rm law}=\min\left\{\frac{p}{2p+1}\big(\log N+2L\log s\big),\ p\log N\right\}.
$$
For each of the following classes take the worst-case test risk over assignments and curves, minimized over all eligible algorithms including training design.

| Information available during prediction | Effective log precision $b$ |
| --- | --- |
| Unrestricted | $b_{\rm law}$ |
| Streaming update with $B$ working bits | $\min(b_{\rm law},B(\log 2)/2)$ |
| Input-dependent affine state of real dimension $r$ with affine output | $\min(b_{\rm law},(\log r)/2)$ |

The working bits measure the maximum number of persistent bits, not learned weights, current inputs or temporary arithmetic. The affine state may encode the start freely before seeing commands. Its coefficients can depend on the current command but never again on the start except through the affine state. We do not charge for the size of the transition matrices. Arbitrary real-valued recurrent updates have no such affine restriction.

**Theorem, subject to review.** If $m\to\infty$ and
$$
 \frac{b-\lambda m}{\nu\sqrt m}\longrightarrow a\in[-\infty,\infty],
$$
the minimax test MSE tends to $1-\Phi(a)$, with $\Phi$ the standard normal CDF. The statement allows arbitrary sequences of positive integer budgets. For a list of experiments fixed in advance, even randomized, a lower bound holds with $\log s$ replaced by $\log s-\kappa$ for some $\kappa>0$. We do not know a matching fixed-design bound when $L$ grows. For each **fixed** $L$, independent random training paths of exactly length $L$ with the test law and one noisy scalar achieve the same limiting risk as the optimal adaptive learner.

For example, at fixed $L$ the half-risk boundary is $\log N=(2+1/p)\lambda m+o(\sqrt m)$. With sufficiently long adaptive experiments it becomes $\log N=\lambda m/p+o(\sqrt m)$. The second requirement survives arbitrarily long experiments. A bounded noisy scalar contains only a bounded amount of information, and this time there are many small independently varying parts of the law.

There is strict separation between fixed and adaptive lists. Take $\log N/m$ converging to $c$ strictly between $\lambda/p$ and $(2+1/p)\lambda$, and choose $L/m$ converging strictly between
$$
 \frac{(2+1/p)\lambda-c}{2\log s}
 \quad\text{and}\quad
 \frac{(2+1/p)\lambda-c}{2(\log s-\kappa)} .
$$
With sufficiently large memory the adaptive risk tends to zero and the fixed-list risk tends to one. This is a statement about label and maximum path length budgets. Active design can itself be expensive.

## Why the original growth law still applies

At a predicted position computed from the past, consider a next command with a fresh isotropic control. The derivative of the true dynamics there is a shear with entry $u^\top v'_k(x_i)$. This entry has the fixed scalar marginal $Z$ of the sphere regardless of the history, position, symbol or learned law. The axes are fair. Hence the derivative matrices evaluated along this path, even if the state is rounded between steps, are independent with exactly the earlier law. The same assertion holds on the true path. One-step operator norms and inverse norms are at most $s$. The Taylor remainder is bounded quadratically by the Lipschitz derivative.

The [adaptive construction](curves_adaptive.md) attains correct wiring and uniform curve error $\operatorname{poly}(m)e^{-b_*}$ with probability tending uniformly to one, where $b_*=\min(b_{\rm law},(\lambda+1)m)$ can be used. This rate is needed only when $b$ grows at least linearly with $m$. [Centered differences of the fitted values](curves_adaptive.md#computing-the-confidence-test-directly-from-fitted-values) give the necessary accuracy for the derivative estimate. The [confidence test and memory proof](mixing_memory.md) apply with $b$ capped at $(\lambda+1)m$. In its tracking estimate the per-step phase term is replaced by at most $A\max_k\|\widehat v_k-v_k\|_\infty$. On acceptance the final error vanishes in probability. On rejection the independent query makes the loss of zero exactly one in expectation. This proves the unrestricted and finite-bit upper bounds. When $a=-\infty$ predict zero throughout.

For the affine upper bound take $B=\lfloor\log_2 r\rfloor$ and represent each possible working state by its own basis vector. Each command defines a transition matrix with one unit entry in each column. The query sets a linear readout. Time dependence, if needed, can also be coded in $O(\log m)$ bits. The additive loss of $O(\log m)$ in log precision leaves the limit unchanged. This argument avoids assuming a diagonal Fourier covariance for arbitrary curves.

For the memory lower bounds restrict to the original sine and cosine curves, even revealing them and the assignment. The unused control entries are side information about the radius but do not change the marginal second moment operator of the target over commands. The [power and feature-space bound](mixing.md#from-growth-to-risk) therefore applies. The [lower bound for learning the curves](curves_lower.md) works with unlimited memory. Taking the maximum over the respective bounds gives the minimum precision in each row. One may pass to subsequences on which the normalized individual budgets all have limits on the extended line.

## Scope

The theorem has specific geometry, fixed noise and independence assumptions and an exact arithmetic convention for individual operations. It does not assert that an unrestricted neural network can find the estimator by gradient descent. The role of state dependence here is to evaluate an unknown function at a changing coordinate and to steer informative measurements. Whether the particular layer replacing a Transformer's FFN helps remains an experimental question.

## Comparison with prior work

The exponent $p/(2p+1)$ is classical in one-dimensional smooth regression. See [Stone, 1982, Theorem 1 and the abstract](https://websites.umich.edu/jizhu/jizhu/wuke/Stone-AoS82.pdf). The fixed-length estimator reduces the observations to such a regression directly. [Schötz](https://arxiv.org/abs/2407.14989) and [Schötz and Siebel](https://arxiv.org/abs/2407.14993) analyze estimation of a smooth ODE vector field from noisy sampled solutions, distinguishing trajectory sampling geometries. [Ziemann, Sandberg and Matni](https://proceedings.mlr.press/v178/ziemann22a.html) bound out-of-sample errors of a nonparametric regression learned from a single trajectory. [Naumer and Kamalabadi](https://proceedings.mlr.press/v206/naumer23a.html) optimize linear measurements for forecasting under a time-averaged information criterion. See also the [random flow and forecasting references](mixing_related.md).

The distinction worth investigating is the transition in **terminal prediction risk** when curve estimation, branching training policies, allowed experiment length and working state all vary. The stated example uses special continuous shear laws, fresh random test sequences and an isotropic control distribution. A matching exponent in a general estimation problem would not by itself establish the forecast transition. This source check is selective and makes no priority claim.
