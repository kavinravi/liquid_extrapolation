# Learning the measurement and its time scale on short records

15 December 2026 UTC. The [rank results](hidden_changes.md) compare to a calibrated posterior with the **correct** measurement map. The actual model must learn what a reading means and how that meaning changes with the time step. This note prices all three uncertainties together in an experiment with short labelled histories.

## Result

Let $N$ be the total number of labelled training positions, $n$ the test length, and $J$ an upper bound on the number of test calibration periods. Define
$$
 L=\log(n h_0)\ge1,\qquad
 \rho(n,J)=
 \begin{cases}
 1& J=1,\\
 \log\log(16n)& J=2,\\
 J\log(en/J)& 3\le J\le n .
 \end{cases}
$$
Take the following setting.

* The hidden states are stationary signs with adjacent correlation $\exp(-\kappa h)$ for the duration $h$ between positions. The parameter $\kappa\in[0,K]$ can be unknown. The design draws independent fair sensor polarities $S_i=\pm1$, observed with their respective readings. They are independent of the sign process. The magnitude $G>0$ is fixed and known.
* For a sign $\theta$ the conditional density of an ideal pair $X=(U,V)$ relative to the uniform square is
$$
  1+\theta S\tanh\!\left(G\sqrt h\,(h/h_0)^\alpha\,\psi(X)\right).
$$
Here $\psi$ is an unknown function on $[-1,1]^2$, odd in $v$. For a fixed integer $s\ge2$, its continuous partial derivatives through order $s$, including the function, are bounded by $B>0$. Assume $\|\psi\|_2\ge b>0$ under the uniform measure. Take $b$ sufficiently small given the fixed constants. The unknown $\alpha$ satisfies $|\alpha|\le A/L$ with $A>0$. This is the [local range of exponents](signal_power.md#learning-the-power-while-compressing-the-next-record) in which a unit of physical time still carries order-one information. Larger parameter classes also inherit the lower bound.
* Training consists of independent short records of a fixed length at least two, with roughly equal numbers at constant spacings $h_0$ and $h_1=h_0e^D$, $0\le D\le D_{\max}$. We observe the signs, polarities and ideal readings. All constants apart from $N,n,J,D$ are fixed. Rounding group sizes to whole histories affects constants only.
* In a fresh test sequence at step $1/n$ both channels pass through unknown strictly increasing functions, constant on each of at most $J$ contiguous segments. The maps and cuts are fixed independently of the data. Only the signed keys, transformed readings and durations are available. The reference knows the laws and transformations and computes the exact posterior of the final sign.

Among arbitrary predictors of that posterior, the minimum worst-case mean squared error satisfies
$$
 \boxed{\displaystyle
 R_{N,n,J,D}\ \asymp\
 \min\left\{1,\ N^{-s/(s+1)}+\frac{L^2}{N D^2}+\frac{\rho(n,J)}{n}\right\}.} \tag{1}
$$
For $D=0$ read the middle term as infinite. If the exponent is known, omit that term, including at $D=0$. If the change locations are known for a given partition with $J$ segments, replace $\rho$ by $J$. The rates are for sufficiently large $N,n$ and constants depend only on the fixed bounds. An attaining procedure for the hidden-change problem does not require $J$.

The first term is the usual squared-error rate for two-variable smooth regression, as in [Stone's global rates](https://websites.umich.edu/jizhu/jizhu/wuke/Stone-AoS82.pdf). The contrast between one and multiple hidden changes parallels [piecewise constant estimation](https://arxiv.org/pdf/1705.06386#page=10). The question here is why the same costs can matter for **one scalar prediction** and how the exponent can still be learned at a parametric rate in a nonlinear unknown measurement family. All arguments for this particular experiment are given below or in the linked proofs.

## Reduction of the labelled task

In either training group, use $Y=\theta S$. Averaging over the independent fair polarity makes $X$ uniform on the square even conditional on the whole latent path. The joint law of $(X,Y)$ is independent of that path. Conditional on $X$ the binary response has mean
$$
 m_j(X)=\tanh(\gamma_j\psi(X)),\qquad
 \gamma_0=G\sqrt{h_0},\quad \gamma_1=\gamma_0 e^{(1/2+\alpha)D}.
$$
The pairs $(X,Y)$ are therefore independent across all training positions, even within each short record. Both mean functions are uniformly smooth through order $s$ and bounded away from $\pm1$. The individual training signs still give information about $\kappa$.

In each group reserve a fixed fraction of positions for checking the measurement scale. From the rest estimate $m_j$ by projecting onto tensor polynomials of degree at most $s-1$ in each coordinate on each of $r^2$ equal squares, with $r\asymp N^{1/(2s+2)}$. For example take rescaled Legendre polynomials on each square with the uniform probability normalization. Replace each population inner product with the sample average of the basis function times $Y$. Clip the estimate to a known compact subinterval of $(-1,1)$ containing the true means, available from the parameter bounds. Resolve cell boundaries by a fixed convention.

For every deterministic $x$ and each $j$ this gives
$$
 \left(\mathbb E|\widehat m_j(x)-m_j(x)|^4\right)^{1/2}
 \le C(r^{-2s}+r^2/N)\le C' N^{-s/(s+1)}. \tag{2}
$$
Indeed in a cell the orthogonal projection reproduces the degree $s-1$ Taylor polynomial and has bounded supremum-to-supremum norm depending only on $s$. The bias is $O(r^{-s})$. At a fixed $x$ the projection kernel as a function of the sample point is at most $C r^2$ in magnitude and supported on a cell of probability $r^{-2}$. The fourth centered moment of the average is at most $C(r^4/N^2+r^6/N^3)$ by expansion. This proves (2) including points on the cell boundaries. Thus $\widehat\psi=\operatorname{atanh}(\widehat m_0)/\gamma_0$ has the same bound up to constants. There is no assumption of a uniform supremum bound **on the random error** of the estimate.

## Learn the exponent without paying the shape error twice

The two log likelihood functions are proportional, even though the two binary regression functions are nonlinear. Let $f(t)=\operatorname{atanh}(t)^2$. Then
$$
 Q_j=\mathbb E f(m_j(X))=\gamma_j^2\|\psi\|_2^2,
 \qquad \alpha=\frac{\log Q_1-\log Q_0}{2D}-\tfrac12
$$
for $D>0$. The crude plug-in estimate of a $Q_j$ could have error of first order in the regression error. Use the reserved independent labelled observations $H_j$ from that group instead, forming
$$
 \widehat Q_j=\frac{1}{|H_j|}\sum_{(X,Y)\in H_j}
 \left[f(\widehat m_j(X))+f'(\widehat m_j(X))(Y-\widehat m_j(X))\right].
$$
Clip to an interval with fixed positive endpoints containing every possible $Q_j$. Such endpoints follow from $b,B$ and the amplitude bounds. Conditional on the fitted regression the variance before clipping is $O(N^{-1})$, and the absolute bias is at most $C\int|\widehat m_j-m_j|^2$ by Taylor's theorem. The squared bias has expectation $O(N^{-2s/(s+1)})$ by (2) and Jensen. Therefore $\mathbb E(\widehat Q_j-Q_j)^2=O(N^{-1})$. Substitute these values in the formula for $\alpha$ and project onto the stipulated range. On that range the test multiplier satisfies
$$
 \mathbb E\left|e^{-\widehat\alpha L}-e^{-\alpha L}\right|^2
 \le C\min(1,L^2/(ND^2)).
$$
Use the full possible range bound at $D=0$. This is a simple one-step bias correction with held-out observations. It does not require the noiseless function values supplied in some development diagnostics.

For $\kappa$, count sign flips at the first duration. Their probability is $(1-e^{-\kappa h_0})/2$, a smooth function with derivative bounded away from zero on the parameter interval. Project the empirical frequency onto its allowed interval and invert. Independent flips and a fixed record length of at least two give mean squared error $O(1/N)$.

## Deploying the estimates

First hold $\kappa$ fixed. Under the product reference $P$ at deployment, reconstruct $\widehat X_i$ without using polarities, by the [adaptive terminal estimator](revision.md) or by the known-segment rank estimator. Their total squared coordinate error has second norm $O(\rho(n,J))$ and $O(J)$ respectively. The latter follows directly by summing the fourth moment bounds on each rank error, including singleton segments.

Given training data and coordinates, the gain signs are independent and centered under $P$. The [running sum inequality](hidden_changes.md#why-coordinate-error-is-sufficient) bounds the expected squared difference between the posterior predictions by a constant times the second norm under $P$ of
$$
 n^{-1}\sum_i\left|
  e^{-\widehat\alpha L}\widehat\psi(\widehat X_i)
  -e^{-\alpha L}\psi(X_i)\right|^2 .
$$
Take this bound conditional on the training data and average over training afterwards. The exponent component contributes at most the displayed multiplier risk since the fitted functions are clipped. For the coordinate component use the Lipschitz constant of the **true** $\psi$. For the remaining error $\widehat\psi(\widehat X_i)-\psi(\widehat X_i)$, take a joint second norm of the mean square by Jensen. Apply (2) first in the training data for each fixed realization of the reconstructed coordinates. These coordinates are independent of the training draws. This gives $O(N^{-s/(s+1)})$ even at a grid of random, dependent or repeated rank values. In particular the estimator itself need not be Lipschitz.

For the rate component, use the same increments in two recursions but switch transition rate. At state $z$ the derivative of the transition $\operatorname{atanh}(e^{-\kappa/n}\tanh z)$ with respect to $\kappa$ is bounded in magnitude by $|\sinh(2z)|/(2n)$. The state derivative has magnitude at most one. Uniformly over $\kappa\in[0,K]$ the states are bounded by twice the maximum absolute cumulative input. Given the coordinates and training data under $P$ this maximum has a sub-Gaussian upper tail uniformly in $n$, by bounded increments times independent fair signs and the exponential martingale maximal inequality. Consequently all fixed exponential moments are uniformly bounded. Sum the rate derivatives over $n$ steps and transfer by the likelihood second moment bound. Averaging gives rate contribution $O(\mathbb E|\widehat\kappa-\kappa|^2)=O(N^{-1})$. This proves the combined upper bound. All errors are also bounded by four.

## Why one scalar answer still has to pay each cost

**Changes.** Reveal all sensor and time parameters. At $\alpha=0$ take a fixed linear marginal signal $\psi(u,v)=c_1v$ in the class. The known and hidden boundary lower bounds in [the marginal proof](margins.md) and [the hidden-change proof](hidden_changes.md) apply. The training observations are independent of the hidden test calibrations and add no information about them.

**Transfer from regression.** For the other two lower bounds take identity calibrations and a fixed known $\kappa$. Restrict to functions supported on a fixed small patch and its reflection in $v$. Put $f_*(x)=e^{-\alpha L}\psi(x)$ and absorb the fixed magnitude $G$ into the gains. For any prior on these functions the Bayes prediction error is at least a constant times
$$
 \mathbb E\|f_*-\mathbb E(f_*\mid\text{training})\|_2^2. \tag{3}
$$
To check this, compare with $P$ at deployment while keeping the true training law. The likelihood ratio for the actual test data integrated over stationary sign paths has a uniform positive lower bound since the increments are bounded by $C/\sqrt n$. Under this new experiment the test readings and polarities are independent of the parameters. Conditional on training, draw two independent posterior functions $f_*,\widetilde f_*$. For the same test data, half the expected squared distance between their two answers gives the Bayes error under this experiment.

Let $\epsilon$ be as in the [sparse difference argument](hidden_changes.md#a-scalar-posterior-can-reveal-the-cost-of-many-unknowns), for bound $e^A B$. Choose the support probability strictly below $\epsilon/4$ and keep it fixed. When the number of readings falling in the support is at most $\epsilon n$, equation (4) there gives a lower bound by $c_2n^{-1}\sum_i|f_*(X_i)-\widetilde f_*(X_i)|^2$ averaged over polarities. At any given index conditional on its value in the support, the remaining count is binomial with mean below $\epsilon n/4$. For large enough $n$ the favorable event still has probability at least one half. Integrating each summand establishes (3). This avoids subtracting an absolute tail error that might be large compared with an arbitrarily small training risk.

**Shape.** Fix $\alpha=0$. Inside the patch above the axis choose a smooth nonzero bump supported on a small fixed part, and disjointly reserve a smaller square. Extend both by odd reflection as appropriate. Keep the fixed bump's derivatives through order $s$ below $B/2$. This supplies a fixed positive lower bound for the norm. Take $b$ small enough to permit it. In the reserved square pack order $r^2$ disjoint copies of a smooth compactly supported bump scaled to diameter of order $1/r$ and height $\eta r^{-s}$, with independent fair signs, also extended oddly. Choose $\eta$ small. Their derivatives satisfy the bounds and the supports do not overlap. Reversing one sign changes the squared $L^2$ distance by a quantity of order $\eta^2 r^{-2s-2}$.

For one training observation the two response probabilities are bounded away from zero and one, and the divergence is bounded by a constant times the integrated squared difference between the functions. Training signs have the same law in both experiments. Thus the relative entropy for neighboring choices is at most $C N\eta^2 r^{-2s-2}$. With $r\asymp N^{1/(2s+2)}$ choose $\eta$ small enough to bound total variation below one half by Pinsker's inequality. Even revealing every other bump sign, any procedure then misclassifies this one with average probability at least one quarter. On that event a nearest-sign decision from the fitted function incurs at least a quarter of the squared separation on that support. Adding over disjoint supports and applying (3) gives the first term of (1).

**Exponent.** Use just the fixed nonzero bump and its odd reflection, with the exponent alternatives $\alpha=\pm\eta\min(1/L,1/(\sqrt N D))$, using $1/L$ when $D=0$. Take $\eta$ small relative to $A$ and the fixed bounds. Training laws at $h_0$ are identical. At $h_1$ the total divergence is bounded by $C N D^2\alpha^2$, since the derivative of the amplitude in the exponent is of order $D$ or smaller. The alternatives again have total variation at most one half. Meanwhile their effective test functions differ in squared norm by at least $c_3\min(1,L^2/(ND^2))$. The same two-choice argument and (3) give the exponent term.

Taking the largest of the three lower bounds suffices for their sum up to constants. The claim concerns labelled short sequences with signed exogenous keys and independent test changes. It gives neither a distribution-free guarantee for an ordinary Transformer nor a claim that one particular training algorithm reaches the rate. The two design controls are separate. Changing training durations helps identify the clock. Changing measurement polarity limits the damage from hidden transformations.
