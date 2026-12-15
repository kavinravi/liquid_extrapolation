# Learning a family of clocks from narrow, noisy calibration

15 December 2026 UTC. A separate theoretical problem motivated by the [conditional oscillator pilot](settings_pilot.md). The system changes between training records. A calibration sensor tries to tell us which system generated each record. How much **variation across systems** do we need to predict a different system for a long time?

There are three distinct obstacles even if the learner knows exactly what kind of dynamics to use.

* Too few distinct settings make the response to a new setting unidentifiable.
* Even with enough settings, narrow variation and imprecise calibration multiply the required number of histories. For a quadratic effect, halving the training range costs a factor of 16 in sample size with accurate calibration and a factor of **256** when the calibration noise is large relative to that range. These factors refer to powers in an asymptotic rate, with other scales fixed.
* Uncertainty about the particular test system limits the useful forecast length even with its whole family known.

This note makes these claims precise in a bounded rotation experiment. The minimax calculations include estimators much more general than a trained attention layer. They do not model optimizer convergence.

## Assumptions

Use the [controlled rotation](phase.md) $z'=u+(z-u)\exp(i h\omega(P,c))$ with $P=|z-u|^2$, reset $z=0$, real commanded center $u$ and duration $h$. The real position is observed with independent $N(0,\sigma^2)$ noise in training, for fixed $0<\sigma\le1$. Assume
$$
 \omega(P,c)=\sum_{k=0}^r f_k(P)c^k,\qquad -1\le c\le1 .
$$
Here $r\ge1$ is a fixed integer. The coefficient functions have bounded derivatives through integer order $s\ge1$, including the functions themselves, on the reachable interval, and $1\le\omega\le2$. Take the derivative bound at least three. For the test preparation fix $\omega(a,c)=w_0=1.4$ at $a=1/4$. Write $b=3/4$.

In each of $N$ independent system draws, take a fixed number of dictionary slots, for example four. In each slot draw $c=D X$ independently, where $0<D\le .6$. The distribution of $X$ is known, with at least $r+1$ distinct values in $[-1,1]$ in its support. Its law is fixed as $D$ varies, and can be continuous. The calibration record gives the key and a reading $W=c+\nu Z$, with independent standard normal $Z$, $0\le\nu\le1$. A query selects the active slot by a fixed, possibly unknown permutation. All commands in the episode address that system. No active setting or association labels are supplied.

Allow up to $K$ short commands per episode, including resets if desired, $|u|\le U,\,0\le h\le H$ for fixed $K,U,H\ge1$. The radius can grow by at most $2U$ per command. It suffices to impose smoothness on $[0,4K^2U^2]$. The policy can choose its query after seeing all current calibration readings, use all earlier records, and choose each short command using the positions observed so far. It receives no extra episodes on which it can screen readings for free. Independent randomization is allowed. The test comes after training.

At test the query and all settings may be arbitrary, even restricted to have absolute values in $[.75,1]$. Test readings have standard deviation $\nu_0\ge0$. The test input specifies a pulse with $u=1/2$ and duration $\arccos(1-2P)/w_0$, followed by a zero center for time $t$. Draw $P$ uniformly on $[a,b]$, $t$ uniformly on $[0,T]$, independently, $T\ge1$. No test measurements of the trajectory. The pulse prepares $z=P-i\sqrt{P(1-P)}$ for every law. The target is
$$
 y(P,t,c)=\sqrt P\cos(t\omega(P,c)-\arccos\sqrt P).
$$
The learner can infer $P$ from the first duration. Use mean squared error averaged over the training data, readings, test energies, times and randomization, then maximized over the family, permutation, test query and settings. Minimize over training policies and predictors.

## Rate

Put
$$
 I_r=D^{2r}\left(\frac{D^2}{D^2+\nu^2}\right)^r .
$$
The minimax mean squared error satisfies
$$
 \boxed{\quad R\asymp \min\left\{1,\ T^2\left[(N I_r)^{-2s/(2s+1)}+\nu_0^2\right]\right\}.\quad}
$$
Constants may depend on the fixed distribution of $X$, family bounds, degree, smoothness, noise in the training positions, number of keys and short-command limits. They need not be uniform as the support of $X$ becomes degenerate. The upper rate uses one position reading per episode and does not require knowing the permutation. The lower rate allows the larger adaptive experiment even with that permutation supplied.

Consequently, a fixed sufficiently small target error requires test uncertainty of order at most $1/T$ and training sample size of order at least $T^{2+1/s}/I_r$. These orders also suffice with suitable constants. At low training calibration noise the effective information per record has order $D^{2r}$. At high noise relative to $D$ this becomes $D^{4r}/\nu^{2r}$. These statements concern a family of possible functions. Some single functions are easy, including ones that ignore the setting.

If $X$ has at most $r$ distinct values $x_i$, even observing the setting exactly on every training episode cannot give a vanishing uniform risk. Add or subtract a small multiple of $B(P)\prod_i(c-Dx_i)$ from the constant law, where $B$ is a smooth bump supported inside $(a,b)$. The training process agrees under both laws for every policy. On $[.75,1]$ every factor is bounded away from zero. Taking the multiple of order $1/T$ gives a constant sensor gap in RMS by the [time separation estimate](phase_precision.md#separation-in-position). This covers the binary ambiguity at degree two.

## Construction using noisy inputs only

Use each query equally often up to rounding, and first work with a single query. Put $F(w)=1-\cos w$. At a chosen energy $P$ reset, command $u=\sqrt P$ for duration one, then divide the noisy position by $\sqrt P$. The resulting $Y$ has conditional mean $F(\omega(P,DX))$ for the active $X$ and bounded second moment. The conditional mean depends on the slot, never on its sensor noise. Write $B_P(c)=F(\omega(P,c))$.

Let $L_k$ be orthonormal polynomials in the law of $X$ through degree $r$, with $L_0=1$. Replace each monomial $x^j$ in $L_k(x)$ by the coefficient of $v^j/j!$ in
$$
 \exp\left(v\,W/D-\nu^2 v^2/(2D^2)\right).
$$
Call the resulting function $\widetilde L_k(W)$. Conditional expectation gives exactly $L_k(X)$ by the Gaussian moment formula. Since $X$ is bounded and the polynomial is fixed, the second moment is at most $C(1+\nu^2/D^2)^k$. At every sampled energy use the following statistics.
$$
 m_0=\mathbb E Y,\qquad m_{j,k}=D^{-k}\mathbb E[Y\widetilde L_k(W_j)],\quad 1\le k\le r .
$$
All $m_{j,k}$ vanish off the active key by independence. On that key they are $D^{-k}\mathbb E[B_P(DX)L_k(X)]$. After scaling, the variance of each single-record statistic is at most $C/I_r$, including $Y$. Conditional second moments of $Y$ are bounded uniformly.

### Undoing the nonlinear position measurement

For fixed $P$, let $p(c)$ be a degree-at-most-$r$ polynomial, with bounded coefficient vector, taking values in $[1,2]$ on $[-1,1]$. Define
$$
 M_k(p)=D^{-k}\mathbb E[F(p(DX))L_k(X)],\quad 0\le k\le r .
$$
The map $M$ has a uniformly Lipschitz inverse on its image in coefficient norm. Indeed, for another polynomial $q$ the difference has components
$$
 M_k(p)-M_k(q)=\sum_{\ell=0}^r (p_\ell-q_\ell)\,
 D^{\ell-k}\mathbb E[L_k(X)X^\ell b(DX)],\qquad
 b(c)=\int_0^1 F'(q(c)+v(p(c)-q(c)))\,dv .
$$
The function $b$ is bounded below by a positive constant and has bounded derivatives of every fixed order. All matrix entries are bounded. For $\ell<k$ expand $b$ at zero through order $k-\ell-1$. Orthogonality cancels those terms, giving the factor $D^{k-\ell}$ needed to bound the remainder. The determinant is bounded away from zero as well. The opposite row and column scalings cancel in it. Expressing $X^\ell$ in the orthonormal basis leaves a fixed invertible basis change and the positive definite matrix with entries $\mathbb E[L_k L_\ell b(DX)]$. Its smallest eigenvalue is at least $\min b$. This proves the inverse estimate, and also a forward Lipschitz bound.

For a candidate active key place $M_0$ in the common mean and $M_1,\ldots,M_r$ in that key's entries, zeros elsewhere. If two candidate keys differ, the distance between their full moment vectors still controls the difference in their polynomial coefficients. Sum over keys first and apply the inverse estimate. Thus a least-squares fit of these moments over keys and allowed polynomials has coefficient error at most a constant times the error in the empirical moment vector, by comparison with the true vector. This uses only compact minimization. A measurable choice follows for example by deterministic tie breaking on successively finer finite nets to the desired accuracy. Tiny nonconstant coefficients need not identify the permutation accurately.

### Estimating the energy dependence

For $N I_r$ bounded a bounded prediction suffices. Otherwise take order $(N I_r)^{1/(2s+1)}$ equal intervals of $[a,b]$. Use $s$ fixed distinct interpolation nodes per interval, scaled to that interval, and distribute training episodes nearly equally over nodes and queries. At a node the moment fit has expected squared coefficient error at most $C m/(N I_r)$ for $m$ intervals. Use degree $s-1$ polynomial interpolation on each interval. Its weights are bounded for fixed $s$ and its approximation bias for each $f_k$ is at most $C m^{-s}$ by the ordinary interpolation remainder. Consequently the mean squared coefficient error at every energy is at most $C(N I_r)^{-2s/(2s+1)}$.

One detail when the estimated key varies by node is important. Interpolate the constant coefficient and, for positive powers, the coefficient vectors **separated by key**, with zeros elsewhere. For different selected keys the error in each nonconstant coefficient is still controlled by the full moment error. Compare $p$ with the constant $q=F^{-1}(M_0(p))$. This constant lies in $[1,2]$, all its higher moments vanish and the inverse estimate bounds the vector $(p_1,\ldots,p_r)$ by $C\|(M_1(p),\ldots,M_r(p))\|$. Apply this to both candidates. Evaluate the resulting polynomial using test readings clipped to $[-1,1]$ and clip frequency to $[1,2]$. The additional squared error from the test measurements is bounded by $C\nu_0^2$. Boundedness and the derivative of cosine yield the claimed upper bound.

## Lower bound with adaptive short experiments

First consider uncertainty in the test setting. Fix one law $\omega(P,c)=w_0+\gamma(P-a)c$ on the test interval, smoothly continued with sufficiently small nonzero $\gamma$ on the reachable interval. Even if that law and permutation are supplied, two test settings separated by $c_0\min(\nu_0,1/T)$ inside $[.75,1]$ have bounded Gaussian relative entropy for small $c_0$. Training is identical under the two choices. Their squared sensor gap averaged over $P,t$ is bounded below by a constant times $\min(1,T^2\nu_0^2)$ by time separation. Integrate the ordinary two-point inequality, using that the inputs $P,t$ have a common law. For zero uncertainty the claimed term vanishes.

### How much of a changing setting survives in a noisy reading?

For $L=L_r$ the degree-$r$ orthonormal polynomial, write
$$
 \zeta(W)=\mathbb E[L(X)\mid W],\qquad
 \mathbb E\zeta(W)^2\asymp \left(\frac{D^2}{D^2+\nu^2}\right)^r=\rho .
$$
The lower bound follows by Cauchy–Schwarz from $\mathbb E[\zeta(W)\widetilde L_r(W)]=1$ and the preceding variance estimate. For the upper bound if $\nu\le D$ use Jensen's inequality. Otherwise put $h=D/\nu<1$, let $\varphi$ denote the standard normal density, and use the variable $y=W/\nu$. The squared norm is
$$
 \int\varphi(y)
 \frac{(\mathbb E L(X)\exp(hXy-h^2 X^2/2))^2}
 {\mathbb E\exp(hXy-h^2 X^2/2)}\,dy.
$$
The denominator is at least $\exp(-|y|-1/2)$. Expand the numerator's exponential in $h$ through degree $r-1$. Every term is a multiple of $X^k$ with $k<r$, hence vanishes after multiplication by $L$ and integration over $X$. The remainder inside the square is bounded by $C h^r(1+|y|)^r\exp(|y|)$ by Taylor's theorem and bounded $X$. The Gaussian integral gives $O(h^{2r})$. This argument handles skewed and discrete distributions.

### A family that is hard to tell apart

Choose $m$ disjoint intervals of length $b_0/m=\delta$ filling a fixed subinterval of $(a,b)$. Place on each interval a translated and rescaled copy $\psi_i$ of one nonzero smooth bump with support strictly inside the unit interval, bounded by one. Let $\tau_i=\pm1$ independently and consider
$$
 \omega_\tau(P,c)=w_0+\lambda\, D^r L(c/D)
                 \sum_{i=1}^m\tau_i\psi_i(P),\qquad \lambda=\epsilon\,\delta^s.
$$
The polynomial factor has uniformly bounded coefficients. It is also bounded away from zero for $c\in[.75,1]$. All roots of $L$ are in $[-1,1]$. Indeed if it has fewer than $r$ sign changes inside the convex hull of the support, multiplying by the linear factors at those changes gives a nonzero integral of one sign, contradicting orthogonality. The assumption of at least $r+1$ support points prevents vanishing everywhere. Since $D\le .6$ every scaled factor is at least .15 at these test settings. Take $\epsilon$ sufficiently small. All laws satisfy the specified conditions including the fixed preparation frequency. In training the perturbation is bounded by $C\lambda D^r$, and its first energy derivative by $C\lambda D^r/\delta$.

We show a bound on the **sum over neighbors** obtained by reversing one $\tau_i$ at a time. This step allows the state to choose later energies endogenously and also permits adaptive commands. Condition on the past before an episode, the calibration readings and all independent policy random numbers. At any fixed record of position readings $y$, the policy uses identical commands under all laws. Shorter experiments can be padded by uninformative Gaussian readings. One active key is chosen from the calibrations. Denote its setting by $D X$ and use the constant law $w_0$ as reference. Write $\mu_0(y)$ for the vector of reference means along the policy, whose $j$-th entry uses only readings before $j$. Under the reference, $\xi=(y-\mu_0(y))/\sigma$ consists of independent standard normal innovations.

At these fixed commands, uniformly over policy, signs, latent values and readings, the change in mean vector has the expansion
$$
 \mu_\tau(y,X)-\mu_0(y)=\lambda D^r L(X)\, A_\tau(y)+O(\lambda D^{2r}),\qquad |A_\tau(y)|\le C .
$$
To see it, every state and squared radius changes from the constant law by at most $C\lambda D^r$ by induction over the fixed number of holds. Evaluating the perturbation at displaced energies rather than reference energies costs $C\lambda^2 D^{2r}/\delta\le C'\lambda D^{2r}$. Expand the rotations at the reference angles, carrying the first variations of the entering states linearly and discarding products of changes. The remaining coefficient $A_\tau$ uses only the reference trajectory and command choices. Resets clear the entering variation. This calculation differentiates neither the policy nor the readings.

Write $p_\tau,p_0$ for conditional densities of the within-episode readings including the posterior mixture over the active $X$. The Gaussian sequential likelihood for each $X$ relative to the reference is the exponential of
$$
 \xi^\top(\mu_\tau-\mu_0)/\sigma-\|\mu_\tau-\mu_0\|^2/(2\sigma^2).
$$
Expand at zero **before** averaging over $X$. The displayed mean expansion and the exponential remainder bound give
$$
 \big|p_\tau/p_0-1\big|
 \le C\lambda D^r\big(|\zeta(W_{\rm active})|+D^r\big)\exp(C\|\xi\|),
 \qquad p_\tau/p_0\ge \exp[-C(1+\|\xi\|)].
$$
The first-order term averages to a multiple of $\zeta$, since the slot is chosen using its readings and the policy randomness. These bounds also hold for each neighbor.

At each fixed record only a bounded number of neighbors can affect this density. For any $X$ the energies differ from their reference values by at most $C\lambda D^r\le C'\delta$. Each of the $K$ reference energies therefore lies near only a bounded number of intervals. If the flipped interval is outside all those neighborhoods, both trajectories are identical by induction for every $X$. This prevents a factor of $m$ when summing likelihood errors. Using $\mathrm{KL}(p,q)\le\int (p-q)^2/q$, summing inside the integral, and then integrating the Gaussian innovations bounds the sum of conditional relative entropies by
$$
 C\lambda^2 D^{2r}(\zeta(W_{\rm active})^2+D^{2r}).
$$
Average over calibrations. The chosen squared posterior mean is bounded by the sum over the fixed number of slots. Also $D^{2r}\le C\rho$ since $\nu\le1$. The chain rule for relative entropy over the $N$ adaptive episodes now gives, for the full training distributions,
$$
 \sum_{i=1}^m \mathrm{KL}(\mathbb P_\tau,\mathbb P_{\tau^{(i)}})
 \le C N \lambda^2 I_r .
$$
The bound holds for each sign vector. Choosing the next experiment to target an estimated weak point does not invalidate this inequality.

### Transfer to forecast error

Use $m$ the ceiling of a large constant times $\max(1,(NI_r)^{1/(2s+1)},T^{1/s})$. Then $T\lambda$ is small, and the average neighbor divergence is bounded by a sufficiently small constant. Fix any common test settings in $[.75,1]$. On interval $i$ the sensor depends on its own sign alone. By the [time separation estimate](phase_precision.md#separation-in-position) the squared distance between its two curves, integrated over that interval and averaged over time, is at least $c\,\delta T^2\lambda^2$. Read off a sign estimate by taking whichever of the two curves is closer to the predicted function on that interval. A wrong sign costs at least a quarter of this squared distance. Randomized predictors may be replaced by their conditional mean under squared loss.

For a uniform prior on signs, pair each sign vector with its neighbor at each coordinate. The average probability of a wrong sign is at least one half times one minus the mean total variation distance of paired training laws. The common test readings add no divergence. The relative entropy bound, Pinsker's inequality and Jensen's inequality make this probability bounded below. Summing over the $m$ intervals proves a lower bound of order
$$
 T^2 m^{-2s}\asymp \min\{1,T^2 (N I_r)^{-2s/(2s+1)}\}.
$$
Combining the two lower bounds finishes the proof.

## Scope

The long test uses only one displacement and a release on a known energy interval. The empirical study also evaluates an extra displacement, different starting frequencies, misspecified dependence and input support, plus network optimization. Its assumptions need separate checks. This theorem is about the information in a training design and calibration precision. In particular it does not claim that the polynomial dependence on settings can be inferred from the binary example, nor that attention is the only way to store a calibration table.
