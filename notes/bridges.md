# An explicit two-sum filter attaining the dimension bound

15 December 2026 UTC. In the [switching observation problem](evidence.md), a scalar update using every observation predicts the hidden sign exactly in the sense of returning its conditional mean. The [dimension bound](evidence.md#the-dimension-theorem) shows how much excess error is unavoidable if we only get to read $d$ linear combinations of the observations. Its upper bound uses a high-dimensional conditional expectation. Here is a constructive alternative with the same worst-case order. It also explains why treating two overlapping summaries as independent observations can be costly.

## Use the two ends of a block

Take $m$ nearly equal consecutive blocks of length at most $\lceil n/m\rceil$, $1\le m\le n$. Include a fair sign $\theta_0$ one transition before the first observation, leaving the original law unchanged. Retain just the latent signs at block boundaries in the probabilistic model. For a block of $B$ steps with endpoints $l,r\in\{-1,1\}$, the conditional mean of sign $i$ within the block is
$$
 U_i=L_i l + R_i r,\qquad
 L_i=\frac{\sinh(\kappa(B-i)/n)}{\sinh(\kappa B/n)},\qquad
 R_i=\frac{\sinh(\kappa i/n)}{\sinh(\kappa B/n)},\quad 1\le i\le B.
$$
Indeed the transition over $j$ steps has mass $(1+a^j l r)/2$ with $a=e^{-\kappa/n}$. Multiplying the transitions on each side of $i$ and normalizing gives $(a^i l+a^{B-i}r)/(1+a^B l r)$. Checking $l=r$ and $l=-r$ gives the displayed coefficients. At $\kappa=0$ use the linear interpolation limit. Only equal endpoints have positive probability then. Conditional on all boundary signs, different blocks are independent.

**Approximate model.** Keep the exact distribution of boundary signs. Replace the Gaussian observation means $b\theta_i$ inside each block by $b U_i$, where $b=\sqrt{q/n}$. Give the observations independent unit noise conditional on these endpoints. The true conditional distribution inside the block is a mixture and generally has correlated residuals. Only two data-dependent numbers per block appear in the approximate likelihood. Set
$$
 z_L=b\sum_i L_i X_i,\quad z_R=b\sum_i R_i X_i,\qquad
 C_{LR}=b^2\sum_i L_i R_i.
$$
The $2\times2$ transfer matrix is proportional to
$$
 M_{lr}=\frac{1+a^B lr}{2}\exp(l z_L+r z_R-lr C_{LR}).
$$
We have dropped the common observation density and $\exp[-b^2\sum(L_i^2+R_i^2)/2]$. The cross term comes from squaring $L_i l+R_i r$ in the Gaussian normalizer. Two memory summaries from the same observations share noise. Omitting this term changes the posterior.

Multiplying the transfer matrices starting from a fair sign and normalizing gives the posterior mean $F_m$ in the approximate model. Equivalently propagate half log odds $y$ from zero by
$$
 c=\tanh\big(\operatorname{atanh}(a^B)-C_{LR}\big),\qquad
 y'=z_R+\operatorname{atanh}(c\tanh(y+z_L)).
$$
For stable implementations one can use $c=(a^B-\tanh C_{LR})/(1-a^B\tanh C_{LR})$. At zero switching, $c=1$ and the two unscaled weights sum to one at each time. The posterior is exact. For a single observation per block $L_1=0,R_1=1$ and the original nonlinear filter is recovered for any switching rate.

For $0<c\le1$ this update has a direct continuous-time interpretation in posterior-mean coordinates. Apply one bounded, state-dependent evidence update with strength $z_L$, relax toward zero with attenuation $c$, then apply a second evidence update with strength $z_R$. For fixed positive $q,\kappa$, sufficiently short blocks have $0<c<1$. Very long blocks can have negative $c$. The positive transfer matrix still makes sense, while the interpretation as decay toward zero no longer applies. In either case all blocks can be formed independently and multiplied in parallel. There are $O(n)$ total weighted additions and $O(m)$ small matrix products, with no need to enumerate paths.

## Finite-record guarantee

For fixed $q,\kappa$ and every $1\le m\le n$,
$$
 \mathbb E_{\rm true}(F-F_m)^2\le C(q,\kappa)\,m^{-3}.
$$
Together with the [adaptive lower bound](evidence.md#a-lower-bound-even-for-adaptive-measurements) this gives the optimal order for $d=2m$ raw linear measurements in its stated range. The construction uses the known observation model. Cost of estimating its parameters is a separate issue.

### Likelihood comparison

Let $Q=N(0,I_n)$ and $K_v(x)=\exp(b v^\top x-b^2\|v\|^2/2)$. For $e\in\{1,\theta_n\}$ define
$$
 A_e=\mathbb E_\theta[e K_\theta],\qquad
 B_e=\mathbb E_\theta[e K_U].
$$
Here $U$ concatenates all bridge means, and $e$ depends only on the boundaries. The true and approximate means are $A_{\theta_n}/A_1$ and $B_{\theta_n}/B_1$. We have $|F_m|\le1$ and $A_1\ge e^{-q/2}$ by sign symmetry. Thus
$$
 \mathbb E_{\rm true}(F-F_m)^2
 \le 2e^{q/2}\sum_{e\in\{1,\theta_n\}}\mathbb E_Q(A_e-B_e)^2 .
$$
Only a second moment of the likelihood difference is needed.

Use a second, independent latent path denoted by primes. The identity $\mathbb E_Q[K_vK_w]=\exp(b^2 v^\top w)$ reduces the right-hand terms to
$$
 \mathbb E_{\theta,\theta'}\left[
 e e'\exp(b^2 U^\top U')
 (e^{X+Y+Z}-e^X-e^Y+1)\right],
$$
where in this calculation only $X,Y,Z$ denote scalars
$$
 D=\theta-U,\quad D'=\theta'-U',\qquad
 X=b^2 D^\top U',\quad Y=b^2 U^\top D',\quad Z=b^2 D^\top D'.
$$
Every exponent is bounded in magnitude by a constant times $q$. Condition on **both** sets of endpoints and denote that conditional expectation by $E_*$. Then $X,Y$ are independent and centered, and $Z$ has mean zero even conditional on either path alone as well as all endpoints. The factor preceding the parentheses is fixed. Expand only in $Z$. The first part without $Z$ has conditional mean $E_*[e^X-1] E_*[e^Y-1]$. The linear part has conditional mean $E_*[(e^X-1)(e^Y-1)Z]$ by centering. The remainder is at most $C Z^2$ in absolute value. Consequently the absolute **conditional expectation** of the parentheses is bounded by
$$
 C\, E_*[X^2] E_*[Y^2]+ C\,E_*[Z^2].
$$
Use $|e^X-1|\le C |X|$, the corresponding centered second-order bound, and $2|XYZ|\le X^2Y^2+Z^2$.

### Block variances

Write $h_j=B_j/n$ and $V_j=B_j^{-1}E_*\|D_j\|^2$ for block $j$. Its unconditional mean is at most $C h_j$. Indeed conditional expectation is the best least-squares estimate from the endpoints. The constant estimate at the left endpoint has squared error at interior step $i$ of expectation $2(1-a^i)\le 2\kappa i/n$. The primed path has the same bounds independently. Independence across blocks given endpoints and Cauchy–Schwarz give
$$
 E_*X^2\le q^2\sum_j h_j^2 V_j,\qquad
 E_*Y^2\le q^2\sum_j h_j^2 V'_j,\qquad
 E_*Z^2\le q^2\sum_j h_j^2 V_j V'_j.
$$
Average the product of the first two bounds and the last bound. This costs at most a constant times
$$
 \left(\sum_j h_j^3\right)^2+\sum_j h_j^4\ \le\ C(m^{-4}+m^{-3}).
$$
We used $\sum h_j=1$ and $\max h_j\le2/m$. This proves the claimed rate. In fact the same calculation works for unequal blocks with these sums in place of the uniform rate.

The proof relies on two cancellations. Replacing the random path by its conditional mean removes a first-order likelihood error. Retaining the shared-noise term makes the remaining observation likelihood a normalized Gaussian for every choice of endpoints. A direct test can remove that single coefficient while keeping the two data-dependent measurements fixed.

## Removing a single scalar changes the exponent

Suppose now $q,\kappa>0$ and take equal blocks $B=n/m\ge2$, $h=1/m$. Let $F^{\rm omit}_m$ use exactly the same two sums, dropping $-lr C_{LR}$ from the transfer matrices. Then, as $m$ increases, uniformly for $B\ge2$,
$$
 \boxed{\quad
 F^{\rm omit}_m-F =
 -\frac{\kappa q}{3}h(1-B^{-2})\,\partial_\kappa F
 + O_{L^2(P_\kappa)}(h^{3/2}).\quad}
$$
The derivative holds the observations fixed. Its norm is bounded above and away from zero uniformly for sufficiently large $n$. The resulting excess mean squared error is of order $m^{-2}$. For $B=1$ both versions are exact. This comparison changes no input weight, no observation and no linear measurement.

### A change to the assumed transition rate

Let $\rho=e^{-\kappa h}$. Since $(1+\rho lr)$ is proportional to $\exp(lr\operatorname{atanh}\rho)$, the omitted term changes the boundary transition parameter to
$$
 \rho_*=\tanh(\operatorname{atanh}\rho+C_{LR}),\qquad \kappa_*=-h^{-1}\log\rho_* .
$$
This is an exact identity provided the observation weights stay at their original values. It gives $\kappa_*<\kappa$. Uniformly in block size the weights differ from linear interpolation by $O(h^2)$, by expanding the hyperbolic sines. The discrete average of $(i/B)(1-i/B)$ is $(1-B^{-2})/6$. Thus
$$
 C_{LR}=\frac{qh}{6}(1-B^{-2})+O(h^3),\qquad
 \kappa_*=\kappa-\frac{\kappa q}{3}h(1-B^{-2})+O(h^2).
$$
For the second expansion use $(1-\rho^2)/\rho=2\sinh(\kappa h)$, observing that the second derivative of $\log\tanh z$ is $O(h)$ for $z\ge\operatorname{atanh}\rho$ at small $h$.

On any compact neighborhood of $\kappa>0$, the derivative in $\kappa$ of either observation weight is $O(h^2)$ uniformly, again from the expansion with the removable zero at $h=0$. Recomputing them at $\kappa_*$ therefore changes the entire vector of bridge means by at most $C h^3$ per entry. For two deterministic mean vectors $U,\tilde U$ so related the $L^2(Q)$ norm of $K_U-K_{\tilde U}$ is $O(h^3)$. Differentiate along their line segment, using $b\|U-\tilde U\|\le C\sqrt q\,h^3$ and Gaussian exponential moments for shifts of bounded norm. Averaging over the endpoints preserves that order. The preceding likelihood proof applied at $\kappa_*$ now gives
$$
 \|F_m^{\rm omit}-F(\kappa_*;X)\|_{L^2(P_{\kappa_*})}=O(h^{3/2}).
$$
Here $P_\alpha$ denotes the data law with switching parameter $\alpha$, and $F(\alpha;X)$ its exact posterior mean.

This estimate transfers to $P_\kappa$ at the same order. Include the latent path and let $J$ be the number of sign changes. The ratio of per-step flip probabilities at $\kappa$ and $\kappa_*$ is bounded by $\exp(C h)$, and the ratio for remaining unchanged is at most one. The full likelihood ratio is bounded by $\exp(C h J)$ since the emissions given the signs are unchanged. On $J\le1/h$ this is bounded. On its complement the original probability is at most $C e^{-1/h}$ by the uniformly bounded exponential moment of $J$ under $P_\kappa$. Both estimates are bounded by one in absolute value.

### Sensitivity of the full filter

Using the notation of the [derivative bounds](evidence.md#bounds-on-the-recursion), differentiating $\phi(r)$ in $\kappa$ at fixed $r$ gives $-\phi'(r)\sinh(2r)/(2n)$. Therefore
$$
 \partial_\kappa F= -\frac{1-F^2}{2n}\sum_{k=1}^{n-1}\sinh(2R_k)G_{kn}.
$$
The path bounds used there hold also under $P_\kappa$ conditional on any latent path since the drift of each cumulative signal is bounded by $q$ in magnitude. In fact they hold uniformly for evaluating the recursion at any nearby positive parameter. The first derivative is bounded by $A=C e^{CM}$. The second derivative is bounded by a quantity of the same form. In the differentiated recursion its propagator is at most one and all added terms involve either $\phi''$, $\partial_\kappa\phi'$ or $\partial^2_\kappa\phi$, each bounded by $A/n$, times at most two already bounded first derivatives. Summation and the outer hyperbolic tangent preserve the bound. These estimates justify Taylor expansion in $L^2(P_\kappa)$, proving the displayed formula.

For a uniform lower bound on the first derivative, consider cumulative observations $S_i=i/n$. Then $0\le R_i\le1$. On this interval $\phi'\ge e^{-C/n}$ by its exact expression. Thus $R_i\ge (i/n)e^{-C}$ by induction, and $G_{kn}\ge e^{-C}$. The derivative formula has one sign and has magnitude at least a positive constant for large $n$.

The derivative stays bounded away from zero in a fixed tube $\max_i|S_i-i/n|\le\epsilon$. For two such driving paths the difference of the recursions is a sum of increments of their cumulative difference propagated by factors in $[0,1]$, by the mean value theorem. For each final index the products of these factors increase with the entering index, so summation by parts bounds the state difference by $2\epsilon$ when comparing with the center path. The derivative products $G_{kn}$ then change by at most $C\epsilon$ by telescoping with $|\phi''|\le C/n$ on this bounded region. Apply the formula again and choose small $\epsilon$. The tube has probability bounded below uniformly in $n$. On the all-positive component $S_i$ is a Brownian path with variance rate $q$ and drift $q$ sampled at $i/n$. A fixed uniform tube around a linear function starting at zero has positive probability. For example, divide time into a fixed sufficiently fine grid, require the Gaussian values at grid points to lie within half the tube, and the independent bridges on these intervals to stay within the other half. Each event has positive probability. The component itself has probability at least $e^{-\kappa}/2$. This completes the lower bound.

A learned decay parameter could absorb some of this change at one block length. The required change varies with length, which is why the comparison should include new sampling rates.

## Why a second sum matters

For $B\ge2$ the best estimate from just the unweighted sum in each equal block has excess mean squared error of order $m^{-2}$. This provides a separate matched-measurement-count comparison using twice as many blocks when available. Giving the first and last samples different weights changes the order of the error.

For a lower bound under $Q_+$ use the first rather than the second derivative. The gradient components are $b g_i$ with $g_i=(1-F^2)G_{in}$. We have $\mathbb E_+ g_i\ge c>0$ uniformly since the event $M\le C$ has uniform positive probability and on this event each transition derivative is at least $\exp(-C'/n)$. Also $g_{i+1}-g_i\ge(1-a)g_{i+1}$. Thus the expected gradient increases by at least $c n^{-3/2}$ per step for fixed positive $q,\kappa$. On a block of length $B$ its squared distance from a constant is at least $c^2 B(B^2-1)/(12n^3)$, using the variance of an arithmetic progression or the sum of all squared pairwise differences. All standard Gaussian coordinates along vectors orthogonal to the block constants are independent of the observed sums under $Q_+$. Gaussian integration by parts and Bessel's inequality with these linear coordinates bound the mean squared approximation error below by the sum of those distances. Multiplying by the component probability gives at least a constant times $(1-B^{-2})m^{-2}$.

The conditional expectation upper bound of the [dimension proof](evidence.md#upper-bound-by-two-measurements-per-block) with block constants instead of linear interpolation gives $O(m^{-2})$ by the first difference bound. There is also a direct implementation with the same order. Attribute all the observations to the final sign of their own block and use the correct boundary transition. Let $U$ now repeat that sign throughout the block. This is an approximation from block sums alone. We may use exactly the same two likelihoods $A_e,B_e$ with this $U$. Relative to the true sign, $\mathbb E|\theta_i-U_i|\le C/m$ for every $i$. In the two-copy calculation the scalar differences satisfy
$$
 \mathbb E|Z|\le b^2\sum_i(\mathbb E|\theta_i-U_i|)^2\le C/m^2,\qquad
 \mathbb E|XY|\le b^4\left(\sum_i\mathbb E|\theta_i-U_i|\right)^2\le C/m^2 .
$$
Use independence of the paths, the unit bound on $U_i$, and $|e^{X+Y+Z}-e^X-e^Y+1|\le C(|Z|+|XY|)$ on the bounded range. This proves the same order for the endpoint-only filter. Similarly, replacing the two hyperbolic weights by linear interpolation and recomputing the shared-noise correction preserves the $O(m^{-3})$ result. Each conditional mean changes by $O(h^2)$, giving $O(h^2)$ in likelihood norm by Gaussian shift differentiation.
