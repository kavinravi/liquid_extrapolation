# Which short records would make extrapolation reliable?

15 December 2026 UTC. In the [learned clock study](signed_replication.md), the exponent uniquely determines the scale of the signal on every new grid. This is a serious assumption. With a curved log response two systems can agree at both training durations yet differ on the test. This note asks what can be achieved by choosing the durations in short labelled histories. It treats the physical test horizon as fixed. The number of labelled positions is the cost.

## Setting and answer

Let $x=\log(h_0/h)$, so $x=0$ is the base spacing, and $x=L=\log(nh_0)$ is the target with $n$ readings per unit time. Write the evidence from one observation as
$$
 S\sqrt{h_0}\,e^{-x/2+u(x)}\phi(X).
$$
The signed model, observed polarity $S$, ideal pair $X$, labels and Markov rate $\kappa\in[0,K]$ are as in the [learning problem](learning_changes.md#result). Absorb $G$ in the smooth unknown measurement $\phi$. Assume the same size and smoothness bounds for a two-variable function with $s\ge2$ derivatives and with norm bounded away from zero. Take $u(0)=0$, $|u|\le A$ and let $u'$ be Lipschitz with constant at most $\rho$. A power law corresponds to $u(x)=(1/2-p)x$. For the new result $\rho$ can range from zero to arbitrarily large values. The allowed clock interval is $[-D,L]$ with fixed $D\ge0$.

Use $N$ labelled training positions in independent short records of fixed length at least two. A record can be placed at any $x\in[-D,T]$ with $1\le T<L$ and $L\ge3$. Thus even the closest allowed training spacing is at least $e^g$ times as long as the test spacing, with $g=L-T>0$. Sampling choices may depend on previous records. The test is fresh and has ideal coordinates. The target is the conditional mean of the last sign given the test observations under the actual parameters. No test labels are available.

For $\rho>0$ let $t$ be the unique positive solution
$$
 \rho^2 t^4=e^{L-t}/N,\qquad
 W=\rho^2\min\{L,\max(g,t)\}^4.
$$
For $\rho=0$ put $W=0$. Under the stated assumptions the best worst-case mean squared terminal error over training designs and predictors is
$$
 \boxed{\displaystyle
 R\asymp \min\{1,\ N^{-s/(s+1)}+L^2/N+W\}.} \tag{1}
$$
Constants can depend on the fixed bounds, $D,h_0$ and the training record length. The result holds for sufficiently large $n,N$. The upper bound needs at most three durations, all chosen before seeing data. The lower bound even allows adaptive designs. No claim about a universal clock for unrestricted sensors is intended.

The three costs have different causes. One has to learn the response, estimate its time slope, and then pay for uncertainty about how that slope changes. If $g$ stays fixed and positive, even infinitely many labels leave a price of order $\min(1,\rho^2g^4)$ when the other terms vanish. If a constant fraction of the distance in log time is unobserved, curvature of order $1/L^2$ is enough to matter. Permitting much shorter training durations introduces a different difficulty. Each labelled measurement then carries little information. At the same label budget, the closest observed duration need not be the best one.

The use of derivative restrictions to bound extrapolation has precedent, for example [Pfister and Bühlmann](https://arxiv.org/pdf/2402.09758). Their setting bounds derivatives outside the data support using derivatives inside it. Here a numerical curvature bound is supplied and the data support is a decision. [Gao](https://arxiv.org/pdf/1710.06809) studies linear minimax estimation at a boundary with a Lipschitz first derivative. Our first result permits arbitrary nonlinear filters and adaptive clock choices with binary responses.

## Estimating scale at a chosen duration

Recall the [label reduction](learning_changes.md#reduction-of-the-labelled-task). At the base duration we observe independent pairs with response $Y=S\theta$ of mean $m=\tanh(\sqrt{h_0}\phi(X))$. At clock $x\ge0$ it is $F_b(m)=\tanh(b\operatorname{atanh}m)$ for $b=e^{-x/2+u(x)}$. A constant fraction of $N$ labels at zero supplies the local projection estimate $\widehat m$ as in that proof. Clip to a known compact subinterval of $(-1,1)$ containing all true means. On fresh fractions at zero and $x$, use the [weighted equation](weighted_clock.md) in the free variable $v\in[-A,A]$ with $b_v=e^{-x/2+v}$ in place of its scale parameter. Explicitly, with $w(z)=z(1-z^2)$,
$$
 e^{x/2}\left[
 \operatorname{avg}_x w(\widehat m)(Y-F_{b_v}(\widehat m))-
 \operatorname{avg}_0\widehat m b_v(1-F_{b_v}(\widehat m)^2)(Y-\widehat m)
 \right].
$$
Use the same endpoint or bracketed-root rule. At $x=0$ the true residual scale is known to be zero and we may set its estimate to zero.

For clarity, the original bounded-correction proof assumed scale at least one. Here the fitted probability is clipped first. After multiplication by $e^{x/2}$ the first two derivatives in the regression mean of $F_{b_v}$ are uniformly bounded on this compact interval, including for $b_v<1$. The derivatives in $v$ of these rescaled functions are bounded too. The population equation with $\widehat m=m$ has derivative at most $-c<0$ since $\mathbb E m^2$ stays positive. The conditional mean error is $O(d^2+|v-u(x)|d)$ where $d=\|\widehat m-m\|_2$, by the same weighted Taylor argument. The conditional supremum fluctuation has second moment $O(e^x/N)$ by bounding its value at the left endpoint plus the integral of the derivative in absolute value. Use $\mathbb E d^4=O(N^{-2s/(s+1)})$. The [root argument](weighted_clock.md#guarantee) gives
$$
 \mathbb E(\widehat u(x)-u(x))^2\le C\min(1,e^x/N). \tag{2}
$$
The two nonzero clock estimates may share the base sample. The variance bounds need no independence between the two estimates. Use the base sign flips for $\kappa$.

## Upper bound by choosing two locations in addition to zero

For $0\le x<y\le T$ extrapolate the line through the two estimates and clip the result to $[-A,A]$. Its squared error is bounded in expectation by a constant times
$$
 \rho^2(L-x)^2(L-y)^2+
 \frac{e^y}{N}\left(\frac{L-x}{y-x}\right)^2. \tag{3}
$$
The first term follows by integrating the Lipschitz bound on the derivative, or the nonnegative interpolation kernel below. The second follows from (2) and the two weights. With $\rho=0$ take $x=0,y=1$.

Otherwise put $b=\max(g,t)$. If $b\le1$, use $y=L-b,x=L-2b$. These are feasible and the weights are $-1,2$. The variance term is at most $4e^L/N\le4e\rho^2t^4$ and the first term is $4\rho^2 b^4$. If $b>1$ and $2b\le L-1$, take $y=L-2b,x=y-1$. The bias term is $O(\rho^2 b^4)$. The variance term is at most $(1+2b)^2 e^{-b}e^{L-t}/N=O(\rho^2 t^4)$. Otherwise take $x=0,y=1$. In that case $\min(L,b)\ge L/3$ so the first term is $O(W)$, and the second is $O(L^2/N)$.

The estimated score deployed at $L$ is $e^{\widehat u(L)}\widehat\phi$. The [running sum argument](learning_changes.md#deploying-the-estimates) bounds its risk by a constant times the sum of the two component risks and the rate error $O(1/N)$. All true and fitted multipliers are bounded. This proves the upper bound with the cap from bounded outputs.

## Lower bounds against adaptive sampling

It suffices to use $\kappa=0$ throughout and identity calibrations. Under the test reference all observations are independent of the parameters. Equation (3) of the [interaction proof](order_filter.md#training-changing-instruments-and-architectural-error) applied to two posterior draws gives a lower bound by the Bayes squared $L^2$ risk of estimating $e^{u(L)}\phi$ from training alone. Transfer to the observation law by the uniform lower bound on its marginal density. This accounts for all information in the unlabelled test sequence.

At a chosen location $x$, the relative entropy per labelled position between two such models is at most
$$
 C e^{-x}\|e^{u_1(x)}\phi_1-e^{u_2(x)}\phi_2\|_2^2.
$$
The conditional probabilities are bounded away from zero and one and tanh is Lipschitz. The conditional design rule given past data is the same in both worlds. Taking conditional expectations of successive log likelihood ratios bounds the divergence of the whole adaptive experiment by $N$ times the supremum of this single-position bound. This reasoning allows randomization by the learner.

* **Sensor.** Fix $u=0$. The smooth bump lower bound from the [learning argument](learning_changes.md#why-one-scalar-answer-still-has-to-pay-each-cost) still applies since $e^{-x}\le e^D$. This gives $N^{-s/(s+1)}$.
* **Slope.** Use a fixed nonzero response. Compare $u=0$ to $u(x)=\delta x/L$ with $\delta=c\min(1,L/\sqrt N)$. Since $\sup_{x\ge-D}x^2e^{-x}<\infty$, divergence is bounded by $C c^2$. The target discrepancy in norm is at least a constant times $\delta$. For $c$ sufficiently small the two admissible models have total variation below one half, proving the slope term.
* **Unobserved interval.** For any $0<h\le L$ take $u_h(x)=\delta[(x-L+h)_+/h]^2$ and $\delta=c\min(1,\rho h^2)$. This is admissible, with Lipschitz derivative at most $2\delta/h^2$. At $h=g$ the zero response in log scale and this perturbation agree at all allowed locations, regardless of sample size.
* **Scarce information near the target.** Now use $h=\min(t,L)$. The two scales agree below $L-h$. Above it the total divergence is at most $C N e^{-L+h}\delta^2\le C c^2$, by the definition of $t$. Again take $c$ small enough. The two perturbations together give order $\min(1,W)$ by taking the larger loss.

The maximum of these lower bounds proves (1) up to constants. If independent unknown test calibrations with at most $J$ joint periods are also allowed, add $\rho(n,J)/n$ from the [calibration result](learning_changes.md#result) inside the cap, using its notation for the separate change-count term. Its upper bound uses only unsigned coordinates and its lower bound already holds with the true clock supplied. A key-degree restriction with tanh adds $\bar k^2$ for maximum switching rate $\bar k\le K$ by the [order result](order_filter.md#training-changing-instruments-and-architectural-error) with $a=1$. The unrestricted result above does not need either extension.

## Exactly optimizing a linear design criterion

For numerical choices there is a simpler regression problem with an exact solution. Suppose a unit of effort at $x\in[0,T]$ gives an unbiased observation of $v(x)$ with variance $\sigma^2 e^x$. Allocate total effort $M$ continuously across finitely many locations, with independent sample means and variances inversely proportional to effort. Let $v'$ be $\rho$-Lipschitz, allowing arbitrary intercept and slope. Estimate $v(L)$ by a fixed linear combination of these means. This abstracts the variance scale in (2). The actual log-scale estimates from binary labels may be biased or correlated and have different constants. Exact optimality here applies only to the regression criterion. The two-clock property also gives a rate-optimal design for the original problem as explained below.

A **two-point** design is minimax among all such linear designs. For $0\le x<y\le T$ put $s(r)=e^{r/2}$ and
$$
 B=\tfrac12(L-x)(L-y),\qquad
 V=\frac{(L-y)s(x)+(L-x)s(y)}{y-x}.
$$
Choose $x,y$ minimizing
$$
 \rho^2 B^2+\sigma^2 V^2/M. \tag{4}
$$
Use the line extrapolation weights $-(L-y)/(y-x)$ and $(L-x)/(y-x)$, with efforts proportional to their absolute values times $s(x),s(y)$ respectively. This is related to classical [optimal design for a linear contrast](https://arxiv.org/pdf/0911.3801), with a curvature bias in the criterion.

**Reduction to a dual inequality.** For arbitrary locations $t_i$ let $b_i$ be the estimator weights. Finite risk requires $\sum_i b_i=1,\sum_i b_i t_i=L$ by testing affine functions. Effort proportional to $|b_i|s(t_i)$ minimizes variance by Cauchy–Schwarz, giving $\sigma^2 V_b^2/M$, with $V_b=\sum_i|b_i|s(t_i)$. For the bias write
$$
 K_b(r)=L-r-\sum_i b_i(t_i-r)_+,\quad 0\le r\le L,\qquad
 B_b=\int_0^L |K_b(r)|\,dr.
$$
Integrating the second derivative twice shows that the maximum absolute bias is $\rho B_b$, attained by taking $v''=\rho\operatorname{sign}K_b$ almost everywhere. For two locations the kernel vanishes before $x$, equals $(L-y)(r-x)/(y-x)$ from $x$ to $y$ and $L-r$ thereafter. Thus $B_b=B$.

Fix a minimizing pair in (4), which exists since $L>T$ makes the variance diverge at coincidence. Write
$$
 \lambda=\rho^2 M B/(\sigma^2 V).
$$
If every design has $V_b+\lambda B_b\ge V+\lambda B$, (4) is globally optimal even allowing arbitrarily many points. This follows by expanding the two squares around $(B,V)$ and keeping the linear terms. To prove the inequality we construct a function $F$ with $\lambda$-Lipschitz derivative, $|F(r)|\le s(r)$ on $[0,T]$ and $F(L)=V+\lambda B$. The kernel formula gives $F(L)\le V_b+\lambda B_b$ for every competing rule.

**The witness.** On $[x,L]$ take the unique quadratic with $F(x)=-s(x)$, $F(y)=s(y)$, $F''=\lambda$. By the two-point kernel it has the required value at $L$. First-order conditions for the minimizing pair give
$$
 F'(x)\ge-s'(x),\qquad F'(y)\ge s'(y),
$$
with equality at the left if $x>0$ and at the right if $y<T$. To see the signs, write $\Delta=y-x$ and $m=(s(x)+s(y))/\Delta$. The two derivatives of the quadratic are $m-\lambda\Delta/2$ and $m+\lambda\Delta/2$. At the optimum the derivatives of (4) are a positive common multiple of those of $V+\lambda B$ holding $\lambda$ fixed. The latter are $(L-y)(F'(x)+s'(x))/\Delta$ and $(L-x)(s'(y)-F'(y))/\Delta$.

Now $F+s$ is convex and nondecreasing after $x$. On $[x,y]$ the derivative of $F-s$ is concave because $s'''>0$ and is nonnegative at $y$. Hence $F-s$ can only decrease and then increase, or increase throughout, and its largest endpoint value is zero. If $y<T$, then $\lambda<s''(y)$, since otherwise $F-s$ would be convex up to its zero with derivative zero at $y$, contradicting its negative value at $x$. Thus $F-s$ decreases after $y$. If $x>0$, the left tangency requires
$$
 \lambda=2(s(y)+s(x))/\Delta^2+s(x)/\Delta>s(x)/4
$$
by the exponential series. Extend $F$ by $-s$ to the left. The derivative remains continuous with Lipschitz constant at most $\lambda$. This proves the witness and the global result. The proof works at the fixed boundaries as well.

**Computation.** One may solve for $\lambda$ by a scalar search. The same witness proves that a pair satisfying the indicated endpoint conditions minimizes $V+\lambda B$ for a supplied $\lambda$. For an unconstrained right endpoint define
$$
 d_0=2(1+e^{-d_0/2})=2.556929\ldots,\quad
 d_*=4\coth(d_*/4)=4.798715\ldots,\quad
 \lambda_*=(1+e^{d_*/2})/(2d_*).
$$
When $0\le\lambda\le\lambda_*$ take $x=0$ and solve $[e^{y/2}(y-2)-2]/y^2=\lambda$ on $[d_0,d_*]$. The left expression is strictly increasing there. For larger $\lambda$ use $x=2\log(\lambda/\lambda_*)$ and $y=x+d_*$. These formulas follow by setting the right derivative to tangency and testing the left derivative, then setting both to tangency when the left endpoint leaves zero. With $y>T$, take $y=T$. Retain $x=0$ when $\lambda\le 2(s(T)+1)/T^2+1/T$, otherwise solve $2(s(T)+s(x))/(T-x)^2+s(x)/(T-x)=\lambda$. This left side increases strictly to infinity. The right endpoint condition when $x>0$ is now equivalent to $\Delta\le d_*$, which follows by the truncation. At $x=0$ it follows from the monotone expression for right tangency. These choices are continuous. As $\lambda$ grows, comparison of the minima of $V+\lambda B$ at two values shows $B$ decreases weakly and $V$ increases weakly. Therefore the equation for $\lambda$ in (4) has a unique solution.

**Back to labels.** The estimator in (2) with a separate fraction of the labels allocated at zero for learning and the remaining labels in two constant-sized groups gives risk at most a constant times (4) with $M$ proportional to $N$ and fixed $\sigma>0$, in addition to the sensor and rate terms. For two nonzero groups equal allocation costs at most a factor of two in the independent variance expression, and another fixed factor handles arbitrary dependence. Comparing (4) at its optimum to the constructive design of (3) proves that these locations achieve the rate in (1). For an endpoint at zero no extra sample is necessary for the known value $u(0)$. Giving either group a vanishing fraction without revisiting the nuisance estimates would require additional care.
