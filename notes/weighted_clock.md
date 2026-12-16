# A bounded correction for learning the time exponent

15 December 2026 UTC. The [squared norm estimator](learning_changes.md) has the right asymptotic rate for fixed bounds but uses the derivative of $\operatorname{atanh}(u)^2$. Near a fitted probability of zero or one the derivative is large. The [signed pilot follow-up](signed_reference.md) showed a finite-sample problem on Mix. The second training group can instead be compared directly to the first on the binary response scale.

## Equation

Let $m=m_0$ be the mean of $Y=S\theta$ at spacing $h_0$ conditional on the ideal reading $X$. At spacing $h_0e^D$ the conditional mean is $F_{t_*}(m)$ where
$$
 t_*=\exp(p_*D),\quad F_t(u)=\tanh(t\operatorname{atanh}u).
$$
Use $0<D\le D_{\max}$ and powers in a fixed compact positive interval containing $p_*$. Then $1\le t\le T$ for a fixed $T$. Train an estimate $u=\widehat m(X)\in(-1,1)$ on a fixed fraction of the lower-duration examples. Use independent evaluation groups with counts of order $N$ at each duration. For $w(u)=u(1-u^2)$ form
$$
 \widehat B(t)
 =\operatorname{avg}_{1} w(u)\left(Y-F_t(u)\right)
 -\operatorname{avg}_{0} ut\left(1-F_t(u)^2\right)(Y-u).
$$
The subscripts refer to the two evaluation groups. Bracket a root in the allowed interval for $t$, or choose its lower endpoint if the contrast there is nonpositive and its upper endpoint if the contrast there is nonnegative. If both endpoint rules apply use the first. One can reverse the training and evaluation folds and average the two contrasts before finding the root. The empirical function need not be monotone.

All summands are bounded uniformly even if some fitted means approach the edge of the interval. The second term removes a first-order error. Indeed $w(u)\partial_u F_t(u)=ut(1-F_t(u)^2)$. This particular weighting keeps the correction bounded and forces the instrument to change sign with the fitted response.

## Guarantee

Assume the original conditions on the true signal, so $|m|\le1-\eta$ for a fixed $\eta>0$ and $\mathbb E m^2$ is bounded below. For the exact root or endpoint rule,
$$
 \mathbb E(\widehat p-p_*)^2 \le
 C\min\left(1,\ \frac{N^{-1}+\mathbb E\|\widehat m-m\|_2^4}{D^2}\right),
$$
with the mean of the two fourth moments for two folds. Here $\widehat p=\log\widehat t/D$. The localized polynomial projection in the [learning proof](learning_changes.md#reduction-of-the-labelled-task) has $\mathbb E\|\widehat m-m\|_2^4=O(N^{-2s/(s+1)})$. The same transfer rate follows. This result does not assert optimal finite-sample constants.

To see it, write
$$
 B(t)=\mathbb E w(m)(F_{t_*}(m)-F_t(m)).
$$
Its derivative is at most $-c<0$ since $m\operatorname{atanh}m\ge m^2$ and both $1-m^2$ and $1-F_t(m)^2$ are bounded below. Let $\bar B$ be the conditional expectation of the empirical contrast given the first-stage fit for one fold. With $d=\|\widehat m-m\|_2$,
$$
 |\bar B(t)-B(t)|\le C\big(d^2+|t-t_*|d\big).
$$
For the weight replacement use Lipschitz continuity of $w$, Cauchy–Schwarz and bounded $\partial_t F_t$. The remaining term is the weighted Taylor remainder of $F_t$ around $u$ evaluated at $m$. For $|v|<1$,
$$
 0\le F'_t(v)\le t,\qquad
 F''_t(v)=2F'_t(v)\frac{v-tF_t(v)}{1-v^2},
$$
where primes denote derivatives in the value. The first bound uses $t\ge1$. Along $v=(1-a)u+am$, concavity gives $1-v^2\ge(1-a)(1-u^2)$. The factor $1-a$ in the integral remainder and the factor $1-u^2$ in $w$ cancel this potential singularity. Thus the absolute weighted remainder is at most $C|u-m|^2$, including for a very inaccurate $u$.

Conditionally the mean-zero fluctuation $\widehat B-\bar B$ and its derivative in $t$ have variance at most $C/N$ at every $t$ by independence. This uses bounded $|\operatorname{atanh}(u)|(1-F_t(u)^2)$ for $t\ge1$. Bound the supremum of the fluctuation by its absolute value at the left endpoint plus the integral of its absolute derivative. By Cauchy–Schwarz its supremum has second moment $O(1/N)$. For two folds apply the argument to each separately and average the bounds.

Let $q=|\widehat t-t_*|$. The sign condition at the chosen endpoint or root and the previous estimates imply
$$
 cq\le C d^2+Cqd+\sup_t|\widehat B(t)-\bar B(t)|.
$$
When $Cd\le c/2$ absorb the middle term. Otherwise use the bounded range of $q$ to bound it by a constant times $d^2$. Square, average and divide by $D^2$, using the Lipschitz constant of $\log$ on $[1,T]$. This proves the result. Stopping bisection with a power bracket of width $\delta$ adds at most a constant times $\delta^2$ to the bound. The [implementation](../scripts/signed_reference.py) uses width $2^{-27}$ after 26 steps.

The bound uses fresh observations to evaluate the fitted mean. A model fitted on all signs and recalibrated on those same signs needs a separate argument. Learning the clock alone also leaves any systematic error in the fitted shape or the state transition in place.
