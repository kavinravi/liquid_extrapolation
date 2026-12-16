# The error close to an integer number of iterations

15 December 2026 UTC. Mathematical follow-up to the [two-duration result](unknown_link.md). This argument is a draft for review. It uses its definitions, model assumptions, reduction to score risk, and estimates on whole iterations. It addresses the unresolved case in that result, in which the requested translation approaches the lattice of observed translations as the number of labels increases.

## Rate

Use **only the original two groups**. Write $q=k+\sigma$ using a nearest integer $k$, and set $\rho=|\sigma|\le1/2$. Set $\rho^2\log(e/\rho)=0$ at zero. Under the [same assumptions](unknown_link.md#model-and-result) the sharp rate up to constants is
$$
 \boxed{\displaystyle R\asymp R_0+r^2\rho^2\log(e/\rho).} \tag{1}
$$
As before $r=N^{-1/5}$ and $\gamma=(nh_0)^{-1/2}$. For $\gamma\ge r$, $R_0=r^4/\gamma^2$. For $\gamma<r$ use the original small-scale formula with the logarithmic growth if the power is unknown, or $R_0=r^2$ with known half power. In this latter regime (1) already follows from the preceding bounds. For the rest of the proof assume $\gamma\ge r$.

A single sinusoidal ambiguity gives only the term $r^2\rho^2$ near the lattice. The extra logarithm arises because many different angular frequencies, learned from different parts of the very short training interval near the zero **sensor value**, contribute comparable derivative uncertainty. Here angular frequency refers to oscillation in the logarithm of the scalar sensor. The proof controls their accumulated **integrated** squared error. Summing worst-case absolute errors would lose a second logarithm.

## A finite estimator of the conjugacy

Write $d=\log\lambda=pD$, bounded above and below by positive constants, and use the log sensor coordinate $s=\log a(x)$ for $x>0$. Its upper end is $s_*=\log a(1)$. On this scale $g$ is the translation by $-d$. The estimator operates in $x$, so this coordinate is needed only for the analysis.

Use [the same knot estimates](unknown_link.md#learning-whole-iterates) and good event, replacing the linear interpolation by cubic Hermite interpolation. For each knot except zero choose the secant slope to its left, and at zero choose the first secant slope. Thus the first interval is exactly linear. Check for slopes bounded below by half the class lower bound, bounded above by twice its upper bound and a gap at least half the class lower bound on $(m_1-m_0)/x$. Return zero on failure. On the good event all checks hold for large $N$. The local cubic, by rescaling a cell to unit width and subtracting a tangent, gives the following bounds for each curve $\hat m$.

* Uniform derivative error $O(\sqrt r)$ and second derivative bounded almost everywhere by $C/\sqrt r$. The latter uses the knot error threshold $O(r^{3/2})$ divided by squared mesh size.
* At each deterministic argument, RMS errors $O(\min(r^2,rx))$ in value and $O(r)$ in slope. The second derivative has RMS bounded by a constant. Indeed each adjacent knot has RMS error $O(r^2)$ and the degree-three basis functions on the unit cell have bounded first two derivatives. On the first interval the value and derivative bounds follow from the first slope. The true tangent remainder is $O(r^2)$ on the required cells.

RMS here and below includes the good-event indicator. Form $\hat g=\hat m_1^{-1}\hat m_0$ and $\hat d=\log(\hat m_1'(0)/\hat m_0'(0))$. With the passing checks $\hat g(x)\le\beta x$, $\beta<1$ fixed. Iterate until $\hat g^J(1)$ is within the first cell of width $b$. Set
$$
 \hat a(x)=e^{J\hat d}\hat g^J(x),\qquad
 \hat y=\hat a^{-1}\big(e^{-q\hat d}\hat a(x)\big), \qquad
 \hat m_*=\hat m_0(\hat y).
$$
This uses $O(1+\log(1/r))$ iterates. The inverse exists since the input lies between 0 and $\hat a(x)$. The definition is independent of any further iterations since $\hat g(x)=e^{-\hat d}x$ in the first cell. Hence $\hat a\circ\hat g=e^{-\hat d}\hat a$ exactly. Retain the fitted ratio in this step even when the true power is available, ensuring exact agreement with whole iterations. Clip the final response and use the same rate estimate and filter as before.

Define on $(-\infty,s_*]$
$$
 G(s)=\log a(\hat g(a^{-1}(e^s))),\quad
 S(s)=\log\hat a(a^{-1}(e^s)),\quad
 V(s)=S(s)-S(s-d)-\hat d=S(G(s))-S(s-d).
$$
Write $W(s)=S(s)-s$. The next estimates are uniform over $s$, with $t=e^s$. All constants may depend on the fixed class, $h_0$ and $D$.
$$
 \begin{split}
 c\le S'(s)&\le C,\qquad
 \|V(s)\|_{\rm rms}\le C\min(r,r^2/t),\\
 \|V'(s)\|_{\rm rms}&\le C\min(r,t),\qquad
 \mathbb E\left[\mathbf1_{\rm good}\int_I |V''(v)|^2dv\right]\le C_I t^2.
 \end{split}\tag{2}
$$
Here $I$ is a log interval ending at $s$, of any fixed bounded length, with a constant controlled by the length bound alone. The second derivatives in this argument can be taken almost everywhere. The first derivatives are locally Lipschitz.

### Proof of (2)

First, $\|G(s)-(s-d)\|_{\rm rms}\le C\min(r,r^2/t)$ by comparing the two fits at $x$ and the deterministic $g(x)$ and using the inverse slope bound. In absolute coordinates this says $\|\hat g(x)-g(x)\|_{\rm rms}\le C\min(rx,r^2)$. For the derivative evaluate
$$
 \hat g'(x)=\hat m_0'(x)/\hat m_1'(\hat g(x)).
$$
Moving from $g(x)$ to $\hat g(x)$ in the denominator costs at most $Cr^{-1/2}|\hat g(x)-g(x)|$, with RMS $O(r^{3/2})$. Together with the two pointwise slope estimates and the log chain rule this gives $\|G'(s)-1\|_{\rm rms}\le Cr$. When $x<b$ the exact linearity of $\hat g$ and the regularity of the true $a$ give $|G'(s)-1|\le Ct$. These imply the combined RMS bound $C\min(t,r)$ since $t\asymp x$ and $b\asymp r$.

The corresponding good-event uniform derivative bound is $|G'-1|\le C\sqrt r$ by the uniform slope estimates and the Lipschitz derivatives of the true maps. For $i\le J\le C(1+\log(1/r))$, derivatives of $G^i$ are bounded above and below by positive constants. Also
$$
 |G^i(s)-(s-id)|\le C i\sqrt r\le C
$$
by the uniform relative value bound. If $B(s)=\log a^{-1}(e^s)$ then $S(s)=J\hat d+B(G^J(s))$, with $B'$ bounded above and below by positive constants and $|B''(s)|\le Ct$. This proves the first derivative bounds for $S$ and the value bound for $V$.

For the curvature estimates it is useful to track $G''$. Put $x=a^{-1}(e^s)$ and $y=\hat g(x)$. The ordinary chain rule gives
$$
 |G''(s)|\le Ct\big(1+|\hat m_0''(x)|+|\hat m_1''(y)|\big)
       + C|\hat g'(x)-\hat g(x)/x|.
$$
Indeed differentiating the log derivative $x\hat g'(x)/\hat g(x)$ gives a term with $x\hat g''(x)$ and another bounded by the discrepancy of the slope and the secant to zero. The true coordinate changes have bounded log slopes and log curvature $O(t)$. The discrepancy vanishes for $x<b$. For $x\ge b$ it is bounded by $C(t+\sqrt r)$ uniformly and $C(t+r)$ in RMS. Thus $|G''(s)|\le Ct/\sqrt r$ and $\mathbb E[\mathbf1_{\rm good}\int_I|G''|^2]\le C_I t^2$. For the latter, integrate the term at the random $y$ by the change of variable $s\mapsto\log y$. Its derivative is bounded above and below. Its image lies in a deterministic interval of bounded length at log distance $O(1)$ from $s$ at the upper end of $I$. This permits the deterministic pointwise second-moment estimate for the fitted curvature. If the enclosing interval extends past the domain, intersect with that domain.

The second derivative of $B\circ G^J$ is bounded by
$$
 C\left(t e^{-Jd}+\sum_{i<J}|G''\circ G^i|\right)
$$
since all partial derivative products are bounded. This yields $|S''(s)|\le Ct/\sqrt r$ by geometric summation. The RMS of the $L^2(I)$ norm is at most $C_I t$ by the same sum, changing variables by $G^i$ in each term. The image interval is now within a bounded enlargement of $I-id$ and the inverse derivatives are bounded. This proves the last bound in (2) by differencing $S''$ and its translate. Finally
$$
 V'(s)=S'(G(s))(G'(s)-1)+S'(G(s))-S'(s-d).
$$
The second pair costs at most $C t/\sqrt r$ times the error in the value of $G$, hence has RMS $O(\sqrt r\min(t,r))$. The first term has RMS $O(\min(t,r))$. This proves (2).

### Summing the translation errors

The error in the log sensor coordinate at the endpoint is bounded by $C|S(s)-S(s-qd)-q\hat d|$ by invertibility. Split the expression inside the absolute value as
$$
 \sum_{i<k} V(s-id) + \sigma(d-\hat d)
 + W(s-kd)-W(s-(k+\sigma)d).
$$
The first sum has RMS at most $Cr^2/(\gamma t)$ by (2) and geometric summation since $e^{-kd}\asymp\gamma$. The fitted log ratio has RMS error $O(r)$.

For the remaining increment take $z$ to be the larger argument and $h=\rho d$. By telescoping, using that $W$ tends to a constant at $-\infty$,
$$
 W(z)-W(z-h)=\sum_{j\ge0}\big[V(z-jd)-V(z-h-jd)\big]. \tag{3}
$$
In fact $\hat a(x)=x$ in the first cell and $a$ has a positive derivative at zero. The constant difference $d-\hat d$ disappears on subtracting the paired terms.

Integrate over any unit interval $[z_0-1,z_0]$ in the domain. Let $t_j=e^{z_0-jd}$. Suppose $\rho>0$. The part with $t_j>r/\rho$ costs at most $Cr\rho$ in root integrated mean square using the value bounds and the geometric sum of $r^2/t_j$. The part with $t_j<r$ costs at most $Cr\rho$ by integrating the derivative estimate $C t_j$ over distance $h$ and summing. There remain at most $C\log(e/\rho)$ indices.

Here one needs cancellation in the integral. For a common offset $0\le u\le h$ consider $w_j(z)=V(z-u-jd)$ on the unit interval. Each $\mathbb E[\mathbf1_{\rm good}\int|w_j'|^2]\le Cr^2$. For $i<j$ among the remaining indices integrate by parts in $\int w_i'w_j'$. Use (2) and Cauchy–Schwarz on the two boundary products $w_iw_j'$ and on $\int w_iw_j''$. This gives
$$
 \mathbb E\left[\mathbf1_{\rm good}\left|\int w_i'w_j'\right|\right]
 \le C(r^3/t_i+r^2 t_j/t_i)\le C r^2 e^{-(j-i)d}.
$$
The summed derivative therefore costs at most $Cr\sqrt{\log(e/\rho)}$ in root integrated mean square. Integrate over the offset $u$ to get $Cr\rho\sqrt{\log(e/\rho)}$ for (3).

For prediction, clipping as in the [whole-iteration proof](unknown_link.md#learning-whole-iterates) bounds squared effective response error by $Cx^2$ times squared log error. The extra log error from $\hat m_0$ at the deterministic argument $g^q(x)$ is bounded in RMS by $Cr^2/(\gamma t)$, and its fitted log slopes are bounded. The $x^2$ factor cancels $1/t^2$ in both whole-step terms. For (3), decompose $s$ into successive unit intervals ending at $s_*,s_*-1,\ldots$. The corresponding $z$ intervals are fixed translates. The measure $x^2 dx$ has density at most $Ce^{3s}$ with respect to $ds$, so the integrated contributions sum geometrically. With the rate error and bad-event probability from the preceding proof this gives the upper bound in (1). The increment is zero when $\rho=0$.

## Why the logarithm is necessary

Use $\kappa=0$, the fixed half power, $d=D/2$, $\lambda=e^d$, the linear baseline $t=a_0x$ and $f(t)=t$ as in the earlier lower bounds. Thus $\gamma=e^{-qd}$. Work first for small $\rho>0$. Let $\psi$ be a fixed nonzero smooth bump supported in $(1/4,3/4)$, and use integers $\ell=1,B,B^2,\ldots$ up to
$$
 K_0=\min(\gamma/r,c_*/\rho)
$$
with $c_*>0$ sufficiently small and $B$ a sufficiently large fixed integer. Call the number of levels $m$. At level $\ell$ let $\theta_{\ell i}$ be independent fair signs, $0\le i<\ell$, and extend the following functions with period one from $u\in[0,1]$.
$$
 W_\ell(u)=\frac{c r}{\ell}\sum_{i=0}^{\ell-1}\theta_{\ell i}\psi(\ell u-i),
 \qquad U(u)=\sum_\ell W_\ell(u).
$$
Combine them in a single monotone coordinate change. For $t>0$ use $u=\log(t/a_0)/d$ and set
$$
 H(t)=t\exp P(t),\qquad
 P(t)=\sum_\ell \chi(t/(c_0\ell r))W_\ell(u),
$$
with the earlier smooth cutoff from zero to one between arguments 1 and 2. Fix $2c_0<a_0/\lambda$. Extend $H$ by oddness. The sensor is $H(a_0x)$ and the link is $H^{-1}$. With differentiation in $\log t$, each summand and its first and second derivatives are bounded by $Ccr/\ell,Ccr,Ccr\ell$ respectively. The active levels satisfy $\ell\le t/(c_0r)$. Consequently $H'$ is uniformly within $Ccr(1+\log(1/r))$ of one. In $H''$, division by $t$ is harmless because $\sum_{\text{active}}\ell\le Ct/(c_0r)$ and the squared first-derivative term is bounded by a constant times the same sum multiplied by $cr$. Thus $|H''|\le Cc/c_0$ uniformly. Choose $c$ sufficiently small for all class constraints and for the testing bound below.

### Training cost of a single sign

All sensors agree at the base group. At the longer duration let $y=H^{-1}(\lambda H(t))$. For **every** sign vector $|y-\lambda t|\le Ccr^2$. Indeed $P(\lambda t)-P(t)$ contains only levels with $c_0\ell r/\lambda\le t\le2c_0\ell r$, a bounded number, and multiplication by $t$ makes their effect $O(cr^2)$.

Flip one sign at level $\ell$ and write $\widetilde P$ for the changed exponent, $A=\widetilde P-P$. At $\lambda t$, $A(\lambda t)-A(t)$ vanishes outside the above annulus and also unless the log phase lies in one cell of width $1/\ell$ modulo one. This support has ordinary length $O(r)$ since the annulus has bounded log length and $t=O(\ell r)$ there. On it $t|A(\lambda t)-A(t)|\le Ccr^2$. A substitution into the changed inverse equation bounds the absolute change in $y$ by
$$
 C t|A(y)-A(t)|\le C t|A(\lambda t)-A(t)| + C c^2 r^3 .
$$
For the remainder use $y\asymp t$ and the log derivative bound $Ccr$ on $A$. This step accounts for interference from other levels that are simultaneously present. The squared difference integrated over coordinates is at most $C c^2 r^5+C c^4r^6$. The labelled divergence between neighbors is at most a fixed small constant because $Nr^5=1$. Hence each sign has probability of error bounded away from zero under the product prior, even with all other signs revealed.

### Test signal of all levels

On $t\in[a_0/\lambda,a_0]$ all cutoffs are one at $t$ and at $\gamma t$. They remain so at $y_*=H^{-1}(\gamma H(t))$ for large $N$ by the strict margin in $2c_0<a_0/\lambda$ and $|P|\le Ccr$. Writing $Z=\log(y_*/(\gamma t))$ gives
$$
 Z=U(u)-U(u-\sigma+Z/d).
$$
Since $\|U'\|_\infty\le Ccrm$, for large $N$,
$$
 |Z|\le Ccrm\rho,\qquad
 |Z-[U(u)-U(u-\sigma)]|\le Cc^2r^2m^2\rho. \tag{4}
$$
The squared norm of the last error is negligible compared with $c^2 r^2\rho^2 m$ since $m=O(1+\log(1/r))$. Over this interval the effective score $\sqrt n\,\operatorname{atanh}(\gamma t e^Z)$ is uniformly bi-Lipschitz as a function of $Z$ near zero. In estimating $Z$ from any score estimator, first clip to the image of this range. Lebesgue measure in $u$ over a period is equivalent to uniform coordinate measure restricted to this interval.

For any real coefficients $b_i$, let $F_\ell$ be the difference at $u$ and $u-\sigma$ of the periodic function $\sum b_i\psi(\ell u-i)$ divided by $\ell\rho$. On a single level the cell supports of the differences are disjoint. Since $\ell\rho\le c_*$, translation divided by the shift has norm bounded above and below on this fixed bump by convergence to its nonzero derivative. Thus
$$
 \|F_\ell\|_2^2\asymp \ell^{-1}\sum_i b_i^2,\qquad
 \|F_\ell'\|_2\le C\ell\|F_\ell\|_2.
$$
Within each cell its integral is zero, so it has a periodic primitive of norm at most $C\ell^{-1}\|F_\ell\|_2$ by integrating from the start of each cell. For $\ell<j$, integration by parts with the primitive on the finer level bounds the absolute cross product by $C(\ell/j)\|F_\ell\|_2\|F_j\|_2$. Choose $B$ large enough that the geometric sum of these off-diagonal bounds in each row is less than one half. Expanding the norm of the sum and using $2ab\le a^2+b^2$ then gives
$$
 \left\|\sum_\ell F_\ell\right\|_2^2\ge c'\sum_\ell\ell^{-1}\sum_i b_{\ell i}^2.
$$

Decode any function estimate by the closest of the finite linearized signals $U(u)-U(u-\sigma)$. Applying this last inequality to differences of sign vectors, each wrongly decoded sign costs at least a constant times $c^2r^2\rho^2/\ell$ in squared distance, summed over all signs. Each level has $\ell$ such signs with error probabilities bounded away from zero. The triangle inequality and (4) therefore give Bayes score risk at least $c' c^2 r^2\rho^2 m$. Apply the [test-record reduction](target_repeats.md#lower-bounds) to retain this order in terminal risk, even with access to all the test polarities.

For $\rho\le c_*$, $m$ is comparable to $1+\log\min(\gamma/r,1/\rho)$ with constants depending on $B,c_*$. If $\gamma/r<1/\rho$ the missing part costs at most the whole-step risk because
$$
 \rho^2\log(r/(\gamma\rho)) \le C(r/\gamma)^2
$$
by boundedness of $v^2\log(1/v)$ on $0<v<1$. Larger $\rho$ is covered by the original single oscillation and the zero case by the whole-iteration result. Combining the lower bounds proves (1).

The logarithmic correction applies when the test grid can approach the lattice arbitrarily closely. For the discrete choices $64,128,\ldots,4096$ in the [fixed-budget experiment](link_replication.md), $\rho$ is zero or one half. That experiment illustrates the contrast at fixed separation. It cannot distinguish the logarithmic correction.
