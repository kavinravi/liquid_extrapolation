# When two training spacings predict some finer grids more accurately than others

15 December 2026 UTC. In the [power study](clock_certificate.md) the half log odds are a known transform of the observation probability. Here the detector itself has an **unknown** response curve. One additional, carefully placed training duration can change the sample-size exponent. The mechanism is the difference between applying a learned map a whole number of times and reconstructing its fractional iterates.

## Example

Train at intervals $1/16$ and $1/4$, four times apart. Test on $n$ readings spanning one unit of time. At $n=64$ the interval is four times finer than the shortest training interval. At $n=256$ it is sixteen times finer. With enough labels the optimal squared errors at both lengths decay like $N^{-4/5}$ as the number of short training labels $N$ grows. At **128** readings, between those two targets, the worst-case rate deteriorates to $N^{-2/5}$. Giving a fixed fraction of the very same label budget to histories at $1/8$ restores $N^{-4/5}$ simultaneously at all three lengths. Every training interval is still longer than any test interval. The constants can differ. This is a statement about classes of detectors, not an ordering of errors for every single system.

These exponents assume one smooth monotone coordinate, an unknown smooth monotone link, sign labels, bounded total information per query and no previous observations of the target distribution. For a given training sample size the distinction fades on sufficiently fine grids. The model is deliberately narrow so the dependence on the queried clock can be isolated. An experiment with a known link, such as the earlier signed likelihood fit, does not have to pay this cost.

## Model and result

Take a single ideal coordinate $X$ uniform on $[-1,1]$, and the fair Markov sign $\theta$ with adjacent correlation $e^{-\kappa h}$, $\kappa\in[0,K]$. At each reading, observe a polarity $S$ with
$$
 \mathbb E[S\mid X,\theta]=\theta\,m_h(X),\qquad
 m_h(x)=f\left((h/h_0)^p a(x)\right).
$$
The coordinates are independent of all states and each other. Polarity draws are independent given coordinates and states. At deployment the correct filter adds $S\operatorname{atanh}m_h(X)$ to its predicted half log odds. During training $Y=S\theta$ has mean $m_h(X)$ and the $(X,Y)$ pairs are independent even inside each short record. The short sign histories also give the rate from flip counts.

Assume $a$ and $f$ are odd, increasing and continuously differentiable with Lipschitz derivatives. Bound the derivatives above and below by fixed positive constants and fix the Lipschitz bounds. Normalize $f'(0)=1$. Require $|f|\le1-\eta$ on a fixed interval containing all used arguments. These conditions apply on the relevant compact domains only. Use fixed bounds with slack for a linear sensor $a(x)=a_0x$ of small positive slope, $f(t)=t$, and small perturbations. For example choose the domain for $f$ inside $(-1,1)$ and choose $a_0$ small relative to its radius and the largest allowed multiplier.

Use two training groups with $N$ total labelled positions, both in fixed positive proportions, at $h_0,h_0e^D$, with fixed $D>0$. Histories have a fixed length at least two. Let
$$
 L=\log(nh_0),\qquad q=L/D\ge1,\qquad
 |(p-1/2)L|\le A,\qquad 0<p_{\min}\le p\le p_{\max}
$$
with $A>0$ and $1/2$ interior to the power interval. Here $h_0$ is fixed and test spacing is $1/n$. Define
$$
 r=N^{-1/5},\qquad \gamma=e^{-L/2},\qquad
 R_0=\min\left\{1,
 \frac{r^4}{\max(\gamma,r)^2}
 \left(1+\log_+(r/\gamma)\right)^2\right\},
 \quad \log_+u=\max(0,\log u).
$$
Write $R$ for the minimax mean squared error over all predictors of the true terminal posterior mean, using the labelled short records and the entire fresh test input. For sufficiently large $N$, with constants independent of $N,n$, the following bounds hold.
$$
 \boxed{\displaystyle
 R_0+r^2\sin^2(\pi q)\ \lesssim\ R\ \lesssim\ R_0+r^2\mathbf 1_{\{q\notin\mathbb Z\}} .} \tag{1}
$$
The lower bound on the oscillatory term is only needed when $\gamma\ge r$. Thus the rate is pinned down on integer steps, at every fixed distance away from integers, and on all sufficiently fine grids with $\gamma\le r$. The bounds leave room if $q$ approaches an integer as $N$ grows with $\gamma\gg r$.

With an additional positive fraction of the $N$ labels at $h_0 e^{\tau D}$, for a fixed $0<\tau<1$, the rate is $R_0$ at all $q\in\mathbb Z+\tau$ as well as at integers. A single extra duration with $\tau=1/2$ serves all half-integers. If the power is given and fixed at $1/2$, remove the logarithmic factor from $R_0$ throughout. The off-integer cost remains.

## Why a fractional iteration appears

Let $\lambda=e^{pD}$, $m_0=f\circ a$, $m_1=f\circ(\lambda a)$, using subscripts 0 and 1 for the two groups. On $[0,1]$ define
$$
 g=m_1^{-1}\circ m_0,\qquad
 g^u(x)=a^{-1}(\lambda^{-u}a(x)),\quad u\ge0.
$$
Then $a(g(x))=\lambda^{-1}a(x)$. We write $g^j$ for iteration and $g^0$ for the identity. The target response is $m_0(g^q(x))$. In particular, at an integer $q$ we can use only the directly observable regression functions. With a third group at the stated duration we can form $g^\tau=m_\tau^{-1}\circ m_0$ directly. For other queries the derivative ratio $m_1'(0)/m_0'(0)=\lambda$ and the behavior near zero supply the missing fraction.

This is Schröder's equation. [Alfaro Vigo et al., Journal of Computational Dynamics, 2020](https://www.aimsciences.org/article/doi/10.3934/jcd.2020008) use conjugation and functional equations to recover a one-dimensional continuous field from discrete maps, including stability and numerical approximations. See also their [construction](https://arxiv.org/pdf/2004.00424#page=4). We use the classical conjugacy to study a statistical question. Two noisy binary regressions specify the map indirectly, the target is one conditional expectation after many measurements, and the estimation rate depends on the fraction of an iterate required. The derivation below is specific to these assumptions.

## Reduction to a regression loss

Put $m_*=m_{1/n}$ and $F=\sqrt n\,\operatorname{atanh}m_*$. The boundedness assumptions imply $|m_*(x)|\le C\gamma |x|$, $\|F\|_\infty\le C$. In an upper bound we may clip the fitted response to the intersection of $[-1+\eta,1-\eta]$ and $[-C\gamma|x|,C\gamma|x|]$. Hence
$$
 \|\widehat F-F\|_2^2\le C\gamma^{-2}\|\widehat m_*-m_*\|_2^2.
$$
The [terminal argument for independent ideal inputs](target_repeats.md#upper-bound-when-unlabelled-records-are-plentiful) bounds terminal error by a constant times the expected squared score error plus the rate error $O(1/N)$. It only needs bounded effective scores. In the lower bound take $\kappa=0$. The [Bayes reduction](target_repeats.md#lower-bounds) bounds terminal risk below by a constant times Bayes risk for estimating $F$ from the labelled data, for every prior. Separation in squared score norm is at least $c\gamma^{-2}$ times the squared $L^2$ separation of target responses. Observing the test polarities, even jointly, is already allowed in this comparison.

## Learning whole iterates

Estimate each $m_j$ by linear interpolation on equal intervals of width $b=1/\lceil 1/r\rceil\asymp r$ on $[0,1]$. Fold the coordinate by taking $|X|$ with response $\operatorname{sign}(X)Y$. Set the value at zero to zero. At a positive grid point $z$ use the average over that group's labels of
$$
 b^{-1}\mathbf1_{\{z-b\le |X|\le z\}}
 \big(4-6(z-|X|)/b\big)\operatorname{sign}(X)Y .
$$
This reproduces affine functions in expectation. Each knot has bias $O(r^2)$ and variance $O(1/(Nr))=O(r^4)$. The summands are bounded by $4/b$. The probability that **any** knot error exceeds $C r^{3/2}$ is at most $C r^{-1} e^{-c/r}$ by Bernstein's inequality and a union bound. Call the complementary event good. Its use is analytical. The estimator needs only check that each fitted curve is strictly increasing, positive off zero and that every longer-duration curve dominates the base curve. If a check fails use zero.

Write $\|\cdot\|_{\rm rms}$ for root mean square over training draws multiplied by the indicator of the good event. There the fitted derivatives away from knots differ from true derivatives by at most $C\sqrt r$ uniformly. Their first slopes have root mean squared errors $O(r)$. At every deterministic $0<x\le1$,
$$
 \left\|\log\widehat m_j(x)-\log m_j(x)\right\|_{\rm rms}
 \le C\min(r,r^2/x). \tag{2}
$$
For $x\ge b$ this follows by interpolation and lower slope bounds. For $x<b$ use the first slope and the true Lipschitz derivative. The fitted domination check succeeds since $m_1(x)-m_0(x)\ge c x$ and likewise for a fixed third duration. The same statements hold for $\widehat g=\widehat m_1^{-1}\circ\widehat m_0$ in (2). Indeed the inverse is uniformly Lipschitz in log coordinates and one can compare the curves at the deterministic points $x$ and $g(x)\asymp x$.

A key issue is iteration stability. On the good event $\widehat g(x)\le \beta x$ for a fixed $\beta<1$ by the gap of the curves and their upper slope bounds. For each estimated curve $v$,
$$
 \left|\log\frac{xv'(x)}{v(x)}\right|\le C\sqrt x \quad\text{almost everywhere}.
$$
Below $b$ the log vanishes. Above $b$ compare with the true derivative and average slope using $C(x+\sqrt r)\le C'\sqrt x$. The chain rule in log coordinates gives the same bound for $\widehat g$. Thus the log-coordinate derivatives of **every iterate** are between positive constants, since the log of the derivative of the composition is bounded by $C\sqrt x\sum_{i\ge0}\beta^{i/2}$. The inverses on their images also have this uniform log Lipschitz bound. The argument uses piecewise smooth increasing maps, so integration across knots is valid.

Telescoping with a prefix of true iterates and a suffix of fitted ones now gives
$$
 \|\log\widehat g^j(x)-\log g^j(x)\|_{\rm rms}
 \le C\sum_{i<j}\min(r,r^2\lambda^i/x)
 \le C r^2\lambda^j/x . \tag{3}
$$
We used $g^i(x)\asymp\lambda^{-i}x$. There is no evaluation of a noisy regression estimate at a random point in (2) or in the errors on the right of (3). Use the fitted map's Lipschitz bound to transport each deterministic-point error. The same argument applies to the final $\widehat m_0$, and to one extra observed fractional map. Since $\lambda^{-q}\asymp\gamma$, this gives order $r^4/\gamma^2$ in risk for whole iterates or directly observed compositions. To see the conversion, after the stipulated clipping, the squared effective error at $x$ is at most $C x^2$ times the squared difference of the logs of the positive responses before clipping. This follows by the mean value theorem in log coordinates on the clipped range. Extend by oddness to negative inputs.

## Filling a fraction and stopping near zero

Use the ratio $\widehat\lambda$ of the two first slopes. On the good event its log differs from $\log\lambda$ by at most $C\sqrt r$ with RMS at most $Cr$. When the exact power is known use it instead. Let
$$
 J=\left\lceil\frac{\log(1/r)}{\log\widehat\lambda}\right\rceil .
$$
If $\widehat\lambda\le1$ use the zero fallback. On the good event $J$ is within a bounded integer distance of the deterministic cutoff using $\lambda$, since $\sqrt r\log(1/r)$ tends to zero. Hence $\lambda^{-J}\asymp r$. All estimates involving this random index below follow by summing the squared bounds over the bounded list of possible deterministic indices on the good event.

For $\gamma\ge r$ with directly observed compositions use (3). In the remaining cases write $q=k+\tau$ with integer $k$ and $0\le\tau<1$ and approximate $y=g^q(x)$ as follows.

* When $k\le J$, set
$$
 \widehat y=(\widehat g^{J-k})^{-1}
      \big(\widehat\lambda^{-\tau}\widehat g^J(x)\big).
$$
The argument lies in the domain of the inverse since $\widehat g^k(x)\le1$. On the true scale, $g^{J-k}(y)=a^{-1}(\lambda^{-J-\tau}a(x))$ and $\lambda^{-\tau}g^J(x)$ differ in log by at most $C r$, using the linear expansion of $a^{-1}$ at zero with quadratic remainder. Compare the input to the fitted inverse directly with $\widehat g^{J-k}(y)$, both in its domain. Using (3) twice and $y\asymp\lambda^{-k}x$ gives log RMS at most $C r/x$. Log Lipschitz inversion transfers this to $\widehat y$.
* When $k>J$, use
$$
 \widehat y=\widehat\lambda^{-(q-J)}\widehat g^J(x).
$$
The true $g^J(x)$ is at most $C r$, so replacing the remaining iterates by their linear action gives log error $O(r)$ uniformly in the number of remaining steps. This follows by expanding $a$ at $g^J(x)$ and $a^{-1}$ at $\lambda^{-q}a(x)$, both with relative error $O(r)$. The stochastic log RMS is at most $C r/x+C r(q-J)$, with the second term absent for known power. Also $q-J\le C(1+\log_+(r/\gamma))$ because $q\log\lambda=L/2+O(1)$.

Apply $\widehat m_0$ and clip as before. Its additional log RMS at $y$ is at most $C r$. The squared risks in either case are bounded by $C r^2(1+\log_+(r/\gamma))^2$, or $C r^2$ with known power. Use the trivial constant bound as well. The complement of the good event costs less than order $r^4$ by bounded outputs. This proves the upper bounds in (1) and for the extra group.

## Why each cost is necessary

All constructions can use $\kappa=0$ and a baseline $a(x)=a_0x$, $f(t)=t$, $p=1/2$. Relative entropy between two training distributions is at most $C N$ times the sum of their squared mean-function distances at the observed spacings, since the conditional binary probabilities are bounded away from the endpoints. Taking small fixed perturbation constants makes the total variation between neighboring alternatives less than one half. Testing two such alternatives costs at least a fixed fraction of their squared score separation. The same bound applies along independent coordinates of a cube of alternatives, by pairing neighbors under the uniform prior.

**Local response, $\gamma\ge r$.** Keep $a,p$ fixed. Put disjoint reflected pairs of smooth bumps in $f$ at arguments between $a_0\gamma/3$ and $2a_0\gamma/3$. Use width $c_0 r$ and height $c_1 r^2$, with order $\gamma/r$ bumps. Choose $c_0$ first small enough to fit at least one pair, then $c_1$ sufficiently small for the derivative and entropy conditions. Each group sees a changed argument on coordinate mass $O(r)$ per bump, giving neighbor divergence $O(c_1^2 N r^5)$. At the target each bump occupies coordinate mass of order $r/\gamma$. Its squared score separation is of order $r^5/\gamma^3$. The signs of the perturbations can be recovered by choosing the closer score on each disjoint support, losing at least one quarter of that separation on an error. Summing the testing costs gives $r^4/\gamma^2$. The argument remains valid with a third duration.

**Clock ambiguity, $\gamma\le r$.** Replace the sensor by $H(a_0x)$ and the link by $H^{-1}$. Take the odd increasing map, for $t>0$,
$$
 H(t)=t\exp\big(\epsilon\chi(t/r)\log(t/r)\big),
 \qquad \epsilon=c\min(r,1/L),
$$
where a smooth cutoff $\chi$ is zero up to one and one from two onward. Use $p'=(1+\epsilon)/2$. The derivatives of $H$ remain close to one and the absolute second derivative is bounded by $C\epsilon/r$ on the fixed domain. In particular the inverse also meets the smoothness and positivity bounds. The normalization at the origin is unchanged. The new base response is identical. For a longer training spacing with original multiplier $v\ge1$, the new one is $v^{1+\epsilon}$. Thus
$$
 H(vt)=v^{1+\epsilon}H(t)\qquad(t\ge 2r).
$$
For $0\le t\le 2r$ the difference is at most $C\epsilon r$ by the bounded cutoff expression and fixed $v$. This gives training divergence $O(N\epsilon^2 r^3)$ even for several fixed longer spacings. On a fixed interior range of positive $t=a_0x$, the target argument $\gamma^{1+\epsilon}H(t)=\gamma t\,(\gamma t/r)^\epsilon$ is below $r$, taking $a_0<1$. There $H^{-1}$ is the identity. Relative to the baseline, the effective score separation in norm is therefore at least
$$
 c'\min\{1,r(1+\log(r/\gamma))\}.
$$
Indeed $|\log(\gamma t/r)|$ is comparable there to $1+\log(r/\gamma)$. If $1/L<r$, then $\log(r/\gamma)=L/2-\log(1/r)$ is comparable to $L$ for large $N$. This proves the logarithmic lower bound.

With **known power**, instead take the new sensor $(1+\epsilon)a_0x$, $\epsilon=cr$, and the new link
$$
 f_1(z)=\frac z{1+\epsilon}
 \left[1+\epsilon\left(1-\chi\left(\frac{|z|}{(1+\epsilon)r}\right)\right)\right].
$$
It has derivative one at zero. All longer-spacing mean changes are $O(r^2)$ within mass $O(r)$, while the entire target mean picks up a factor $1+\epsilon$. This gives the required $r^2$ cost.

**Fractional ambiguity, $\gamma\ge r$.** Keep $p=1/2$ fixed and set $\lambda=e^{D/2}$. Again use the sensor $H(a_0x)$ and link $H^{-1}$ but now, for $t>0$, use
$$
 H(t)=t\exp\left\{\epsilon\chi(t/(c_0 r))
     \sin\left(\frac{2\pi\log(t/r)}{\log\lambda}\right)\right\},
 \qquad \epsilon=c_1 r.
$$
Extend by oddness. Choose $2c_0<a_0/\lambda$. Then choose $c_1$ sufficiently small. The derivative differs from one by $O(c_1 r)$ and the second derivative is bounded by $C c_1/c_0$. The two worlds agree at the base. At the other training spacing they agree wherever $t\ge 2c_0r$ because $H(\lambda t)=\lambda H(t)$ there. Otherwise the mean discrepancy is $O(c_1r^2)$. The same small divergence calculation applies. At the target compare $\gamma H(t)$ with $H(\gamma t)$ for $t\in[a_0/\lambda,a_0]$. Both sine terms are active and their phases differ by $2\pi q$. The squared difference of the sines integrated over this full period in log coordinates is a constant times $\sin^2(\pi q)$. The weighting by $t^2$ and the change from $dt$ to log coordinates are bounded above and below on the chosen interval. The exponential and $H^{-1}$ are uniformly bi-Lipschitz on the ranges used. After dividing by $\gamma^2$ the squared separation is at least $c r^2\sin^2(\pi q)$. This construction generally changes the intermediate training group over a much larger part of the domain, which explains why it creates no contradiction with the extra-duration upper bound.

Together these bounds prove (1). At fixed $D$ the hard fractional alternatives resemble a small oscillation periodic in the logarithm of the sensor magnitude. At near-zero readings they must smooth out to have a valid derivative. That small part of the input distribution is the only place where the two original training groups can see the difference.
