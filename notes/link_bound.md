# The same million labels can leave almost all the ambiguity or almost none

15 December 2026 UTC. This is a finite comparison for the [unknown-link model](unknown_link.md). It concerns the best possible predictor in a **specified two-world experiment** with common known sign dynamics. It allows arbitrary learning algorithms and the complete unlabelled test record. Both worlds are known possibilities. The unknown information is which of them generated the data.

## Statement

Use $h_0=1/16$, $p=1/2$, any fixed finite nonnegative sign rate, and a query of $n=128$ readings at interval $1/128$. Take **1,048,576 labels** in records of length 16. Consider two designs.

* Original uses 524,288 labels each at $1/16$ and $1/4$.
* Split uses 349,520 each at those same intervals and 349,536 at $1/8$.

Give the two worlds below equal prior probability. Denote by $B_0>0$ the minimum expected squared error in the terminal sign posterior with the test record alone. Denote the corresponding Bayes risks with training by $B_{\rm orig},B_{\rm split}$. Then
$$
 B_{\rm orig}>.99982 B_0,\qquad B_{\rm split}<.00011 B_0.
$$
The Bayes risk ratio exceeds 9,000. For the **minimax** risk over the two worlds the ratio exceeds 4,500 since the maximum of two nonnegative risks lies between their average and twice their average. Even giving the best of all possible architectures exactly as many labels at the first pair of durations cannot match what one can infer at the second design. This comparison uses an explicit ambiguity constructed for those durations. It gives no guarantee of a large absolute gap and no risk ratio for an unrestricted class of sensors.

## Two detectors

Let $a_0=.4$, $\epsilon=.06$, $\omega=2\pi/\log 2$, $s=.001$. Use a cutoff $\chi(u)$ equal to zero for $u\le1$, to one for $u\ge2$, and to $3(u-1)^2-2(u-1)^3$ in between. For $t>0$ set
$$
 H(t)=t\exp\{\epsilon\chi(t/s)\sin(\omega\log(t/a_0))\}.
$$
Extend by oddness. The derivative on the active interval is the exponential factor times
$$
 1+\epsilon\big[(t/s)\chi'(t/s)\sin(\omega\log(t/a_0))+
       \omega\chi(t/s)\cos(\omega\log(t/a_0))\big].
$$
Since $|(t/s)\chi'|\le3$ and $\omega<9.1$, this is positive, with $H'<1.68$. The derivative is Lipschitz with a finite, potentially large constant. The inverse has the same regularity. Inside the cutoff the transformation is the identity.

Write $v=\sqrt{h/h_0}$ and $t=.4 x$ for coordinate $x$. The two binary response means for $Y=S\theta$ are
$$
 m_v(x)=vt,\qquad m_v'(x)=H^{-1}(vH(t)).
$$
The prime here denotes the alternative world. At $v=1$ they agree everywhere. At $v=2$ they agree for $|t|\ge2s$ since $H(2t)=2H(t)$. In general the absolute difference is at most $.128 v |t|$ since the multiplicative distortion is bounded by $e^{2\epsilon}<1.128$. At the test multiplier $v=2^{-3/2}$ the phases at $t$ and $vt$ instead differ by an odd multiple of $\pi$. There is positive probability of a nonzero posterior difference, for example by taking the preceding readings sufficiently close to zero and the last coordinate inside an active interval where the sine differs from zero. Both laws give positive probability to every polarity pattern. Hence $B_0>0$.

## How much can additional training shrink the conditional variance?

Let $P,Q$ be the two laws for the labelled training data, with densities $p,q$ and affinity $A=\int\sqrt{pq}$. Given only the new record, let $\pi$ be the conditional probability of the first world. Let $\Delta$ be the difference of the two possible final posterior means. Conditional squared risk without labels is $\pi(1-\pi)\Delta^2$. After averaging over the training data that factor is multiplied by
$$
 J(\pi)=\int\frac{pq}{\pi p+(1-\pi)q}.
$$
This follows by substituting the two posterior probabilities after training. Cauchy–Schwarz against the mixture density and the arithmetic-geometric mean inequality give
$$
 A^2\le J(\pi)\le\frac{A}{2\sqrt{\pi(1-\pi)}}.
$$
Also $J(\pi)\le1$ by conditional variance decomposition. If the absolute test log likelihood ratio is bounded by $\Lambda$, integrating over queries gives
$$
 A^2 B_0\le B_{\rm train}\le\min(1,A\cosh(\Lambda/2)) B_0. \tag{1}
$$
For the 128 readings, $v<.354$, $|m|,|m'|<.161$. A single conditional log density ratio given the complete hidden signs has absolute value at most $.128\cdot .354\cdot .4/(1-.161)$. This holds for both polarities, every history and either sign. The same bound summed over time applies after averaging the likelihoods over the common sign prior. Hence $\Lambda<2.8$.

## Affinity of the training labels

The labelled sign paths have identical law in the two worlds. The products $S\theta$ and their coordinates are independent across labels and independent of the revealed paths. Thus the full affinity is the product over individual labels. Let $A_v$ be a one-label affinity at multiplier $v$. It is the mean over uniform coordinates of
$$
 \tfrac12\left(\sqrt{(1+m)(1+m')}+\sqrt{(1-m)(1-m')}\right).
$$
For a fixed coordinate with means bounded by $b<1$, one minus the displayed expression lies between $(m-m')^2/8$ and $(m-m')^2/[8(1-b)]$. For the first inequality apply Cauchy–Schwarz to the difference of the two Bernoulli laws written as a difference of squares of their square roots. For the second, rationalize the squared differences of the roots.

**Original.** At multiplier two only a fraction $.005$ of coordinates can differ, there by at most $.000512$ with both means below $.005$ in magnitude. Thus (1) and Bernoulli's inequality give
$$
 B_{\rm orig}/B_0\ge A_2^{1,048,576}
 \ge 1-\frac{1,048,576\cdot.005\cdot.000512^2}{8(1-.005)}>.99982.
$$

**Split.** At $v=\sqrt 2$ and $x\in[1/2,1]$ the two sine terms are opposite and both cutoffs equal one. Comparing $H(vt)$ to $vH(t)$ and using the derivative bound gives
$$
 |m-m'|\ge \frac{2\epsilon v a_0 x|\sin(\omega\log x)|}{1.68}.
$$
Odd symmetry accounts for negative $x$. The integral of $x^2\sin^2(\omega\log x)$ from $1/2$ to 1 equals
$$
 \frac78\left(\frac16-\frac{3}{2(9+4\omega^2)}\right)>.14 .
$$
Consequently $1-A_{\sqrt2}\ge .06^2\cdot .4^2\cdot .14/1.68^2$. Using only the intermediate group in the upper bound and $1-u\le e^{-u}$ gives
$$
 B_{\rm split}/B_0
 \le \cosh(1.4)\exp\big(-349,536\cdot .06^2\cdot .4^2\cdot .14/1.68^2\big)
 <.00011.
$$
The proof does not require a simulation, a normal approximation or the ability to resolve a very small risk by Monte Carlo. For deployment at 64 or 256 readings the powers of two align and the two sensors already agree on much of the coordinate domain. That observation concerns the absolute size of $B_0$ on those grids.
