# Do unlabelled records at the new duration remove the ambiguity?

15 December 2026 UTC. The [five-world bound](clock_holdout.md) is for one future history at a time. A deployed system may have seen other unlabelled histories at the target duration. This changes the answer. Here is a calculation for the signed measurement family. It retains switching, unknown smooth observations, a time law, noisy short labels and a terminal query. The records must be independent resets with the same parameters, and the measurements must share a common calibration.

## Statement

Use the [ideal two-channel model](learning_changes.md#result), absorb $G$ into $\phi$, and use uniform probability on the square for all function norms and integrals. Write
$$
 h_0>0,\quad L=\log(nh_0)\ge1,\quad p=\tfrac12+\alpha,\quad |\alpha|L\le A,
 \qquad F=e^{-\alpha L}\phi .
$$
Keep the same bounded derivatives through fixed integer order $s\ge2$, odd symmetry in the second coordinate, $\|\phi\|_2\ge b>0$ and switching rate $\kappa\in[0,K]$. Take the norm threshold small enough for the smooth perturbations below. Constants including $A>0$ are fixed. A labelled observation supplies $(X,S,\theta)$ with a uniform pair $X$, a hidden sign $\theta$ revealed by the label, and a polarity $S$ with
$$
 \mathbb E[S\mid\theta,X]=\theta\tanh\!\left(\sqrt{h_0}(h/h_0)^p\phi(X)\right).
$$
Observations are conditionally independent given the signs. Each new record starts at a fair sign, and adjacent correlation at step $h$ is $e^{-\kappa h}$. The data consist of

* $N=N_0+N_1$ labelled positions in independent fixed-length histories of at least two readings at $h_0$ and $h_0e^D$, respectively. Unless $N=0$, each group has a fixed positive fraction, with $0\le D\le D_{\max}$. For $D=0$ the two groups coincide.
* $M$ additional independent **unlabelled** histories of $n$ readings at step $1/n$. Thus there are $Mn$ extra input pairs and polarities.
* One fresh history at step $1/n$. Predict the conditional mean of its last sign given this record under the true model. No calibration shifts are applied.

Let $t_*=\exp((1/2-A/L)D)$ and define
$$
 H(\phi,t)=\int \operatorname{sech}(\sqrt{h_0}t\phi(x))\,dx,\qquad
 P_N=\frac{\sup_\phi H(\phi,1)^{N_0} H(\phi,t_*)^{N_1}}{\sqrt{1+N}} .
$$
The supremum is over the admissible base functions. For all sufficiently large $n$, the minimum over all predictors of the worst expected squared discrepancy from the target satisfies
$$
 \boxed{\displaystyle R\asymp
  (1+N+M)^{-s/(s+1)}
  +\frac{1}{1+M+ND^2/L^2}
  + P_N.} \tag{1}
$$
The constants are uniform over $N,M,n,D$. With no labels set $P_0=1$. The third term decays exponentially in $N$ and is usually negligible unless $M$ is very large. Keeping the affinity in this term gives a constant-factor statement even there.

An entire high-frequency unlabelled trajectory is worth order one in the shape term. A single individual reading has no marginal signal about the sensor. Pairs contain a signal. There are enough pairs within a trajectory to give a bounded-variance estimate of a rank-one operator, even as each increment shrinks. Short labels resolve its remaining sign, since reversing every hidden sign and the whole measurement changes no unlabelled law. The middle term says where records are valuable specifically for extrapolation. When $D=0$ adding labels forever cannot remove a clock ambiguity. Additional independent target records can, provided that the sign is learned. These are different experiments from extrapolating with no observations of the new domain.

## Precedents

[Abraham, Gassiat and Naulet, JMLR 2025](https://jmlr.org/papers/volume26/24-2230/24-2230.pdf#page=3) study learning two-state nonparametric HMMs near indistinguishability. Their estimation bounds depend on separation and mixing conditions. In (1) the adjacent transition has absolute spectral gap $1-e^{-\kappa/n}$, which tends to zero, while the emission separation also vanishes. The proof uses independent histories and long blocks within each. The parameter being scored is a terminal conditional mean on a previously unseen record.

[Dan et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/8ba6c657b03fc7c8dd4dff8e45defcd2-Abstract.html) distinguish learning components from assigning them labels in a nonparametric mixture. [Țifrea et al., NeurIPS 2023](https://papers.nips.cc/paper/2023/file/458fa8ee331566383d8e74bdb647f829-Paper-Conference.pdf#page=2) compare labelled and unlabelled rates for symmetric Gaussian mixtures. Sign assignment and using two views for moment estimation are familiar ideas. The calculation below combines a change of sampling scale with estimating a smooth direction and choosing its sign. No priority claim is needed.

## Lower bounds

Restrict to $\kappa=0$. A record at deployment has increments $SF(X)/\sqrt n$ and terminal prediction $\tanh Z_F$ where $Z_f=n^{-1/2}\sum S_i f(X_i)$. Replace the final record's distribution by independent uniforms and fair polarities, retaining the true distribution of **all previous records**. The actual density relative to this reference is
$$
 \cosh(Z_F)\Big/\prod_i\cosh(F(X_i)/\sqrt n)\ \ge\ e^{-\|F\|_\infty^2/2}.
$$
Under the reference, $\mathbb E (Z_f-Z_g)^2=\|f-g\|_2^2$ for any two possible scores. For a lower bound **after** the tanh, condition on all unsigned inputs. The Rademacher fourth moment bound and Cauchy–Schwarz give
$$
 \mathbb E[(Z_f-Z_g)^2(Z_f^2+Z_g^2)]\le C\|f-g\|_2^2 .
$$
Discarding the event where either magnitude exceeds a sufficiently large constant thus loses at most half the input discrepancy. On the retained interval tanh has derivative bounded below. Consequently for any prior, drawing two independent posterior functions given just the previous records lower bounds the Bayes terminal error by a constant times the Bayes squared $L^2$ error for estimating $F$ from those records. The test history cannot be counted as another labelled trajectory.

**Shape.** Take $p=1/2$. Revealing all the missing signs in the $M$ histories can only make estimation easier. Conditional Bernoulli relative entropy is bounded by $C$ times the squared gap of logits in the half-log-odds convention. The training divergence for two functions is at most $C(N+M)\|\phi-\phi'\|_2^2$ since all $n$ measurements of one extra record together have total scale squared one. Apply the [disjoint smooth bumps argument](learning_changes.md#why-one-scalar-answer-still-has-to-pay-each-cost) with $1+N+M$ in place of $N$. In detail, for $r$ of order $(1+N+M)^{1/(2s+2)}$ one can place order $r^2$ reflected pairs of bumps of height $c r^{-s}$ on disjoint squares of side order $1/r$ away from the support of a nonzero smooth baseline. Neighbors differ in squared norm of order $c^2r^{-2s-2}$. Small fixed $c$ bounds their total variation below one half. Under independent fair bump signs the expected number of errors is at least a constant fraction of the number of pairs. Projection on each bump converts each mistake to at least its squared norm. This proves the first term.

**Scale.** Again allow all missing signs. Compare $\alpha=0$ with $\alpha=\delta/L$ at the same fixed nonzero $\phi$. The first group does not change. Divergence is at most $C\delta^2(ND^2/L^2+M)$. Choose $\delta$ a small constant times $(1+M+ND^2/L^2)^{-1/2}$. The squared terminal score separation is at least $c\delta^2$, proving the second term.

**Orientation.** Keep the extra records unlabelled. Take $p=1/2-A/L$ and a symmetric prior on $\phi,-\phi$. The unlabelled law is identical in the two worlds. Write $Y_i=S_i\theta_i$ at each labelled position. These are independent given the coordinates and their joint law with the coordinates is independent of the actual path of signs. Set $t_i$ equal to 1 and $t_*$ in the two groups. Relative to fair responses with independent uniform coordinates, the two labelled densities are
$$
 e^{\pm Z}\prod_i\operatorname{sech}(\sqrt{h_0}t_i\phi(X_i)),\qquad
 Z=\sqrt{h_0}\sum_i t_iY_i\phi(X_i).
$$
The best probability of misclassification is half the integral of the smaller density. This equals
$$
 \tfrac12 H(\phi,1)^{N_0}H(\phi,t_*)^{N_1}\,\mathbb E_Q e^{-|Z|},
$$
where $Q$ keeps fair responses and weights the coordinate densities by their normalized sech factors. The terms of $Z$ are independent and centered under $Q$, uniformly bounded with variances bounded above and below. By the [Berry–Esseen inequality for independent variables](https://arxiv.org/pdf/2602.06234#page=1) a fixed sufficiently wide symmetric interval has mass at least $c/\sqrt{N}$ for large $N$. Indeed the normal probability is a constant times the width over $\sqrt N$ and the approximation error is at most $C/\sqrt N$ independently of the chosen width. Small $N$ follow from boundedness. The scores for the two worlds are separated by at least a constant in norm. Nearest-score classification and the supremum give the last term of (1). Taking the largest of the three bounds suffices.

## Unlabelled moments

Put $g(x)=\sqrt n\,\tanh(F(x)/\sqrt n)$. This function has bounded derivatives through order $s$ and norm bounded below. For $k=\lfloor n/3\rfloor$, take the first three successive blocks $I_0,I_1,I_2$ of $k$ indices each. Use
$$
 A_j(w)=\frac{\sqrt n}{k}\sum_{i\in I_j}S_iw(X_i).
$$
For $j=1,2$ conditional independence gives the exact identity
$$
 \mathbb E[A_0(w) A_j(v)] =
 C_j(\kappa)\langle w,g\rangle\langle v,g\rangle,\qquad
 C_j(r)=k^{-2}\sum_{i\in I_0,a\in I_j}e^{-r(a-i)/n}.
 \tag{2}
$$
In particular $C_2/C_1=e^{-rk/n}$, and both coefficients and this ratio are bounded below on $[0,K]$. The inverse ratio has bounded derivative there. Each block's conditional second moment given the complete hidden path is at most $C\|w\|_2^2$. The conditional variance is bounded by $(n/k)\|w\|_2^2$ and the conditional mean has absolute value at most $\|w\|_2\|g\|_2$. Thus the product has variance at most $C\|w\|_2^2\|v\|_2^2$ by disjointness conditional on the path. Averages over $M$ records estimate these moments with variance of order $1/M$ for bounded norms. No mixing bound for a length-$n$ chain is used.

## Upper bound when labels are plentiful

Suppose $N\ge M$ and $N$ is at least a sufficiently large constant. From the labelled base records alone, the [local polynomial fit and flip count](learning_changes.md#reduction-of-the-labelled-task) give a uniformly bounded estimate $\widehat\phi$ with expected squared norm error $O(N^{-s/(s+1)})$ and a projected rate with risk $O(1/N)$. It remains to find $a=e^{-\alpha L}\in[e^{-A},e^A]$.

If $ND^2/L^2\ge M$ use the [two-group amplitude estimate](weighted_clock.md) with its independent training split, reverting to any allowed value if $D=0$. The resulting gain risk is $O((1+ND^2/L^2)^{-1})$ by clipping. The constants allow either ordering of $h_0$ and the unit of physical time. The sigmoid ratio mapping is used on a compact subset of its mean domain, so the weighted equation remains valid if the minimum exponent is slightly negative as well.

Otherwise use (2) with $w=v=\widehat\phi$ and $j=1$. Write $q=\widehat\phi$. If $\|q\|_2<b/2$ use a fixed gain instead. This failure event costs $O(N^{-s/(s+1)})$ by Markov's inequality. Invert the following increasing function on $[e^{-A},e^A]$ at the empirical moment with endpoint clipping,
$$
 C_1(\widehat\kappa)
 \left\langle q,\sqrt n\tanh(tq/\sqrt n)\right\rangle^2 .
$$
Its derivative is bounded below by a positive constant since $t$ is bounded away from zero, $q$ is uniformly bounded, and $\|q\|_2\ge b/2$. Its discrepancy at $t=a$ from the conditional mean of the moment is at most $C(\|\phi-q\|_2+|\widehat\kappa-\kappa|)$ by bounded derivatives. Hence gain risk is $O(N^{-s/(s+1)}+1/M)$. Using either estimator gives expected squared error for $\widehat F=\widehat a q$ at most a constant times (1). All small-$N$ cases here can use a zero predictor.

## Upper bound when unlabelled records are plentiful

Now $M>N$. It suffices to estimate the rate and $F$ up to sign at cost $O(M^{-s/(s+1)})$, and then orient the estimate with probability of error at most $C(P_N+M^{-s/(s+1)})$.

**Direction and rate.** Take a fixed, sufficiently fine tensor polynomial space on a square partition with orthonormal basis $w_1,\ldots,w_d$. By Taylor approximation and the lower bound on $\|g\|_2$, at least one $|\langle w_i,g\rangle|$ exceeds a fixed $\eta>0$ uniformly in the class. This coarse space has fixed dimension independent of $M,n$. Compute (2) empirically for $w=v=w_i$, both lags, using half the independent histories. Each estimate has mean squared error $O(1/M)$. Select $w$ with largest empirical first-lag moment. By the variance bound and a union bound over this fixed list, except with probability $O(1/M)$ its actual first-lag moment is at least $e^{-K}\eta^2/2$. On this event the ratio and square root formulas below are uniformly well-conditioned. Clip the denominator from below at $e^{-K}\eta^2/4$, project the ratio to $[e^{-K k/n},1]$, and use
$$
 \widehat\kappa=-\frac n k\log(\widehat C_2/\widehat C_1),\qquad
 \widehat d=\sqrt{\widehat C_1/C_1(\widehat\kappa)}.
$$
Here $\widehat C_j$ denotes the selected empirical product, including its unknown squared projection, and the ratio uses the stated projection. Also clip the first product above at a fixed upper bound for the true moment. These estimates have squared risks $O(1/M)$ for the rate and $|\langle w,g\rangle|$. Selection among a finite list and clipping on the bad event preserve those bounds.

On the remaining records estimate (2) for this $w$ and each element $v$ of a finer orthonormal piecewise tensor polynomial basis of degree up to $s-1$ in each coordinate. Divide the empirical mean by $C_1(\widehat\kappa)\widehat d$. This estimates the coefficient of $g$ up to the same sign $\operatorname{sign}\langle w,g\rangle$ at every coordinate. On the good event the denominator is bounded below. Conditional sampling variance per coefficient is $O(1/M)$, while the expected squared error in the common multiplier is $O(1/M)$, multiplied by a total squared coefficient norm of order one. Use $r$ cells per axis with $r\asymp M^{1/(2s+2)}$. The squared projection bias is $O(r^{-2s})$. Clip the reconstruction to the known pointwise range of $g$ and invert by $\sqrt n\operatorname{atanh}(g/\sqrt n)$. This is uniformly Lipschitz for sufficiently large $n$ on the clipped range. Boundedness handles the bad event. The resulting estimate $q$ satisfies
$$
 \mathbb E\min_{\epsilon=\pm1}\|\epsilon q-F\|_2^2
 \le C(r^{-2s}+r^2/M+1/M).
$$

**Orientation with unknown training power.** Choose the sign of $q$ by the sign of $\sum_i t_iY_i q(X_i)$ on the labelled positions, with $t_i=1$ or $t_*$ as in the lower bound. Arbitrary tie breaking is sufficient. This rule uses the smallest allowed ratio at the second duration. Condition on the previous unlabelled data and, for analysis, name the closer of $q,-q$ as $q$. Put $e=\|q-F\|_2$ and $c=\sqrt{h_0}/a$. Each actual response has mean $\tanh(c t_i' F(X_i))$, where $t_i'\ge t_i$ and all constants are positive and bounded uniformly above and below.

A large fixed $e$ allows a trivial error bound $C e^2$. For small $e$, each $t_iY_i q(X_i)$ has expectation bounded below by a constant. This follows by substituting $F$ for $q$, using the norm lower bound, and bounding the change by $C e$. If $Ne^2>1$, Chebyshev gives error $O(1/N)=O(e^2)$. It remains to treat $Ne^2\le1$ without losing a factor in the exponent.

Set $V_i=c t_iY_iq(X_i)$. We claim
$$
 \mathbb E e^{-V_i}\le H(\phi,t_i)+C e^2 . \tag{3}
$$
Given $X_i=x$, the left expression is $\cosh(c t_i q)-\tanh(c t_i' F)\sinh(c t_i q)$ at $x$. When $qF\ge0$ it is largest at $t_i'=t_i$, giving $\cosh(c t_i(F-q))/\cosh(c t_iF)$. Its difference from the reciprocal denominator is at most $C|F-q|^2$ by boundedness. Where the signs disagree, both magnitudes are at most $|F-q|$ and the same upper bound holds by expansion about zero. Integration proves (3).

Tilt the independent positions by $e^{-V_i}/\mathbb E e^{-V_i}$. The tilted variables remain bounded and have variance bounded below, because the tilt and both conditional sign probabilities are bounded away from zero and $\|q\|_2$ is bounded below. Apply Berry–Esseen to their centered sum. Every interval of length one for the sum of the uncentered variables has tilted probability at most $C/\sqrt{1+N}$. Summing over $[-j-1,-j]$ for $j\ge0$ with factors $e^{-j}$ gives
$$
 \Pr\Big(\sum_i V_i\le0\Big)
 \le \frac C{\sqrt{1+N}}\prod_i\mathbb E e^{-V_i}
 \le C P_N\exp(CNe^2)\le C'P_N .
$$
Here $H$ is bounded below by a positive constant. Together the cases give conditional error at most $C(P_N+e^2)$. This proves the required orientation cost even when $M$ grows exponentially relative to $N$.

**Terminal error.** Plug the estimates into the exact one-state posterior. The [running-sum and rate bounds](learning_changes.md#deploying-the-estimates) give an upper bound by a constant times the expected sum of squared $L^2$ score and squared rate errors. To see why a squared norm suffices here, condition on the estimates, then on the independent ideal coordinates. Under the fair-polarity reference the fourth moment of the maximum partial sum of increment differences is bounded by $C(n^{-1}\sum_i(\widehat F-F)^2(X_i))^2$. Conditional on the same coordinates the observation likelihood has bounded second moment uniformly, since each increment is bounded by $C/\sqrt n$. Transfer by Cauchy–Schwarz before averaging over the coordinates. The rate term follows from the bounded exponential moments of the maximum partial input sum. The test is independent of the fitted rule conditional on the system. This completes (1).

## Interpretation and scope

For $M=0$ this gives the earlier label and spacing terms. If $D=0$ and $N\gg M$, order $1/M$ uncertainty can dominate despite very accurate short measurements. If $M\gg N$, extra records also teach the observation map. In the extreme, the irreducible task from labels is to orient that map. For the [curved clock](extrapolation_design.md), the moment procedure for estimating a scalar gain from unlabelled data only uses $F=a\phi$ for a positive bounded $a$. Thus its upper bound survives an arbitrary bounded discrepancy in log gain. The full formula (1) assumes a power on the labelled and deployment spacings. Drifts in the measurement *shape*, changing calibrations common across records, a growing physical horizon or dependence between records require separate analysis.
