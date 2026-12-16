# The price of choosing a short transition from a list

Research draft, 15 December 2026 UTC. A sharp answer for selecting among finitely many candidate short transitions, even when the candidates need not be flows. We can do better than estimating the entire short transition or [testing a single proposal for an unspecified error](endpoint_validation.md). Here a second proposal indicates the direction in which to look for that error. One can test just **one scalar per pair**. In one dimension this requires no smoothing or projection.

## Problem and result

Use the [random late observation design](endpoint_rates.md) with $d\ge1$, integer $s\ge2$, uniform starts and durations in $[1,2]$, smooth autonomous velocity, positive fixed noise level and $0<t\le1/2$. Let $n$ be the number of fresh validation records. Conditional on training, supply a list of $N\ge2$ candidates $Q_j$ independent of validation, with the diffeomorphism, inverse and $C^s$ bounds in the [testing problem](endpoint_validation.md). Allow repeated candidates. The forecasts can be evaluated exactly and we can integrate known periodic functions of them. The lower bound even allows unlimited computation. Use $D(Q)=\|Q-G_t\|_2^2$ and define
$$
 L=\log(2N),\quad
 B_n(t,N)=\min\{t^2(L/n)^{s/(s+1)},\ L/n\},\quad
 R_n(t)=\min\{t^2 n^{-2s/(2s+d+2)},\ t^{2d/(2s+d)}n^{-2s/(2s+d)}\}.
$$

There is a selector with
$$
 \boxed{\mathbb E D(\widehat Q)\le C\left[\min_j D(Q_j)+
                                  \min\{B_n(t,N),R_n(t)\}\right].} \tag{1}
$$
The expectation is over validation observations. For the upper bound, independent conditionally centered noises with a common second-moment bound suffice. For the lower bound take a fixed positive Gaussian variance. Even when **one of the supplied maps is exact**, the worst-case expected loss of any selector is at least $c\min\{B_n(t,N),R_n(t)\}$, uniformly in $t,N$ for sufficiently large $n$. Constants depend on the fixed class bounds. They need not approach one in front of the best approximation error. The result is about a supplied list, without restrictions on how it was generated. The hard lists consist of true flows in the admissible class.

For two candidates and any fixed short time the squared price can be $1/n$ up to constants. At tiny $t$, divide by $t^2$ and the rate becomes $n^{-s/(s+1)}$. The spatial dimension enters the saturation point and the constants. No additional condition on $s$ relative to $d$ is needed for this result.

## Directional comparisons

Keep $A,A_t=A\circ G_t$, the normalized window $w$ and the uniform lower and upper Lipschitz bounds $a,B$ of [the shift construction](endpoint_rates.md). Write $H_Q=A\circ Q-A_t$. For any fixed periodic vector test $f$, the following scalar has mean $\langle f,H_Q\rangle$,
$$
 Z_Q(f)=\int f(x)\cdot(Q(x)-x)\,dx+
 Y\cdot\big[w(T)P_Q f(X)-w(T-t)f(X)\big],
 \qquad P_Q f=(f\circ Q^{-1})|\det DQ^{-1}|.                \tag{2}
$$
For $\|f\|_2\le C_0$, the same change-of-density and path argument as [the covariance calculation](endpoint_validation.md#a-residual-with-observable-coefficients) gives
$$
 {\rm Var}\,Z_Q(f)\le C\min\{1,t^2(1+\|Df\|_2^2)\}.          \tag{3}
$$
The constants here and below may change. A constant drift fitted independently of validation can replace $Y$ by $Y-bT$ provided $bt$ is subtracted from the displacement in the known integral. This follows because $\int P_Q f=\int f$ and $\int r(w(r)-w(r-t))\,dr=-t$.

**One dimension.** For two distinct proposals $Q,P$, let $e=Q-P$, $\rho=\|e\|_2$, and take $f=e/\rho$. The lifted average $A$ is increasing and its derivative is at least $a$. Consequently
$$
 \langle f,H_Q-H_P\rangle\ge a\rho.
$$
If $\|P-G_t\|_2\le a\rho/(4B)$ then $\mathbb E[Z_Q(f)+Z_P(f)]\ge a\rho/2$. Interchanging the role of the accurate candidate changes the sign. This compares the two using a single common record, with no unknown mean profile to estimate. It does not force the closer candidate to win every close contest.

**General dimension.** The same choice can fail when the long flow rotates directions. Use the first third of the data to find a periodic-displacement lift $A_0$ with $\|D(A_0-A)\|_\infty\le a/2$ and derivatives of orders one and two bounded by fixed constants except on an event of probability $C\exp(-c n)$. One construction is a fixed product Fejér approximation of $A-I$ followed by coefficient estimation using $w(T)Y$ and the corresponding sine and cosine factors. Derivatives of $A$ have a uniform modulus of continuity by the second derivative bound, so a fixed degree suffices for error $a/4$ on the first derivative. Estimate the finitely many coefficients to a sufficiently small fixed accuracy by medians over independent blocks of fixed large size. Chebyshev and a binomial tail bound give the asserted probability with bounded variance. The identity part is known. Coefficients can also be clipped to fixed bounds including the true values.

Conditional on this event of accurate approximation take
$$
 f=(A_0\circ Q-A_0\circ P)/\rho.
$$
Its norm is bounded. The numerator differs from $H_Q-H_P$ by at most $(a/2)|e|$ pointwise. Thus $\langle f,H_Q-H_P\rangle\ge a^2\rho/2$, by the lower Lipschitz bound. The same separation of the sign of the summed means follows with fixed positive constants $c_1,c_2$ in place of $a/(4B),a/2$. Only a coarse estimate of the nuisance function is needed, independently of the target accuracy.

In both cases
$$
 \|Df\|_2\le C(1+\|De\|_2/\rho)
          \le C\big(1+(t/\rho)^{1/s}\big).
$$
The first inequality uses bounded second derivatives of $A_0$ and bounded first derivatives of the two proposals. For the second, apply Hölder to the Fourier sums for the first derivative using $\|e\|_{H^s}\le Ct$. For any comparison with $\rho\ge t K^{-s}$, (3) bounds the variance of the summed statistic by $C V_K$ with $V_K=\min\{1,t^2K^2\}$ for $K\ge1$. The two terms may be dependent.

## Tournament and risk

The decision rule below is the finite, zero-penalty version of [Birgé's T-estimator](https://www.numdam.org/article/AIHPB_2006__42_3_273_0.pdf#page=11). See the [literature comparison](endpoint_related.md#testing-a-proposed-map-and-comparing-candidates) for robust block comparisons and indirect observations.

If $R_n\le B_n$ choose the candidate nearest in $L^2$ to the [full estimator](endpoint_rates.md). By the triangle inequality its distance to truth is at most the best distance plus twice the estimation error. This gives (1) in this case.

Otherwise, divide the remaining records into an odd number $b$ of equal blocks of order $\log(2N)$, with a sufficiently large multiplicative constant and $b\ge5$. Discard a possible remainder. In this regime $L=o(n)$ uniformly. Indeed $B_n<R_n$ implies $L/n$ is at most the larger of $(R_n/t^2)^{(s+1)/s}$ and $R_n$, both vanishing uniformly. Compare each pair by the sign of its median block mean of $Z_Q(f)+Z_P(f)$. Positive favors $P$. Break ties deterministically, allowing equal candidates to be compared arbitrarily. For each candidate compute the largest distance to any opponent that beats it, zero if none. Return a minimizer. Cycles pose no problem.

Here is a mean-risk argument including rare large errors. For analysis only choose
$$
 K=\max\{(n/L)^{1/(2s+2)},(nt^2/L)^{1/(2s)}\}.
$$
Then $t^2 K^{-2s}=B_n$ and $V_K L/n\le B_n$. Let $\zeta$ be the largest absolute median error relative to the conditional means over pairs with $\rho\ge tK^{-s}$, zero for an empty set. Conditional on the good first stage, the variance bound, Chebyshev on each block and a union bound over sets of at least half the blocks give
$$
 \Pr(\zeta^2>u)\le \min\{1,N^2(C V_K b/(nu))^{b/2}\}.
$$
Split the tail integral at a sufficiently large constant times $V_K b/n$. Since $b$ is at least a large constant times $\log(2N)$ and exceeds two, $\mathbb E\zeta^2\le C V_K L/n$ on that event.

The best candidate beats every opponent farther from it than
$$
 R=tK^{-s}+c_1^{-1}\min_j\sqrt{D(Q_j)}+c_2^{-1}\zeta.
$$
Its largest defeat distance is at most $R$. The selected candidate therefore has largest defeat distance at most $R$ too. Their mutual distance cannot exceed $R$, since one loses directly to the other. Apply the triangle inequality and the expectation bound. A failed first stage costs at most $Ct^2$ times its exponentially small probability, absorbed by $B_n$. This proves the claim. In one dimension the comparison itself has no $K$, preliminary estimation or knowledge of $s$. The saturation fallback if the list is enormous still uses the full estimator.

## Why even an exact candidate list can be hard

Use the [conjugate translations](endpoint_rates.md#why-the-powers-are-necessary). Write
$$
 k_*=\max\{n^{1/(2s+d+2)},(nt^2)^{1/(2s+d)}\},\quad
 l=\min\{\lfloor\log_2 N\rfloor,\lfloor k_*^d\rfloor\},\quad
 k=\left\lceil\max\{(n/l)^{1/(2s+2)},(nt^2/l)^{1/(2s)}\}\right\rceil.
$$
Since $l\le k_*^d$, we have $k\ge k_*$. Partition the $k^d$ spatial cubes as evenly as possible into $l$ nonempty groups. Share one bit across all cubes in a group. With $c=c_0\min(1,1/(kt))$ and displacement scale $A_*=\lambda/(c k^{s+1})$ the $2^l$ bit vectors specify a common list of candidate maps, independent of which vector is true. Pad the list by duplicates if necessary.

Toggling one bit changes the late observation mean by at most $C A_*$, and only if the start or the original endpoint belongs to the toggled group. Each event has probability at most $C/l$ by the density bound and group size. Thus Gaussian relative entropy over $n$ records is at most $C n A_*^2/l\le C'\lambda^2$ by the choice of $k$. The short forecasts differ by at least $c'\lambda t k^{-s}$ on central patches of total volume at least $c''/l$ in that group. These constants are uniform in the other bits. Taking $\lambda$ small fixes a positive testing error per bit under the uniform prior. Summing the errors as in the estimation proof yields risk at least $c'''t^2 k^{-2s}$ for any estimator, hence for any selector.

Before the cap on $l$ this has order $B_n$. At $l\asymp k_*^d$ we have $k\asymp k_*$ and the order is $R_n$. This proves sharpness. In particular, a test against an unrestricted direction and a comparison with a proposed alternative need not have the same resolution. The faster rate concerns selection when one candidate is good. It offers no reassurance that any member of an arbitrary list is accurate.
