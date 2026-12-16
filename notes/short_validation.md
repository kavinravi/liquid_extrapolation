# How much short validation data does extrapolation need?

15 December 2026 UTC. The [transfer calculation](clock_certificate.md) bounds long error from **population excess** on short records. Normally we have a finite validation bank with noisy sign labels. There is a useful difference between choosing a model and checking if a single model is correct. This note gives separate rates for the two problems. It considers a specified length and unaltered test coordinates.

## Experiment

Use the ideal signed experiment of the [learning analysis](learning_changes.md), with true sensor magnitude included in $\phi$ as in the [transfer bound](clock_certificate.md#two-results). Assume $s\ge2$ bounded derivatives, nonvanishing norm, and true switching rate $k\le\kappa\le K$ with $k>0$. Let $n$ be the test length, $L=\log(nh_0)\ge1$ and $|(p-1/2)L|\le A$. The $N$ validation positions are grouped into fresh fixed-length labelled histories at $h_0$ and $h_0e^D$, both in nonvanishing proportions. They are independent of all candidates. Unknown quantities include the true shape, clock and rate. Validation data do not include posterior targets or any observations at the test duration.

A candidate in the scalar family specifies an effective measurement $g$ at test length $n$, rate $r$ and squared strength $l$. In particular, if it uses a time power and a base score, $g=e^{(1/2-\widehat p)L}\widehat\phi$. Its test jumps are $Sg(X)/\sqrt n$. All model bounds in the [transfer calculation](clock_certificate.md) apply. The validator has access to the candidate parameters and can evaluate $g$ at arbitrary ideal readings. The terminal posterior loss is $R_n$. These assumptions exclude unrestricted black-box Transformers.

Define
$$
 U=\min\{1,L^2/(ND^2)\},\qquad
 V=N^{-2s/(2s+1)}.
$$
Read $U=1$ for $D=0$. With known true clock, use $U=0$ and keep the rate term $1/N$ where needed. Constants below depend only on fixed bounds. For lower bounds take the allowed minimum norm small enough to admit a compactly supported baseline with slack in the derivative constraints. Allow the candidate class to contain the matching smooth true models.

## A score using only short validation labels

On a fixed fraction of the validation bank estimate the true power by either of the [two-group corrections](weighted_clock.md) and project onto the true local interval. Denote this estimate by $p_v$. Estimate $\kappa_v$ by counting observed sign flips as in the learning proof. Use a fixed value from the allowed interval when $D=0$. With
$$
 T=L^2(p_v-p)^2+(\kappa_v-\kappa)^2
$$
we have $\mathbb E T\le C(U+1/N)$. The other lower-duration validation histories supply order $N$ independent pairs $(X,Y)$ with $Y=S\theta$, conditional mean $m=\tanh(\sqrt{h_0}\phi)$ and $X$ uniform on the square. This last independence holds within each history because the polarity is independently randomized and the product $S\theta$ removes the latent sign.

For each candidate compute
$$
 a_g(X)=\tanh(\sqrt{h_0}e^{(p_v-1/2)L}g(X)),\qquad
 P_g=(r-\kappa_v)^2+(l-1)^2.
$$
Thus the candidate's **test** increment is converted to a predicted binary response at the **validation** duration using an independent clock estimate. The subscript on $P_g$ refers to the whole candidate. Conditional on the estimates, set $Q_g=\|a_g-m\|_2^2+P_g$. Uniformly in the candidate,
$$
 c R_n-C T\le Q_g\le C(R_n+T). \tag{1}
$$
Indeed with $p_v=p$ the indicated transformation maps the true effective score $f$ back to $m$. On bounded sets of $\|g\|_2$ both scores are bounded pointwise by the shape assumptions, and this transformation is uniformly bi-Lipschitz. At sufficiently large $\|g\|_2$ a fixed positive mass has $|g|\ge\|g\|_2/2$, by the bound on $\|g\|_\infty/\|g\|_2$. On it the transformed score is close to saturation while $m$ is bounded away from it. Thus the squared distance is comparable to $\min(1,\|g-f\|_2^2)$ even in that case. Perturbing $p_v$ changes the transformed score by at most $C L|p_v-p|$ since $|z|\operatorname{sech}^2z$ is bounded. Use both triangle inequalities, the bounded parameter ranges and the [terminal risk equivalence](clock_certificate.md#two-results). Any fixed positive weights on the two penalties are also allowed, with different comparison constants.

## Choosing from a library

Given $M\ge2$ candidates, select the one with smallest
$$
 \operatorname{avg}(Y-a_g(X))^2 + P_g .
$$
Then in expectation over validation data, conditional on the library,
$$
 \mathbb E R_n(\widehat j)\le
 C\min_{j\le M}R_n(j)+C\min\{1,U+\log(M)/N\}. \tag{2}
$$
This is a constant-factor oracle comparison. For an explicit proof subtract $(Y-m(X))^2$ inside each empirical loss for analysis only. The difference has expectation $\|a_g-m\|_2^2$, is bounded by four and has variance at most $16\|a_g-m\|_2^2$. Apply Bernstein's inequality and a union bound. Except with probability $e^{-x}$ each empirical difference plus penalty is between $\tfrac12 Q_g-C(x+\log(2M))/N$ and $\tfrac32 Q_g+C(x+\log(2M))/N$. Compare the selected score with that of a best candidate for $R_n$, use (1), integrate the tail conditional on the preliminary estimates and average over them.

**Why this is sharp for moderately sized libraries.** Even with one exact member, the worst-case expected error has a matching lower bound for $2\le M$ and $\log M\le cN^{1/(s+1)}$. For the clock term take a fixed nonzero admissible sensor with power $1/2$ or $1/2+\eta\min(1/L,1/(\sqrt N D))$ and supply the two corresponding models in both worlds. Use $1/L$ at $D=0$. The [labelled-data bound](learning_changes.md#why-one-scalar-answer-still-has-to-pay-each-cost) gives total variation bounded below one half for sufficiently small $\eta$, while the two effective measurements differ in squared distance by order $U$. By (1) of the transfer calculation choosing the wrong member costs order $U$.

For the library-size term choose $m_0=\lfloor\log_2 M\rfloor$ disjoint smooth bumps on squares of side comparable to $1/\sqrt{m_0}$, with disjoint odd reflections. Use a separate baseline bump for the norm condition. Assign each of the $m_0$ adjustable bumps an independent sign and amplitude $\eta\sqrt{m_0/N}$. The derivative of order $s$ is bounded by $C\eta m_0^{(s+1)/2}/\sqrt N$ as required. Fix the true power at $1/2$. Supply the $2^{m_0}$ corresponding candidates, padding with copies if necessary. Each neighbor differs in squared measurement norm by order $\eta^2/N$. As in the learning proof, neighboring validation laws have relative entropy $O(\eta^2)$. A constant fraction of the bits is misclassified in expectation even if all other bits are revealed when testing each one. Add the squared discrepancies and apply the terminal equivalence. Taking the larger of the two constructions proves the lower bound. The candidates in these worst-case examples are supplied independently of the actual parameter. The procedure is not told which candidate is exact.

## Checking one model

To check a single candidate we cannot drop the unknown noise level by comparing two validation losses. Yet one can distinguish a correct terminal answer from error on the scale
$$
 \boxed{\displaystyle U+V
   =\min\{1,L^2/(ND^2)\}+N^{-2s/(2s+1)}.} \tag{3}
$$
More precisely there exists a statistic $Z$ such that with probability at least .95
$$
 c R_n-C(U+V)\le Z\le C(R_n+U+V).
$$
This yields a test of $R_n=0$ with both errors at most .05 against $R_n\ge C'(U+V)$ for a large fixed constant. As usual the guarantee can be vacuous when the scale is order one. Conversely no test has both errors at most .1 uniformly against $R_n\ge c'(U+V)$ for a small fixed constant. This is an order result. It does not specify a calibrated finite-data cutoff.

Use a second-order estimator of squared regression discrepancy. Conditional on the preliminary estimates, partition the square into $r_0^2$ equal cells with $r_0\asymp N^{1/(2s+1)}$. Take tensor polynomials of degrees up to $s-1$ on each cell and add the **one known function** $a_g$ to their span. Let $K(x,x')$ be the orthogonal projection kernel onto this space under uniform measure. This is a theoretical procedure allowing exact integration of the known candidate. Its rank $d$ is $O(r_0^2)$. With $m_v$ remaining lower-duration observations, set
$$
 Z=P_g+\frac1{m_v(m_v-1)}
 \sum_{i\ne j}(Y_i-a_g(X_i))K(X_i,X_j)(Y_j-a_g(X_j)).
$$
The conditional expectation is $P_g$ plus the squared norm of the projected residual. Because $a_g$ lies in the span and $m$ is smooth, the omitted squared norm is at most $C r_0^{-2s}$ by Taylor approximation. This argument requires no extra smoothness of the candidate.

The conditional variance is at most $C(\|m-a_g\|_2^2/m_v+d/m_v^2)$. In the double sum of covariances disjoint pairs contribute zero, those sharing one index are bounded by a constant times the squared norm of the projected residual by conditioning on that index, and identical or reversed pairs use $\iint K^2=d$. By Chebyshev, with probability at least .975 the total error relative to $Q_g$ is at most $\tfrac12 Q_g+C(r_0^{-2s}+r_0/N)$. Use Markov's inequality on $T$ with failure probability .025, and (1), to obtain the display.

For the lower bound, the two-clock construction applies with the first model supplied as the fixed candidate. To obtain the shape term, fix the power at $1/2$, let the candidate equal the null law and use a baseline smooth odd pair of bumps. In a disjoint region where the baseline is zero, use $m_1\asymp r_0^2$ smaller bumps of diameter comparable to $1/r_0$ and height $\eta r_0^{-s}$, with their odd reflections and independent fair signs. All alternatives have squared terminal error at least $c\eta^2 r_0^{-2s}$ by the transfer bound.

Under the null each added bump lies where the conditional binary mean is zero. For two sign vectors $\xi,\zeta$ the inner product of their single-observation likelihood ratios under the null at training spacing $j$ is
$$
 1+\sum_{b=1}^{m_1}\xi_b\zeta_b A_{bj},\qquad
 0\le A_{bj}\le C\eta^2 r_0^{-2s-2}.
$$
Here $A_{bj}$ is the integral of the squared new binary mean on that pair of supports. This formula follows exactly from oddness of $\tanh$, disjoint supports and binary responses. The labelled path law is shared. Multiply by independence across positions and bound $1+u\le e^u$. Averaging over independent $\xi,\zeta$ and using $\cosh x\le e^{x^2/2}$ gives a mixture likelihood second moment at most
$$
 \exp(C N^2\eta^4 r_0^{-4s-2}).
$$
At the stated $r_0$ take $\eta$ small enough for total variation to remain below one half. Thus even the mixture cannot be reliably distinguished. This gives the other term of (3).

The shape exponent agrees with the squared version of a classical [smooth multivariate regression detection rate](https://arxiv.org/pdf/0910.0936#page=13). [T-Cal](https://jmlr.org/papers/volume24/22-0320/22-0320.pdf) studies another validation problem based on residual products. Here the null concerns an unobserved terminal posterior at a new duration. The fitted clock and the actual clock can be different even under the null. Both validation results rely on a known sensor family with independent signed keys. A change of calibration at deployment requires additional analysis.
