# When does a linear memory need nonlinear feedback?

15 December 2026 UTC. Consider predicting a changing sign from many weak readings. A linear memory followed by a binary softmax can add evidence perfectly if the sign stays fixed. How much does it lose as the switching rate increases? Is an arbitrarily wide linear memory with a polynomial output head enough? The answer depends on where we put the last nonlinearity.

This note gives a **population** separation. It assumes ideal observations and arithmetic. Constants may depend strongly on the chosen polynomial degree. The last section combines the approximation error with learning from short histories and calibration uncertainty. The relevant prior work includes [Mah et al. on linear approximations to filtering](https://jpughesanford.github.io/pdf/my_papers/mah2026.pdf#page=5) and [Ramakrishnan, Auconi and Friedrich on learning Volterra filters](https://arxiv.org/pdf/2206.13018#page=4). We do not claim a new filtering equation or that the idea of using higher-order products is new.

## Known system

Use the [signed experiment](clock_certificate.md#two-results) on one physical unit, with $n$ readings. The true state starts at zero. At reading $i$ apply
$$
 z_i=\operatorname{atanh}(e^{-\kappa/n}\tanh z_{i-1})+
       a S_i f(X_i)/\sqrt n,\qquad y=\tanh z_n.
$$
Here $S_i$ is the observed random polarity, $X_i$ is the pair of channels and $y$ is the desired posterior mean. The latent sign has adjacent correlation $e^{-\kappa/n}$. Use the product reference with independent fair polarities and independent uniform coordinates. Given hidden sign $\theta_i$, the observation density relative to that reference is $1+\theta_i S_i\tanh(a f(X_i)/\sqrt n)$. Let $0\le a\le A$, $0\le\kappa\le K$, $\|f\|_\infty\le B$ and $\|f\|_2\ge b>0$, with fixed bounds. As before, take the sensor odd in its second coordinate to keep the polarity exogenous. All other functions in this section may know the system exactly.

Fix an integer $d\ge1$. Write $\mathcal P_d$ for **every** real function of this form,
$$
 P(S,X)=\sum_{I\subseteq\{1,\ldots,n\},\ |I|\le d} c_I(X_1,\ldots,X_n)\prod_{i\in I} S_i.
$$
Coefficients can be arbitrary measurable functions of the whole unsigned record. They may depend on position, duration and length. There are no norm, precision, width or data limits. Equivalently, at fixed $X$, $P$ is a sum of functions of at most $d$ keys each. Let $q$ be the smallest **odd** integer strictly greater than $d$. For all sufficiently large $n$, uniformly over the stated ranges, we have
$$
 \boxed{\begin{aligned}
 \inf_{P\in\mathcal P_d}\mathbb E[(\tanh P-y)^2]&\asymp \kappa^2 a^{2q},\\
 \inf_{P\in\mathcal P_d}\mathbb E[(P-y)^2]&\asymp a^{2q}.
 \end{aligned}} \tag{1}
$$
Both expectations are under the actual observation law. The second class uses a polynomial as the final answer with no output clipping. The first gives the signed mean of a two-way softmax with logits $P,-P$. The two rates differ even in the limit of a static sign. They concern squared posterior error, equivalently excess squared loss for predicting the sign.

| Allowed key degree | First missing odd order | Squared error with final tanh | Squared error with a direct polynomial |
| --- | --- | --- | --- |
| 1 or 2 | 3 | $\kappa^2 a^6$ | $a^6$ |
| 3 or 4 | 5 | $\kappa^2 a^{10}$ | $a^{10}$ |
| 5 or 6 | 7 | $\kappa^2 a^{14}$ | $a^{14}$ |

**Architectural scope.** Consider a linear recurrent state with transition matrices that can depend on all $X$ and on time, and an input vector computed separately from each $(X_i,S_i)$. The state after unrolling is affine in the keys since a function of one bit is affine. A polynomial head of total degree at most $d$ therefore belongs to the class, at any width and with any number of stored states read by the head. This includes a time-invariant linear recurrence with arbitrary local observation features. It also allows a network to estimate or recalibrate the sensor from unsigned readings before forming its features. With $d=1$, the linear filter with the correct discount and local score attains the first rate.

The lower bound leaves out transitions that multiply an earlier state by a quantity depending on the current key. The exact two-by-two likelihood matrix product uses precisely this operation. Multilayer attention over signed inputs, a general neural readout and even a general smooth scalar activation between two linear layers can leave both classes. This is a test of which interactions the output can express. It gives no lower bound on width for an arbitrary architecture or on parallel time.

## Upper bounds

Use the path representation in the [transfer proof](clock_certificate.md#flow-and-reference-distribution). Write
$$
 W(t)=n^{-1/2}\sum_{i\le nt} S_i f(X_i),\qquad
 Z_\kappa(w)(t)=w(t)-\frac{\kappa}{2}\int_0^t \sinh(2Z_\kappa(w)(u))\,du .
$$
The terminal log odds divided by two are exactly $Z_\kappa(aW)(1)$. Let $F_\kappa$ denote either this terminal state functional or its composition with tanh. It is odd in the path. Given $X$ under the product reference, $M=\|W\|_\infty$ has a uniform sub-Gaussian tail. The marginal observation density relative to that reference is bounded below by a positive constant and has bounded conditional second moment given $X$, by the same likelihood argument.

Expand $F_\kappa(vW)$ at $v=0$ through order $q-1$. Only odd terms occur. A term of degree $j$ is a $j$-linear form applied to $W$ repeatedly, so it is in $\mathcal P_j$ after using $S_i^2=1$. All retained terms have degree at most $d$. On $|v|\le A$ the $q$th derivative in $v$ is bounded by $C M^q e^{CM}$. For the state without tanh this improves to $C\kappa M^q e^{CM}$ because at $\kappa=0$ the functional is linear in its input and the derivative in $\kappa$ of the $q$th derivative satisfies the original bound. These derivative estimates follow by differentiating the path equation to any fixed order. The homogeneous coefficient is $-\kappa\cosh(2Z)\le0$. The forcing is a finite sum of products of lower derivatives and derivatives of the drift on $|Z|\le 2AM$, as in the transfer proof. The same argument allows a right derivative at zero rate.

The Taylor remainder and the 1-Lipschitz final tanh give the two upper bounds after squaring and integrating, using Cauchy–Schwarz with the density. The Taylor polynomial can be implemented without storing all key products. Propagate the coefficients of a polynomial in $v$ through the scalar update, truncating above degree $d$ at every step. For $d=3$, writing $\lambda=e^{-\kappa/n}$ and $w_i=S_i f(X_i)/\sqrt n$, the two coefficients start at zero and update in parallel from the preceding pair,
$$
 A_i=\lambda A_{i-1}+w_i,\qquad
 B_i=\lambda B_{i-1}-
 \tfrac13\lambda(1-\lambda^2)A_{i-1}^3 .
$$
Use $\tanh(aA_n+a^3 B_n)$ for the first class. The direct cubic answer is $a A_n+a^3(B_n-A_n^3/3)$. These implement upper bounds up to constants. Better coefficients at a given amplitude are possible.

## A mixed difference that survives refinement

We prove the lower bounds under the product reference. The key is to vary $q$ disjoint blocks of polarities, holding all coordinates fixed. Consider the alternating sum over all $2^q$ choices of two possibilities per block, with sign $(-1)^{q-|I|}$ for the choice of the second version in blocks indexed by $I$. Denote this sum by $\Delta$. For any $P\in\mathcal P_d$ it is exactly zero. Every monomial omits at least one whole block. We need a contrast of the true terminal **logit** for the first class, and a contrast of the true **answer** for the second class.

We give the details ensuring uniformity when $a$ or $\kappa$ tends to zero. Consider continuous inputs $w_0+\sum_{j\in I}v_j$ in a fixed ball before multiplying by $a$. Repeated integration in each direction gives
$$
 \Delta F_\kappa
 = a^q\int_{[0,1]^q} D^q F_\kappa\!\left(a(w_0+\sum_j t_j v_j)\right)
               [v_1,\ldots,v_q]\,dt.
$$
For the logit $F_\kappa=Z_\kappa(\cdot)(1)$, $D^q F_0=0$. Replace $D^q F_\kappa$ by $\kappa\int_0^1 \partial_\kappa D^q F_{s\kappa}\,ds$, where the derivative is in the rate argument. Consequently the normalized contrasts, divided respectively by $\kappa a^q$ and $a^q$, extend continuously through zero. They are uniformly Lipschitz in each input path on that ball by the fixed-order derivative bounds. The integral formula and bounds also apply to step functions.

Choose $q$ consecutive disjoint time blocks just before time $1-\tau$. The first version is flat and the second rises linearly by a fixed small $x>0$ during the block, then keeps its new height. Outside these blocks take flat increments. As the total block width tends to zero the terminal logit with $j$ rises tends to
$$
 T_{\kappa,\tau}(jax)=\operatorname{atanh}(e^{-\kappa\tau}\tanh(jax)).
$$
The normalized contrasts converge uniformly to those of these values or of their final tanh. Indeed the integral of the drift over the short blocks is $O(\text{width})$ on a bounded set. The same estimate holds after any of the finitely many derivatives in rise amplitudes and in $\kappa$ by the variation equations. The remaining autonomous flow has bounded derivatives there. Apply the integral contrast formula to these derivatives. No uniform convergence of a ramp to a discontinuous jump is required.

Choose a fixed small positive $\tau<1/2$. As $\tau$ decreases to zero,
$$
 \partial_z^q T_{\kappa,\tau}(z)
 =-\kappa\tau\, 2^{q-1}\cosh(2z)+O((\kappa\tau)^2)
$$
uniformly on each fixed compact interval, by smooth expansion in $\kappa\tau$ and odd $q\ge3$. Thus for sufficiently small fixed $\tau$ this derivative is negative with magnitude at least $c\kappa$ throughout $[0,q A x]$ when $\kappa>0$. For the direct output,
$$
 \partial_z^q\tanh(T_{\kappa,\tau}(z))=e^{-\kappa\tau}\tanh^{(q)}(z).
$$
The derivative at zero of each odd order of tanh is nonzero. This follows inductively from $y'=1-y^2$ and $y(0)=0$, since successive odd Taylor coefficients alternate sign and every product contributing to one coefficient has the same sign. Choose $x$ small enough for constant sign and a fixed positive magnitude bound on the entire interval. Integrating over each rise gives limiting contrasts bounded below in absolute value by $c\kappa a^q$ and $ca^q$ respectively. Fix the block widths sufficiently small and then take a sufficiently small, fixed uniform neighborhood of the path construction. The bounds persist with smaller constants across that neighborhood.

To realize the neighborhood with positive probability, draw a second independent key at every position, retaining the **same** $X_i$. The two reference walks have independent increments across positions. The paired increments, before division by $\sqrt n$, are centered and bounded with covariance $\|f\|_2^2 I_2$. Their polygonal interpolations converge along any subsequence of converging variances to a pair of independent Brownian motions with the common limiting variance per unit time. For an elementary support argument one can also apply the [block proof](clock_certificate.md#detecting-amplitude-forgetting-and-curvature-separately) to each sum and difference after a central limit argument. More explicitly, on each of $m$ equal subintervals the probability of hitting both prescribed endpoint increments within $\epsilon/(4m)$ is at least $c\epsilon^2/m$ for fixed large $m$ then sufficiently large $n$, by the two-dimensional central limit theorem. The probability of a within-block fluctuation exceeding $\epsilon/4$ in either coordinate is at most $4e^{-c'm\epsilon^2}$ by the exponential maximal inequality. Choose $m$ large and multiply the positive differences over independent blocks. Uniformity follows by extracting converging variance subsequences, using bounded increments and $b>0$.

Take the first path close to zero and the second close to the sum of the ramps. The mixed walks choose the second sequence only on the selected blocks, using indices with observation times in each block. Differences of the walks restricted to a block are differences of partial sums, so all mixed walks approximate their assigned paths within $C_q\epsilon$. This event has probability bounded away from zero, uniformly for all sufficiently large $n$. Each individual mixed walk has the original reference law with the original coordinates.

For the direct answer at least one corner must err by $ca^q/2^q$ on this event. For a logit at least one corner has error at least $c\kappa a^q/2^q$ before the final tanh. The true logits on the event are uniformly bounded. For $|z|\le C$, $|\tanh u-\tanh z|\ge c_C\min(1,|u-z|)$ for every real $u$, by monotonicity and the derivative on the larger interval. Thus saturation of a competitor cannot remove the lower bound. Square, add over all corners and average. Each has the same expected error under the reference. Transfer by the likelihood lower bound to obtain (1).

The same argument allows individual terms depending arbitrarily on the keys within each of at most $d$ short contiguous windows, with locations fixed independently of the keys given $X$. Leave fixed small gaps between the ramps and require window length $o(n)$. Each window then touches at most one of the $q$ blocks, and the alternating sum still vanishes. The result is for every fixed $d$. It makes no assertion uniform in growing $d$.

## Training, changing instruments and architectural error

Extend the assumptions of the [joint learning problem](learning_changes.md#result) as follows. Write $p$ for its exponent $1/2+\alpha$. Allow a known center $p_0\in[1/2,P_{\max}]$, with $|p-p_0|\le A_0/L$, $A_0>0$ fixed. Set $a=\exp((1/2-p_0)L)$ and $f=G\exp((p_0-p)L)\psi$. This gives exactly the test scaling above with $a\le1$. Permit unknown $\kappa\in[0,\bar k]$, $0\le\bar k\le K$. Both $a$ and the maximum rate $\bar k$ can tend to zero. The two training spacings $h_0,h_0e^D$ and labelled short records are as before. Set
$$
 B_* = N^{-s/(s+1)}+\min\{1,L^2/(ND^2)\}+\rho(n,J)/n,
$$
where $L=\log(nh_0)$, $N$ counts training labels, $s\ge2$ bounds the smoothness order and the [calibration term](learning_changes.md#result) is $1/n$ for one period, $\log\log(16n)/n$ for at most two, and $J\log(en/J)/n$ for $3\le J\le n$. Use $J/n$ for a given partition and the same conventions for zero duration separation and supplied exponents as in that proof.

Fit a predictor from the short labels. In the restricted cases the coefficients may use all training data, including training keys, and all **transformed** test coordinates. The degree restriction applies only to the test keys. The minimum worst-case terminal errors are
$$
 \boxed{\begin{array}{ll}
 \text{Unrestricted} &\asymp a^2\min\{1,B_*\},\\
 \text{Degree }d\text{ then tanh} &\asymp a^2\min\{1,B_*+\bar k^2 a^{2q-2}\},\\
 \text{Direct degree }d &\asymp a^2\min\{1,B_*+a^{2q-2}\}.
 \end{array}} \tag{2}
$$
In particular, if $a=1$, $\bar k>0$ is fixed and all three statistical errors tend to zero, bounded key degree leaves a nonzero error. At much lower amplitude or rate, the same approximation cost can be smaller than the price of learning the sensor. These are absolute squared errors. When $a$ shrinks, even a zero predictor costs only order $a^2$.

**Upper bounds.** Use the [measurement, clock and rate estimators](learning_changes.md#reduction-of-the-labelled-task), projecting the power onto its stated interval around $p_0$. The factors $e^{pD}$ are still bounded above and away from zero uniformly, so the same training bounds apply. Estimate test coordinates without the keys, as in the [terminal selection argument](revision.md). Relative to the proof there, the effective score difference has acquired the common factor $a$. At a fixed rate the squared error is thus $O(a^2 B_*)$. For the rate contribution the state stays bounded by $2aM$ where $M$ is the maximum absolute partial sum with the factor $a$ removed from the fitted increments. The derivative in rate of each discrete transition is now bounded by $CaM e^{CM}/n$. Hence the rate contributes $O(a^2/N)$ by the same conditional tail and likelihood bounds. This proves the unrestricted result. For a restricted output take the corresponding Taylor expansion evaluated at the fitted sensor and rate. Its remainder estimate uses only bounded fitted scores and fair reference keys conditional on those scores, since coordinate calibration never reads a key. The actual density is still controlled using the true system. This adds the displayed architecture term. The zero predictor supplies the common cap.

**Statistical lower bounds.** Restrict to $\kappa=0$. For any two deterministic vectors of ideal effective scores $u,v$ bounded by a fixed constant, define $R(u)=\sum_i S_i u_i/\sqrt n$. Under independent fair keys,
$$
 \mathbb E_S[(\tanh(aR(u))-\tanh(aR(v)))^2]
 \ge c a^2 \|u-v\|_{\ell^2}^2/n. \tag{3}
$$
Indeed $R(u-v)$ has fourth moment at most three times the square of its variance. Restrict to $|R(u)|,|R(v)|\le C$ for a sufficiently large fixed $C$. The omitted part costs at most half that variance by Cauchy–Schwarz and the uniform tails. On the event, tanh has derivative bounded below. This argument allows arbitrary changes in the vector.

As in the [two posterior draws argument](learning_changes.md#why-one-scalar-answer-still-has-to-pay-each-cost), keep the actual training law and use the product reference at test, with the true posterior still the target. Conditional on the training set and observed coordinates the keys are independent of the parameter and calibration under this reference. Draw two independent versions of these unknowns from their conditional distribution. Half the expected squared distance of the two answers is the Bayes prediction error, and (3) lower bounds it by $ca^2$ times the average Bayes error for the ideal effective scores. This pays the common factor exactly once.

With identity calibration the smooth bump prior and two power alternatives of the [learning proof](learning_changes.md#why-one-scalar-answer-still-has-to-pay-each-cost) give the first two terms, translating the alternatives to be centered at $p_0$. The training divergences only change by fixed factors. For hidden changes take $p=p_0$ and a linear second-channel sensor. The [unknown interval constructions](hidden_changes.md#lower-bounds-for-hidden-intervals) lower bound the average score error under the reference by $\rho(n,J)/n$ for $J\ge2$. For any supplied partition, including one period, in each segment of length $m$ independently choose the identity or a calibration with inverse $x\mapsto x+\delta w(x)/\sqrt m$, for a fixed interior smooth bump $w$ equal to one on a subinterval. The two transformed data laws in this segment have divergence $O(\delta^2)$ as in those constructions. At any specified position the event that its reading falls on the plateau has fixed positive probability under identity. For small fixed $\delta$ the overlap mass of the two laws on that event is at least half this probability by total variation. The two ideal scores there differ by order $\delta/\sqrt m$, giving Bayes squared error at least $c/m$ for that position by integrating against the smaller density. Add over positions and segments, then divide by $n$. This gives $J/n$. The marginal observation likelihood has a uniform positive lower bound, so all these lower bounds transfer to the actual experiment.

**Architecture lower bounds.** Fix any admissible nonzero sensor, identity calibration, $p=p_0$ and $\kappa=\bar k$. Even revealing every parameter to the predictor, (1) applies conditionally on any training draw. Taking the largest lower bound proves (2) up to constants.

This adds a restriction on the predictor to a minimax result. It does not identify the best optimizer or the best practical basis size. In particular, eliminating the key-degree penalty by a normalized matrix product still leaves all three statistical terms.

## Numerical bounds on a finite grid

There is also a finite calculation without a small-ball constant. For fixed $X$ on any uniform cube of $m$ key vectors let $H_i>0$ be the true marginal likelihood ratio relative to the reference, $z_i$ the true logit divided by two in the sense of the state update above, $y_i=\tanh z_i$. Use a vector $r$ orthogonal under the uniform law to every allowed logit on this cube. Write $\langle\cdot\rangle$ for the uniform average on the cube. Define
$$
 D=|\langle r z\rangle|,\quad
 V=\left\langle\frac{r^2}{H(1-y^2)^2}\right\rangle,\quad
 b=\min_i(1-|y_i|)\sqrt{H_i/m}.
$$
For every allowed logit $P$, the (possibly unnormalized) risk satisfies
$$
 \langle H(\tanh P-y)^2\rangle\ge
 \left(\frac{D}{\sqrt V+D/b}\right)^2. \tag{4}
$$
Take zero for a zero witness. If the root risk $u$ is at least $b$ this is immediate. Otherwise $|\tanh P_i-y_i|\le(u/b)(1-|y_i|)$ at every vertex. All intermediate $x$ between the two outputs satisfy $1-x^2\ge (1-u/b)(1-y_i^2)$. Apply the mean-value inequality to atanh and Cauchy–Schwarz to $D=|\langle r(z-P)\rangle|$ to obtain $D\le u\sqrt V/(1-u/b)$. For a direct polynomial the lower bound is simply $\langle r y\rangle^2/\langle r^2/H\rangle$.

On the entire cube we can use the residual after projecting $z$ or $y$ onto key degree at most $d$ under the uniform measure. Another choice partitions the cube into groups obtained by independently reversing all keys in each of $q$ disjoint intervals. On a group of $2^q$ vertices take the parity of the reversal bits for $r$. Every monomial of order $d<q$ misses at least one interval. Average the lower bounds over groups under the uniform law. Both procedures lower bound the true risk. The second can be useful because its $b$ uses $2^q$ in place of $2^n$. Neither yields the exact optimizer in general. Evaluating either projection as a predictor on the actual law gives an upper bound. The calculations below use floating point, with no interval certificate.
