# Relearning both sensor scales from the record

15 December 2026 UTC. The [feature experiment](feature.md) assumes a known distribution for pure noise. What if both sensor scales change arbitrarily between training and deployment, even repeatedly during deployment? If all the evidence lies in the relation between two channels, **one can lose as little as a constant times the number of recalibrations divided by the record length**. This rate also limits a predictor with unlimited capacity and access to all observations through the current time.

This is a mathematical claim for a specific class of weak observations. No fit or architecture result enters the proof. Known change locations and strictly increasing, constant-within-segment transformations matter.

## Setting and result

Use the stationary switching sign $\theta_i\in\{-1,1\}$ with adjacent correlation $a=\exp(-\kappa/n)$, $\kappa\ge0$. On a known partition into contiguous segments, let the ideal readings $U_i,V_i$ have density relative to independent uniforms on $[-1,1]^2$
$$
  1+\theta_i\tanh(\ell_i),\qquad \ell_i=\frac{g_i}{\sqrt n}\psi(U_i,V_i).
$$
The pairs are conditionally independent given the path. Fix known gains with $0<c\le |g_i|\le C$ and a nonzero twice continuously differentiable score $\psi$ odd in either argument separately. These assumptions cover Wave and Poly from the [observation experiment](harmonic_replication.md). The marginal laws of each channel are uniform conditional on either sign. The gains can be random independent keys by conditioning on them.

For segment $b$ the actual observations are
$$
 X_i=A_b(U_i),\qquad Y_i=B_b(V_i),
$$
where every map is strictly increasing and unknown. The maps may differ freely across channels and segments. There are no ties or rounding. For a prefix ending at $t\le n$ let $J_t$ be its number of nonempty segments. The reference $F_t$ knows the maps. It is the conditional mean of the current sign, computed as
$$
 z_0=0,\qquad z_i=\operatorname{atanh}(a\tanh z_{i-1})+\ell_i,\qquad F_t=\tanh z_t .
$$
For $\kappa=0$ the transition is the identity. The predictor knows the law, gains and boundaries but has only the transformed pairs through $t$. Uniformly over partitions, $n$ and $1\le t\le n$,
$$
 \boxed{\quad
 \inf_{\widehat F_t}\sup_{A,B}
   \mathbb E_{A,B}(\widehat F_t-F_t)^2\ \asymp\ J_t/n .
 \quad} \tag{1}
$$
The constants can depend on the score, gain bounds and $\kappa$. By orthogonality of conditional expectation the loss on the left is excess squared loss for predicting the sign. The same strategy attains the upper bound for every prefix. The same prior proves all lower bounds. Hence the optimal average excess over a full path has order $n^{-2}\sum_t J_t$.

**Estimator.** Within each segment of the available prefix, replace a channel value having rank $r$ among its $m$ values by $(2r-1)/m-1$. Evaluate the score and recursion at these two coordinates. The answer uses only ranks and is exactly invariant to both transformations. At a segment boundary one can retain the final scalar state and discard the previous data. At a query inside a segment, rank all the available readings in that segment and recompute from the last boundary. Earlier increments in the open segment can change. Permanently storing the rank at arrival is a different estimator. A terminal query takes $O(\sum_b m_b\log(2m_b))$ time. Repeated queries can require more work.

## Upper bound

Let $P$ denote the product law of the ideal uniform pairs, up to time $t$. The actual marginal likelihood $L$ with the signs integrated out satisfies
$$
 L=\mathbb E_\theta\exp\bigg\{\sum_i\theta_i\ell_i-\sum_i\log\cosh\ell_i\bigg\}
 \ge \exp(-C_1),\qquad \mathbb E_P L^2\le \exp(C_2). \tag{2}
$$
The lower bound uses the zero mean of each sign, Jensen's inequality and $\log\cosh x\le x^2/2$. For the upper bound, square inside the sign expectation by Jensen and integrate independent factors. Each factor has second moment at most $1+C_2/n$. These bounds hold for every prefix.

In a segment of size $m$, let $d_i=\widehat U_i-U_i$ and $e_i=\widehat V_i-V_i$ be the errors of the rank coordinates. Conditional on $U_i$, its rank minus one is binomial with $m-1$ trials and probability $(1+U_i)/2$. Thus $\|d_i\|_8,\|e_i\|_8\le C_3/\sqrt m$, by expanding the eighth power of the centered sum. Every nonzero term uses at most four distinct trials and the conditional bias is at most $1/m$. Here all norms are under $P$.

Consider the maximum over partial sums in this segment of
$$
 \sum_i g_i\{\psi(\widehat U_i,\widehat V_i)-\psi(U_i,V_i)\}.
$$
It has bounded fourth norm independent of $m$. Indeed the total absolute Taylor remainder is bounded by $C_4\sum_i(d_i^2+e_i^2)$, bounded in fourth norm. For the first linear term condition on **all** the $U$ values. The summands $g_i d_i\partial_u\psi(U_i,V_i)$ are then independent and centered because the derivative integrates to zero in $v$. By the fourth-moment maximal inequality and expansion of the fourth moment, the conditional fourth moment of the maximum is bounded by $C_5(\sum_i d_i^2)^2$. Its expectation is bounded. Exchange coordinates for the other term.

The totals from different segments are independent under $P$, and each has mean zero by reversing the first coordinate throughout that segment. Their maximum cumulative sum has fourth norm $O(\sqrt{J_t})$, again by the martingale maximal inequality. The largest of the within-segment maxima has fourth norm $O(J_t^{1/4})$ by summing fourth moments. After division by $\sqrt n$ the maximum cumulative input discrepancy has fourth norm $O(\sqrt{J_t/n})$. The [running sum bound](evidence.md#bounds-on-the-recursion) gives at most twice that discrepancy at the output. Indeed the difference of the two recursions is linear in the input differences with coefficients in $[0,1]$ nondecreasing in the input index, by the mean value theorem. Summation by parts gives the bound. Cauchy–Schwarz with (2) proves the claimed risk.

## Lower bound for every decoder

It suffices to hide a single real parameter on the first channel of each segment. Draw independent standard normals $\eta_b$ and set
$$
 A_b(u)=\tanh(\operatorname{atanh}u+\eta_b),\qquad B_b(v)=v.
$$
Extend the first map continuously to the endpoints. Keep the product reference law $P$ for readings, now augmented with these independent normals. Define $w(u)=1-u^2$ and for segment $b$ of size $m_b$ set
$$
 D_b=\partial_{\eta_b}-\sum_{i\in b}w(U_i)\partial_{U_i},\qquad
 q_i=g_i w(U_i)\partial_u\psi(U_i,V_i),\qquad T_b=m_b^{-1}\sum_{i\in b}q_i.
$$
The flow of $D_b$ fixes the observed data. Its adjoint applied to $T_b$ under $P$ is
$$
 W_b=\eta_b T_b+\sum_{i\in b}\partial_{U_i}(w(U_i)T_b).
$$
Boundary terms vanish by $w(\pm1)=0$ and Gaussian decay. Consequently $\mathbb E_P[\widehat F_t W_b]=0$ for every bounded predictor from the observations. First apply integration by parts to smooth functions of them, then use density in their squared-integrable functions. Clipping to $[-1,1]$ can only improve a predictor.

The $W_b$ are independent, mean zero and bounded in second norm. To see the last assertion expand the derivative. The sum of $w'$ terms times $T_b$ has bounded second norm since the two factors have fourth norms $O(\sqrt{m_b})$ and $O(1/\sqrt{m_b})$ by independence across indices and centering. The remaining derivative is an average of bounded terms.

Write $H_i=\partial F_t/\partial\ell_i$. It depends only on the sequence of scores and gains and is nonnegative. Reversing both coordinates at a single index preserves $\psi$ and negates $q_i$. Thus the off-diagonal terms vanish exactly in
$$
 -\mathbb E_P[F_t W_b]
 =-\mathbb E_P[(D_b F_t)T_b]
 =\frac{1}{m_b\sqrt n}\sum_{i\in b}\mathbb E_P[H_i q_i^2].
$$
Each expectation is uniformly bounded below by a positive constant. In fact $\mathbb E_P q_i^2$ has a positive lower bound since $\partial_u\psi$ cannot vanish identically. Under $P$ the maximum absolute cumulative log input has bounded second moment by independence and centering. Outside an event of arbitrarily small probability this maximum is bounded by a fixed $M$, so all $|z_i|$ are bounded by $2M$. On this event the terminal derivative is at least $\operatorname{sech}^2(2M)$. For the transition derivative the formula
$$
 \frac{a(1-\tanh^2 z)}{1-a^2\tanh^2 z}
 =\frac{a}{1+(1-a^2)\sinh^2 z}
$$
gives a product lower bound $\exp(-\kappa-2\kappa\sinh^2(2M))$ over any suffix. Choose $M$ so that the discarded contribution to $\mathbb E_P q_i^2$ is at most half its lower bound, using boundedness of $q_i$.

Summing over segments gives an inner product of the error with $\sum_b W_b$ of magnitude at least $c_6J_t/\sqrt n$. The second norm of this sum is at most $C_7\sqrt{J_t}$. Cauchy–Schwarz now gives a lower bound of order $J_t/n$ on average squared error under $P$. The lower likelihood bound in (2) transfers it to the true experiment with the same parameter prior. The maximum risk dominates this average. This proves (1), including unequal segment sizes and singleton segments.

## Relation to earlier work and limits

Rank invariance and recovering dependence from data with unknown marginal distributions are established. [Segers, van den Akker and Werker](https://arxiv.org/abs/1306.6658) analyze efficient rank-based estimation for Gaussian copulas. [Bücher and colleagues](https://arxiv.org/abs/1206.2557) use empirical copulas to detect changes in dependence. [Henzi and Law](https://doi.org/10.1093/biomet/asae023) use sequential ranks to test independence. Here the target is a time-varying posterior under weak observations. The calculation prices repeated changes of both marginal scales, includes the cost of a partially observed segment and permits arbitrary decoders in the lower bound. This comparison does not establish priority.

The estimator uses a **known interaction**. For a learned map, any gain or shape error remains. The bound on the rank approximation applies also to a fixed smooth odd-by-odd learned score on a compact square with bounded fitted gains, relative to running that learned score on the ideal inputs. Conditional on a fixed sequence of exogenous nonnegative rates, the same running sum argument holds. The true likelihood bounds still use the generating score. Hidden changes, decreasing maps, ties, univariate evidence and a model that receives only the previous scalar state and the current observation all need separate treatment.
