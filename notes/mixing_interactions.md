# Almost every command must interact

16 December 2026 UTC. Research draft for [the random shear example](mixing.md). This obstruction holds even when every layer can inspect the starting position and final question. The [linear memory bound](mixing_width.md) instead restricts how the start enters. Both use the same [integer walk](mixing_spectrum.md).

## A measurable definition of command dependence

Give the learner the true phases. Write $Z=(X,I,\gamma)$ for the reset and terminal query, and $W_1,\ldots,W_m$ for the independent commands. Write $P_i$ for integration over command $i$ alone. For a square-integrable function $f$, let
$$
 f_S=\prod_{i\in S}(I-P_i)\prod_{i\notin S}P_i f.
$$
These commuting orthogonal projections give a decomposition of $f$ into mutually orthogonal terms, including the baseline $f_\varnothing=\mathbb E[f\mid Z]$. Keep all dependence on $Z$ unrestricted, even discontinuous dependence.

Consider the class of arbitrary sums of functions of $Z$ and at most $d$ commands each. Any adaptive procedure consulting at most $d$ commands belongs to this class after conditioning on its random tape. Partition it according to the ordered indices consulted. On each such branch its value times the branch indicator is a function of just those commands and $Z$. The sum over all branches recovers the output. An operation that compares all keys in order to choose one is not a single consultation under this definition.

For the unit-energy target $f$, define the integer random variable $J_m$ by
$$
 \Pr(J_m=j)=\sum_{|S|=j}\|f_S\|_2^2.
$$
This is the distribution of interaction order under the power of the target. It includes the part predictable with no commands. The exact smallest test MSE in the stated sum class is $\Pr(J_m>d)$, by orthogonality and projection.

**Claim.** For the strong test law, a coupling exists under which
$$
 M_m=m-J_m \uparrow M_\infty < \infty\quad\text{almost surely},\qquad
 \mathbb E e^{c M_\infty}<\infty\quad\text{for some }c>0.
$$
Every nonnegative integer has positive probability under $M_\infty$. Consequently:

* If $m-d\to\infty$, even an unlimited number of summands of order at most $d$ can explain only $O(e^{-c(m-d)})$ power.
* At $d=m-k$ for a fixed positive integer $k$, optimal MSE tends to $\Pr(M_\infty<k)\in(0,1)$. Omitting even the last order has a nonvanishing cost.
* Resampling a single, uniformly chosen command and keeping everything else fixed changes the answer by $2\mathbb E J_m/m$ in expected squared difference, tending to two. More generally, resampling each command independently with probability $\epsilon$ gives correlation $\mathbb E(1-\epsilon)^{J_m}$. For $m\epsilon\to b\in[0,\infty]$ this tends to $e^{-b}$. Both identities follow by applying the command integrations to each component.

The result is about the number of **distinct random commands in an interaction**. A single nonlinear operation applied to a summary of many commands may already create interactions of all orders. Recurrence, learned time constants and sensitivity to starts are different properties.

## Exact distribution by tagging one walk

Use complex waves first. For a mode $k$, averaging the one-command composition operator is diagonal with multiplier
$$
 \alpha(k)=\tfrac12\big(\phi(k_1)+\phi(k_2)\big)
$$
where $\phi(z)$ is the characteristic function of the displacement in [the spectrum calculation](mixing_spectrum.md#2-a-walk-on-the-integer-lattice). On a pure mode, the **power** of the averaged operator stays at that mode with mass $\alpha(k)^2$. If the composition operator is centered instead, its mean power matrix is the original power matrix minus precisely this term. The diagonal property is retained, since the cross moments with the average are both its own second moment. All remaining masses are nonnegative.

Let $T$ be the ordinary transition of $K$, written here with origin first. Put $D(k,l)=1_{\{l=k\}}\alpha(k)^2$. Begin at a signed coordinate axis chosen uniformly. At each backwards step choose the next mode $l$ and simultaneously assign a mark using these **joint** probabilities.

| event | probability given $k$ |
| --- | --- |
| No mark and next mode $l$ | $D(k,l)$ |
| Mark and next mode $l$ | $T(k,l)-D(k,l)$ |

A mode can stay put with or without a mark. At a single token a projection on a component $S$ means applying the centered random operator if this position is in $S$, the averaged operator otherwise. All command integrations factor because each operator is linear on functions of the state and uses a separate command. Induction using the diagonal power law gives the energy of $f_S$ as the probability of exactly this pattern of marks. The uniform final question gives the real target the same law. Thus $J_m$ has the distribution of the total number of marks in the first $m$ steps of **one** infinite walk. Conditional on the past, the probability of no mark is $\alpha(K)^2$.

One finite consequence is a binomial bound. Set $\rho=\sup_{k\ne0}|\alpha(k)|<1$ by the continuous density and decay of $\phi$. Couple the mark coin with independent uniforms. Then $J_m$ stochastically dominates a binomial of parameters $m,1-\rho^2$. For $A=3$ or $.75$, $\rho=(1+\phi(1))/2$. For strong controls use $|\phi(l)|\le8/(3l)^2$ for $|l|\ge2$ and $\phi(1)>.43$. For Mild use the same Bessel bound from $|l|\ge4$ and compare $l=1,2,3$ by the convergent alternating series for $8J_2(z)/z^2$. This yields the [command-blind risk](mixing_twins_pilot.md#controls) exactly at order zero.

## Why only finitely many steps are missed

We need an expectation estimate, since eventual escape alone does not give the stated tail. Write $R(k)=\|k\|$. From the [escape proof](mixing_spectrum.md#escape-even-from-a-single-low-mode), for some $a\in(0,1/6)$ and $\delta>0$,
$$
 \mathbb E[R(K')^{-a}\mid k]\le(1-\delta)R(k)^{-a}
$$
outside a fixed finite set $B$ of modes of radius at most $R_0$. While outside $B$ until the next entrance, the expected sum of $R^{-a}$ is at most $R(k)^{-a}/\delta$. The probability of entrance is at most $(R_0/R(k))^a$. From each point of $B$, uniformly over this finite set, there is positive probability of jumping to a point with return probability at most $1/2$. So the expected number of visits to $B$ is bounded uniformly in the start. Decomposing at visits and applying the entrance bound from outside yields
$$
 \mathbb E_k\sum_{t\ge0}R(K_t)^{-a}\le C R(k)^{-a}.                 \tag{1}
$$

For $w(k)=(1+|k_1|)^{-1}+(1+|k_2|)^{-1}$ we have $\alpha(k)^2\le C w(k)$. We claim
$$
 \mathbb E[w(K')\mid k]\le\tfrac12 w(k)+C R(k)^{-a}.
$$
One fair choice of held coordinate accounts for the first term. For the changed coordinate, if the held magnitude is at least $\sqrt R$, the [single-bin bound](mixing_spectrum.md#accuracy-of-the-continuous-approximation) gives probability $O(R^{-1/4})$ of landing within $R^{1/4}$ of zero. Farther out the inverse weight is at most $R^{-1/4}$. If the held magnitude is smaller, the other input coordinate has size at least $R/2$ for large $R$. The second moment of the shift is $O(R)$, so the chance to move at least $R/4$ is $O(1/R)$. Bounded radii require only a change of constant.

Summing this inequality, using (1) and conditioning before each mark, gives
$$
 \mathbb E_k M_\infty\le C'\left(w(k)+R(k)^{-a}\right)\le C_0.
$$
For each ordered selection of $j$ distinct missed steps, condition after its first selected step. The expected number of ways to choose the remaining steps is bounded by the uniform bound for $j-1$ selections, by the Markov property. Induction and nonnegativity give $\sup_k \mathbb E_k\binom{M_\infty}{j}\le C_0^j$. Expanding $(1+z)^{M_\infty}$ for $0<z<1/C_0$ proves the exponential moment.

At a unit mode the probability of no mark is strictly positive. After any prescribed number of initial misses, two nonzero shifts can move the two coordinates to arbitrarily large magnitudes. Both shifts necessarily carry marks and have positive probability. From the resulting mode the expected number of further misses can be made less than $1/2$, so there is a positive probability of zero further misses. This proves the support assertion.

## Implications for attention

Define total sensitivity of a predictor $g$ to the independent commands as
$$
 \mathcal I(g)=\tfrac12\sum_{i=1}^m\mathbb E(g-g^{(i)})^2
 =\sum_S |S|\|g_S\|_2^2 ,
$$
where the superscript replaces just command $i$. Project both target and predictor to orders above $d$. The reverse triangle inequality gives
$$
 \mathbb E(f-g)^2\ge
 \left(\sqrt{\Pr(J_m>d)}-\sqrt{\mathcal I(g)/(d+1)}\right)_+^2 .
$$
For example at $d=m-\lceil\sqrt m\rceil$, any $\mathcal I(g)=o(m)$ forces limiting error at least one. This is a necessary condition only. Predicting a wildly wrong trajectory can give high sensitivity.

Here is one sufficient regularity condition giving low sensitivity in a Transformer. Allow every token to see $Z$, with an arbitrary bounded embedding of its own command. For token $j$ at a layer, sum over $i$ the **worst** change of that token's vector when command $i$ is varied, holding the rest including $Z$ fixed. Take the maximum over $j$ and call the result $D$. Initially $D=O(1)$. A uniformly Lipschitz pointwise block multiplies $D$ by at most a constant.

For one softmax head with bounded value vectors and uniformly Lipschitz score and value maps, suppose its weights are bounded above by $C$ times a **deterministic row-stochastic matrix** $P$. This holds for any fixed mask and positional bias with bounded content logits, by exponentiating the bias alone and normalizing. Empty rows can be defined to contribute zero. With $d_j$ the change of token $j$ between two inputs, the resulting change of its output is at most
$$
 C'\left(d_j+\sum_v P_{jv}d_v\right).
$$
For the value term average the separate differences. For the weight term interpolate the scores, which keeps the same content bound, and differentiate softmax. Each score difference is bounded by a constant times $d_j+d_v$. A fixed number of heads, bounded output projections, residuals and standard normalized pointwise layers with fixed positive epsilon preserve a constant-factor bound. Taking suprema before summing gives $D_{\rm next}\le C'' D$ independently of width in time. For a bounded number of layers, terminal sensitivity is at most $D_{\rm final}^2/2=O(1)$. With uniform layer constants this also excludes a fixed improvement over zero at depth $o(\log m)$. Uniform pre-normalization can ensure the bounded score and value conditions even when residual streams grow. Learned score ranges, operator norms or widths growing with $m$, nonlinear recurrence over all tokens and unrestricted adaptive key selection require separate arguments.

## Context

The distribution of variance over interaction orders and Monte Carlo estimation of mean dimension are established in functional ANOVA. See [Liu and Owen](https://artowen.su.domains/reports/estmeandim.pdf). The sensitivity of Transformers to individual tokens and the learning bias towards low-sensitivity functions have strong precedents in [Hahn](https://arxiv.org/abs/1906.06755) and [Hahn and Rofin](https://aclanthology.org/2024.acl-long.800/). The claim to evaluate here is the exact marking law and its near-full interaction order for this specific continuous flow, together with the independent arithmetic and state limits. No priority claim is made. The different [low-signal analysis](weak_signals.md) is about changing every scalar by a small amount.
