# Which training orders predict every future switch?

15 December 2026. Research draft. The [orthogonal predictor](unitary_pilot.md) suggests an information question. Suppose every action is already linear in a **known** feature representation. Each training sequence has one final scalar, all its commands last a positive time, and different sequences use different starts. When can training on a few fixed orders determine predictions on every command sequence? How badly can small training errors grow?

## The result in brief

There are $q\ge2$ commands and $d\ge2$ real coordinates. Write $L=d-1$ for orthogonal flows and $L=d$ for general linear contractions. A word is **reduced** if neighboring letters differ. A subsequence may skip any letters but must preserve order. A successful collection of training orders must contain **every reduced word of length $L$ as a subsequence of at least one order**.

| Assumption on every update | Necessary and sufficient coverage length $L$ | Shortest single training order | Worst RMS amplification through elapsed time $H\ge1$ |
| --- | ---: | ---: | ---: |
| Orthogonal | $d-1$ | $1+(q-1)(d-1)$ | $\asymp H^{d-1}$ |
| Contractive | $d$ | $1+(q-1)d$ | $\asymp H^d$ |

For two commands and four coordinates, the single order **ABAB** suffices for all orthogonal systems and can fail for contractions. **ABABA** suffices for both. Arbitrarily many held-command measurements can fail already for three-dimensional rotations. The number of physical switches at test is unrestricted, including arbitrarily rapid alternation within the elapsed horizon. The constants depend on the dimension, rate bound, alphabet and training design. They may be large. The result is a fixed-dimension worst-case guarantee.

The separation persists if the larger class adds just **one unknown dissipative direction to one command**, allowing all rotations as well. The proof concerns linear updates at fixed rates for each command. No claim about arbitrary nonlinear liquid cells follows.

## Observation model

Fix a known feature column $\phi(x)\in\mathbb R^d$ on the distribution of fresh starts with $\mathbb E\phi\phi^\top=I$. Whiten any known positive definite second moment first. A start could be an isotropic vector itself, or a point with known orthonormal Fourier features. One unknown sensor column $g$ has norm at most one. For each command $a$ there is a fixed unknown real matrix $A_a$ of operator norm at most $M>0$. The orthogonal class imposes $A_a+A_a^\top=0$. The contractive class imposes $A_a+A_a^\top\preceq0$. Both give $\|e^{tA_a}\|\le1$ at all positive times, by differentiating squared norm. The contractive class includes the orthogonal class.

For a word $w=a_1\ldots a_k$ in chronological order and nonnegative durations $t$, the conditional mean at the end is
$$
 f(w,t,x)=\phi(x)^\top v(w,t),\qquad
 v(w,t)=e^{t_1 A_{a_1}}\cdots e^{t_k A_{a_k}}g .
$$
The model executes a row vector forward. In the proof we propagate the **sensor column** backwards. RMS over starts is exactly Euclidean distance between the corresponding columns. No training observation reveals that whole column.

The training law places fixed positive masses on a finite nonempty set of nonempty orders. On each order, independently of $x$, sample each duration independently and uniformly in a fixed interval of nonzero width bounded away from zero and infinity. Intervals can depend on the order and position. A joint density bounded below on such a box and bounded training durations suffice as well. Write $\delta$ for RMS discrepancy of two models on that law, including the starts. Put
$$
 \Delta_H=\sup_{w,t:\ \sum_i t_i\le H}\|v(w,t)-\widetilde v(w,t)\| .
$$
The supremum includes all finite words. An empty word represents the common zero-time limit.

**Theorem.** For a training collection satisfying the coverage criterion,
$$
 \Delta_H\ \le\ \min(2,C H^L\delta)
 \qquad (H\ge1).
 \tag{1}
$$
For each $\epsilon>0$ the supremum of $\Delta_H$ over model pairs with $\delta\le\epsilon$ is at least $c\min(1,H^L\epsilon)$. If coverage fails, this supremum is bounded below by a positive constant even at $\epsilon=0$. Thus the criterion is exact for identification on the class. It does not assert that each particular plant needs every pattern.

With $N$ independent noisy examples and bounded features, the minimax worst-query RMS prediction error under coverage is
$$
 \asymp \min(1,H^L/\sqrt N).                                    \tag{2}
$$
The upper bound uses independent conditionally centered errors with a uniform second-moment bound. The lower bound uses fixed positive variance Gaussian errors. The supremum over test schedules can be taken **outside** the sample expectation in the lower bound. The upper result even controls the expected square of the supremum in (1). Without coverage the worst-case risk stays bounded away from zero. This is a sample bound, with no efficient optimization claim.

## Why coverage gives quantitative control of derivatives

Denote a generator product by $A_w=A_{a_1}\cdots A_{a_k}$, including the identity for the empty word. We first show
$$
 \max_{|w|\le L}\|A_wg-\widetilde A_w\widetilde g\|\le C_0\delta. \tag{3}
$$
Reduce $w$ by merging identical consecutive letters. Extend the reduced sequence to length $L$ if necessary by appending letters different from the last. Embed it in a training order. Set all times to zero and take derivatives in the selected positions, of order equal to the corresponding run lengths in $w$. This extracts the desired product. It remains to bound those derivatives from observations strictly away from zero.

Fix every time but one and any coordinate. The difference of the two analytic responses solves a monic constant-coefficient ODE of order $2d$, with polynomial the product of the two characteristic polynomials for that command, by Cayley–Hamilton. Its other coefficients belong to a fixed compact box depending on $d,M$. Represent the solution by the column of derivatives of orders zero through $2d-1$ and the companion matrix $B$. For any observation interval $I$ in the design, the matrix
$$
 \int_I e^{rB^\top} e_1e_1^\top e^{rB}\,dr
$$
is positive definite. A zero integral would give an analytic solution zero on $I$, hence every initial derivative zero. The minimum eigenvalue has a positive lower bound by compactness. Every derivative required at zero is therefore bounded by a constant times the $L^2(I)$ norm. The same argument bounds first derivatives in $L^2(I)$ and any fixed derivative on a fixed compact time interval. It is uniform when eigenvalues collide or modes disappear. Apply it one variable at a time, integrating in the others. The polynomial for a remaining variable is unchanged after differentiating the first ones. Positive training masses give (3). This step would be invalid if all times in one order were constrained to be equal.

For each command write $E_a=A_a-\widetilde A_a$. Subtracting two consecutive products in (3) gives
$$
 \|E_a A_wg\|\le(1+M) C_0\delta,\qquad |w|\le L-1.              \tag{4}
$$

## Propagation without an inverse condition number

A direct inverse of a reachability matrix may be arbitrarily unstable. Instead construct an orthonormal list $b_i$ with **scales** $s_i>0$. Use normalized generators $C_a=A_a/m$, $m=\max(1,M)$. Start with $b_1=g/\|g\|$, $s_1=\|g\|$. If $g=0$, (3) and contractivity already suffice. With $P_i$ projection onto the first $i$ vectors, set
$$
 s_{i+1}=\max_{j\le i,a}s_j\|(I-P_i)C_a b_j\|.
$$
If this maximum is zero, stop. Otherwise take $b_{i+1}$ to be the corresponding unit residual. The list has length $r\le d$, spans a common invariant space and has nonincreasing scales. Old residuals cannot grow under further projection, and the new candidate from column $i$ is at most $s_i$.

Each $s_i b_i$ is a combination of $C_wg$ through length $i-1$ with sum of absolute coefficients bounded only in terms of $d$. To check the induction, start with $C_a s_j b_j$ and subtract its projections on the preceding $b_k$. For $k\le j$ the coefficient in units of $s_k$ has magnitude at most $s_j/s_k\le1$. For $k>j$ use the bound on the residual when $b_k$ was chosen. Thus the sum of absolute coefficients needed at the next step is at most $1+i$ times the largest previous sum. In particular
$$
 \|E_a b_i\|\le C_1\delta/s_i\qquad (i\le\min(L,r)).          \tag{5}
$$

Let $z(u)$ be the true sensor after propagating backwards through any piecewise constant control for elapsed time $u$. In the invariant space, set $T_i(u)=\|(I-P_{i-1})z(u)\|$ with $P_0=0$. We claim
$$
 T_i(u)\le C_i s_i(1+u)^{i-1}.                              \tag{6}
$$
For $i=1$ this is contractivity. For $i>1$ the compression of each generator to this tail is dissipative, so its homogeneous propagator has norm at most one. The remaining forcing comes from the first $i-1$ columns. The construction gives $\|(I-P_{i-1})A_a b_j\|\le m s_i/s_j$ for $j<i$. Starting with zero tail, variation of constants therefore gives
$$
 T_i(u)\le m s_i\int_0^u \sum_{j<i} T_j(v)/s_j\,dv .
$$
This proves (6) by induction with constants independent of all scales and switch counts.

For contractions, (5) controls every column used by the trajectory. Combining (5) with (6) bounds $\|E_a z(u)\|$ by $C\delta(1+u)^{d-1}$. For orthogonal flows the desired exponent here is only $d-2$. It already holds if $r<d$. Otherwise the missing column in (5) is the last. By skew symmetry its diagonal is zero and
$$
 \|E_a b_d\|^2=\sum_{i<d}|\langle E_a b_i,b_d\rangle|^2
             \le C\delta^2/s_{d-1}^2.
$$
Use $T_{d-1}$ for the entire last pair. This proves $\|E_a z(u)\|\le C\delta(1+u)^{L-1}$ in both classes. Propagate the discrepancy using the second model's contractive evolution. Its initial size is at most $C_0\delta$ by (3) and the integrated forcing is at most $C\delta H^L$. This proves (1).

## The missing order and the horizon power

Here is one construction for both lower bounds. Given a reduced chronological order $w$ of length $L$, read its letters **in reverse** as $a_1,\dots,a_L$. Set $g=e_1$. For $i=1,\ldots,d-1$ put a rotation coupling $i$ to $i+1$ into generator $A_{a_i}$, sending $e_i$ towards $e_{i+1}$. In the contraction case additionally put a negative diagonal at coordinate $d$ in command $a_d$. Terms within each single command act on disjoint coordinates since successive letters differ. The last term, a rotation in one case and damping in the other, is present in one model and absent in its partner.

Before the models can disagree a path through the coordinates must cross the first $d-2$ edges in order and use the last rotation. For a damping discrepancy it must cross all $d-1$ edges and then encounter $a_d$. One exponential of a single command can cross only one edge. Thus the response is identical at every duration on every training order omitting $w$ as a subsequence. With all nonzero rates equal to a small fixed $\lambda\le M$ and time $1/L$ on each segment of $w$, the difference on the final coordinate is
$$
 \sin(\lambda/L)^{d-1}\quad\text{or}\quad
 \sin(\lambda/L)^{d-1}(1-e^{-\lambda/L})
$$
in magnitude. This proves necessity. Zero damping in the second model is allowed. The rates can be arbitrarily small but fixed.

To prove sharpness under coverage, choose any reduced $w$ of length $L$. Replace the rates by $\lambda/H$ and make the last one $\alpha\lambda/H$ versus zero, $0\le\alpha\le1$. Every product of fewer than $L$ generators applied to $g$ agrees. At total training duration bounded by $T$, expand all exponentials and telescope each product of degree $k\ge L$. Its matrix discrepancy is at most $k\alpha(\lambda/H)^k$. Summing over the multinomial coefficients gives a uniform training discrepancy at most
$$
 \alpha\sum_{k\ge L}k(\lambda T/H)^k/k!\le C_T\alpha H^{-L}.
$$
At the test word with durations $H/L$, the final-coordinate difference is at least $c\alpha$ by the same rotation or damping calculation with the final factor changed. Taking $\alpha=\min(1,\epsilon H^L/C_T)$ proves sharpness. The worst plants here depend on the horizon. Long-horizon failure is possible even if the training duration bound and number of changes are fixed and every update has norm at most one.

## How many tokens in one training order?

A periodic list $1,\ldots,q,1,\ldots$ of length $q+(L-1)(q-1)$ suffices. Embed the first letter by its first appearance. Every subsequent different letter comes within $q-1$ positions. Conversely, choose the latest first appearance among all $q$ letters. Now choose the latest next appearance among the $q-1$ letters different from the chosen one. Continue for $L$ letters. If any required letter is absent, coverage already fails. Greedy first-possible embedding of the resulting reduced word ends no earlier than $q+(L-1)(q-1)$, and no other embedding ends sooner. This proves the asserted minimum. A collection of orders can trade their count against the length of each one.

## From observations to the rate

Under uniform independent durations, take a fixed rectangular partition in every training box. Let $P$ be projection onto the cell averages, separately by training order. For a difference $F=v-\tilde v$ the same ODE argument gives $\|\partial_i F\|_2\le C\|F\|_2$ on each box. The usual cell Poincaré inequality therefore gives $\|F-PF\|_2\le\tfrac12\|F\|_2$ with a **fixed** sufficiently fine partition, uniformly over all pairs. Equivalently, the inequality follows by successively averaging in each coordinate and integrating the one-variable derivative bound. For nonuniform designs with a known density lower bound on boxes, keep the box experiments by thinning to a uniform subdesign with known positive probability, using the known design density.

Estimate the finite table of cell means of $v$ by averaging $\phi(x)Y$ times the cell indicator divided by its probability. These are unbiased by the second moment identity. Their total expected squared error in the cell-weighted norm is $O(1/N)$ by bounded second moments and fixed positive probabilities. Choose an admissible model with distance of its projected table to this estimate within $N^{-1/2}$ of the infimum. A countable dense parameter subset suffices. The triangle inequality and projection bound give expected squared training discrepancy $O(1/N)$. Apply (1) to this single model. No test schedule is needed for fitting.

For the matching lower bound the pair above with $\alpha=c'\min(1,H^L/\sqrt N)$ has Gaussian divergence at most a small constant since it equals $N\delta^2/(2\sigma^2)$. The test word was fixed independently of the data. Applying the two-point testing bound to the two possible functions of a fresh start gives (2), even for estimators outside the model class. With failed coverage use the pair of identical training laws. The lower construction uses a common **known** sensor, so learning the sensor is incidental to this obstruction.

## Limits

This is a statement about all admissible linear flows on a known start representation. Low-dimensional starts with unknown encoding, nonlinear state-dependent updates, one initial state repeated without resets, shared durations, discrete time grids with aliases and finite-precision observations can change the answer. Good population coverage gives no guarantee of successful gradient training. In particular a fixed dimension in (2) can hide a severe dependence of the constants on how many independent durations must be varied.

## Related problems

* [Petreczky on realization of switched systems](https://www.numdam.org/item/COCV_2011__17_2_410_0.pdf) uses formal power series and includes constrained switching. [Baştuğ et al.](https://arxiv.org/pdf/1409.1444) study model reduction that preserves behavior on selected discrete switching sequences. The generator words used here are related to their reachability and Markov-parameter language. Our question starts from agreement on a prescribed set of training experiments and asks for quantitative control on **all** future schedules.
* A shortest witness of nonzero output for a weighted automaton can be bounded using growth of a linear span, as in [Kiefer et al.](https://people.mpi-sws.org/~joel/publications/equivprobaut12.pdf#page=5). The corresponding combinatorics of containing all words of a given length as subsequences has a substantial literature, for example [Adamson et al.](https://drops.dagstuhl.de/storage/00lipics/lipics-vol283-isaac2023/LIPIcs.ISAAC.2023.4/LIPIcs.ISAAC.2023.4.pdf#page=1). Here the moments are vectors in **known** coordinates, repeated neighbors can be supplied by a single segment, and skew symmetry removes one necessary step. We make no priority claim for spanning tests or the greedy string argument.
* [Rácz et al.](https://arxiv.org/pdf/2503.13766) study finite-sample identification from a single trajectory. Here the experiments reset independently, give one scalar and allow variation in continuous dwell times. [Zhang's preprint](https://arxiv.org/pdf/2607.10501) treats extrapolation for sparse Fourier sums without frequency separation. A single orthogonal command gives such sums. Arbitrary switching can introduce products of many different rotations. The tail argument above controls all products using total time.

## Reproducible examples

The [numerical check](../scripts/switch_orders.py) uses $d=4$, commands A, B, C and three nine-letter orders. The orders have the same start and end, three uses of each command and **the same multiplicities of every ordered adjacent pair**.

| Training order | All reduced words through | Missing length three | Missing length four |
| --- | ---: | --- | --- |
| ABACBCBAC | 2 | CAB | ACAB, BCAB, CABA, CABC, CACA, CACB, CBAB |
| ABACBACBC | 3 | none | CABA, CACA, CBCA |
| ABCBACBAC | 4 | none | none |

![Controlled order comparison and power law training signal](../results/sweeps/switch_visibility.png)

For every reduced triple use the rotation chain with one last edge absent in its partner. For each reduced quadruple use the chain with and without the final damping. At $H=1$ and unit rates, all and only the omitted patterns give exactly zero computed discrepancy on the corresponding order. Continue CAB and CABA to $H=2^{16}$, setting all rates to $1/H$. Durations are uniform on $[.15,1]$ independently in training. In the third design at the longest horizon, RMS training differences are $8.68\times10^{-16}$ and $8.28\times10^{-21}$. Multiplication by $H^3,H^4$ gives .24434 and .15275. RMS test differences at $H/L$ on each segment remain .03552 and .003350. The systems move more slowly at each stage of this calculation.

To avoid subtracting squared norms of order one, propagate the joint second moment of the first column and the **difference** of columns backwards. Integrate each segment independently by 16-node Gaussian quadrature. Check against a direct tensor product on a smaller rule and repeat selected comparisons at 24 nodes. The [204 rows](../results/sweeps/switch_orders.csv) are numerical illustrations. The stated asymptotics follow from the proof.

[Finite scalar experiments](switch_resets.md) · [A constructive fit using weak equations](switch_fit.md) · [Instance-specific error](switch_instance.md) · [Fixed start](switch_scalar.md) · [Restricted reset directions](switch_partial.md)

When experiments can be chosen sequentially, the [adaptive estimator](switch_active.md) needs exactly one scalar per free parameter in the worst case. The [length and round bounds](switch_adaptation.md) show when a fixed design of comparable depth can require exponentially more measurements.
