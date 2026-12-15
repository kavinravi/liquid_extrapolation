# Can a trained smooth cell track the right vertex indefinitely?

This is an exploratory, computer-assisted argument about specific fitted weights. It follows the [sampled trajectories](composition.md) and the [finite graph check](certification.md). The induction does not need a finite-valued recurrent state. It needs a finite collection of regions with sufficiently predictable images. A successful check concerns a real-valued equation with a specified error model. The verifier uses numerical upper bounds. It has no proof-assistant formalization and no certification of a particular hardware kernel.

## Claim and scope

Take a saved attention-free point CfC with width 64. Treat its fitted float32 tensors as exact real constants. Interpret the interval as $6/25$ and LayerNorm epsilon as $10^{-5}$. Give the model a single legal initial symbol followed by **any finite word** of the three legal actions, with no other symbols and a zero initial recurrent state. After every update, including initialization, allow an arbitrary additive perturbation of Euclidean norm at most $10^{-5}$ to the recurrent state. Use that perturbed state for the readout and next update. The intended certificate says that every output class equals the true vertex. This includes the case of zero perturbation. The claim is conditional on the floating-point assumptions for the checker below. The error radius concerns the hidden state. It does not cover arbitrary perturbations to weights, embeddings, readout, time, symbols or training.

One legal stream can be specified by an adversary. This is much stronger than observing a long run of independently sampled examples. It remains one finite-alphabet problem with two action sets, fixed weights and a fixed clock. A correct answer is the vertex under the group action, **not** the full group element. The guarantee says nothing about handling an unknown group, training reliably on another seed or fitting an ODE more accurately.

## Network being checked

For symbol $i$, let $z_i$ be its residual embedding after the pointwise MLP. Fold the normalized input side of the backbone into an offset $b_i$. With $W$ the recurrent columns, define

$$
u=b_i+Wh,\quad x=u\sigma(u),\quad v=Mx+d,\quad
p=\tanh v_1,\quad q=\tanh v_2,\quad g=\sigma(v_3),\qquad
f_i(h)=p+g(q-p).
$$

Products of vectors are componentwise. The first two blocks of $M,d$ are the two candidate heads. Fold the last two heads into one gate logit by multiplying the time slope by $6/25$ and adding the intercept. A fixed time makes these two linear projections redundant. There is no recurrence through the pointwise context. The last LayerNorm and affine head act on $f_i(h)+e+z_i$, where $e$ is the allowed update perturbation.

## From a finite calculation to an unbounded statement

A cover stores Euclidean balls with a **reference vertex** label. Labels never enter the network. The [search](../verification/cover.py) can propose centers using any heuristic. Its history is discarded for verification. The checker first tests every initial symbol, including the readout and containment of the disturbed initial state. It then begins at **every** ball. Each open branch is expanded on all three symbols. At each edge the integer oracle updates the vertex, the numerical procedure encloses all successors and the head must separate the new class from every competitor. If that enclosure fits inside a ball with the expected label the branch closes. Otherwise all three continuations must be checked. A limit or missing branch gives no proof. A nearest-neighbor index only suggests a containing ball. The code recomputes the distance and requires positive slack.

A finite checked tree rooted in one ball handles any sequence up to its first closed leaf. At that leaf the same argument restarts in the containing ball. Every such step consumes at least one action. Every finite prefix therefore has the correct output. The tree can end at different depths on different branches. This accommodates a locally expanding update followed by a contracting one. Neither a global Lipschitz constant below one nor equality of two continuous states is required.

The ordinary ball radius $R$ is 0.032 or 0.018 here. In the harder five-vertex seed 563 the search delayed adding ordinary balls for five steps. The first five special balls cover the five possible initial conditions. Their actual radii are $1.15\,10^{-5}$ up to binary64 rounding. The initial containment test uses the smaller $1.14\,10^{-5}$, and the first Taylor estimate uses the larger $1.2\,10^{-5}$. No later edge can close on one of those special balls. The verification checks all branches anew, without assuming that a particular prefix length is sufficient.

## Propagating an enclosure

For a positive semidefinite $P$ put $E(P)=\{P^{1/2}v:\|v\|_2\le1\}$. At each branch the state lies in $c+R E(P)$ and $r\ge R\sqrt{\|P\|_2}$ is a scalar outer radius. The matrix is scaled by **R throughout**. The changing $r$ is used in scalar bounds. Ordinary balls start with $P=I$. Write $\delta=h-c$.

At the center compute the raw-logit derivative $V=M\,\mathrm{diag}(\mathrm{SiLU}'(u))W$ and the full Jacobian

$$J=\mathrm{diag}(1-g)A+\mathrm{diag}(g)B+\mathrm{diag}(q-p)C,$$

where $A,B,C$ are the derivatives of $p,q,g$. Since $\mathrm{SiLU}''(u)=\sigma'(u)[2-u\tanh(u/2)]$, its absolute value is at most $1/2$. For a nonnegative bracket use $\sigma'\le1/4$. Otherwise use $\sigma'\le e^{-|u|}$ and $|u|e^{-|u|}\le1/e$. Thus each raw-logit change has a linear term bounded by $R\sqrt{V_j P V_j^T}$ and a remainder bounded by

$$Q_j=\tfrac14\|W^T\mathrm{diag}(|M_j|)W\|_2 r^2.$$

Let $D_j$ bound the sum of the two terms. For activation $\phi$, the remainder after the linear term in $\delta$ is at most $|\phi'(v_j)|Q_j + D_j^2\sup|\phi''|/2$ on $[v_j-D_j,v_j+D_j]$. The absolute second derivatives peak at $\operatorname{atanh}(1/\sqrt3)$ for tanh and twice that for sigmoid on the positive side. Use 0.77 and 0.097 as global upper bounds. Beyond 0.659 and 1.318, respectively, evaluate at the nearest possible distance to zero. This gives three nonnegative remainder vectors $e_p,e_q,e_g$.

The interpolated state's componentwise remainder is bounded by

$$
(1-g)e_p+g e_q+|q-p|e_g+
\big(L(C)+e_g\big)\big(L(A-B)+e_p+e_q\big),\qquad
L(U)_j=R\sqrt{U_j P U_j^T}.
$$

The product is necessary because the gate and candidates both change with the state. Take the Euclidean norm, add center and Jacobian arithmetic allowances and the separate disturbance radius. Call this total $R d_*$. The next perturbation belongs to the sum of $R E(JPJ^T)$ and a ball of radius $R d_*$. For any $\beta>0$, the scalar inequality $2ab\le\beta a^2+b^2/\beta$ applied to support functions bounds that sum by $R E(P')$, where

$$ P'=(1+\beta)JPJ^T + (1+1/\beta)d_*^2 I. $$

The implementation chooses a positive $\beta$ for tightness. Its choice cannot invalidate the bound. Positive diagonal allowances compensate for rounding. Enclosing state uncertainty by these ellipsoids allows directions that contract on successive steps to stay narrow even if the maximum singular vector changes.

## Readout test

Fold the head scale into the output rows and subtract each row's mean. For the correct row minus a competing row let the centered difference be $w$ and the folded bias difference $a$. Set $x=c+z_i$ and $s(x)=\sqrt{\mathrm{mean}((x-\bar x)^2)+10^{-5}}$. The logit gap has the sign of $w^T x+a s(x)$. The function $s$ is $1/8$-Lipschitz in Euclidean norm because mean subtraction is an orthogonal projection in 64 dimensions. Require the numerator at the center to exceed $(\|w\|_2+|a|/8)r$ and the arithmetic allowance. Divide its residual by an upper bound on $s$ to report a lower bound on the gap. Each edge checks its own residual symbol. Equal hidden states following different symbols need not have the same logits.

## Numerical accounting

The distinction between the checker's arithmetic allowance and the larger permitted disturbance matters. The latter is a property of the recurrence being verified. The checker adds its own error allowances **on top** of that amount. No estimate of training-time rounding enters this argument.

### Assumptions and fixed inputs

Use binary64 with round-to-nearest, gradual underflow, correctly rounded elementary arithmetic and square root, and classical dot products (including FMA and reassociation), without reduced precision or a fast approximate matrix algorithm. These are assumptions on the CPU verification environment. The code runs with one BLAS thread. Write $u=2^{-53}$, $\gamma_k=ku/(1-ku)$. Multiplying $k$ factors with individual relative errors in $[-u,u]$ gives an aggregate error at most $\gamma_k$ by the geometric series. A length-64 dot product therefore has absolute error at most $\gamma_{128}|a|^T|b|$ with $\gamma_{128}<1.43\,10^{-14}$. For matrix products the corresponding Frobenius error is at most $\gamma_{128}\|A\|_F\|B\|_F$ by submultiplicativity on absolute values. Even the 4,096-entry squared norm has $\gamma_{8192}<9.10\,10^{-13}$. Subnormal absolute errors below $10^{-307}$ per elementary operation are immaterial at the displayed guard sizes. All denominators are bounded away from zero, including the LayerNorm scale and the clipped ratio in the shape update.

The [fixed encoder](../verification/encoder.py) operates on integer intervals at scale $S=2^{80}$. Each input parameter must be exactly representable on that grid. Linear maps use sign-split interval sums, products use their four corners, and lower and upper divisions round outward. Bound the variance with squared centered intervals, include both $1/100000$ and its binary64 representation in the epsilon interval and use integer square roots. For the sigmoid evaluate $\exp(|x|/128)$ by a positive series through degree 22 for $|x|\le64$. The omitted sum is below $2(1/2)^{23}/23! < 1/S$. Apply seven outward squarings and an interval reciprocal. Above 64 the omitted tail of the saturated sigmoid is smaller than one grid unit. Each collapsed output interval has width below $10^{-14}$ and midpoint magnitude below 10. The absolute budget of $10^{-13}$ includes rounding to binary64. The exact encoder is recomputed directly from the archived fitted tensors during verification.

### Center error and derivatives

The [recurrent checker](../verification/real.py) avoids a dependency on the platform accuracy of exp and tanh. At the center it evaluates the sigmoid with a degree-12 exponential series on $[-40/128,40/128]$ and seven squarings. Clipping the sigmoid outside 40 costs at most $e^{-40}<5\,10^{-18}$. The initial exponential truncation is below $6\,10^{-17}$ by Taylor's theorem. Including rounded coefficients, the Horner error is at most $\gamma_{27} e^{0.3125}$, giving relative error below $6\,10^{-15}$ since the true exponential exceeds 0.73. Repeated squaring raises these factors to power 128 and introduces at most 127 more rounding factors. The relative error stays below $8.0\,10^{-13}$. Allow $10^{-12}$ absolute error after the reciprocal. Compute tanh as twice the sigmoid of twice the argument minus one.

The executable checks $|h|_\infty<1.01$, $|W_{jk}|<0.5$, $|M_{jk}|<1$, absolute row sums below 11.99 for the recurrent and head matrices, offsets below 10 and original parameters below 5 in magnitude. The gap to 12 absorbs the rounding of those row sums. Folding the slope and intercept contributes less than $10^{-14}$ in absolute error per gate coefficient. With these bounds, the following conservative componentwise budgets apply at the center.

| Quantity | Bound on absolute error | Calculation |
| --- | ---: | --- |
| Backbone preactivation | $10^{-12}$ | Encoder offset plus $\gamma_{130}(12\cdot1.01+10)$. Its magnitude is below 23. |
| SiLU and derivative | $4\,10^{-11}$ and $8\,10^{-11}$ | Sigmoid error below $1.25\,10^{-12}$ including its input. Use $x=u\sigma(u)$ and $\sigma(u)+x(1-\sigma(u))$. |
| Raw logits and $V$ entries | $10^{-9}$ each | For logits sum $12(4\,10^{-11})+64\cdot23\cdot10^{-14}+\gamma_{130}\cdot286+10^{-14}$. For the derivative use $12\cdot0.5(8\,10^{-11})$, the coefficient budget and a dot product. The absolute SiLU slope is below 1.5 by $|u|e^{-|u|}\le1/e$. |
| Candidates and gate | $2\,10^{-9}$ and $10^{-9}$ | Their Lipschitz constants are 1 and 0.25. Candidate slope errors are below $5\,10^{-9}$ and the gate slope error is below $2\,10^{-9}$. |
| $A,B,C$ entries | $5\,10^{-8}$ for the first two, $2\,10^{-8}$ for the last | Multiply by the raw slope bound $|V_{ij}|\le12\cdot1.5/2=9$ and include the $V$ error. |
| Interpolated output | $5\,10^{-9}$ | Sum a convex combination of the candidate errors, twice the gate error and elementary rounding. The error norm is below $4.1\,10^{-8}$. |
| $J$ entries | $2\,10^{-7}$ | Bound the candidate slope errors by $5\,10^{-8}$, the derivative of the gating mix by $18\,10^{-9}$, the change in the candidate difference times $C$ by $4\,10^{-9}\cdot 2.25$, and the remaining gate-slope error by $4\,10^{-8}$. Multiply the entry bound by 64 for an operator bound below $1.3\,10^{-5}$. |

The radius update reserves $10^{-7}+2\,10^{-5}r$ for center and Jacobian error plus scalar arithmetic, in addition to the separate $10^{-5}$ disturbance. The direct gate time in a float32 input can differ from $6/25$ by under $6\,10^{-9}$. At a true bounded state the raw time slope is below 286 by the same row-sum bound, so this difference alone changes the state norm by at most $8\cdot2\cdot0.25\cdot286\cdot6\,10^{-9}<7\,10^{-6}$. That would use part of the disturbance budget. It gives no bound for the other operations of a float32 implementation.

### Norms and the outward direction

- For a matrix $L$ use $\|L\|_2\le\sqrt{\|LL^T\|_F}$. The dot error inside the square root is at most $\gamma_{128}\|L\|_F^2$. The square root of that amount is below $1.2\,10^{-7}\|L\|_F$. Include the smaller relative errors of the norm reductions. The code adds $10^{-6}\|L\|_F+10^{-12}$. In the SiLU form $W^T\mathrm{diag}(|M_j|)W$ each entry is a sum of absolute magnitudes at most 3, and includes at most $64\cdot 0.25\cdot10^{-14}$ error from $M$. Multiplying the entry error by 64 still costs under $10^{-9}$ in norm. Allow $10^{-8}$.
- For a linear form $a$, the evaluation of $aPa^T$ has error at most $\gamma_{260}\|P\|_F\|a\|_2^2$. The checker requires $\|P\|_F<500$, $\|V\|_F<50$ and $\|J\|_F<10$. Candidate slopes have magnitude at most one and gate slopes at most a quarter. A row of $A-B$ can have norm at most $\sqrt2\cdot50$ by Cauchy–Schwarz on the two disjoint rows of $V$. Hence the quadratic-form error is below $7.3\,10^{-8}$. Add $10^{-7}$ before taking the square root, including room for rounding that square root and scaling it. The additional $10^{-6}r$ for $V$ and $2\,10^{-5}r$ for the gate and candidate differences exceed the derivative row errors.
- The closest-logit endpoint is moved toward zero by $10^{-8}$ before bounding curvature, covering the $10^{-9}$ raw-logit error. Add $10^{-7}$ to the derivative, mix, gap and curvature factors, more than their componentwise errors. All scalar accumulations of nonnegative remainder terms use $r\le0.25$, $R\le0.1$. Each SiLU form has trace at most $64\cdot3=192$, so its raw quadratic term is at most 3.01. The maximum raw change is below 16. Candidate remainders are below 103, the gate remainder below 16, and the product term below $29\cdot224$. The resulting eight-times-maximum norm estimate is below $6\,10^4$. Even $\gamma_{512}$ times that value is below $4\,10^{-9}$, inside the unused center allowance. This covers the final scalar operations, including division by $R$ for the normalized disturbance. The explicit upward pads in each quadratic form cover cancellation.
- The two products forming $JPJ^T$ have Frobenius error at most $\gamma_{260}\cdot500\cdot10^2<1.45\,10^{-9}$. Symmetrization adds less than $10^{-10}$. The checker adds $10^{-8}I$. In forming the next shape it bounds $1+\beta\le11$ and the diagonal contribution below $10^4$. The unrounded product norm is at most $500\cdot10^2$. Even $10u(11\cdot50000+8\cdot10000)$ is below $10^{-9}$, so a second $10^{-8}I$ covers rounding of the sum, scaling and reciprocal. The scalar outer-radius calculation allows $3\,10^{-8}$ in squared normalized radius and a further $10^{-10}$ after taking the square root and rescaling. A separate [recheck](../verification/recheck.py) tests symmetry, positive eigenvalues and containment of the computed ellipsoids inside those scalar radii at every edge. These numerical checks supplement the analytic allowances.
- At the head the folded linear coefficients and shifts have magnitude below 5. The raw parameter bound of 5 puts the sum of absolute products in a bias dot below 1,600. Its error is below $3\,10^{-11}$. Weight centering errors are below $10^{-12}$ per entry. For $|x_j|<3.02$, the 64-term numerator has absolute product sum below 2,000. The LayerNorm denominator uses at least $\sqrt{10^{-5}}$ and its error is below $10^{-9}$ using the projection's Lipschitz bound and the dot-product budget. The $10^{-7}$ numerator pad dominates the resulting errors. Recomputed center-to-center distances use coordinates of magnitude below 1.01 and a $10^{-9}$ containment pad. Each can be tested in a different summation order without relying on bitwise cancellation.

These estimates are intentionally conservative. They assume the specified arithmetic model and correct execution of the provided code. The decisive test is containment plus positive output margin on every branch. The agreement of PyTorch with the calculated center images is a cross-check, not the proof of enclosure.

## Evidence and comparison with prior work

The [replay record](../results/study/continuous.json) covers all 16 original point CfCs, with 20,354 labeled balls and 484,113 checked initial and action edges. The smallest reported logit gap bound was 7.79, and the smallest containment slack after the guard was $5.23\,10^{-7}$. One branch needed 25 levels before returning to a ball. These levels are a property of the checker, not a maximum supported word length. The additional check of all center updates using PyTorch double precision differed by at most $1.48\,10^{-14}$ in any coordinate. [Exact words](../results/study/witnesses.json) give counterexamples to the corresponding empirical all-word claims for every fitted ordinary GRU, in both tested floating-point formats. They do not prove an impossibility for the GRU architecture.

The finite-cover induction has direct precedent. [Brandoit et al., 2026 preprint, Theorems 3.1–3.2](https://arxiv.org/html/2609.32447) characterize reliable state tracking with labeled regions and bounded per-update disturbances. Their NFSM uses discrete restoration and permits checking a learned transition table. Our question is whether an ordinary trained smooth update without that restoration admits a numerical certificate. Here the output also uses the current residual symbol, so margins are checked on incoming edges. [Bugaud's CTB workshop paper](https://openreview.net/pdf?id=shPakbYAoQ) considers confinement in an accepting region of a tanh RNN on absorbing tasks. The present tasks must leave and revisit multiple classes. [Jacoby, Barrett and Katz](https://theory.stanford.edu/~barrett/pubs/JBK20.pdf) study inductive invariants in RNN verification. [Weiss, Goldberg and Yahav](https://proceedings.mlr.press/v80/weiss18a.html) extract automata from trained networks. Neither the use of invariants nor the idea of representing an automaton in a neural network is a novelty claim here.

A candidate contribution is the practical combination of label-indexed covers, a small number of local transition steps with Taylor enclosures, and explicit perturbation accounting on smooth weights learned from short examples. It remains important to test simpler updates, different state counts and models containing attention. Neither the construction nor its successful application singles out continuous time at a constant interval.
