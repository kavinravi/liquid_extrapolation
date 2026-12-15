# What must a linear probabilistic memory learn?

14 December 2026 UTC. The [exact rank obstruction](erasure_rank.md) on the erasing system uses a command that merges states. For the three permutation systems a positive linear recurrence of the original width can be correct forever. Why did **every** trained instance of it fail? Here is a different obstruction that applies even when arbitrary distributions encode the markers. It gives a finite test, a width bound and a necessary constraint on the interaction of the learned transitions. A model satisfying the constraint can still fail.

## The experiment

Consider a deterministic machine with $n$ states, $n$ even. Each state is a legal initial marker. Commands act by permutations and one command is the identity, called wait. Exactly half the states have color one. Suppose every balanced subset $A$ of the markers has a **suffix** $w_A$ of at most $L$ commands for which precisely the markers in $A$ lead to color one. The suffix is allowed to be empty. This property is [checked](../scripts/stationary.py) by repeatedly taking inverse images of the one-color set. On echo8, echo12 and echo16 it gives 70, 924 and 12,870 subsets, with $L=7,12,17$ respectively. The erasure system falls outside these assumptions.

A model encodes markers with the rows of any stochastic matrix $X$ of shape $n\times m$, applies a learned row stochastic $m\times m$ matrix $P_a$ per command, and outputs the sign of $X P_w d$, component by component. Positive means color one. Include a bias by adding a multiple of the all-ones column to $d$. Require strictly correct signs. This includes averaging either logits or two-class probabilities across states and any fixed sharpening of individual rows. The learned wait matrix $B$ is strictly positive. Its unique stationary distribution $\pi$ follows from the contraction argument in the [rank proof](erasure_rank.md).

Write $D_k=\max_{ij}\frac12\sum_\ell |(B^k)_{i\ell}-(B^k)_{j\ell}|$, the maximum total variation distance between rows. The range of $B^k v$ is at most $D_k\operatorname{osc}(v)$, where $\operatorname{osc}(v)=\max v-\min v$. Subtract a constant from $v$ before applying a row difference. The bound is attained by the indicator of a suitable set. Hence $D_{k+r}\le D_kD_r$ and $D_k\le D_1^k$ with $D_1<1$. The range cannot increase under any row stochastic matrix. Define $M=\operatorname{osc}(d)$.

## Result

Suppose the model gets every $w_A$ right with minimum absolute margin $\gamma>0$ across all markers. Suppose also that for every such suffix it gets the following two extended tests right.

* Wait $k$ times and apply $w_A$.
* Wait $k$ times, apply one arbitrary command $a$, then apply $w_A$.

If $m<n$ then $\gamma\le M D_k$. If $m=n$ then
$$
\gamma\,\|\pi P_a-\pi\|_1\ \le\ 4M D_k
\qquad\text{for every }a .
$$
These conclusions need no uniform margin on the extended tests. In particular, exact correctness on all finite words requires **at least $n$ coordinates**. At width $n$ the learned transitions must have a **common stationary distribution**, and $\pi d=0$. Both properties are necessary even with a separately trained stochastic encoder for each marker.

At width $n$ these tests need only one chosen suffix per command with nonzero stationary discrepancy. The suffix depends on the weights and the machine, and can be selected before computing its scores. The result uses the margin on that selected suffix. A zero or wrong short margin already disproves strict correctness. The total token count of each test, including the marker, is at most $k+L+2$.

### Proof

Every linear subspace of $\mathbb R^n$ of dimension at least two contains a nonzero vector $c$ with at most $n/2$ positive entries and at most $n/2$ negative entries. Otherwise the unit sphere in the subspace is the union of two disjoint nonempty relatively open sets according to which sign occurs more than half the time. That contradicts connectedness. Complete the positive set of such a $c$ to a balanced $A$ using zeros. For $v=P_{w_A}d$ we have
$$
c^\top X v \ge \gamma\|c\|_1 .
$$
For this same suffix the rows of $X B^k v$ include both signs. The entries of $B^k v$ therefore straddle zero. The stationary mean $\pi v=\pi B^k v$ is in their interval, so $|\pi v|\le MD_k$. Also $|u v|\le MD_k$ for $u=\pi P_a$ by applying the same argument to $P_a v$. The new command permutes the true labels, so they still include both signs.

If $m<n$, the subspace of $c$ with $c^\top X$ in the span of $\pi$ has dimension at least $n-m+1\ge2$. Take the vector and matching suffix as above. With $c^\top X=b\pi$, row stochasticity gives $|b|\le\|c\|_1$. This proves the first inequality.

If $m=n$ and $u\ne\pi$, use the span of $\pi,u$ instead. Its inverse image again has dimension at least two. Write $c^\top X=b\pi+e u$. The left side of the preceding margin inequality is at most $(|b|+|e|)MD_k$. Also
$$
(|b|+|e|)\|u-\pi\|_1\le 4\|b\pi+e u\|_1\le4\|c\|_1.
$$
Indeed, $e(u-\pi)=(b\pi+eu)-(b+e)\pi$, with $|b+e|\le\|b\pi+eu\|_1$. Use the analogous inequality with $b$ and add. This gives the claim. The empty suffix and arbitrarily many waits imply $\pi d=0$ directly.

When $X=I$, an explicit split takes the largest $n/2$ ratios $u_i/\pi_i$. Choose a median $\theta$ between the two middle ratios. Then $c^\top=u-\theta\pi$ works. Ties at the median can be broken in any order. Thus a mismatch between the stationary law of waits and that induced by a single other action points to a specific short suffix to try after many waits.

### The logarithmic dependence is real

Let $Q_a$ be the true permutation matrices, $\pi$ uniform, $0<r<1$ and $P_a=rQ_a+(1-r)\mathbf 1\pi$. Use one-hot starts and $d_i=\pm 1$ according to color. Every finite score has the correct sign and magnitude $r^{|w|}$. This proves sufficiency of $n$ for the stated class of tasks. It also exhibits decaying margins.

Perturb one non-wait transition by $\epsilon\mathbf1(e_i-e_j)^\top$ with $i$ positive and $j$ negative, writing $e_i$ as a column. Keep $0<\epsilon<(1-r)/n$. The learned wait law stays uniform, $D_k=r^k$ and the changed transition moves $\pi$ by $2\epsilon$ in $L^1$. Every score on a word of length $\ell$ changes by at most $2\epsilon(1-r^\ell)/(1-r)$ since each injected zero-mass row contracts by $r$ at each later step. So **all** words with $r^\ell>2\epsilon/(1-r)$ remain strictly correct. On the other hand $k$ waits followed by just the perturbed action add exactly $2\epsilon$ to every unperturbed score. A true negative fails once $r^{k+1}<2\epsilon$. At fixed $n,r$ the worst-case length scale for detecting such small discrepancies is logarithmic in $1/\epsilon$.

A common invariant distribution by itself does not check the rule. Taking all transitions equal to the same noisy identity preserves the uniform law and immediately fails on a color-changing command. Exact permutations evade the contraction hypothesis. A state vote is nonlinear and avoids the single shared matrix on the suffix.

## Scope and related work

The classical [probabilistic automata setting of Rabin](https://www.sciencedirect.com/science/article/pii/S0019995863902900) uses a cut point for acceptance. [Golovkins and Kravtsev](https://arxiv.org/pdf/cs/0209018#page=2) study doubly stochastic automata under bounded error. Here the common invariant law can be nonuniform and is a conclusion at minimum width. Only strict signs are required. The task supplies a family of legal initial states and a finite collection of reachable balanced labelings. This proof makes no priority claim.

## Numerical diagnostic fixed after the failure search

Use all four positive linear rules (original and probability-mixture observations, with or without two votes confined to the rows) on all three echo systems in the new panel. This gives 384 fits. Each already has a certified failure from a separate search. The question here is whether the stationary-law argument itself can diagnose them. Include every fit, regardless of ID. For each of the two non-wait commands separately, choose one balanced suffix by the ratio rule and breadth-first search in command order. Use the same shortest path to each balanced set for every fit.

Use outward-rounded intervals from the [vote checker](../scripts/vote_check.py) on the real weights. Square the wait matrix repeatedly. The stationary distribution lies in the convex hull of the rows of every power. Bound every coordinate by the minimum lower and maximum upper endpoint across rows. Require separation of the two middle ratios by exact cross products. First check the chosen suffix and that command followed by the suffix with zero waits. Then try one, two, four and successive powers of two waits up to the first power satisfying the bound with an upper estimate of $D_k$ and lower estimates of the short margin and stationary discrepancy. Keep the first strictly wrong marker on this grid with its full description and lower margin. Check the theorem at the predicted power even if an earlier failure is found. An already incorrect suffix needs no bound. These lengths need not be minimal. This is a check on inspected systems and fitted models.
