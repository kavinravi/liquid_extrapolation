# Recovering the last rotation column with an unknown metric

15 December 2026. Proof draft. [Word coverage](switch_orders.md) · [Unknown initial features](switch_encoder.md) · [Smooth features](switch_smooth.md)

The length of a training order counts changes of command. The order of a derivative can be higher. This distinction matters when two descriptions of a rotation use different metrics. The following argument gives one more derivative of control from the shorter coverage condition. It is a uniform inequality, including systems arbitrarily close to losing a state direction.

## Claim

Let $A_a,\tilde A_a$ be two tuples of real skew matrices of size $d\ge2$, with bounded norms, and let $g,\tilde g$ be bounded sensor columns. Suppose the invertible map $T$ and its inverse have bounded norm. For a word $w$ write $A_w$ for the ordered matrix product and $\ell(w)$ for the length after merging equal consecutive letters. Include the empty word. Suppose that
$$
 \| \tilde A_w\tilde g - T A_w g\|\le\epsilon
 \quad\text{for }|w|\le d,\quad\ell(w)\le d-1.                       \tag{1}
$$
Then the same bound with a **fixed multiplier** $C$ holds for *every* word of length at most $d$. Constants may depend on the dimension, alphabet and stated bounds. In particular the [positive-duration derivative bound](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) on orders covering the reduced words of length $d-1$ suffices. We do not need to differentiate an unobserved schedule.

The extra step has a price. The resulting propagation bound is $O(H^d\epsilon)$ when $T$ need only be well conditioned. Getting $H^{d-1}$ by skew symmetry requires knowing a common metric or an appropriately weighted estimate of it.

## 1. Where a discrepancy could remain

Rescale by a fixed constant so both tuples have norms at most one. Form the [scaled list](switch_orders.md#propagation-without-an-inverse-condition-number) for $A,g$. Work in its orthonormal basis and write $e_i$ for its axes. Use decreasing positive scales $s_i$ so $s_1e_1=g$. Each $s_i e_i$ is a combination of generator products on $g$ of length at most $i-1$, with uniformly bounded coefficients. For $l>i$,
$$
 |(A_a)_{li}|\le s_l/s_i .
$$
Write $E_a=\tilde A_a T-T A_a$. Subtract consecutive products in (1). Then
$$
 \|E_a e_i\|\lesssim\epsilon/s_i\qquad(i\le d-1).                      \tag{2}
$$
All coordinates of $A_wg$ are $O(s_i)$ for fixed $|w|$, by the entry bound and decreasing scales. Thus a list shorter than $d$ proves the claim at once, including the trivial case $g=0$. For a full list it suffices to prove
$$
 s_d\max_a\|E_a e_d\|\lesssim\epsilon .                                \tag{3}
$$

Suppose (3) fails along a sequence with ratio tending to infinity. One can always take $\epsilon>0$, even for exact equality. Pass to subsequences as needed. Write $S=\operatorname{diag}(s_i)$. The entries of $C_a=S^{-1}A_a S$ have modulus at most one. Let $C_a^*$ denote a simultaneous limit. The star here denotes a limit only.

## 2. The only possible limiting chain

For all words $|w|\le d-1$ with $\ell(w)\le d-2$, (1) gives $\|E_a A_wg\|\lesssim\epsilon$ for every $a$. By (2), $A_wg=SC_w e_1$ and the failure of (3), the last component of $C_w^*e_1$ must vanish.

For clarity, form $F_i$ as the span of the columns $C_w^*e_1$ for **ordinary** length $|w|\le i$. The bounded representations in Section 1 show $e_1,\ldots,e_{i+1}\in F_i$ for $0\le i<d$. The space $F_{d-2}$ misses $e_d$, whereas $F_{d-1}$ contains it. Equality $F_i=F_{i+1}$ would make $F_i$ invariant for every matrix and prevent all further growth. Hence each step adds exactly one dimension and $F_i$ is precisely the first $i+1$ axes. In particular all limiting entries more than one row below the diagonal vanish. The vectors
$$
 \alpha_i=((C_a^*)_{i+1,i})_{a=1}^q,\qquad 1\le i<d
$$
are nonzero. In the original coordinates, writing $c_i=s_{i+1}/s_i$, this gives
$$
 (A_a)_{i+1,i}=c_i(\alpha_{i,a}+o(1)),\qquad
 (A_a)_{li}=o(s_l/s_i)\quad(l>i+1).                                  \tag{4}
$$

Consecutive $\alpha_i$ have disjoint support. If some letter occurs in both $\alpha_i$ and $\alpha_{i+1}$, choose it at both positions in a path from $e_1$ to $e_d$, using any nonzero forward letter elsewhere. In $d-1$ steps the only possible path in the limit moves up one index every time. Its product is nonzero. Yet the word has reduced length at most $d-2$ and the last component must vanish. This is the first use of a repeated command.

## 3. Which entries of the metric can be large?

Put $D=T^\top T$. Skew symmetry gives an exact commutator identity
$$
 A_aD-D A_a=T^\top E_a+E_a^\top T .                                    \tag{5}
$$
For $1\le i\le k<d$ its $(i,k)$ entry is $O(\epsilon/s_k)$ by (2). We claim
$$
 \begin{aligned}
 s_k |D_{ik}|&\lesssim\epsilon &&(i<k\le d),\\
 s_{i+1} c_i |D_{i+1,i+1}-D_{ii}|&\lesssim\epsilon &&(i\le d-2).          \tag{6}
 \end{aligned}
$$
The extra factor $c_i$ is essential to the argument. A small rotation can reveal a scale change only through its product with that change.

Let $m$ be the largest left side of (6). If $m/\epsilon$ is unbounded, take a further subsequence along which it tends to infinity. Denote the limits of the signed, normalized entries by
$$
 x_{ik}=\lim s_k D_{ik}/m,\qquad
 b_i=\lim s_{i+1}c_i(D_{i+1,i+1}-D_{ii})/m.
$$
They have absolute value at most one and at least one has absolute value one.

Induct on $k=1,\ldots,d-1$. Suppose all $x_{il}$ through column $l=k$ and all $b_i$ through $i=k-2$ vanish. For each $i\le k$, multiply the $(i,k)$ entry of (5) by $s_k/m$ and take the limit for all letters. The right hand side vanishes. In the left hand side collect the diagonal entries of $D$ first.

* For $i<k$ the diagonal term is $(A_a)_{ik}(D_{kk}-D_{ii})$. For $i=k-1$ its normalized limit is $-\alpha_{k-1,a} b_{k-1}$. For $i<k-1$ it vanishes. Indeed telescope the difference over edges $j=i,\ldots,k-1$ and use (4), $s_k\le s_{j+1}$ and $s_k/s_i\le c_j$. For $i=k$ there is no diagonal term.
* Every remaining term with summation index $l\le k$ vanishes by induction since $s_k\le s_l$ and $\|A_a\|\le1$. Every term with $l>k+1$ vanishes by (4). The metric factor is at most $m/s_l$ and the generator entry is $o(s_l/s_i)$ or $o(s_l/s_k)$.
* At $l=k+1$, the term $-D_{i,k+1}(A_a)_{k+1,k}$ gives $-\alpha_{k,a} x_{i,k+1}$. The other term contributes the same amount for $i=k$ and vanishes for $i<k$ by (4).

Thus the diagonal equation gives $2\alpha_k x_{k,k+1}=0$. For $i<k$ we have
$$
 \alpha_k x_{i,k+1}+\mathbf 1_{i=k-1}\alpha_{k-1} b_{k-1}=0 .
$$
The disjoint nonempty supports force all new limits to vanish, including $b_{k-1}$ when $k>1$. This induction contradicts the normalization and proves (6).

## 4. The final diagonal and the last column

Choose a letter $a$ with $\alpha_{d-1,a}\ne0$. The word beginning with $aa$ followed by at most $d-2$ other letters always satisfies (1). Thus
$$
 \|E_a A_a e_{d-1}\|\lesssim\epsilon/s_{d-1}
$$
by the bounded representation of $s_{d-1}e_{d-1}$. Subtract all terms along the first $d-1$ columns using (2). The last coefficient is bounded below in modulus by a constant times $c_{d-1}$ by (4). Consequently $\|E_a e_d\|\lesssim\epsilon/s_d$. This is the second use of a repeated command.

Apply (5) at $(d-1,d)$ for this letter. All off-diagonal metric entries are $O(\epsilon/s_d)$ by (6). This leaves
$$
 s_d c_{d-1}|D_{dd}-D_{d-1,d-1}|\lesssim\epsilon .
$$
We now have the second line of (6) for **every** edge. For every letter, each entry of the commutator is $O(\epsilon/s_d)$. To see this for the diagonal-metric contribution with $i<k$, telescope as before using $|(A_a)_{ik}|\le s_k/s_i\le c_j$ for $i\le j<k$ and $s_d\le s_{j+1}$. All remaining terms have an off-diagonal metric factor.

Returning to (5), the first $d-1$ columns of $T^\top E_a$ already have this bound. Symmetrization therefore bounds all entries in the last column as well, including its diagonal. The inverse bound on $T$ gives (3), contradicting the sequence. Multiplying by any product of length $d-1$ proves the claim via (2). This proof gives existence of a uniform constant and need not compute it.

## Application to statistical fitting

The coarse comparison map $T$ in [the statistical argument](switch_smooth.md#2-separate-the-input-fit-from-the-motion) can be singular. In the full-rank case with $s_d$ larger than a sufficiently large constant times $\epsilon$, the same coarse residual gives a lower bound on $\sigma_{\min}(T)$. Indeed the maps $P_0\Phi,P_0\Psi$ are bounded above and below, and their discrepancy after $T$ on $e_i$ is $O(\epsilon/s_i)$. For smaller $s_d$, (3) follows from boundedness alone. The same reasoning applies to a comparison using the full input functions. Thus the extra derivative estimate remains valid without a lower bound on the unknown excitation scales.

This argument is specific to real skew generators. For dissipative motion the final diagonal entry of a generator can vary independently of every earlier direction. The [damping example](switch_orders.md#the-missing-order-and-the-horizon-power) requires one more command.

## Numerical check on the scaling

The [matrix check](../scripts/switch_metric.py) builds the map in (5) directly by matrix multiplication, using one variable for each scaled off-diagonal entry and each scaled successive diagonal difference in (6). The outputs are the upper triangle through index $d-1$, multiplied by the scale of the column, for every command. A second check adds the final diagonal difference and just the $(d-1,d)$ row for the last edge color. The tests compare both maps with direct commutators of randomly drawn positive definite metrics.

For $2\le d\le9$ enumerate all 765 reduced chains with three available colors. Use unit rates, rates log-uniform from $10^{-10}$ to one, and rates alternating one with $10^{-10}$. Across all [2,295 cases](../results/sweeps/switch_metric.csv) the smallest product of rates was $9.75\times10^{-64}$. The smallest singular value was .2609 and the largest 3.266 across both scaled maps. These finite calculations check the scaling and rank on the limiting chain structures. The proof also treats entries away from the chain and does not use a numerical lower bound.
