# What changes if every sequence starts at the same point?

15 December 2026. Research draft. [Variable resets](switch_orders.md) · [A particular system](switch_instance.md)

The earlier theorem uses many initial states to identify an entire sensor column through population regression. Suppose the observation is instead a **single scalar function of the schedule**, even at population level. Do not vary the starting state. The leading power of the elapsed horizon can almost double. For real rotations even the parity of the dimension can matter.

## Setting and results

Use the same $q\ge2$ commands, $d\ge2$ real coordinates, uniform generator norm bound $M>0$ and duration boxes on fixed training orders. Each experiment returns just
$$
 f(w,t)=b^\top e^{t_1 A_{a_1}}\cdots e^{t_m A_{a_m}}g
$$
with $\|b\|,\|g\|\le1$. In a *return* experiment $b=g$. General experiments allow different directions. They can have a single known unit start $b$ and an unknown sensor $g$. Write $\delta$ for RMS training difference and $\Delta_H$ for the largest absolute test discrepancy over all schedules of elapsed time at most $H\ge1$. For each row of the table let $L$ denote its indicated power.

| Class | Power $L$ | Sufficient reduced subsequences of length $L$ |
| --- | ---: | --- |
| Contractive, even if measuring a return | $2d-1$ | All |
| Orthogonal, return | $2d-2$ | All up to reversal |
| Orthogonal, general, odd $d$ | $2d-2$ | All |
| Orthogonal, general, even $d$ | $2d-1$ | All |

**Theorem.** Under the stated coverage, $\Delta_H\le C H^L\delta$ and the worst discrepancy at $\delta\le\epsilon$ is $\asymp \min(1,H^L\epsilon)$. There is no restriction on the number of subsequent switches. Each power is sharp even with arbitrarily rich training over a bounded total duration. With independent scalar labels the minimax worst-query RMS rate under coverage is $\asymp\min(1,H^L/\sqrt N)$ under the same noise assumptions as [before](switch_orders.md#from-observations-to-the-rate).

For **two commands**, the shortest single order guaranteeing all predictions in the return setting has $2d$ tokens for contractions and $2d-2$ for rotations. For larger alphabets the table gives sufficient coverage, with the necessary palindromes described below. No claim here that the listed full sets of words are necessary in every row.

For example in four dimensions, a varied known start and an unknown sensor give horizon powers three and four for rotations and contractions respectively. A fixed start with a return reading gives six and seven. For a fixed start and a separately unknown sensor even rotations allow power seven in this dimension.

## First reduce to products

Set $n=2d$, $B_a=\operatorname{diag}(A_a,\tilde A_a)$, $z=(g,\tilde g)$, and $\ell=(b,-\tilde b)$, using vertical concatenation. Let $\mu_w=\ell^\top B_w z$ with $B_w$ the ordered product. The companion equation argument in the [main proof](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives) gives
$$
 \max_{|w|\le L}|\mu_w|\le C\delta .
$$
It needs only the observed scalar. In the skew return case transposition gives $\mu_{w^{\rm rev}}=(-1)^{|w|}\mu_w$ and so either orientation suffices. Shorter words follow by extending their reductions to length $L$.

For a tuple $C_a$ of norm at most one use the [scaled list](switch_orders.md#propagation-without-an-inverse-condition-number) starting at $z$ in $\mathbb R^n$, with $m=1$ in that construction. Write $b_i'$ for its basis vectors, $s_i$ for scales and $r$ for its length. If $z=0$ the result is trivial. Two consequences will be useful.

1. $s_i|\ell^\top b_i'|$ is bounded by a constant times the largest absolute scalar product moment through length $i-1$. This follows by expanding $s_i b_i'$ in generator words.
2. Each matrix has bounded entries in the basis of **scaled** vectors $s_i b_i'$. For row $i$ and column $j$ the factor $s_j/s_i$ is at most one when $i\le j$. For $i>j$ the construction bounds the unscaled coefficient by $s_i/s_j$. The initial column has first coordinate one and all others zero.

In particular, bounding moments through length $n-1$ by one bounds moments through **any fixed finite length** by a constant depending only on the dimension and the length. If the tuple is dissipative, propagation for time $T$ gives at most $C(1+T)^{r-1}$ times that initial moment bound, by summing the tail estimates (6) in the main proof. Taking $C_a=B_a/\max(1,M)$ already proves the claimed upper bounds when $L=n-1$.

## A lost degree from a rank constraint

For skew return pairs, and for arbitrary skew pairs in odd state dimension, the normalized products of any tuple $C_a=B_a/\rho$ with $\|C_a\|\le1$ satisfy
$$
 \max_{|w|=n-1}|\ell^\top C_w z|
 \le C\max_{|w|\le n-2}|\ell^\top C_w z|.                       \tag{1}
$$
To see this, suppose the ratio is unbounded, including the possibility of a zero denominator and positive numerator. Divide all scalar entries by their positive maximum in degree $k=n-1$. On a subsequence all entries through degree $2k$ converge, by the preceding finite-length bound. The limit is zero below degree $k$ and has a nonzero tensor $F$ at degree $k$.

The finite Hankel matrix of entries indexed by concatenations $uv$ with both lengths at most $k$ has rank at most $n$ by factoring through $\mathbb R^n$. The rank bound persists in the limit. Group rows by increasing length and columns by decreasing length. All blocks strictly above the block diagonal are zero. On the block diagonal are the $k+1=n$ flattenings of $F$ splitting after $0,\ldots,k$ indices. The total rank is at least the sum of their ranks, by choosing one maximal square nonsingular minor in each and taking the joint triangular minor. Since each flattening is nonzero, each must have rank one. Successively split off the first factor to obtain
$$
 F=u_1\otimes\cdots\otimes u_k,\qquad u_j\ne0.
$$
In particular $F(\lambda,\ldots,\lambda)=\prod_j (u_j^\top\lambda)$ is nonzero for some common real $\lambda$, since a finite union of proper hyperplanes cannot fill $\mathbb R^q$.

* For a return and skew generators, the odd power of the single skew matrix $\sum_a\lambda_a C_a$ gives zero on each return. The displayed contraction must be zero.
* If $d$ is odd, each of the two real skew blocks of this same matrix has an eigenvalue zero. The product of their characteristic polynomials divided by the variable is a monic polynomial of degree $n-1$ annihilating both blocks, by Cayley–Hamilton. For fixed $\lambda$ the coefficients are uniformly bounded. Hence the normalized degree $n-1$ contraction tends to zero since the shorter moments do.

Both contradict the nonzero contraction. This proves (1). Alone this gives a bound on the needed training derivatives. Improving the **horizon** power takes one more argument.

## Skew symmetry saves one power of time

Use $\rho=\max(H^{-1},\max_a\|B_a\|)$ and $C_a=B_a/\rho$. The normalized moments through $n-2$ are bounded by $C\delta\max(1,\rho^{-(n-2)})$. By (1) the same bound holds in degree $n-1$. The normalized elapsed time is $T=\rho H$. If $T=1$ the fixed-time estimate suffices. If $r<n$ the ordinary tail estimate suffices as well.

Otherwise $r=n$, $\max_a\|C_a\|=1$, and some off-diagonal entry in the orthonormal basis has magnitude at least $1/n$. This uses the zero diagonal. By skew symmetry choose such an entry in row $i$ and column $j<i$. Then $s_i/s_j\ge 1/n$ by construction, so $s_i\ge s_{i-1}/n$. At this index bound the tail norm $T_i(u)$ by $T_{i-1}(u)$, which is at most $C s_i(1+u)^{i-2}$. The integral recurrence for all later tails retains this saved power. Earlier tails already have exponent at most $n-2$. The result is
$$
 \Delta_H\le C(1+\rho H)^{n-2}\delta\max(1,\rho^{-(n-2)})
 \le C' H^{n-2}\delta .
$$
The constants do not require distinct eigenvalues or a lower bound on the nonzero rates.

## Return measurements that attain the powers

Take $b=g=e_1$. Choose a reduced list $a_1,\ldots,a_{d-1}$ and give $a_i$ the rotation edge between coordinates $i$ and $i+1$. These edges are disjoint within a command.

For rotations vary the speed of the last edge. The earliest possible difference in a return has to traverse the whole chain in both directions. One segment can go out and back on its own edge, so a necessary subsequence for any difference is
$$
 a_1\cdots a_{d-2}\ a_{d-1}\ a_{d-2}\cdots a_1 .
$$
Use the listed schedule at $t=H/(2d-3)$ per piece with rates $\lambda/H$, for small fixed $0<\lambda\le M$. The last edge has that speed versus $(1-\alpha)\lambda/H$ with $0\le\alpha\le1$. The absolute difference is
$$
 \sin(\lambda/(2d-3))^{2d-4}
 \left|\cos(\lambda/(2d-3))-\cos((1-\alpha)\lambda/(2d-3))\right|
 \ge c\alpha.
$$
At degree below $2d-2$ every product moment agrees since an affected path must use the last edge twice. This includes $d=2$, with the outer product empty.

For contractions add a negative diagonal at the last coordinate on any $a_d\ne a_{d-1}$ and vary just this damping, $\alpha\lambda/H$ versus zero. A difference requires the palindromic subsequence
$$
 a_1\cdots a_{d-1}\ a_d\ a_{d-1}\cdots a_1 .
$$
At its equal durations $H/(2d-1)$ the absolute gap is $\sin(\lambda/(2d-1))^{2d-2}(1-\exp(-\alpha\lambda/(2d-1)))\ge c\alpha$. All degrees below $2d-1$ agree.

These examples give exact failure on any training family missing even one respective reduced palindrome. For two commands both alternating palindromes of the indicated odd length must occur. One order needs at least one more token. Alternating for that many tokens suffices by the table, using reversal for rotations. For larger alphabets a periodic order of length $1+(q-1)L$ suffices in every row. In the skew return case delete its last letter. Only one reduced length-$L$ word first needs that letter, the greedy latest-choice word. Its reverse is different since $L$ is even and the word is reduced, so coverage up to reversal still holds.

At any bounded total training time, expansion of the products and the telescoping bound in the [earlier construction](switch_orders.md#the-missing-order-and-the-horizon-power) give pointwise gap $O(\alpha/H^L)$ for both pairs. This proves the sharp powers in all but the last row.

## Even-dimensional rotations with an independent sensor

Take $d=2m$. Choose $d$ distinct small positive rates $\omega_i\le M$ and coefficients $c_i$ for which
$$
 \sum_i c_i\omega_i^{2j+1}=0\quad(0\le j\le d-2),
 \qquad
 \sum_i c_i\omega_i^{2d-1}\ne0.
$$
These exist by the Vandermonde determinant in the squared rates. Use $m$ disjoint rotation planes in each of two systems, with the first $m$ rates in one and the others in its partner, all divided by $H$. Give every command the same generator in each system. The common start has a component of size $1/\sqrt m$ on the first axis of every plane. Choose the two sensor vectors on the second axes so the response difference at total time $T$ is
$$
 \alpha\sum_i c_i\sin(\omega_i T/H).
$$
A common scaling of the coefficients ensures the sensor norm bounds and can absorb the sign convention. A common orthogonal conjugation permits any fixed unit start. Taylor expansion gives $O(\alpha/H^{2d-1})$ on the training range. The nonzero coefficient guarantees some fixed fraction $T/H\in(0,1]$ with gap at least $c\alpha$. This also shows why the relation between the start and readout matters. In odd dimensions the return construction already attains $2d-2$.

In each case vary $\alpha$ as a small constant times $\min(1,\epsilon H^L)$ for the deterministic statement or $\min(1,H^L/\sqrt N)$ for a Gaussian two-point lower bound. For the statistical upper bound use the fixed partition estimate in the main theorem directly on scalar readings. Apply the chosen model to all schedules. Constants can depend strongly on the training design. These results concern mean responses with access to reset experiments, even when every reset goes to the same point.

[Intermediate reset ranks and numerical checks](switch_partial.md)
