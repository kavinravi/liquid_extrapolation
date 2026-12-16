# Which clock readings can we leave out?

15 December 2026. Proof draft. [Adaptive estimator](switch_active.md) · [Hidden words and adaptive rounds](switch_adaptation.md)

Use a single short clock, $R_b=\exp(\tau A_b)$ with $0<M\tau<\pi/2$, in the full reset model. Every measurement is a scalar $x^\top R_w g$, with the initial direction chosen by the experimenter. We have $q\ge2$ commands and $d\ge2$ coordinates. Put $L=d-1$ for rotations and $L=d$ for contractions. The cap is $L$ tokens per measurement, including the possibility of measuring at zero. Each step is a contraction with symmetric part uniformly positive by the [angle bound](switch_active.md#reading-a-generator-off-the-fitted-columns).

## What is necessary and what suffices

1. **Every length is necessary.** Even an adaptive experiment using all nonempty words through $L$ cannot determine all future responses. The least possible cap with a nonempty requirement is $L+1$. For a fixed design with zero allowed at cap $L$, each length needs $d$ independent starts. Each word of length $L$ separately needs $d$ independent starts.
2. **Any one intermediate length can be reduced to a single word.** Fix any command $a$ and choose $1\le m<L$. At length $m$ keep just $a^m$. Use every word at every other length through $L$, with $d$ orthogonal directions per word. This gives uniform stability, even close to a degenerate reachable space.
3. **One word per shorter length can fail.** Keeping just the powers of $a$ below $L$ can leave undetectable changes, even for rotations. There are also constraints across the shorter lengths coming from *which* words were tried there.

Consequently the minimum number $N$ of scalar readings in a fixed design satisfies
$$
 d(q^L+L)\le N\le d\left(q^L+1+\sum_{j=0}^{L-2}q^j\right).                 \tag{1}
$$
An empty sum is zero. The upper bound uses $m=L-1$ when possible. These counts coincide for $L=1,2$. For three commands and four coordinates the intervals are **120–128** for rotations and **340–380** for contractions. The adaptive counts are 22 and 52. [A second design](#a-smaller-fixed-design) gives the sharp leading count $d q^L(1+o(1))$ as $d$ grows for every fixed $q\ge2$. It tightens the contraction upper bound to **364** if $L M\tau<\pi/2$. We do not claim exact fixed counts for general $L$. The comparison concerns the cap as well as the cost. Continuous choices of duration change the problem.

## Hiding one length

Take all commands identical. In the rotation case choose a cyclic sensor for a short rotation $R$ with distinct eigenvalues over the complex field. Use distinct small positive angles in mutually orthogonal planes and a fixed line in odd dimension. A real sensor with a component in every plane and on the line if present is cyclic by the Vandermonde determinant. The $d$ vectors $v_j=R^jg$, $0\le j\le L$, are independent. Reflect across the hyperplane spanned by all except $v_k$. Conjugate the step by this reflection and apply it to the sensor too. Only length $k$ changes.

For contractions choose a diagonal strict contraction $R$ with distinct eigenvalues strictly between $e^{-M\tau}$ and 1. Start with a sensor of norm strictly below one and no zero components. Make a small nonzero change to $v_k$ alone among $v_0,\ldots,v_d$. For the new list $z_j$ use the sensor $z_0$ and step
$$
 [z_1\ \cdots\ z_d]\,[z_0\ \cdots\ z_{d-1}]^{-1}.
$$
The inverse exists and the principal logarithm divided by $\tau$ remains strictly dissipative with room under the norm cap by continuity.

In each case rotate the pair to hide its difference from any deficient set of starts at length $k$. The two systems differ on a future response, by continuity even when the distinguishing word is empty. With $k=0$ they agree on the entire nonempty experiment, irrespective of adaptation. Appending an anchor to every adaptive query attains $L+1$ as proved in [the adaptive result](switch_active.md). For a fixed list restricted to lengths 1 through $L+1$, each of those lengths again needs $d$ directions. Replace each sensor by its own inverse step applied to that sensor, scaling both down by the same factor if needed. This shifts the example one place. For (1) count $d$ directions at each length below $L$ and use [the separate hidden word construction](switch_adaptation.md#hiding-an-arbitrary-word-on-one-clock) at length $L$.

## A smaller fixed design

Choose a clock with $L M\tau<\pi/2$. Fix one command $a$. Call every other symbol a change from $a$, including each individual occurrence in a run. Use the following list with $d$ orthogonal starts at each entry.

* Use **every** order of length $L$.
* Below that, count $a$ once and each other symbol twice. Use every word of total count at most $L-1$, including the empty word.

For example with $L=4$ and letters A, B, C, take all 81 words of length four. Add just the empty word, A, AA, AAA, B, C, AB, AC, BA and CA. In contrast, using just the four powers of A below length four can leave an exact ambiguity.

**Theorem.** For either this list or the single omitted layer design in item 2 above, the maximum discrepancy between the response columns of any two admissible models over the full table through $L$ is at most $C$ times that on the list. The first design needs the shorter clock condition above. Item 2 needs only $M\tau<\pi/2$. The constant can depend badly on dimension and clock. Fit any admissible system minimizing discrepancy to the observations and use its columns to supply the adaptive algorithm by linearity. This yields the [uniform prediction bound](switch_active.md#all-future-schedules) $O(\min(1,H^L\epsilon))$ with scalar errors bounded by $\epsilon$.

Let $c_j$ count words with total count $j$. Splitting by their last symbol gives
$$
 c_0=c_1=1,\qquad c_j=c_{j-1}+(q-1)c_{j-2},\qquad
 \lambda_q=\frac{1+\sqrt{4q-3}}2.
$$
For fixed $q\ge2$, $\lambda_q<q$. The number of scalar readings in this list is
$$
 d\left(q^L+\sum_{j=0}^{L-1}c_j\right)
 = d q^L\left(1+O_q((\lambda_q/q)^L)\right).
$$
The necessary top layer gives the matching leading constant one. This is a result about query count at the minimum cap. It does not control the dependence of the noise multiplier on growing $d$. In particular choosing a smaller $\tau$ at larger dimension can make distinctions hard to measure.

The proof uses the number of changes from $a$ in a first discrepancy. Between successive changes, repeated steps of $a$ act on quotients of a nested sequence of spaces. If a gap uses up the dimension of its quotient, the discrepancy must remain visible after padding that gap to the maximum length. Each gap therefore needs a spare dimension. The argument for rotations has to account for one more dimension, even when a limiting model loses rank.

### Normalize a hypothetical failure

Suppose there is a sequence for which the largest discrepancy $\delta$ on the full table is positive and $\epsilon/\delta\to0$. The empty word gives a sensor difference $o(\delta)$, so we may use the same sensor $g$ in both models with that much additional error. Use the [scaled list construction](switch_orders.md#propagation-without-an-inverse-condition-number) on the steps $S_b$ and $g$, which are already norm bounded by one. Work in its orthonormal coordinates and write $T=\operatorname{diag}(s_1,\ldots,s_D)$ for the nonincreasing scales of its $D$-dimensional invariant span. In products with physical matrices regard $T$ as the map into this span. We pass to a subsequence with constant $D$. Zero sensors cannot give the stated failure.

With $T e_1=g$ form the limits
$$
 U_b=\lim T^{-1} S_b T,\qquad
 P_b=\lim (R_b-S_b)T/\delta,\qquad Q_b=\lim R_b.
$$
The first matrices have bounded entries by construction. Each $s_j e_j$ is a bounded combination of $S_wg$ through length $j-1$. Subtracting consecutive products bounds the second matrices through column $L$. The only possible extra column is $d$ for rotations. The two largest singular values of a nonzero difference of proper orthogonal matrices are equal. This follows from the plane decomposition of their relative rotation, including pairs of eigenvalues $-1$. A bound on the first $d-1$ columns therefore bounds the operator norm by the same bound up to a fixed factor, using a largest right singular direction in their domain. Since $s_d\le s_{d-1}$ this also bounds the scaled last column. Take converging subsequences throughout. Every eigenvalue of $U_b$ has positive real part, by similarity on the invariant span and the uniform angle bound. Each $Q_b$ has positive definite symmetric part.

For each fixed word $w$ put $u_w=U_w e_1$ and let $z_w$ be the limit of its column discrepancy divided by $\delta$, in the same physical coordinates. The limits exist by the recursion
$$
 z_{\varnothing}=0,\qquad z_{bw}=Q_b z_w+P_b u_w.                         \tag{2}
$$
Thus $z$ vanishes on the measured words, in particular at every word of length $L$, and is nonzero somewhere through $L$. We have $P_a\ne0$, since otherwise prepending $a$ repeatedly would propagate any discrepancy to the top by the invertible $Q_a$.

In the rotation case when $D=d$, we also have
$$
 J=\lim s_d T^{-1}\ne0,\quad B_b=\lim S_b,\quad U_b J=J B_b.
$$
Take further subsequences if needed. Every $P_b J=\lim s_d(R_b-S_b)/\delta$ either vanishes or has two equal largest positive singular values. Each $B_b$ is orthogonal. In particular $K=\operatorname{im}J$ is a common invariant subspace. This extra structure will matter only at equality in the dimension counts.

### Split words at the changes from the anchor

Choose $h$ minimal among **all** words with $z_w\ne0$, with no restriction on length, counting occurrences of letters other than $a$. Among words with $h$ such letters choose a shortest discrepancy of length $m$. We will show $m<L$ and $h\ge1$.

Write $A=U_a$, $Q=Q_a$, $P=P_a$. Let $W_i$ span the $u_w$ with at most $i$ changes, $W_{-1}=0$. These spaces are invariant under $A$. Put $r_i=\dim W_i-\dim W_{i-1}$, and let $A_i$ be induced by $A$ on $W_i/W_{i-1}$. By (2), $P$ kills $W_{h-1}$, every $P_b$ kills $W_{h-2}$ when $h\ge1$, and $W_{h-1}$ is proper. We index the gaps right to left, so an order with $h$ changes has the form
$$
 a^{s_h} b_h a^{s_{h-1}}\cdots b_1 a^{s_0},\qquad b_i\ne a .
$$
For fixed $b_i$ the discrepancy satisfies the characteristic recurrence of $A_i$ in each gap $s_i$ with $i<h$. Indeed the suffix at that gap has zero discrepancy, and changing its column by a vector in $W_{i-1}$ has zero effect. Each spanning word of that smaller space would give fewer than $h$ changes after adding the prefix. This reasoning also proves $r_i>0$ for $i<h$.

For the leading gap $s=s_h$, let $v$ and $y$ be the column and discrepancy just before that gap. When $h=0$ take $v=e_1$, $y=0$. With $f_s$ the resulting discrepancy, (2) gives
$$
 f_0=y,\qquad f_{s+1}=Q f_s+P A^s v.                                     \tag{3}
$$
The forcing sequence satisfies the characteristic recurrence of $A_h$ because $P$ kills $W_{h-1}$. A zero-dimensional quotient gives zero forcing.

Minimality of the length now gives $s_i\le r_i-1$ for $i<h$ and $s_h\le r_h$. Otherwise earlier zeros force the selected discrepancy to vanish. Thus
$$
 m=h+\sum_{i=0}^h s_i\le\sum_{i=0}^h r_i\le D .                         \tag{4}
$$
We will also use the following consequence. For a fixed smaller number of changes $i<h$, the words with those $i$ changes and gap exponents $0,\ldots,r_j-1$ at each stage $j\le i$ span $W_i$ modulo $W_{i-1}$. Apply Cayley–Hamilton in each quotient, observing $U_b W_{j-1}\subseteq W_j$ at the next change.

If $m\ge L$, it must exceed $L$ since the top is measured. Thus only rotations with $m=D=d=L+1$ are possible. In (4) every gap saturates its bound. For $h\ge1$ the just-stated spanning property gives $P_b W_{h-1}=0$ for all $b$. Indeed the words for that test, including $b$, have length at most $\dim W_{h-1}\le d-1$, and shorter discrepancies vanish for $h$ changes. The anchor already kills that space. Now $r_h>0$, $W_h$ is full, and in (3) the first $r_h-1$ powers of $v$ in the quotient are killed by $P$, while the next is detected. The powers up to that first detection are independent, so $P$ has rank one. Hence $PJ=0$.

For words with at most $h$ changes we may now set every nonanchor $P_b$ to zero without changing the responses. They only act on $W_{h-1}$. Divide the domain of the $U_b$ by $K$, replacing $e_1$ by its image. This preserves (2) for those words because $PJ=0$. Repeating (4) in the smaller dimension is impossible. This proves $m<L$. Both designs measure all powers through $L$, so $h\ge1$.

### What vanishing at the top costs

Write $p=L-m\ge1$. For the smaller design we use $p M\tau<\pi/2$. For a matrix $C$ of size $r\ge1$, write $H_j(C)$ for the complete homogeneous polynomial of degree $j$ in its eigenvalues, with $H_0=1$ and $H_{-1}=0$. For $0\le j\le p$, these numbers are strictly positive for every $A_i$ of positive dimension. Indeed the arguments of the eigenvalues have magnitude at most $M\tau$ and the monomials occur with conjugates. The argument bound follows from the eigenvalues of the original exponentials, restriction, similarity, passage to the limit and quotients.

If a sequence obeys the characteristic recurrence of $C$ with its first $r-1$ entries zero and next entry $z$, then entry $r-1+j$ is $H_j(C)z$. This follows by multiplying its generating series by $\det(I-tC)$ and using $\det(I-tC)^{-1}=\sum_j H_j(C)t^j$. A tail gap with $s_i=r_i-1$ would therefore still give a nonzero discrepancy after lengthening just that gap by $p$. This contradicts the top observations.

If $s_h=r_h>0$, use the same identity on the forcing in (3). After padding the leading gap by $p$ the discrepancy would be
$$
 \sum_{j=0}^p H_j(A_h) Q^{p-j} z,\qquad z=f_{s_h}\ne0 .
$$
This has positive inner product with $z$ by the angle bound for $Q^j$ through $p$ steps. If $r_h=0$ the discrepancy instead propagates by $Q^p$ and again cannot vanish. Thus
$$
 s_i\le r_i-2\ (i<h),\qquad s_h\le r_h-1,\qquad m+h+1\le D .             \tag{5}
$$

For the single omitted layer design, no other length through $L$ can have a discrepancy. Here we can use the weaker $M\tau<\pi/2$ even when $p$ is large. Each tail gap considered alone has only the one nonzero entry through index $s_i+p$. The characteristic polynomial of $A_i$ has nonzero coefficients with alternating signs since its real linear and quadratic factors do. The first recurrence would be violated if $s_i+p\ge r_i$. For the leading gap the forcing in (3) has just the entries $z$ at $s_h-1$ if $s_h>0$, then $-Qz$ at $s_h$, through index $s_h+p-1$. A recurrence involving both cannot cancel since their coefficients have opposite signs and $\langle z,Qz\rangle>0$. If $r_h<s_h$ the earlier argument already rules it out. This gives
$$
 s_i+p<r_i\ (i<h),\qquad s_h+p\le r_h,\qquad L+hp\le D .                 \tag{6}
$$
In particular (5) holds as well.

For contractions, (5) implies $m+h\le L-1$ so the smaller list measured the word. For the single omitted layer (6) is impossible. In rotations the only remaining possibility in either proof is equality $m+h+1=D=d=L+1$, with $p=h$ and, in (6), $p=h=1$. In particular $pM\tau<\pi/2$ in either remaining case.


### The last dimension for rotations

In the equality case every minimum-length discrepancy with $h$ changes must have exactly $s_i=r_i-2$ for $i<h$ and $s_h=r_h-1$. We first bound the image of $W_{h-1}$ under the nonanchor $P_b$.

Consider one tuple of $h$ changes ending on the left with $b$ and take leading gap zero. The discrepancy is $P_b u$ on the suffix column $u$. By the spanning property it suffices to consider gap choices $0\le t_i\le r_i-1$ for $i<h$. Every such word has length at most $\dim W_{h-1}=d-r_h\le L$. If one $t_i=r_i-1$, extend that gap to total length $L$. By the characteristic recurrence the coefficient on the original value is $H_j(A_i)>0$ with $j$ the added length, provided the original length was at least $m$. The remaining terms have strictly smaller total length. This coefficient follows by setting all entries before $r_i-1$ equal to zero in the recurrence. Thus by induction on length, the measured top and all values shorter than $m$ being zero, every value lies in the span of those with $t_i\le r_i-2$ throughout. This last set has length at most $m-s_h$.

**If $s_h=0$**, the quotient $W_h/W_{h-1}$ has dimension one. All $P_b W_{h-1}$ lie on the same line. In fact the only possibly nonzero starting values in the induction have length exactly $m$. For each one, padding the leading gap to the top in (3) gives
$$
 y=-\sum_{j=0}^{p-1} Q^{-j-1}\mu^j P v ,
$$
where $\mu$ is the scalar action of $A_h$ and $P$ has rank one. The matrix multiplying $Pv$ is common. Since $PJ=0$ and $\ker P=W_{h-1}$, each $P_b J$ has rank at most one and thus vanishes. Divide by $K$ as before, this time retaining all the $P_b$ on the quotient. This preserves the entire sequence $z$. In the smaller dimension (5) is impossible.

**If $s_h>0$**, the induction yields $P_b W_{h-1}=0$ for all $b$. If $PJ=0$, erase the nonanchor error maps and divide by $K$ as after (4). The same $h,m$ are still minimal and (5) is impossible. Otherwise $PJ$ has rank at least two. Work on $V=W_h/W_{h-1}$, of dimension $r=r_h\ge2$. Write $C=A_h$ and keep $P$ for the induced map. For the selected gaps, $v$ in this quotient satisfies
$$
 PC^j v=0\quad (j<r-2),\qquad PC^{r-2}v=z\ne0 .
$$
Thus the $r-2$ independent columns before the first detection span $\ker P$ and $P$ has rank exactly two.

There exists a linear map $\Phi$ of norm at most one on $\operatorname{im}P$ with
$$
 PC^{r-1}v=(\operatorname{tr} C) z-\Phi z.                              \tag{7}
$$
To see this, project $J$ onto $V$, calling the map $J'$. Its image is invariant under $C$, and $CJ'=J'B_a$. The physical orthogonal complement of $\ker J'$ is invariant under $B_a$. Transport its inner product to the image. On this image $C$ is orthogonal, and $P$ is a scaled isometry on the two-plane $E$ orthogonal there to its kernel, by the two equal singular values of $PJ$. Split the entire space as $\ker P\oplus E$. In this splitting write the block of $C$ on $E$ as $D_2$. This block is the orthogonal compression in the transported metric, so $\|D_2\|\le1$. The block on $\ker P$ has trace $\operatorname{tr}C-\operatorname{tr}D_2$. In the power basis $v,\ldots,C^{r-3}v$ of the kernel, only the last column of that block contributes to its trace. Consequently, applying $C$ once more to $C^{r-2}v$, the part coming from the kernel gives $(\operatorname{tr} C-\operatorname{tr}D_2)z$ after $P$, and the other part gives $P D_2 (P|_E)^{-1}z$. For an empty kernel the first term is zero. This proves (7) with $\Phi$ the transport of $(\operatorname{tr}D_2)I-D_2$ by the scaled isometry. In dimension two this adjugate has the same norm as $D_2$.

The generating series calculation with these last two initial values gives
$$
 PC^{r-2+j}v=H_j(C) z-H_{j-1}(C)\Phi z .
$$
By (3), the vanishing at the top now requires
$$
 D_p(Q)z=D_{p-1}(Q)\Phi z,\qquad D_k(x)=\sum_{j=0}^k H_j(C) x^{k-j}.
$$
For every eigenvalue $\lambda$ of the orthogonal $Q$, $|D_p(\lambda)|>|D_{p-1}(\lambda)|$. Indeed $\lambda D_{p-1}(\lambda)$ has positive real part by $pM\tau<\pi/2$ and we add the positive number $H_p(C)$. Normality gives $\|D_p(Q)^{-1}D_{p-1}(Q)\|<1$, contradicting $z\ne0$ and $\|\Phi\|\le1$. This proves both designs.

## What shorter words still have to contain

With $1\le k\le\lfloor d/2\rfloor-1$, fix any $k$-letter target. On $k+1$ coordinates construct the single-clock rotation chain $P_b$ for that target as in [the hidden word proof](switch_adaptation.md#hiding-an-arbitrary-word-on-one-clock). Take a small common rotation $V$ on a second plane with angle $0<\theta<\pi/L$. On $2(k+1)$ coordinates use $V\otimes P_b$ with sensor $u\otimes e_1$ for a unit planar $u$. On leftover coordinates use the identity. The angles can be taken sufficiently small for either clock condition and either class. These are rotations, also admissible as contractions.

Let $n$ be a unit normal in the plane to $V^L u$. Conjugate every step by reflection across the hyperplane perpendicular to $n\otimes e_{k+1}$. The sensor is fixed. At length $j$ the two columns differ only in this last direction with separation
$$
 2|\sin((L-j)\theta)|\,|\langle e_{k+1},P_w e_1\rangle| .
$$
Every top word agrees. At shorter lengths a difference requires containing the target as a subsequence. The target itself gives a nonzero difference. In particular if $k=1$ and the target differs from $a$, keeping just the powers of $a$ below the top loses the distinction for $d\ge4$.

For each target, the starts of shorter queries containing it must span the whole state space, by simultaneous rotation of the two systems. Let $F$ be the fraction of length-$k$ words covered by a periodic word of length $L-1$. From [the waiting time count](switch_adaptation.md#two-fixed-training-orders-suffice-at-half-the-total-span-of-opposite-cycles), $F$ is the probability that $k$ independent uniform integers from 1 through $q$ sum to at most $L-1$. Thus at lengths $k$ through $L-1$ together a fixed design needs at least $\lceil d/F\rceil$ scalar measurements. Lengths below $k$ still need at least $dk$ readings in total. For fixed $q\ge4$ and $k=\lfloor d/2\rfloor-1$, $F$ decays exponentially with $d$. Even the smaller term beyond $d q^L$ is then necessarily exponential. The exponent of this lower bound need not match that of the sufficient design.

## Numerical checks

[Code](../scripts/switch_depth.py) · [Tests](../tests/test_switch_depth.py) · [96 counts](../results/sweeps/switch_depth_budgets.csv)

* In [60 pairs](../results/sweeps/switch_depth_lengths.csv) in dimensions 2 through 7, the smallest discrepancy at the hidden length was $7.44\times10^{-9}$ or greater. At every other length it was below $6.4\times10^{-16}$. This example uses the single-step condition.
* For [78 pairs](../results/sweeps/switch_depth_patterns.csv) over three letters we checked every target of lengths one to three in the last construction, both caps, and every nonempty query through the cap. Across 367,785 comparisons the largest top discrepancy was below $3.35\times10^{-16}$. At shorter orders missing the target we got zero. On each target itself the gap exceeded $3.39\times10^{-6}$. Checked the logarithms and their exponentials, including $LM\tau<\pi/2$ for these pairs.
* [Local conditioning](../results/sweeps/switch_depth_local.csv) uses three commands on 36 chains in dimensions 2 through 7, with equal, geometrically uneven or uniformly tiny forward steps. The smallest product of edge parameters was $10^{-72}$. Differentiate the entire table in every step and sensor direction, using tangent rotations for the orthogonal case. Scale the perturbation bases by the chain products to avoid losing columns numerically. If the full Jacobian has thin QR factorization $X=UR$, the worst linearized ratio of full-table Euclidean norm to observed-table Euclidean norm is $1/\sigma_{\min}(U_{\rm observed})$. This was below 1.665 for the smaller design and below 1.450 for every choice of a single layer. These numbers are local to the simulated chains. They do not estimate a universal constant, and they say nothing about the accuracy of recovering weak individual parameters.
