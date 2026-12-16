# Memory for motion before calibration

15 December 2026 UTC. Working theorem motivated by the optical projection experiment and by the earlier question about a [summary that can be computed independently of a prefix](galerkin.md). Here the missing prefix specifies a calibration. This is a question about representation at inference time. We do not assume the calibration can be estimated from any particular prefix. Neither population prediction risk nor training a neural network appears in the statement.

## Problem and result

A record is a piecewise constant command $u:[0,1]\to\mathbb R^3$ of norm at most one, with finitely many positive-duration pieces and no common upper bound on their number. A calibration is a real $3\times m$ matrix $A$ in a fixed compact set containing a nonempty open set. We consider either
$$
 m=3,\quad l(u)=u,\quad A=W,\qquad\text{or}\qquad
 m=4,\quad l(u)=(u,1),\quad A=[W\ b].
$$
Write $[a]v=a\times v$. Evolve a rotation by
$$
 \dot R=[A l(u(t))]R,\qquad R(0)=I.
$$
The sign convention for a vector fixed in the world uses the negative calibration instead, with no change to the result. In the **encoder** we do not yet know $A$. Only after completing the record may a decoder choose $A$ and recover the response. Use worst-case absolute error at one scalar
$$
 F_u(A)=e_1^\top R(1)e_2.
$$
The same result holds if the decoder must return the full matrix in operator norm or its action on arbitrary unit vectors. With a fixed known calibration, the rotation itself has a constant-size associative summary.

Let $D(\epsilon)$ be the least number of real coordinates of a summary computed independently of $A$, continuous in command amplitudes on each fixed partition, sufficient for uniform error at most $\epsilon$. It may depend on the tolerance. No regularity of the decoder is needed for the lower bound. Give the decoder the partition for free if desired. Let $B(\epsilon)$ be the least number of bits for the same guarantee with arbitrary encoders and decoders. Put $L=\log(1/\epsilon)$ and $q=3m-3$. For all sufficiently small $\epsilon$,
$$
 \boxed{\quad D(\epsilon)\asymp (L/\log L)^q,\qquad
 B(\epsilon)\asymp L(L/\log L)^q.\quad} \tag{1}
$$
The exponent is **six** for an unknown linear calibration and **nine** for an unknown affine calibration. Constants can depend strongly on the open set and the motion bounds. The real upper bound can use an associative product. The bit upper bound concerns storage of a completed summary with real arithmetic before rounding. It does not bound intermediate rounding in a scan. The proofs are constructive up to a topological step for real coordinates. No claim is made that these worst-case sizes are necessary for typical motions or feasible to train.

## A polynomial upper bound

Rotate the output coordinates of $A$ by $Q\in SO(3)$ so its first column lies on the first axis and its second lies in the first two coordinates. Such a frame exists even with dependent or zero columns. In this frame $A$ has $q$ possibly nonzero entries. Since $[Qa]=Q[a]Q^\top$, the rotation response is conjugated by $Q$. It suffices to store the polynomial in the $q$ remaining entries on this fixed linear slice. The encoder does not have to choose a frame.

For a constant command of duration $h$ form the Taylor polynomial of $\exp(h[A l(u)])$ on this slice, through total degree $p$. Multiply in input order with later matrices on the left, discarding terms above $p$ after every product. This is an associative matrix product over a quotient ring. There are at most $9\binom{p+q}{q}$ coefficients. If $M$ bounds $\|A l(u)\|$ along all the rotated inputs, the discarded terms in operator norm sum to at most
$$
 \sum_{r>p} M^r/r! \ \le\ e^M M^{p+1}/(p+1)!.
$$
Indeed, expansion of all factors at total degree $r$ gives the scalar majorant by the multinomial formula and the unit total duration. Conjugation preserves the error bound. Taking $p$ a sufficiently large multiple of $L/\log L$ suffices. The bound holds at every prefix with total duration at most one. The storage and merge are continuous in the input. If desired a continuous decoder exists even at degenerate calibrations. Restriction of equivariant matrix polynomials to this slice is an injective linear map in finite dimensions because every orbit intersects it. Extend the inverse from the image linearly and evaluate the restored polynomial directly on $A$.

For the bit bound each coefficient is bounded independently of the partition and $p$. For example, sum the norms of the coefficient matrices of each infinitesimal generator, weighted by its duration. This sum over the record is bounded by a constant, so the sum over coefficients of the product is at most its exponential. On the slice every variable has absolute value at most a fixed $K\ge1$. Round each scalar coefficient with error at most $\epsilon/(6\binom{p+q}{q}K^p)$ and use the orthogonal frame decoder. This costs $O(L)$ bits per coefficient and adds at most $\epsilon/2$ to the matrix error. Use the remaining half for truncation.

## Lower bound idea

The derivative with respect to a tiny change during a command is a vector transported by the inverse of the preceding rotation. A record made of nested repetitions produces a rectangular array of such derivatives. Finite differences of their coefficients give **exact powers** of $q$ scalar rotation invariants. This avoids needing to physically reverse a record, which would reverse the arrow of time in the affine case. It also avoids any estimate of the radius of a coordinate chart in an increasingly high-dimensional nilpotent group.

We will produce, for every sufficiently large integer $p$, a fixed partition and a continuous family of legal commands $u_c$ indexed by the unit ball in $\mathbb R^{p^q}$ with
$$
 \|F_{u_c}-F_{u_d}\|_\infty
 \ \ge\ \exp[-C p\log p]\,\|c-d\|_2. \tag{2}
$$
Supremum here is over the given calibration set. Each record has at most $O(p^q)$ pieces. The same scalar and the same fixed initial direction work for the entire ball.

## Independent scalar invariants

For vectors $a_j$ with norm less than one, set $z_j(A)=|A l(a_j)|^2$. We can choose $q$ such vectors arbitrarily near $a_0=e_1/4$ so that these $q$ polynomials have joint derivative of rank $q$ at $A=[\rho I\ 0]$ (last column absent if $m=3$), for any $\rho>0$. Indeed the derivative of $A^\top A$ there has image dimension six in the linear case, and nine in the affine case. In the latter case the upper symmetric block and the three cross entries vary freely. The lower diagonal entry has zero derivative. The map from these symmetric matrices to the quadratic polynomials $l(u)^\top H l(u)$ is injective, also on any open ball of inputs. Evaluations in that ball span the dual. Select $q$ independent evaluations. Fix the vectors sufficiently close that every $2a_j-a_{j+1}$ is interior to the input ball, taking $a_{q+1}=a_0$.

## A family of legal forward records

Set $N=2p+1$, $h_1=1/N$, $h_{j+1}=h_j/(2N)$ through $j=q$ and $\delta=h_{q+1}$. A base block of duration $\delta$ holds input $a_0$. A level $j$ block consists of $N$ copies of the level $j+1$ block followed by one constant hold of $2a_j-a_{j+1}$ for $h_j/2$. Its length is $h_j$ and its mean is exactly $a_j$. The whole record consists of $N$ level 1 blocks. In each level $q$ block we use only the **first** base block as a site for perturbation. Its location is indexed by $k=(k_1,\ldots,k_q)$, $0\le k_j\le 2p$, counting completed sibling blocks at each level. There are $N^q$ such sites. Consecutive identical unused base blocks may be merged.

Let $R_j$ be the unperturbed rotation of a level $j$ block, $C_j=R_j^{-1}$, and $R_{\rm all}=R_1^N$. Let $w=e_3$ and vary the input in a single site by a scalar times $w$. Define the vector $\delta V$ by the skew matrix $R_{q+1}^{-1}\partial_w R_{q+1}$. Uniformly on a compact calibration set, $V\to Ww$. The inverse of the prefix before that base block is exactly $C_1^{k_1}\cdots C_q^{k_q}$. The product rule and conjugation therefore give the derivative of the scalar output in that site,
$$
 \delta\, e_1^\top R_{\rm all}
   [C_1^{k_1}\cdots C_q^{k_q}V]e_2. \tag{3}
$$
In particular, this is a derivative of a real physical response using only positive time intervals.

Write $P_j$ for orthogonal projection onto the transverse plane of $C_j$. Define $\lambda_j=3-\operatorname{tr} C_j=2(1-\cos\theta_j)$ and $Z_j=\lambda_j/h_j^2$. We work on a neighborhood away from zero limiting axes. For $\alpha=1,\ldots,p$ there is an exact polynomial identity
$$
 C_j^{p-\alpha}(2C_j-I-C_j^2)^\alpha=C_j^p \lambda_j^\alpha P_j. \tag{4}
$$
Both sides vanish on the axis, while each complex transverse eigenvalue $s$ satisfies $2s-1-s^2=s(2-s-s^{-1})$. The degrees of this polynomial lie between 0 and $2p$. No commutation between different levels is used.

## Conditioning on a fixed calibration set

Uniformly on compact sets each $R_j=I+h_j[A l(a_j)]+O(h_j^2)$, with the same remainder order for any first parameter derivative. This follows from the product bound above with total length $h_j$. Since $3-\operatorname{tr}C_j=\|C_j-I\|_F^2/2$, the $Z_j$ converge in $C^1$ to $z_j$. Wherever $z_j>0$, $P_j$ converges to the orthogonal projection $\Pi_j$ onto $(A l(a_j))^\perp$, by the skew part of $C_j$. Also $C_j^p$ converges to $I$ for $j>1$ and to $\exp(-[A l(a_1)]/2)$ for $j=1$. The whole rotation converges to $\exp([A l(a_1)])$. These limits are uniform on compact neighborhoods away from vanishing axes.

Put
$$
 H_p(A)=e_1^\top R_{\rm all}
    [C_1^pP_1 C_2^pP_2\cdots C_q^p P_q V]e_2 .
$$
The limiting $H$ is nonzero somewhere where the derivative of $z$ has rank $q$. In fact at the calibration $[\rho I\ 0]$ the value divided by $\rho$ is arbitrarily close to $-1$ for sufficiently clustered inputs and sufficiently small positive $\rho$. The limiting projections are close to projection perpendicular to $e_1$ and both exponentials are close to identity. Multiplying $H$ by $\prod_j z_j$ clears all projection denominators, giving a real analytic function on the full parameter space. Its product with the nonzero rank minor is nonzero at this example. A nonzero real analytic function cannot vanish on an open set. Thus inside the prescribed calibration set there is a neighborhood where the rank condition and a uniform positive lower bound on $|H_p|$ hold for all large $p$, and all limiting axes are nonzero.

The images of that neighborhood under $Z$ cover a fixed closed box $K_0\subset(0,\infty)^q$ of positive side lengths for all large $p$. For detail, fix the other parameter entries and use the $q$ coordinates of an invertible minor. In a small ball, multiply the local output coordinates by the inverse limiting derivative so the transformed derivative differs from identity by at most $1/2$, uniformly for large $p$. Solving for each target sufficiently near the limiting center by fixed point iteration in that ball gives the assertion. Compactness may shrink this neighborhood and the box, without making either depend on $p$.

## An embedded ball with quantitative separation

Take real $c=(c_\alpha)_{\alpha\in\{1,\ldots,p\}^q}$. For each multi-index $\alpha$, the coefficient array of the scalar polynomial
$$
 \prod_{j=1}^q h_j^{-2\alpha_j}
       s_j^{p-\alpha_j}(2s_j-1-s_j^2)^{\alpha_j}
$$
has indices $k$ of precisely the allowed range. Take its linear combination with weights $c_\alpha$ and denote the array by $D c$. Its operator norm from the Euclidean norm to the maximum norm is at most $M_p=\exp(C_1 p\log p)$. Indeed each factor contributes at most $(4/h_j^2)^p$ in coefficient sum, $1/h_j$ is polynomial in $p$ with $q$ fixed, and $\sum|c_\alpha|\le p^{q/2}\|c\|_2$.

Let $G(d)$ be the scalar response as a function of calibration when the input changes by $d_k w$ at the indicated sites. By linearity of (3) and (4), preserving the order of the matrix factors,
$$
 (DG(0)Dc)(A)=\delta H_p(A)\sum_\alpha c_\alpha Z(A)^\alpha.
$$
On a fixed box of positive side lengths the maximum absolute value of the polynomial on the right, without the prefactor, is at least $\exp(-C_2p)\|c\|_2$. One proof expands the polynomial in a tensor product Chebyshev basis after affine rescaling. Each coefficient in this basis is at most $2^q$ times the sup norm by the cosine integral formula. By the three-term recurrence, converting a degree $r$ Chebyshev polynomial on any fixed interval to monomials has coefficient sum at most $C^r$ for an interval-dependent $C$. Multiplying these bounds and summing at most $(p+1)^q$ terms proves the claim. Thus
$$
 \|DG(0)Dc\|_\infty\ge s_p\|c\|_2,\qquad s_p=\exp(-C_3p)
$$
for a sufficiently large fixed $C_3$, absorbing the polynomial factor $\delta$.

The second derivative of $G$ from the maximum norm twice to the sup norm on responses is bounded by a constant $C_4$ independent of $p$. Differentiate the propagator twice by variation of constants. Each contribution contains two insertions $[Ww]$ times the perturbation amplitudes, integrated over a triangle of area $1/2$ with orthogonal propagators between them. There are two orders. This uses the unit **total** time irrespective of the number of sites. Choose a scale $\tau_p$ at most the input slack divided by $M_p$ and at most $s_p/(2(1+C_4) M_p^2)$, taking the smaller of these two quantities. All commands with changes $\tau_p Dc$ on the unit ball are legal. For $c,d$ in this ball the difference of the nonlinear responses minus its derivative at zero has norm at most $C_4\tau_p^2 M_p^2\|c-d\|_2$ by integrating the derivative along the segment. The reverse triangle inequality gives separation at least $\tau_p s_p\|c-d\|_2/2$. This proves (2).

For real summaries choose $p$ of order $L/\log L$ with sufficiently small prefactor that the coefficient in (2) is at least $\sqrt\epsilon$. If the encoder has fewer than $p^q$ real coordinates, its restriction to the unit sphere has an antipodal collision by Borsuk–Ulam. For these two commands the common answer is wrong by at least $\sqrt\epsilon$ for one command and some calibration. For finite-bit summaries, the unit ball has a packing at distance $3\sqrt\epsilon$ with at least $(1/(3\sqrt\epsilon))^{p^q}$ members by a volume comparison using a maximal packing. Any two such inputs require distinct code words. This proves the bit lower bound as well as the real lower bound in (1).

## Limits of this result

The constant in the lower bound involves a high-dimensional box and can be very small. The inputs in this construction use many scales of motion. No experimental result at finite sampling frequency is evidence for the asymptotic exponent by itself. A model allowed to see its calibration before reading a block, to reread the raw tokens, or to use prior information shrinking the calibration set to a lower dimensional surface may escape (1). In particular a fixed sensor with known alignment has none of this asymptotic cost. A flow with state-dependent damping or strongly nonlinear feedback need not admit the polynomial representation. The statement concerns the linear skew-symmetric subfamily and independent storage.
