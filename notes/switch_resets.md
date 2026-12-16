# A finite set of scalar resets for one fixed command order

15 December 2026. Research draft. [Coverage and horizon theorem](switch_orders.md)

The exponential number of reduced words in that theorem does not force an exponential number of calibration experiments in exact arithmetic. Under the same fixed dimension and bounded rates, let
$$
 p=\begin{cases}
 d+q d(d-1)/2&\text{orthogonal},\\
 d+q d^2&\text{contractive}
 \end{cases}
$$
be the number of real scalar parameters, including the unknown final sensor. Suppose now that the start row $x^\top$ itself is controllable on the sphere of radius $\sqrt d$. Test starts remain isotropic. Fix one order $a_1\ldots a_m$ covering the required subsequences. There is one of length $1+(q-1)L$.

**Result.** There is a single analytic curve of experiments, with every duration in $[1,2]$, such that **almost any $2p$ points on that curve** suffice for
$$
 \sup_{w,\sum t_i\le H}\|v(w,t)-\tilde v(w,t)\|
 \le C H^L\left(\frac1{2p}\sum_{j=1}^{2p}|y_j-\tilde y_j|^2\right)^{1/2}.   \tag{1}
$$
Here $y_j$ denotes just the noiseless scalar at the end of the fixed order for the indicated reset. The constant is finite for each such choice, uniform over **all pairs of admissible models**, and may be very poor. Fewer than $p$ scalar experiments with a fixed nonadaptive design cannot even determine all future responses in general. These are upper and lower bounds on the count, with a factor of two left between them.

For $d=4,q=3$, this gives 44 scalar experiments for the rotation family and 104 for contractions. The shortest individual orders have seven and nine tokens respectively. The count says nothing about sufficient numerical precision. A practical measurement scheme can require many more repetitions, better starts and a much wider range of durations.

## One common dial

Take $m+d$ distinct primes and let $b_i$ be their natural logs divided by the largest log. For a dial position $0<u<\log 2$ use
$$
 t_i(u)=e^{b_i u},\qquad
 z_j(u)=e^{b_{m+j}u},\qquad x(u)=\sqrt d\,z(u)/\|z(u)\|.
$$
Thus **every** initial coordinate and duration is determined by one scalar. The prime logs are rationally independent by unique factorization. More generally any positive rationally independent numbers bounded by one work.

If a vector-valued entire function $F$ of $m$ variables has $x(u)^\top F(t(u))=0$ on any open subinterval, it is identically zero. Multiply out the normalizer and continue the identity along the real axis. Expand at the origin in the duration variables. The exponents of $u$ in the resulting exponential series are
$$
 b_{m+j}+\sum_{i=1}^m\alpha_i b_i,\qquad \alpha_i\in\{0,1,\ldots\},\quad 1\le j\le d .
$$
They are all distinct and only finitely many are below any fixed bound. If any coefficient were nonzero, divide by its exponential at the **smallest** nonzero exponent and send $u$ to $-\infty$. Absolute convergence at zero in the dial variable permits the limit by domination and leaves that lone coefficient. This proves the assertion. The argument concerns population uniqueness. Stable continuation from finitely many noisy readings needs more.

## Compact parameters for normalized differences

For the fixed training order take $F(t)=v(t)-\tilde v(t)$. Every one-variable slice satisfies the joint characteristic equation of order $2d$ from the [derivative estimate](switch_orders.md#why-coverage-gives-quantitative-control-of-derivatives). Denote its companion matrix for position $i$ by $B_i$. Collect all vector derivatives at zero
$$
 J_\alpha=\partial_1^{\alpha_1}\cdots \partial_m^{\alpha_m}F(0),
 \qquad 0\le \alpha_i<2d .
$$
All entries of $J$ and of the $B_i$ are polynomials in the two systems' parameters. Applying the ordinary initial-value formula one coordinate at a time gives
$$
 F(t)=\sum_\alpha J_\alpha\prod_i(e_1^\top e^{t_iB_i}e_{\alpha_i+1}).
$$
If $J=0$, (3) of the coverage proof holds with right side zero. Otherwise normalize $J$ by its Euclidean norm. Take the closure $\mathcal K$ of the tuples $(B_1,\ldots,B_m,J/\|J\|)$ for such pairs. This is a compact set. Each tuple gives an entire function by the same formula. Its listed derivatives still have joint norm one at every limit point. In particular no function in this enlarged family is identically zero.

The set $\mathcal K$ is semialgebraic of dimension at most $2p-1$. Indeed the parameter constraints are polynomial equations and inequalities, using positive semidefinite tests for the norm and dissipation bounds. The two sensors can be divided together by the norm of their concatenation before taking this image, since $J$ scales linearly and neither companion matrix changes. The normalized sensor pair lives on a $(2d-1)$-sphere. The map to tuples is semialgebraic on the region $J\ne0$, and taking its image and closure cannot increase dimension. This uses standard projection, stratification and dimension results, for example [Coste, §§3.3–3.4, Proposition 3.16 and Theorem 3.18](https://users.fmf.uni-lj.si/cimpric/courses04/seminar/SAG.pdf#page=57).

## Selecting finitely many scalar observations

For each tuple $b\in\mathcal K$, write $R(b,u)$ for the scalar on the curve. It is real analytic in the matrix and tensor entries and $u$. At every zero in $u$ some positive-order derivative is nonzero, by the dial argument. Consider simultaneous zeros at $k=2p$ proposed observations.

Partition $\mathcal K$ into smooth semialgebraic strata and the zeros by their $k$ positive integer orders $n_j$. At each such point apply the implicit function theorem to
$$
 \partial_u^{\,n_j-1}R(b,u_j)=0,\quad 1\le j\le k .
$$
The derivative matrix in the $u_j$ is diagonal and nonsingular. Thus the simultaneous zeros of those multiplicities are locally contained in the graph of a smooth function of the stratum variable. Its dimension is at most $2p-1$. A countable collection of coordinate neighborhoods suffices, with only countably many multiplicity choices. The projection of this set onto $\mathbb R^{2p}$ therefore has Lebesgue measure zero, by the null measure of smooth images of lower-dimensional charts.

For every remaining choice of dial positions the norm of the $2p$ evaluations is strictly positive on the whole compact set and has a positive minimum. Undoing normalization bounds $\|J\|$ by a constant times the RMS in (1). Extract all products up to length $L$ directly from $J$ by subsequence coverage. Apply the propagation proof of (1) in [the main result](switch_orders.md). This yields (1) here. In particular this argument includes limiting pairs arbitrarily close to a rank loss. Injectivity on just the unnormalized, distinct pairs would not by itself establish a uniform Lipschitz bound.

For the lower count take a nonempty open set in parameter space where $g,A_a g,\dots,A_a^{d-1}g$ span $\mathbb R^d$ for each command. For skew matrices use distinct nonzero speeds on rotation planes and one zero direction if $d$ is odd, with a nonzero sensor component in each plane and any zero direction. Over the complex numbers the resulting Krylov determinant is a Vandermonde times nonzero components. For contractions use strictly negative distinct diagonal entries, then an open neighborhood in all matrix coordinates. Use bounds with slack. The full predictions as functions of the start and time determine every column $e^{t A_a}g$. The derivatives at zero determine $g$ and each matrix by its action on this basis. Thus any successful fixed design must inject an open subset of $\mathbb R^p$ continuously into its scalar readings. Fewer than $p$ contradict invariance of domain, by padding with zeros into dimension $p$.

## Noise and attribution

For a fixed successful design and $N\ge 2p$, repeat each reset as evenly as possible with independent centered bounded-variance errors. Fit any model within $N^{-1/2}$ of minimizing the unweighted RMS residual to those means. Equation (1) then gives worst-query RMS at most $C\min(1,H^L/\sqrt N)$. The lower construction in the main theorem is pointwise at bounded starts and bounded total training time, so also gives this order for the fixed design. Constants are conditional on the chosen dial positions. A random conditioning constant need not have a finite moment.

[Sontag](https://sontaglab.org/FTPDIR/ident-experiments.pdf#page=1) already showed that $2r+1$ generic experiments suffice for exact identification up to indistinguishability in analytic settings. [Amir et al., Theorem 3.4 and the general finite witness theorem](https://arxiv.org/pdf/2306.06529#page=5) also use low-dimensional analytic families to obtain finite witnesses. Neither the generic dimension argument nor a linear experiment count alone is a priority claim. The ingredients needed here include the single-order information criterion, a one-dimensional curve with no identically missing component, a finite polynomial description of **normalized** analytic differences, and the horizon exponent for arbitrary subsequent switching.
