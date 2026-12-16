# Exactly one scalar reading per parameter

15 December 2026. Research draft. [Fixed-order observations](switch_orders.md) · [Nonadaptive finite designs](switch_resets.md)

When we can choose the initial states and change the next experiment in response to earlier measurements, there is an exact answer for the required number of scalar readings. It also gives a way of **training a continuous-time recurrent model from one discrete clock**.

## Setting and result

Use $q$ commands in $d$ real coordinates with unknown generators $A_a$, $\|A_a\|_{\rm op}\le M$, and unknown final sensor $g$, $\|g\|\le1$. All generators are either skew or dissipative as in the [full-reset problem](switch_orders.md). A query specifies an initial row $x^\top$ of norm $\sqrt d$ and a forward order $w$. It returns just the final scalar $x^\top R_w g$, possibly in error. Here $R_w$ is the ordered product of $R_a=\exp(\tau A_a)$ with one fixed positive time $\tau$, chosen so $M\tau<\pi/2$. Future schedules may have arbitrary nonnegative times, including fractions of $\tau$, and arbitrarily many switches.

| Class | Scalar readings $p$ | Horizon power $L$ | Longest order if the empty order is available |
| --- | ---: | ---: | ---: |
| Orthogonal | $d+qd(d-1)/2$ | $d-1$ | $d-1$ |
| Contractive | $d+qd^2$ | $d$ | $d$ |

**Theorem.** A deterministic adaptive procedure uses at most $p$ queries. If each answer has absolute error at most $\epsilon$, its fitted recurrent predictor satisfies, for $H\ge1$,
$$
 \sup_{w,t:\,\sum_i t_i\le H}\|v(w,t)-\widehat v(w,t)\|
 \le C\min\{1,H^L\epsilon\}.
 \tag{1}
$$
The left side is the worst RMS over isotropic test starts. Neither a nondegenerate reachability matrix nor a known $\epsilon$ is required. If every query must have **positive duration**, the same count works with one extra token in the maximum length. The procedure uses one initial batch followed by at most $L$ adaptive batches. Coordinates for all queries in a batch can be chosen before any of its answers arrive.

The count $p$ is necessary in the worst case even with exact answers, arbitrary times, unbounded lengths and arbitrary deterministic adaptation. Both powers in (1) are sharp against arbitrary adaptive designs with bounded query lengths in elapsed time and bounded starting norm. With $s$ independent noisy readings and the same bounded variance and centering conditions as in the [main theorem](switch_orders.md#from-observations-to-the-rate), repeated measurements yield minimax worst-query RMS of order $\min(1,H^L/\sqrt s)$ against Gaussian noise. All constants are for fixed dimension, alphabet, norm bound and clock. The result is a stability statement about the predictor. Recovering all parameters accurately is impossible on some systems.

For example the budget for $d=4,q=3$ is 22 scalar readings for rotations and 52 for contractions. The budget can include several different starting directions on the same word. We assume exact control of those directions. [The extra token](switch_depth.md#hiding-one-length) for a nonempty order is necessary on one clock. The nonadaptive result with $2p$ generic readings uses a **single prescribed order** with continuously varying durations. It operates under different restrictions.

## How to choose the words

Use column propagation **backwards** from the sensor. Choose the root word $o$ empty, or one fixed letter if a nonempty experiment is required. We seek to extend words by **prepending** a command. At the root, use $d$ readings along $\sqrt d$ times the coordinate axes and divide by $\sqrt d$ to obtain a column $v_1$ approximating $R_o g$. Project onto the unit ball. Start a list of candidate words with this one entry.

At step $j$ select the candidate whose stored column has the largest distance $s_j$ from the span of the previously selected columns. Call its word $w_j$ and its stored column $v_j$. If all distances vanish, stop. Otherwise let $b_j$ be its unit residual. With $P_j$ projection on this new span, and $P_0=0$, we have
$$
 v_j=\sum_{i<j} h_{ij} b_i+s_j b_j,\qquad h_{ij}=b_i^\top v_j .
$$
For every command $a$ construct a column $u_{aj}$ approximately equal to $R_a b_j$ using the scalar queries below. Store the new word $aw_j$ with column
$$
 v_{aj}=\sum_{i<j}h_{ij}u_{ai}+s_j u_{aj}.
$$
Stop after at most $d$ selected columns. All earlier candidate columns retain their values, and ties can be resolved in a fixed order.

**Contractive case.** Measure $aw_j$ along all $d$ coordinate directions, giving $y_{aj}$ after the same normalization. Take $u_{aj}$ to be the unit-ball projection of
$$
 \left(y_{aj}-\sum_{i<j}h_{ij}u_{ai}\right)/s_j.
$$
There are at most $d$ rounds with $qd$ readings per round.

**Orthogonal case.** The $u_{ai}$ for fixed $a$ will be orthonormal. Let $U$ be the span of the first $j-1$. Put $c$ equal to the unit projection of $b_j$ onto $U^\perp$, using any unit vector there if this projection vanishes. Measure $aw_j$ only along an orthonormal basis of $U^\perp\cap c^\perp$. As before use $\sqrt d$ times each unit vector and divide its answer by $\sqrt d$. Form the vector in that subspace with these coordinates divided by $s_j$. Project it onto the ball of radius $\sin(M\tau)$ there, giving $r$. Set
$$
 u_{aj}=r+\sqrt{1-\|r\|^2}\ c .
$$
This needs only $d-j$ scalar answers per letter. The last vector needs none. Thus the initial $d$ queries and the triangular sum over the remaining rounds give the stated $p$. The choice of a **positive** square root uses the short clock.

## Why tiny residuals do not invalidate the estimates

The following deterministic bounds depend only on the dimension. Write $r_0$ for the number of selected columns. Let $U_a$ temporarily denote the map sending each $b_j$ to $u_{aj}$, zero on their orthogonal complement. It has norm at most $\sqrt d$, since every column has norm at most one. This map need not have been known at the start. Every stored child is exactly $U_a v_j$.

For $i<l\le r_0$ the maximizing rule implies
$$
 \|(I-P_{l-1})U_a v_i\|\le s_l,
$$
because all these children were already candidates when $l$ was selected. Consequently for dimension-dependent $C$,
$$
 \|(I-P_{l-1})v_j\|\le C s_l\quad (j\ge l),\qquad
 s_i\|(I-P_{l-1})U_a b_i\|\le C s_l\quad(i<l).              \tag{2}
$$
To see the simultaneous induction, go in increasing $l$. For that $l$, expand the previous display for $v_i$ in increasing $i<l$. All previous coefficients satisfy $|h_{ti}|\le C s_t$ for $t<i$ by earlier values of $l$. Subtracting those terms gives the second bound in (2). For the first bound start at $j=l$. Any later selected column already available at step $l$ obeys the bound directly. Every other one is a child $U_a v_j$ of a column selected at or after $l$. Expand the first $l-1$ coordinates using the second bound and $|h_{ij}|\le C s_i$ for $i<l$. The remaining part increases by at most $\sqrt d$. There are at most $d$ levels. In particular $s_j\le C s_i$ whenever $j\ge i$. The second bound holds also with $l=r_0+1$ and right side zero if selection stopped because every candidate lay in the span.

We next claim for every selected column and letter that
$$
 \|v_j-R_{w_j}g\|\le C\epsilon,\quad
 s_j\|u_{aj}-R_a b_j\|\le C\epsilon,\quad
 \|v_{aj}-R_aR_{w_j}g\|\le C\epsilon.                         \tag{3}
$$
The first follows from the root observation or an earlier child estimate. Assuming the bounds on earlier directions, (2) implies that $\sum_{i<j}h_{ij}u_{ai}$ differs from $R_a P_{j-1}v_j$ by $O(\epsilon)$. For contractions, nonexpansiveness of ball projection gives the middle bound and expansion gives the child bound.

For rotations, let $y=R_a b_j$. Then $\|P_U y\|\le C\epsilon/s_j$ by orthogonality of the true columns and the estimates on the preceding ones. The measured subspace is orthogonal both to $U$ and to $b_j$. On it the projection of $y$ has norm at most $\sin(M\tau)$ because the spherical arc traveled in one step has length at most $M\tau$. The measured projection divided by $s_j$ is within $C\epsilon/s_j$ of that of $y$ by the same subtraction argument. If $\epsilon/s_j$ is not small relative to the fixed constants, the claimed bound follows just from unit norms. Otherwise $y^\top b_j\ge\cos(M\tau)>0$ and $\|P_U y\|$ is sufficiently small that $y^\top c$ is positive and bounded below. The upper-hemisphere completion is Lipschitz there, and removing the small $U$ component costs $O(\epsilon/s_j)$. This proves the middle and then the child bound in (3). No error is divided by a residual in the final prediction guarantee.

## Reading a generator off the fitted columns

Complete the basis arbitrarily. For $j>r_0$ set $s_j=0$. The actual fit will use weights $s_j$. In the proof only, use weights $t_j=\max(s_j,\epsilon)$ and $T$ diagonal in this basis with those entries. It suffices to treat $0<\epsilon\le1$. Exact answers satisfy the same bounds for arbitrarily small $\epsilon$. Larger errors are covered by the prediction norm bound.

Take $c_0=e^{-M\tau}\cos(M\tau)>0$. Each true $R_a$ has symmetric part at least $c_0 I$. Indeed $\|e^{tA}b\|\ge e^{-Mt}$ for unit $b$, and the derivative of its normalized direction is an orthogonal projection of $A$ applied to a unit vector. Thus the change of direction is at most $Mt$ radians. Fit $V_a$ by minimizing
$$
 \sum_{j\le r_0}s_j^2\|V_a b_j-u_{aj}\|^2,\qquad
 \operatorname{sym}V_a\succeq c_0 I,\quad\|V_a-c_0 I\|_F\le\sqrt d .
$$
Here $\operatorname{sym}V=(V+V^\top)/2$. The true matrix is feasible since $\|R_a\|_F\le\sqrt d$ and $\operatorname{tr}R_a\ge d c_0$. Use (3) and the uniform matrix bounds to obtain $\|(V_a-R_a)T\|\le C\epsilon$.

For either $B=R_a$ or $B=V_a$,
$$
 \|T^{-1} B T\|\le C .
$$
Indeed upper triangular entries are controlled by $t_j\le C t_i$ for $j\ge i$. For row $l>i$ use (2) and (3) to get $s_i |b_l^\top R_a b_i|\le C(s_l+\epsilon)$, including the extension past a stopped list. Norm bounds handle $s_i<\epsilon$. The fitted discrete matrix has the same bound by its weighted error.

The principal logarithm preserves both weighted controls
$$
 \|T^{-1}(\log B)T\|\le C,\qquad
 \|(\log V_a-\log R_a)T\|\le C\epsilon.                       \tag{4}
$$
For example use a common fixed contour around the norm-bounded spectra in the open right half-plane. In scaled coordinates the resolvents are bounded on the contour by the adjugate formula and a uniform determinant lower bound. For the difference use the resolvent identity with the ordinary resolvent of $V_a$ on the left and the scaled one of $R_a$ on the right. Integrate against the scalar principal logarithm. The true logarithm equals $\tau A_a$ since every eigenvalue of $\tau A_a$ has imaginary part strictly between $-\pi$ and $\pi$. This argument includes matrices with defective eigenvalues.

Finally choose a generator $\widehat A_a$ minimizing the analogous weighted squared residual to $(\log V_a)/\tau$ under the original skew or dissipation and norm constraints. Both fits are convex. Again the true generator is feasible. We obtain
$$
 \|(\widehat A_a-A_a)T\|\le C\epsilon,\qquad
 \|T^{-1}A_a T\|\le C.                                      \tag{5}
$$
Taking the fits within additive $\zeta^2$ in the squared objectives changes every final error bound by replacing $\epsilon$ with $\epsilon+\zeta$. Fixed Frobenius bounds containing the truth also work, with the implied operator bound used to choose the clock.

When the root is empty take $\widehat g=v_1$. Otherwise undo its single step by the inverse fitted exponential and project onto the unit ball. For a zero first observation use the zero sensor. In either case $\|T^{-1}g\|\le C$ by the root estimate and bounded scaled inverse exponential. Equation (5) and variation of constants on this one fixed interval, also valid for the backwards step with a bounded constant, give $\|\widehat g-g\|\le C\epsilon$.

## All future schedules

For the true evolving sensor $z(u)$, the last bound on $g$ in scaled coordinates and the second part of (5) give
$$
 \|(I-P_{i-1})z(u)\|\le C t_i(1+u)^{i-1}.
$$
This is the [tail argument](switch_orders.md#propagation-without-an-inverse-condition-number) with an initial term at every level. The compression is dissipative and the forcing into the tail from column $j<i$ has coefficient at most $C t_i/t_j$. Multiply by the first part of (5) to get an instantaneous model discrepancy of at most $C\epsilon(1+u)^{d-1}$. For skew generators the last column is controlled by the preceding ones by transposition. Its norm is at most $C\epsilon/t_{d-1}$, so use the last **two** coordinates together and save a power of time. Integration through the fitted contractive flow proves (1). The proof remains valid if earlier answers, and therefore the later choices of commands and starts, depend adversarially on previous queries.

## Lower bounds and noise

Consider the open $p$-dimensional family with cyclic sensor and slack described in the [nonadaptive count argument](switch_resets.md#selecting-finitely-many-scalar-observations). Within that family distinct parameters give distinct full responses. An adaptive strategy can be discontinuous in its answers. Fix a transcript one reply at a time. On a connected smooth patch still possible after the earlier answers, the next query is fixed. Its response is analytic in the plant parameters. If constant on the patch it removes no dimension. Otherwise choose a point of nonzero tangential derivative and restrict to a smaller connected regular level patch. This loses exactly one dimension. With fewer than $p$ replies there is still a positive-dimensional family giving that same transcript, so some future response is undetermined. Variable stopping times with a uniform cap give the same conclusion by padding. This is a worst-case deterministic count.

The [two-point constructions](switch_orders.md#the-missing-order-and-the-horizon-power) have pointwise scalar difference bounded by $C\alpha/H^L$ on **every** query of bounded total time and bounded start norm. For adversarial error give the midpoint reply at every stage. For Gaussian noise apply the chain rule for relative entropy conditional on the common transcript so far. Total divergence over $s$ queries is at most $C s\alpha^2/H^{2L}$, also with randomized actions. Choosing $\alpha$ as in the main theorem proves the lower bounds. Similarly, if the maximum word length is below $L$, the missing-pattern obstruction defeats every adaptive strategy regardless of the number of observations.

For the upper bound repeat each requested scalar query $\lfloor s/p\rfloor$ times before passing its average to the next stage. The expected squared maximum measurement error is $O(1/s)$ for fixed $p$ by summing the conditional second moments. Use (1), with the bounded zero predictor for $s<p$. The dimension dependence of constants, including accumulated effects of greedy orthogonalization and taking logarithms, can be severe. This measurement count does not assert that a single noisy observation of each scalar gives a useful forecast.

## Relation to earlier problems

[Camlibel, van Waarde and Rapisarda](https://arxiv.org/pdf/2407.12509) use online input choices for minimum-length identification of a linear time-invariant model. [Shi, Mazhar and De Schutter](https://arxiv.org/pdf/2203.09862) study finite-sample bounds for switched systems with measured switching. [Weighted automaton learning](https://www.cs.ox.ac.uk/james.worrell/MA-learning.pdf) uses growing bases of responses, with equivalence queries in the stated procedure. [Sontag](https://sontaglab.org/FTPDIR/ident-experiments.pdf) gives generic experiment counts for analytic parameter families. The problem here gives chosen initial directions but only one scalar per reset, one fixed clock, no equivalence queries, and requires predictions for all future timings of a switched model. The count, robustness without a lower singular-value assumption and horizon powers need to be considered together. We make no priority claim for adaptive experiments, orthogonalization, or matrix logarithms in isolation.

## An exhaustive clock check

[Fixed versus adaptive designs](switch_adaptation.md) · [Protocol](switch_clock_fit.md) · [Scores](../results/sweeps/switch_clock_fit/scores.csv) · [Pairs](../results/sweeps/switch_clock_fit/pairs.csv) · [Algorithm tests](../tests/test_switch_active.py)

In four coordinates with three commands we fit both possible systems for each of 27 hidden rotation words and 81 hidden contraction words. There was one unknown orthogonal change of basis across all pairs. All scalar measurements were at unit step, with initial readings at zero allowed. In every pair, exactly **one** reading differed for rotations, and four for contractions. They were all taken on the hidden word. The two measurement transcripts agreed in the initial directions and commands requested. No answer differed on a different order.

| System class | Fits | Readings per fit | Largest error on the word | At half time | At 3.75 times |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rotation | 54 | 22 | $3.17\times 10^{-15}$ | $1.77\times 10^{-15}$ | $3.44\times 10^{-14}$ |
| Contraction | 162 | 52 | $2.19\times 10^{-15}$ | $1.98\times 10^{-15}$ | $3.33\times 10^{-15}$ |

Upper roundings of RMS errors over isotropic starts. Generator errors in joint Frobenius norm were below $1.2\times10^{-12}$. We saved and replayed all 9,612 requested scalars and all predictions exactly. The weighted regression used the direct feasible solution in all cases. Each fit and measurement simulation together took a median of about 2.83 ms on a single CPU thread. This example checks an algebraic construction at high precision. Under small timing errors or sensor noise, the weaker true separations could be difficult to measure.

The [implementation](../scripts/switch_active.py) takes a function of the commanded word and a batch of starts. In the first projection it uses Frobenius ball radius 2.1 instead of 2, still containing all admissible steps after subtracting $c_0I$. In the last projection it uses the same Frobenius radius for the generator, containing all four-dimensional generators with operator norm at most 1.05. The rank threshold $10^{-12}$ adds an absolute numerical tolerance to (1). The theoretical statement assumes exact arithmetic.
