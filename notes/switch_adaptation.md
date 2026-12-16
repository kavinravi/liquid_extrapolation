# How much does choosing the next command buy?

15 December 2026. Research draft. [Model](switch_orders.md) · [Adaptive construction](switch_active.md)

Use the full controllable start model with $q\ge2$ commands, $d\ge2$ coordinates and one scalar per reset. Put $L=d-1$ for rotations and $L=d$ for contractions. A token is one commanded interval, with its own clock value. Count repeated tokens separately. A design is *fixed* if it chooses all orders, times and initial directions before it sees any answers. Let $m$ be the maximum number of training tokens per query.

## A separation at matched depth

Assume the empty word is allowed and $m=L$. The following are exact worst-case identification results in noiseless arithmetic. A fixed design with a single short clock must use **exponentially many scalar measurements**, while the [adaptive algorithm](switch_active.md) uses one per parameter. Here $q$ is fixed as $d$ grows.

| Design | Minimum number of scalar observations |
| --- | ---: |
| Adaptive with one fixed step, $0<M\tau<\pi/2$ | $p$ |
| Fixed with one such step | between $d(q^L+L)$ and $d(q^L+1+\sum_{j=0}^{L-2}q^j)$ |
| Fixed with arbitrary positive times | at least $d q(q-1)^{L-1}$ |

Here $p=d+qd(d-1)/2$ or $p=d+qd^2$ respectively. With three commands and four coordinates, rotations use **22** adaptive queries versus **120–128** in a fixed single-clock design. Contractions use **52** versus **340–380**, narrowed to **340–364** when $LM\tau<\pi/2$. Fixed designs can do much better by allowing longer training orders and varying the durations. The lower bounds already imply a separation with arbitrary times for $q\ge3$ and this depth cap.

The fixed clock upper bound in the table keeps only one repeated order at length $L-1$ and every order at the remaining lengths. [The depth argument](switch_depth.md) proves the additional $dL$ lower bound, sufficiency of this list and a different list with count $(1+o(1))d q^L$ when the clock may be chosen short enough. Both supply the answers to all possible adaptive queries with a dimension-dependent stability constant. If every query must be nonempty at a fixed step, the minimum feasible cap is $L+1$, even with adaptation.

For arbitrary times, a fixed upper bound at length cap $L$ is $2p q(q-1)^{L-1}$, by using [generic scalar resets](switch_resets.md) separately on each reduced order. Normalizing jets on one order works even if its jets are identically zero for some pairs. For such pairs the inequality controlling its jets is automatic. Combining all orders then provides the required product bounds.

## Hiding an arbitrary word on one clock

Choose any word $w$ of length $L$. Include **all** words here, even those with adjacent repetitions. Write the letters in reverse as $a_1,\ldots,a_L$ so the column starts at $g=e_1$. We construct a pair with the following properties.

1. On the clock grid, the difference is zero unless the tested order contains $w$ as a subsequence.
2. At every grid order, any difference is parallel to $e_d$.
3. At $w$ itself the difference is nonzero.

**Rotations.** Let $G_i$ be a rotation by a common small positive angle from $e_i$ toward $e_{i+1}$. In the other model reverse just the angle on the last edge. Define the step for a letter $a$ as
$$
 R_a=\prod_{i:a_i=a}^{\text{increasing }i}G_i .
$$
On a column the largest index acts **first**. In one token the last possible occupied coordinate can increase by at most one. Reaching coordinate $d$ requires all the specified letters in order. At $w$ its amplitude is the product of the sines, and the two signs are opposite. Moreover the two families are conjugate by reflection of the last coordinate, which fixes the initial sensor. This proves all three properties. The steps are real orthogonal and near the identity. The principal logarithms divided by $\tau$ are real skew and have norm below $M$ for sufficiently small fixed angle. Contiguous identical commands cannot make two forward moves in **one** of these particular discrete steps, even though the continuous generator may couple distant coordinates.

**Contractions.** Choose $\gamma\in(e^{-M\tau},1)$ and the discrete matrices
$$
 R_a=\gamma\left(I+\xi\sum_{i<d:a_i=a}e_{i+1} e_i^\top
                   -\beta\xi\,\mathbf 1_{a_d=a}\, e_d e_d^\top\right),
 \qquad\beta\in\{0,1\}.
$$
At $\xi=0$ the logarithms divided by $\tau$ are strictly dissipative with slack in the norm bound. Both properties persist for sufficiently small $\xi>0$ by continuity. Each step has at most one forward edge per coordinate. A change can first occur only after reaching $d$ and taking the last letter. The last coordinate difference then has magnitude $(\gamma\xi)^d$ on the indicated word and never propagates into earlier coordinates.

Now fix any scalar design on this grid. For **each** $w$, the starting directions of queries whose orders contain $w$ must span all of $\mathbb R^d$. Otherwise rotate the entire pair so that the last axis is orthogonal to those starts. It agrees on every measured scalar, and disagrees on a future response. At $m=L$ the sole possible covering word is $w$ itself. Summing over $w$ proves the $d q^L$ lower bound.

With arbitrary times use the disjoint rotation edges in the [continuous lower construction](switch_orders.md#the-missing-order-and-the-horizon-power) on **reduced** words. Reverse the final rotation sign for the skew pair, so the reflection argument applies at every time. For the contraction count take the continuous generators $A_a=-\gamma I+\xi\sum_{i<d:a_i=a}e_{i+1}e_i^\top-\beta\xi\,\mathbf 1_{a_d=a}e_de_d^\top$ with $0<\gamma<M$ and small $\xi$. The perturbation of $-\gamma I$ has square zero before the possible damping term, which acts on a separate coordinate within its command since the word is reduced. Thus one interval still makes at most one move. The last axis is invariant under all commands. The difference is confined to it, and is nonzero on the required word with all durations positive. This proves the third row. The construction for statistical loss below uses rotations with terminal damping instead, to avoid decay of the signal through a long chain.

## Two fixed training orders suffice at half the total span of opposite cycles

![Best possible coverage and the optimal asymptotic training length with adaptive batches](../results/sweeps/switch_adaptation.png)

Allow freely varying positive durations within each order. A single order must have at least $1+(q-1)L$ tokens, as [shown earlier](switch_orders.md#how-many-tokens-in-one-training-order). If **two** orders are allowed, the exact minimum of their maximum lengths is
$$
 m_2=\left\lfloor\frac{qL+1}{2}\right\rfloor .
$$
Use the periodic orders $1,2,\ldots,q,1,2,\ldots$ and $q,q-1,\ldots,1,q,\ldots$, truncated at $m_2$. For any reduced target word, greedily embed it in both infinite orders. The two first positions sum to $q+1$. For each next letter the forward distances in the two cycles sum to $q$, since consecutive letters differ. Thus the two finishing positions sum to $qL+1$. At least one does not exceed $m_2$. For $q=3,L=4$, **ABCABC** and **CBACBA** suffice, whereas any single order needs nine tokens.

For necessity, generate a uniform reduced target of length $L$. In any fixed order the first waiting distance stochastically dominates a uniform variable on $1,\ldots,q$. The next one, conditional on the past, dominates a uniform variable on $1,\ldots,q-1$. Indeed the possible first occurrences occupy distinct positions. Missing letters have infinite wait. Couple sequentially by rank, giving independent uniform lower bounds. Therefore the greatest possible fraction of reduced words covered by one order of length $m$ is
$$
 F_q(L,m)=\Pr\{U_q+U_{q-1}^{(2)}+\cdots+U_{q-1}^{(L)}\le m\},
$$
where every variable is independent and $U_k$ is uniform on the integers $1,\ldots,k$. A periodic order attains equality at every step. This sum is symmetric about $(qL+1)/2$ and has positive mass at every integer in its support. Below $m_2$ its cumulative probability is strictly below $1/2$. Two orders cannot cover all targets.

A fixed list at length cap $m$ thus needs at least $1/F_q(L,m)$ orders and at least $d/F_q(L,m)$ scalar readings. For $q\ge3$ and $m\le(q/2-\eta)L$ with fixed $\eta>0$ this grows exponentially in $L$ by bounded-variable concentration. In particular the reduction from one order to two occurs at a sharp boundary on the linear scale. At or above $m_2$ one can use $2p$ generic scalar experiments **on each** of the two orders. This yields the uniform horizon guarantee using $4p$ readings. The constants can depend badly on the chosen times.

For one fixed clock with repetitions in the target, replace all waiting distances by independent $U_q$ in the counting bound. Call that probability $F_q^*(L,m)$. Each query covers at most that fraction of all $q^L$ words, and each word needs at least $d$ covering queries by the last-axis argument. The lower bound becomes $d/F_q^*(L,m)$. It is exponential for $m=L+1$ too, so forbidding empty experiments and giving the adaptive procedure one extra token does not remove the separation.

## Some adaptation is necessary even with parallel measurements

Count one round as a batch whose queries may depend on all **previous** batches. On the fixed clock at $m=L$, for fixed $q\ge2$, deterministic designs with a number of queries polynomial in $d$ require at least $\Omega(\log d)$ rounds for exact identification. The same statement holds with free timings for $q\ge3$. With free timings the leading constant is sharp, as shown next.

For either hidden chain the reply to a query whose reversed order omits a specified prefix $a_1,\ldots,a_j$ as a subsequence is independent of the **rest** of the path. This remains true for a general start, since we follow the sensor column. In the single-clock rotation construction later-index factors within a letter have already acted when the frontier advances. In the free-time construction consecutive path edges have different labels, so one token cannot advance twice. In both cases the final binary choice remains invisible until all $L$ symbols have been matched. For the argument fix the coordinate basis, common edge angle or speed, and any other constants independently of the unknown path.

Suppose $h$ letters have been fixed so far and $s=L-h$ remain. In any of the next queries, after embedding that prefix greedily there are at most $s$ positions left. Take a random continuation of $j=\lceil(1-\rho)s\rceil$ more letters. On the fixed clock let $b=q$ and sample uniformly from all letters. For free times let $b=q-1$ and sample uniformly among the admissible next letters, using all $q$ on the first step. The chance that a given reversed query contains the longer prefix is at most
$$
 \Pr\left\{\sum_{i=1}^j U_b^{(i)}\le s\right\}\le e^{-c_b s},
$$
choosing $0<\rho<1-2/(b+1)$ and some $c_b>0$. This is the same waiting-distance calculation and Hoeffding's bound. Whenever the number of queries in this batch is below $e^{c_b s}$, some continuation is missed by the entire batch. Choose it, fix the corresponding answers and leave $\lfloor\rho s\rfloor$ letters free. Even if that is zero, the last sign or damping bit remains free because no whole path was traversed.

With $d^{O(1)}$ total queries this argument works in every round that starts with more than a sufficiently large multiple of $\log d$ letters remaining. Iterating the floor recurrence leaves at least $\rho^r L-1/(1-\rho)$ after $r$ such rounds. The claimed lower bound follows. For a fixed number of rounds it also gives an exponential lower bound on the number of queries. It concerns exact worst-case identification. The smallest signal in a single-clock construction may be extremely small.

## The optimal number of rounds with freely varying times

**Theorem.** Fix $q\ge3$. Among deterministic exact identification procedures with $d^{O(1)}$ scalar queries and cap $m=L$, the optimal leading round count as $d$ grows is
$$
 \frac{\log d}{\log(q/(q-2))}\,(1+o(1)).
$$
Precisely, the liminf of rounds divided by $\log d$ for **every** such procedure is at least $1/\log(q/(q-2))$, and there is a procedure attaining this ratio. Its fitted predictions retain the uniform $C H^L\epsilon$ error bound for bounded answer errors, with a dimension-dependent constant. For $q=2$ the two alternating orders of length $L$ suffice in one batch.

For the lower bound, the previous argument takes $b=q-1$. Let $\rho$ approach $1-2/q$ from below after taking the liminf. We need to simulate many of the adaptive algorithm's rounds at once for the reverse inequality. The key is that a **fixed suffix plays the role of an unknown sensor**, of norm at most one.

Measure the root in the first batch, along with the first prefix queries below. Suppose we have simulated $h$ rounds of the adaptive algorithm after that root, so every outstanding candidate suffix $w$ has length at most $h$. Initially use just the root itself. There are at most $1+qh$ candidates. Put $s=L-h$ and $j=\lfloor 2s/q\rfloor$. While $j\ge1$, do the following in **one physical batch**.

1. For each outstanding suffix, hold its clock and letters fixed. Prepend either of the two opposite cyclic orders for coverage through $j$. Their lengths are $\lfloor(qj+1)/2\rfloor\le s$. Take $2p$ generic reset and timing samples for each, varying only the prefix durations and starts as in the [finite design](switch_resets.md). All actual orders meet the cap $L$.
2. For each suffix separately fit an admissible system with a free sensor by minimizing discrepancy to these $4p$ readings. The true system with sensor $R_wg$ is feasible. A minimizer exists by compactness. The normalized derivative bounds therefore control every product discrepancy through $j$ on this **prefix** problem by $C\epsilon$.
3. To predict short prefixes use the finite design for the actual **orders** required by the simulation. Here one must control entire exponentials, not only product derivatives through $j$. The two prefix orders contain the reduction of every prefix of at most $j$ tokens. The normalized jet bound controls the response difference on each entire compact duration box, including zero and times up to $j\tau$, by its companion formula. Merge repeated letters, assign the resulting times in an embedding and set unused slots to zero. The fitted model now answers any scalar query with that suffix and at most $j$ prepended tokens to $C\epsilon$, including starts chosen after the batch.
4. Simulate the next $j$ rounds internally using those predictions. Every required word extends one of the previously outstanding candidates by at most $j$ letters. Newly created candidates can therefore be handled even though they were unknown when the batch started. The original [stability proof](switch_active.md#all-future-schedules) permits errors depending on the transcript. No common choice among the provisional fitted systems is required.

Increase $h$ by $j$ and repeat. If $j=0$, spend the remaining $O(q)$ rounds on ordinary adaptive measurements. The recurrence for $s$ is $s\mapsto\lceil(1-2/q)s\rceil$. It reaches a constant in $\log L/\log(q/(q-2))+O_q(1)$ batches. At most $4p(1+qL)$ measurements per batch suffice. The prefix designs can be fixed in advance for every needed length, with no dependence on the unknown suffix sensor. This proves the upper bound. It concerns the number of measurement rounds. The intermediate parameter fits can be computationally expensive.

The leading result also holds if every query must be nonempty and the cap is $L+1$. Use a one-token anchor for the upper bound. In the lower bound there is one extra position when embedding the random continuation. For each fixed $\rho<1-2/q$ the same exponential estimate with a smaller positive constant holds for all sufficiently large $s$.

### The depth and round trade-off

Write $\beta=1-2/q$ and allow a cap $m\ge L$, including the empty word. With $r$ fixed physical batches, the smallest possible **leading ratio** $m/L$ for a polynomial number of scalar readings is
$$
 c_r=\frac{1}{1-\beta^r}.
$$
For instance with three commands one batch needs a ratio of $3/2$, two batches $9/8$, and three $27/26$. With a one-token anchor add one to the sufficient cap. This is an asymptotic result about a growing dimension, with a stronger finite statement for the one-batch, two-order case above.

In the upper argument set $s=m-h$, and at each batch simulate up to $\lfloor2s/q\rfloor$ levels, stopping when $L$ levels have been reached. After $r$ batches the attainable depth is at least $m(1-\beta^r)-1/(1-\beta)$ unless all levels were already reached. Rounding $m$ above $c_r L$ by a suitable constant therefore suffices. In the lower argument use the same $s=m-h$ and any $\rho<\beta$ sufficiently close to $\beta$. When $m\le(c_r-\eta)L$ with $\eta>0$ fixed, $m(1-\rho^r)+1/(1-\rho)<L$ by a linear margin for large $d$. The hidden prefix can be extended in every batch, leaving part of the word untouched, unless the number of queries grows exponentially.

At the strict cap $m=L$ the number of batches can also be located up to an **additive** constant:
$$
 \frac{\log(d/\log d)}{\log(q/(q-2))}+O(1).
$$
For the upper bound, as soon as the remaining depth is $O(\log d)$, gather every possible extension of each outstanding candidate through that depth on the fixed clock with $d$ coordinate starts in one last batch. There are polynomially many. Simulate the rest using linearity in the start. For the lower bound assume a total query budget $d^C$. At remaining depth $s\ge C_0\log d$ expose $j=\lceil2s/q+B\sqrt{s\log d}\rceil$ letters, taking $B$ large as a function of $C,q$ and $C_0$ sufficiently large that $j\le s$. The waiting-time tail in the batch argument is at most $d^{-C-3}$ by Hoeffding's inequality. There is again an extension missed by every query. The new remainder $s'$ satisfies
$$
 s'\ge\beta s-B\sqrt{s\log d}-1,\qquad
 \sqrt{s'}\ge\sqrt{\beta}\sqrt s-B'\sqrt{\log d}.
$$
The second inequality follows by subtracting square roots and bounding the denominator below by $\sqrt{\beta s}$. Iterate it. Whenever $\beta^r L$ exceeds a sufficiently large multiple of $\log d$, all $r$ rounds of concealment are possible. This proves the matching bound, with a constant depending on the polynomial budget for the lower inequality.

## Statistical interpretation

For the reduced-word obstruction, there is a separate conclusion with order-one loss, arbitrary durations and randomized **nonadaptive** designs. Use a uniformly random reduced path and a fair hidden bit. For a list of $s$ random queries fixed independently of the plant, the chance that any order contains the required pattern is at most $s F_q(L,m)$. With no such order the transcript is independent of the bit even without observation noise. Test at the hidden word, with time $\pi/(2\lambda)$ per rotation edge and $1/\lambda$ for a final damping, for fixed $0<\lambda\le M$. The two possible test columns are separated by 2 for rotations and $1-e^{-1}$ for contractions. Thus for $s F_q(L,m)\le1/2$ some plant and a test of elapsed time $O(d/M)$ incur constant RMS error. The test may reveal the path to the predictor and still cannot reveal the bit. This lower bound does not make the constants of the active procedure dimension-free.

The same constant loss applies to randomized policies below the free-time round bounds, even with independent additive observation noise. For clarity, simulate each batch using only the currently exposed prefix of a uniform random path, extending that prefix by the specified $j$ letters **after** the queries are chosen. If a query matches that extended prefix, mark failure of the simulation and give arbitrary simulated answers. Otherwise all answers are determined by exposed letters and independent noise. Future unexposed letters are independent of this simulation conditional on the last revealed letter. The conditional chance of a match in any batch satisfies the same union bound. The probability of any simulation failure tends to zero for polynomial budgets under the fixed-ratio lower bound and is at most $d^{-3}$ under the additive-constant argument. Up to the first failure the transcript couples exactly to the real experiment. On success both signs or damping choices remain possible with equal probabilities. Averaging over the path and bit then proves the worst-case assertion.

## Related work

Counting the fraction of targets covered by a supersequence is related to [Lenz et al. on covering codes](https://cmrr-star.ucsd.edu/static/pubs/Covering_Codes_Using_Insertions_or_Deletions.pdf) and [Xie, Sun and Ge](https://arxiv.org/pdf/2606.15379). [Kaznatcheev and Panangaden](https://arxiv.org/pdf/2011.10498) study active learning of weighted automata over a finite field with membership and equivalence queries. Here there is no oracle providing counterexamples, and the hidden-word systems must be time samples of bounded real continuous generators. We do not assume the extremal subsequence counts are new. The distinction between a continuous training box and a fixed clock matters even though all test times can vary continuously.

## Numerical checks

The [counting script](../scripts/switch_cover.py) gives [4,674 coverage counts](../results/sweeps/switch_coverage.csv). [Tests](../tests/test_switch_cover.py) enumerate all orders for small problems and check the iterative depth bound. For both continuous classes in dimension four, the [clock witnesses](../results/sweeps/switch_clock.csv) cover every word including repetitions. We checked each discrete step by exponentiating its principal logarithm and checking the generator conditions. In 7,290 word comparisons, exactly one order of the permitted length distinguished each pair. The three-letter case differed by .03660 and the four-letter case by .00002401. The [adaptive predictions](switch_active.md#an-exhaustive-clock-check) give a complementary numerical example.
