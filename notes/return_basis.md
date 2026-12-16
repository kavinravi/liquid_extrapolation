# How many changes of operating mode teach all the longer patterns?

16 December 2026 UTC · [Sensor model](gain_probe.md) · [Indistinguishable devices](../scripts/return_witness.py) · [Construction](../scripts/return_basis.py) · [Simulator checks](../tests/test_return_basis.py) · [Results](../results/sweeps/return_basis.csv)

Imagine identifying a sensor with two operating modes. We can hold either mode for as long as we like, vary the command, switch the mode and record the response continuously. Does unlimited information from tests with one switch suffice for a forecast in which the mode switches back?

**No.** Two legal sensors have exactly the same input-output map on all such tests. One is the other with the two mode labels exchanged. The first switch back can separate them even under the bounded reading errors in our earlier example. For the same sensor family, clean measurements of one form of return pattern determine every finite switching pattern. The number of mode changes needed depends on the structure of the sensor. No bound on the number of components in a mixture is needed.

## A small example of completion

Use a sensor from the original family, from rest, with the command set to one throughout. Each character in a binary word is one interval of the same duration. Write $R(w)$ for the reading at the end. One identity is
$$
R(101)=R(011)+R(100)-R(010).
$$
The last term is the one needed observation with two switches. Knowing the first two without it is insufficient. A less local identity is
$$
R(10101010)=R(10000000)-R(01000000)+R(01100000)-R(00110000)
+R(00111000)-R(00011100)+R(00011110).
$$
Every word on the right groups all the ones together.

At 32 intervals, run all **529** word patterns with a single contiguous group of ones, including the all-zero pattern. Record each prefix. This gives the exact response to **4,294,967,296** mode patterns and any piecewise-constant command levels on that grid. A formula for one endpoint uses at most 32 terms for a step. This is an extrapolation in the number and order of mode changes. The calibration and prediction horizons can be equal. It requires clean observations. At this length the underlying measurements can be extremely redundant at any practical noise level.

## A pair that hides a return

A direct component follows $\dot z=a_m(u-z)$, reporting $z$. A cascade adds $\dot y=b(z-y)$ and reports $y$. The observed instrument averages its components with fixed nonnegative weights. Use the following eight components. Divide masses by 12,902. For the second device swap $a_0$ and $a_1$ in every row.

| Mass | First rate in mode 0 | First rate in mode 1 | Second rate |
|---:|---:|---:|---:|
| 2,912 | .4 | 1 | 3.6 |
| 351 | .4 | 6 | direct |
| 288 | .4 | 6 | 3.6 |
| 3,276 | 1 | .4 | direct |
| 756 | 1 | 3.6 | direct |
| 405 | 6 | .4 | 1 |
| 819 | 6 | 3.6 | direct |
| 4,095 | 6 | 3.6 | 1 |

These masses came from a linear program over a finite grid, followed by a rational nullspace calculation. We check them directly. Write $h=1-z$ and $g=1-y$ during a unit step. In a single mode for time $t$, with $a=a_m$,
$$
 h'=e^{-at} h,\qquad g'=e^{-bt}g+\frac{b}{b-a}(e^{-at}-e^{-bt})h.
$$
The primes denote new values. Start both deficits at one. For a direct component use only the first equation. For each order 01 and 10, expand and collect terms by their two exponential rates. The [verifier](../scripts/return_witness.py) compares all coefficients exactly over the rationals. They agree. This covers all positive durations, including the limit of zero, and therefore the entire observation trace. For arbitrary command levels superpose the steps at all changes of level. Their suffixes also have at most one switch. An adaptive procedure restricted to one switch per experiment, with a fresh start each time, sees the same data even at zero noise.

Now apply $+1$ for .325 in each of 010. The [integer enclosures](../results/sweeps/return_witness.json) place the two readings in $(.55739659,.55739660)$ and $(.54148479,.54148480)$. A threshold at .55 distinguishes the devices with any final error of at most .005. The order 101 reverses the answer. A prediction based on arbitrarily many one-switch traces has worst-case absolute error greater than .007955 here. The threshold identifies this pair only. It does not reconstruct a general sensor in noise.

## A sharp count for cascades

Let a component be a chain with $r\ge1$ stages, each approaching the previous stage at a positive finite rate depending only on the current binary mode. Stage one approaches the command. Read out the last stage. Within an elementary device the $2r$ rates can range independently over nonempty open intervals. In the **shared** case just the last rate is the same in both modes, leaving $2r-1$ independent rates. Shared here means between modes within one device. The value can differ across devices.

Use an arbitrary finite convex mixture of these components. All begin at rest. Denote the number of independent rates by $s$. Assume that every observation is exact and that the times at which modes or commands change are known.

1. On a fixed positive interval grid of $n$ steps, the smallest number of training traces of at most $n$ steps needed in the worst case for exact prediction is
$$
 D(n,s)=\sum_{k=0}^{s-1}\binom{n}{k}.
$$
A trace gives a scalar observation at the end of each grid step. Use $\binom{n}{k}=0$ for $k>n$. The training inputs can be chosen adaptively. The number is also the dimension of the space spanned by the endpoint response functions of a unit step at length $n$.
2. Given arbitrary observation times and all durations, the smallest maximum number of **mode runs** needed is $s$, hence $s-1$ changes. The upper bound uses one orientation of an alternating template, starting in mode 0, with zero durations allowed. The lower bound holds even if every experiment with fewer runs is supplied with continuous observations and arbitrary changes in command.

| Chain | Independent rates | Changes needed | 8-step traces | 32-step traces |
|---|---:|---:|---:|---:|
| Direct, independent modes | 2 | 1 | 9 | 33 |
| Two stages, shared last | 3 | 2 | 37 | 529 |
| Two stages, independent modes | 4 | 3 | 93 | 5,489 |
| Three stages, shared last | 5 | 4 | 163 | 41,449 |

The upper bounds continue to hold for linear combinations including signed readouts. Adding direct devices to the shared two-stage family changes neither bound, as their step responses depend only on the total time spent in each mode. A bound on the number of devices, a known dictionary, observed hidden states or further equations on rates can change the lower bounds.

## Proof of the upper bounds

During a unit step the vector of deficits evolves homogeneously. In mode $m$ for time $t$ the transition is $T_m(t)=\exp(tA_m)$, where the lower bidiagonal generator has entries
$$
(A_m)_{jj}=-a_{jm},\qquad (A_m)_{j,j-1}=a_{jm}\quad (j>1).
$$
The initial vector is all ones. The deficit at the output is the last coordinate of the product applied in chronological order, latest factor on the left. Every transition is lower triangular. The difference of the two orders of a pair of factors, their commutator, is strictly lower triangular. A product containing $r$ such differences, even with arbitrary lower triangular factors interspersed, vanishes. Each difference pushes every basis direction down by at least one coordinate.

Count a leading 1 as a change from an implicit 0. If $d$ counts occurrences of 10 and $e$ is the final symbol, the change count is $2d+e$. Our training set contains precisely the words for which $2d+e<s$. Choose the positions of the changes among $n$ positions. This gives $D(n,s)$ distinct words, and each shorter training word can be extended to length $n$ by repeating its last symbol.

* If there are at least $r$ occurrences of 10, choose any $r$ of them. These pairs cannot overlap. Replace each pair of transitions in the product by the difference between the original and swapped orders. Expand the resulting zero product. The original word is the sum over the nonempty subsets of swaps with sign $(-1)^{1+\text{number of swaps}}$. Every term has fewer inversions, meaning pairs with a 1 earlier than a 0.
* In the shared case there is one more reduction. If $d=r-1$ and $e=1$, use the $r-1$ pair differences, and replace the final 1 by the difference between final modes 1 and 0 at the same duration. The pair differences leave only the last coordinate. The two final actions agree on that coordinate. Expand again. Terms with a changed last symbol have fewer ones. Terms with unchanged symbol have fewer inversions.

In both identities the coefficients sum to one, so they apply to step readings as well as deficits. Induction on the number of ones and then inversions terminates on the training set. This construction preserves the duration of each symbol and works for arbitrary positive interval lengths. Merge consecutive intervals in the same mode by the semigroup law. At most $s$ alternating slots starting with 0 suffice, with a possibly empty initial slot. For a level sequence $u_i$, let $u_0=0$. Linearity from rest gives the endpoint
$$
\sum_{i=1}^n (u_i-u_{i-1}) R(m_i\ldots m_n).
$$
Each suffix uses its own durations. Prefix observations on the training set give the requisite shorter step responses on the grid. Earlier endpoints use the same rule.

### Direct formula for a two-stage forecast

Let $X,Y$ denote total durations in modes 0 and 1. Begin with $R(0^X1^Y)$. Process runs from the start. For a run of zeros of duration $h$, suppose the durations so far, excluding this run, are $x,y$. Let the remaining durations after this run be $z,t$ in modes 0 and 1. Add
$$
 R(0^x1^y0^{z+h}1^t)-R(0^{x+h}1^y0^z1^t).
$$
With a shared final rate, replace the suffix durations $(z,t)$ in this expression by $(z+t,0)$. Exponents here are durations, with zero duration omitted.

To see this, sort each newly extended prefix into zeros followed by ones. Moving the new zero run past the ones changes only the second state. All later transitions act on that difference by a scalar exponential depending just on the remaining totals, or on remaining time alone in the shared case. We can sort the suffix when evaluating this difference. The expression restores the old prediction from the newly sorted one. Summing all the corrections recovers the original prediction from the fully sorted one. Adjacent zero intervals telescope. If the word ends in 0, the last negative term cancels the initial sorted response. If the word starts in 0 its first correction is zero. This yields at most one signed term per run.

## Why fewer fixed-grid traces cannot suffice

The upper bound used only triangularity. For the lower bound the restricted cascade rates and the particular input and output matter. We show that the step readings of all training words, **across lengths 1 through $n$**, are linearly independent as functions of one component, even after adding the constant function.

Take distinct rates within each mode, away from accidental equalities. Diagonalize $A_m$ in a unit lower triangular eigenvector matrix $V_m$, in order of stages. Its entries and those of its inverse are rational in the rates. Each factor in a product contributes an exponential with one of the stage rates. The possible stage indices never decrease in time because the change of eigenbasis is lower triangular. Thus the deficit for a word is a sum of terms of the form
$$
 C(a)\exp\left(-\delta\sum_{j,m} a_{jm} n_{jm}\right)
$$
for grid spacing $\delta$, counts $n_{jm}$ of symbols spent in each mode at each spectral index, and a rational coefficient $C$. If the last rate is shared use its total count. Terms with distinct exponent vectors are independent over rational functions of the rates. Indeed, clear denominators and restrict to a generic line with distinct exponential slopes and nonzero polynomial coefficients. An identity on an open segment extends to the line by analyticity. Removing the term with largest slope successively as the line parameter grows gives the assertion.

Suppose a dependence exists. Among training words with nonzero coefficients choose one with the most ones, then most inversions. Split it at its $d$ descents 10. The $d+1$ consecutive pieces are sorted. Assign spectral index $j$ to piece $j$. The corresponding exponential has a nonzero coefficient for generic rates.

* At the start, the first row of the inverse eigenbasis selects the first initial coordinate, equal to one. Staying at a fixed index across a switch contributes a unit diagonal entry.
* At a descent, the factor for advancing from $j$ to $j+1$ is the entry of $V_0^{-1}V_1$ in row $j+1$, column $j$. It is
$$
\frac{a_{j+1,1}}{a_{j+1,1}-a_{j,1}}
-\frac{a_{j+1,0}}{a_{j+1,0}-a_{j,0}}.
$$
It is generically nonzero even with a common last rate. The last coordinate of the final eigenvector is nonzero by the bidiagonal recurrence and positive rates.

Matching this exponent requires exactly the same consecutive piece lengths and counts. In the shared case, if the selected word reaches index $r$, then $d=r-1$ and it ends in 0. Its entire final piece is zeros. Another word with any ones in that piece would have more ones overall, so is excluded. For every remaining piece the counts of both symbols agree. Reordering a sorted piece adds inversions while the count between pieces stays fixed. By maximality the only possible word is the selected one, and the fixed piece lengths give only one nondecreasing spectral path. No other length or constant can contribute that exponent. This contradicts the dependence.

Consequently the vectors of these readings over all finite positive mixtures contain an open set. To see this, take affinely independent component vectors and vary their positive weights inside the resulting simplex. Fix all shorter readings at an interior point. There remain $D(n,s)$ degrees of freedom at length $n$. The earlier observations in any $n$-step training trace are fixed by the shorter readings, even with arbitrary command levels by superposition. Its final reading supplies at most one linear constraint on the remaining coordinates. Follow an adaptive experiment at the chosen interior point. With fewer traces, a small displacement along a common null direction preserves every observed value and therefore every subsequent choice, while changing some required endpoint. The same lower bound holds for fixed-length endpoint-only tests.

## Why even continuous shorter patterns cannot suffice

This part allows infinitely many observations over arbitrary positive durations. The bound concerns how many changes any one experiment must contain. Each constant-mode run contributes a single rate to an exponential term in its spectral expansion, now with the run duration as a variable. For words of at most $s$ runs, there are finitely many patterns and rational coefficients. Choose a common nonzero polynomial denominator $P$ clearing all these coefficients on a small open box of generic rates. Choose the box with disjoint intervals across independent coordinates, and avoid the zeros of $P$ and of the successive cross-mode entries above. The rate assumptions permit such a choice.

Multiply each response by $P$. Let $L$ exceed the degree of every resulting polynomial coefficient in every coordinate, including $P$ itself. In each interval select $L+1$ equally spaced rates and the alternating binomial weights for an $L$th finite difference. On the product grid take the product of these weights times $P$ at each point. The total signed mass vanishes. In a response with fewer than $s$ runs, each exponential term omits some independent rate. The difference along that coordinate kills the polynomial factor. The signed combination therefore vanishes for **all** such experiments, including arbitrary commands by superposition. Normalize the positive and negative parts to obtain two finite convex mixtures.

For the alternating pattern beginning with 0 and lasting $s$ runs, select indices $1,1,2,2,\ldots,r,r$ in the full case. In the shared case omit the final repetition. This term uses every independent rate. No other grid point or spectral path can give the same vector of exponential slopes in the independent durations, since the rate intervals are disjoint. Its coefficient is nonzero by the preceding eigenvector argument. The signed combination cannot vanish identically in the durations. Some experiment with $s$ runs distinguishes the mixtures. This lower bound also works if the positive run lengths must stay within an open interval.

## Scope, related work and checks

* [Petreczky on switched system realization](https://ir.cwi.nl/pub/4003/04003D.pdf) and [Sontag, Wang and Megretski on identifying bilinear systems](https://sontaglab.org/FTPDIR/sontag_wang_megretski_inputs_tac_54_195_207.pdf) provide context on input-output equivalence and sufficient test families.
* The commutator identity for triangular matrices is classical. See [Boumova and Drensky, pp. 3 and 11](https://arxiv.org/pdf/1101.4503#page=3) for Maltsev’s identity and Proposition 9. For two generators of equal degree their triangular Hilbert series is $\sum_{j=0}^{r-1} t^{2j}/(1-t)^{2j+2}$. Its degree-$n$ coefficient is precisely $D(n,2r)$. The general triangular word count thus has a precedent. Here the lower bound checks that a **scalar measurement of the restricted physical cascade** retains the full dimension, and that a shared terminal rate changes it. We make no priority claim.
* This is an exact information calculation. The lower bound uses an open set of attainable observations that can be very thin. Conditioning, approximate completion from fewer tests, learning physical features and measurement noise are separate questions. If a step reading has error at most $\epsilon$, a reconstruction with coefficients $w$ has error at most $\epsilon\sum_i |w_i|$. This can be large even in the two-stage case. The robust three-interval example concerns only two specified instruments.
* Run `python -m scripts.return_witness` and `python -m scripts.return_basis` from the repository root. The [first checks](../tests/test_return_witness.py) compare against physical transitions on 2,688 random command histories. The [second](../tests/test_return_basis.py) check repeated and distinct poles by matrix exponential, two independent constructions, and 32-step records with arbitrary level changes. A finite-field check independently verifies the identities and ranks on 3,060 words in 48 small triangular settings. It uses arbitrary triangular matrices and is separate from the proof for physical rates.
