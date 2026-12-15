# How much local information can two pulse schedules share?

15 December 2026 UTC. The [pilot](interference_pilot.md) uses a pair of calibration designs with a large difference in identifiability. Here is a precise sense in which their local similarity is optimal. Only the inputs are matched. An experiment that reveals a new parameter must in some way change the joint law with the labels.

## A sharp window length

Take $k\ge4$ even. Repeated commands $1,\ldots,k$ have exactly two short returns at locations $u<v$, identical when they occur. Otherwise each duration is nominal. Work conditional on a fixed short duration, initial angles and first bit. Add a common final switch. The observation times remain fixed. Two designs are $r$-matched if for each **specified** offset the distributions of input windows of length at most $r$ coincide.

**Claim.** The longest possible match between two distinct pair distributions is $k-3$. For $k\ge6$ all differences achieving this match are scalar multiples of the following four changes in probability mass.
$$
 +(1,k-1),\quad +(2,k),\quad -(1,k),\quad -(2,k-1).
$$
In particular the design is forced up to the common mass and the sign and size of the change.

**Proof.** The window laws reveal the one-position probabilities and all pair probabilities for $v-u<r$. Conversely, in each window these determine the probability of each pair of observed short positions. Subtracting those from each one-position probability determines the probabilities of observing each singleton. The remainder is the probability of no short returns. So the undetermined entries lie on the edges $v-u\ge r$ with every vertex sum fixed.

At $r=k-2$ the only undetermined pairs are $(1,k-1),(1,k),(2,k)$. In a difference of distributions the sum of incident edge weights at every vertex must be zero. Remove the leaves. All three differences vanish. At $r=k-3$ for $k\ge6$ two more pendant edges $(1,k-2),(3,k)$ have zero difference, leaving exactly the four-cycle above. The alternating signs give all of its solutions. For $k=4$ all six edges remain and this same cycle still permits a nonzero difference. The null space then has dimension two. The argument concerns distributions of ordered positions conditional on all other inputs. It does not assert uniqueness with a random number of pulses or varying marks within a pair.

This also means the two matched designs give identical averages of **every additive function of short input windows**, including position-dependent local penalties. A nonlinear combination of distant windows can distinguish them. Globally sorted durations agree in every example. The multisets of windows need only agree within each group of four.

## What feedback sees

Use the [one-switch model](exchange_identification.md) with spectator $i$ and selected coordinate $e^{i\theta}$. Write $\delta_j=\pi/2-t_j$, $A=\sum_j (-1)^{j-1}\delta_j$. The product of two successive zero matrices with deficits $d_1,d_2$ is $-\exp(i(d_1-d_2)X)$ with $X$ the two by two swap. Consequently after $k$ repeats the selected and auxiliary coordinates are
$$
 i^k e^{i\theta}\cos A,\qquad i^{1-k}e^{i\theta}\sin A .
$$
This formula holds for odd lengths as well, by one more multiplication. On switching, define $r=\cos A$, $h=\sin A$, $e=\sin d$ for the common nonzero deficit $d$ and $q=2e^2(1-e^2)$. The final measurement at return time $t$ is
$$
 Y=-\sin(2\theta)\,r[(-1)^k\sin(trG)-h\cos(trG)],\qquad
 G=1-\beta_H h^2-\beta_Q q-\beta_L e^2\,\mathbf1_{\{v=k\}} .
$$
The expression also works when $r<0$ by oddness of the sine. The earlier measurements do not involve any coefficient. The magnitudes relevant to the experiment are

| Pair | $A$ | State deficit | Power deficit | Local deficit |
| --- | ---: | ---: | ---: | ---: |
| $(1,k)$ | $0$ | $0$ | $q$ | $e^2$ |
| $(2,k-1)$ | $0$ | $0$ | $q$ | $0$ |
| $(1,k-1)$ | $2d$ | $2q$ | $q$ | $0$ |
| $(2,k)$ | $-2d$ | $2q$ | $q$ | $e^2$ |

Blind samples the first two pairs uniformly, Cross all four uniformly. Under Blind all possible values of $\beta_H$ yield exactly the same training labels, even at zero observation noise. The multiplier and its derivatives also agree for a common neural network with its first output either used or suppressed. The test response can still depend on that output.

For Cross, the first three rows have determinant of magnitude $2q^2 e^2$. With $t=\pi/4$, the pilot's range $e\in[.12,.18]$ and $|\beta_i|\le1$, the derivative in $G$ has absolute value bounded below. Indeed $r\ge .935$, $|h|\le .355$, $|1-G|\le .23$, $trG\le .967$, and $|\sin(2\theta)|\ge\cos(.2\pi)$. Thus the bracket in the derivative is at least $\cos(.967)-.355\sin(.967)>.27$. This gives simultaneous identifiability by inversion. With a smaller common $e$, the three singular values of the design all have order $e^2$. For any fixed allowed pair of angles with nonzero sensor and independent Gaussian noise, the minimax MSE of each coefficient from $N$ balanced labels at the switch is of order $\min(1,\sigma^2/(Ne^4))$ over the cube. Use the [clipped inverse and two-point argument](exchange_identification.md). This statement concerns the two-pulse class with a midpoint observation. Extra repeated commands separate the pulses, with no increase in the signal scale.

## A cost for extrapolation

Fix the other coefficients. Give $\beta_H$ two possible values with opposite sign and the same nonzero magnitude. On a fixed test bank let $Y_+,Y_-$ be the respective noiseless response vectors. Under Blind every predictor $f$ has average MSE
$$
 \mathbb E\left\| f-\tfrac12(Y_++Y_-)\right\|^2+
 \tfrac14\|Y_+-Y_-\|^2 ,
$$
where the squared norm averages over examples. This follows by conditioning on the common training record and expanding the squares. The second term is an exact minimax floor for a learner given the two possibilities. The same midpoint prediction also equalizes their risks. Comparing an actual model's score on just one sign to the floor is not a test of this bound.

Under Cross, for any fixed finite test bank the motion is smooth on the coefficient cube. Inserting the parameter estimates gives MSE at most a bank-dependent constant times the sum of the three estimation risks. For a fixed test with nonzero local derivative in $\beta_H$ the same two-point argument gives the corresponding lower order. That constant need not be uniform in the test horizon. Thus local matching of arbitrarily long input windows and even conditioning on the entire duration multiset cannot guarantee that a calibration design contains the information needed for transfer.

The proof assumes ideal rotation commands, specified initial phases and the stated parameterization. A deterministic controller computing a signed alternating sum from inputs also sees $A$ up to the first switch. Nothing here forces a nonlinear sequential implementation for the calibration problem or rules out attention that can compare distant positions.
