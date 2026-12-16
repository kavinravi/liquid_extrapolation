# A short measurement that changes which long order to choose

16 December 2026 UTC · [Two indistinguishable sensors](return_basis.md#a-pair-that-hides-a-return) · [Exact verifier and policy](../scripts/return_orders.py) · [Certificate](../results/sweeps/return_orders.json) · [Time-stepping tests](../tests/test_return_orders.py)

A controller must choose a schedule that spends 16 intervals in each of two operating modes. Changing an order changes the final sensor reading. The objective is to maximize that reading. The sensor can be any unknown convex combination of the two **specified** instruments $L,R$ in the preceding study, with weight $p\in[0,1]$ on $L$. Its elementary parameters and this family are known. The unknown is the weight, fixed throughout. Swapping the mode labels exchanges $L$ and $R$.

Before choosing, we may apply three short commands from rest. Each lasts at most .325 and has magnitude at most one. The mode, duration and level can depend on previous data. We observe the endpoint of each command with additive error at most .005. Errors can depend on commands already applied. After a fresh start, the actual schedule uses a unit step for 32 intervals of .05 each. Choose all 32 modes before the first interval. No readings arrive during that schedule.

For a balanced schedule $w$ let $f_w(p)$ be its noiseless final level. Let $V(p)$ be the largest of the **601,080,390** such values. Regret is $V(p)-f_w(p)$ in normalized sensor units. We minimize the worst expected regret across sensors and admissible errors, taking the expectation over the controller’s own random choices. Private randomization of the final schedule occurs after observing the calibration.

| Allowed calibration | Minimax expected regret |
|---|---:|
| Any number of separate tests, each with at most one mode change | .0070997663 to .0070998052 |
| Three short commands, including adaptive strategies | .0039959026 to .0039959496 |
| Rounded implementation of the three-command rule | At most .0039959581 |

The optimal worst expected loss therefore decreases by **43.7%**. Just one observation is needed for the upper bound. Hold +1 for .325 in each mode of 010 and keep the final reading. Both sensor classes, the noise model, and the length and quotas are essential context. This is a constructed decision problem, separate from the magnetic measurements. The result does not assert a universal advantage for a particular model.

## Comparing all orders with a small table

Write $q_{ij}=f(0^i1^j0^{32-i-j})$ for the same fixed step, using any $0\le i,j\le16$. The measurement need not be balanced. Use the [two-stage identity](return_basis.md#direct-formula-for-a-two-stage-forecast). Start with $q_{16,16}$. At counts $i,j$, appending a zero earns $q_{ij}-q_{i+1,j}$. Appending a one earns zero. The sum along the path, including the starting value, equals its physical reward. Thus the maximum over all balanced orders takes a table of 17 by 17 entries. Track the top two paths at each state to check uniqueness where needed. The complete action values are affine in $p$, so $V$ is convex and $V(p)=V(1-p)$.

For each instrument the verifier computes an integer interval for each $q_{ij}$ by collecting rational coefficients of exponentials and bounding those exponentials as in the [gain test](gain_probe.md). Every endpoint comparison uses the smaller value for a proposed reward and the larger value for its competitors. The proof needs two regions of $V$.

* At $p=1$ and $p=.774$ the same unique order $P=0^7 1^{16} 0^9$ wins. Hence it wins throughout that interval. Let $A=f_P(1)$ and $K=f_P(1)-f_P(0)$. Numerically $A\approx.74063657$ and $K\approx.01670828$. By symmetry the complementary order wins on $[0,.226]$.
* At $p=.5$, any sequence of 16 adjacent pairs, each 01 or 10, is optimal. In particular take $B=(01)^8(10)^8$. Let $M=f_B(.5)\approx.73353678$ and $J=f_B(1)-f_B(0)\approx.00231716$. To prove optimality, compare consecutive 01 and 10 at grid point $(i,j)$. The gain for 01 is $q_{ij}-q_{i+1,j}-q_{i,j+1}+q_{i+1,j+1}$. It is positive when $i<j$ and negative when $i>j$, verified on all 240 such cells. On the diagonal it is zero by symmetry. Indeed the earlier order only contributes the total time spent in each mode to the first stage, and the suffix only its total duration to the difference in second stages. Swapping mode labels reverses the difference at equal counts. Any excursion to imbalance greater than one has a peak with a strictly improving swap. Repeating reduces the sum of absolute imbalances. All remaining paired orders tie.

## Lower bounds

With no return switch during calibration, the observation map is independent of $p$ by the two-device construction. Give equal prior probability to $p=0,1$. No policy has average reward above $M$. Mixing $B$ and its complement equally gets $M$ for every $p$, while $V(p)\le A$ by convexity. The minimax value is $A-M$.

For three short commands let $g$ be the maximum possible separation of the two elementary instrument readings. The first two readings have zero separation. Any difference on the third requires 010 or 101. Only the initial command contributes, since later step changes have suffixes with at most one switch. Put $h_{a,b}(t)=e^{-at}-e^{-bt}$. Collecting the coefficients in the physical model gives, at level +1 and durations $x,y,z$, the difference $L-R$ on 010 as
$$
\frac{378}{6451}
\left[h_{.4,3.6}(x)h_{1,6}(y)+h_{1,6}(x)h_{.4,3.6}(y)\right]h_{1,3.6}(z).
$$
Each factor increases through .325 because $b e^{-(b-a).325}>a$. This also proves that taking all three durations at their limit is optimal for separation, even with adaptive control. Thus $g\approx .0159118004$. Put $d=.005/g\approx.3142322$.

The two mixture weights $.5\pm d$ can always give identical observations. An admissible error rule returns the midpoint of the two responses to the actions actually taken. At equal probability their average best reward is $V(.5+d)$, while a common decision has average reward at most $M$. The lower bound on minimax regret is
$$
R_* = A - K(.5-d) - M.
$$
This proof gives the bound on any adaptive or randomized calibration under the stated error model. It also permits additional independent one-switch experiments.

## Matching decision rule

Use the 010 experiment above. Let $y_L,y_R$ denote the noiseless final readings of the two instruments. With reported $y$, clip $z=(y-y_R)/(y_L-y_R)$ to $[0,1]$ and put $u=z-.5$. Then $|p-z|\le d$.

For $|u|\le.04$ choose $B$ with probability $(1+Ku/(dJ))/2$ and its complement otherwise. The verifier checks that this lies in $[0,1]$. The resulting expected reward is
$$M + (K u/d)(p-.5).$$
For a fixed report the worst regret is at an endpoint of the consistent mixture interval, by convexity. The endpoints $.5+u\pm d$ both fall in the linear regions of $V$ established above. Substitution gives the same regret at both, $R_* - K u^2/d\le R_*$. An exactly central report realizes the bound.

For $z>.54$ use a deterministic order from the following table. For $z<.46$ use the row for $1-z$ and complement every bit. Upper limits are inclusive.

| Upper limit | Order | Upper regret, including implementation rounding |
|---:|---|---:|
| .550 | 01010101010101011010101010101010 | .003988 |
| .565 | 01010101010101011010101010101100 | .003982 |
| .590 | 01010101010101011010101101010100 | .003929 |
| .650 | 01010101010101011011010110110000 | .003893 |
| 1 | 00101011010101011011011101100000 | .003157 |

These orders came from searching the optimal schedules at a grid of mixture weights, then selecting ones with small worst regret over consecutive intervals of reports. The certificate separately verifies each row against all balanced schedules by evaluating the two extreme possible true weights, using convexity. Every bound is strictly below $R_*$.

The [implemented decision](../scripts/return_orders.py) uses exact rational arithmetic on the supplied number, readings .557396592 and .541484792, and gain 22.9469 in place of $K/(dJ)$. For this verification widen the half-width to $D=(.005+.000000001)/(.557396592-.541484792)$. The rounded endpoints of the two instruments each differ from the exact value by at most $10^{-9}$, so the widened interval covers every physical weight. For the central rule the rounding can add at most $K(D-d)+.04|K-22.9469JD|$ to $R_*$. This proves the third row in the first table. The expectation assumes the returned probability is used as specified.

Recreate the certificate with `python -m scripts.return_orders`. In [return_orders.json](../results/sweeps/return_orders.json), multiply reported bounds by $10^{-12}$ to restore physical values. The two report limits in each row use thousandths. The [separate tests](../tests/test_return_orders.py) compare against time-stepping dynamics at 320 random balanced actions and the named actions, and check 101 mixture weights crossed with 17 observation errors.
