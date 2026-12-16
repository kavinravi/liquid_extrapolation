# A sharp trade-off between new starts and repeated starts

15 December 2026. Research draft. [One observation per independent reset](switch_smooth.md) · [Order criterion](switch_orders.md) · [Changing the physical metric](switch_metric.md)

Suppose the dynamics are rotations in a hidden state. A new initial input teaches the shape of the input map. Several measurements at one input also teach a second moment that tells us the scale of motion. These two uses of a label can imply very different budgets.

## Experiment

Use the orthonormal Hölder model and loss in [the smooth-feature problem](switch_smooth.md), with $d\ge2$, $q\ge2$ and total label budget $n$. A **block** consists of $b$ scalar observations at one common new random input $X$ in $[0,1]^p$. Each time the experimenter chooses $1\le b\le R$ **before** seeing this new $X$, using any previous history. Then draw $X$ independently and uniformly. The experimenter may change the commands and durations within the block. No later block returns to a previously used input. Take $1\le R\le n$. Each observation has independent centered measurement noise with bounded conditional variance. For lower bounds use unit Gaussian noise.

Training schedules have uniformly bounded total time. For the upper bound it suffices to sample orders and times independently from the fixed continuous design covering every reduced word of length $d-1$. The lower bounds allow even arbitrary adaptive schedules within the time limit. A fixed menu of orders lacking a required subsequence retains the exact ambiguity from [the order result](switch_orders.md). The random input assumption and precommitment to block size matter for the lower bound. Free choice of all input locations or outcome-dependent stopping within a block is a different experiment.

Write
$$
 r=n^{-1/2},\quad y=rH^{d-1},\quad
 a=\frac{2\beta}{2\beta+p},\quad
 u=\min(1,8\beta/(4\beta+p)),\quad \gamma=\frac1{2-u},\quad
 \rho=\min(H^{-(d-2)},R^{-1/2}).
$$

**Claim.** The minimax RMS forecast error, including the supremum over all future schedules up to $H\ge1$ inside the square loss, has order
$$
 \boxed{\displaystyle \min\{1,\ y^a + H^{d-1}r^\gamma\rho^{\,1-\gamma}\}.}           \tag{1}
$$
This is a fixed-dimension statement. In particular the constants can depend on the time design and the smoothness radius.

* At $R=1$ the last term before truncation is $H(rH^{d-2})^\gamma$, as in the earlier independent experiment.
* For $\beta<p/4$, repetitions change that term only above the scale $R=H^{2(d-2)}$. Benefits in the *overall rate* stop once the shape term dominates. For smoother inputs shape already controls the rate.
* With $R=n$ and $y\le1$, (1) reduces to $y^a$. The upper construction still uses a fixed fraction of the budget on distinct starts. It chooses the remaining block size by estimating excitation from independent data. Repeating just one input throughout would fail to learn the input functions.
* Under a constraint $R\asymp n^\kappa$, $0\le\kappa\le1$, consistency holds exactly when $H=o(n^\xi)$, where
$$
 \xi=\max\left\{\frac{\gamma}{2(1+(d-2)\gamma)},\
                 \frac{\gamma+\kappa(1-\gamma)}{2(d-1)}\right\}.
$$
For example at $p=4,\beta=1/2,d=4$, the exponent is $.15$ until $\kappa=.6$, then $(3+\kappa)/24$, reaching $1/6$. This is an asymptotic statement about the number of measurements, with no assertion of small constants.

With arbitrary dissipation or a nonwhite unknown metric that allows the scale ambiguity, the $H^dr$ term in the [other two rates](switch_smooth.md#statement) is already forced by pointwise two-system examples. Repeated starts do not remove it.

## Upper bound

Use the fitted tables, projections, coarse transformation $T$, scale $s=s_d$ and unknown metric discrepancy $h=\|T^\top T-I\|$ of [the independent proof](switch_smooth.md#1-a-finite-list-of-functions-of-the-input). In the new experiment spend constant fractions of the budget on the independent observations of that proof, including the pilot giving $\hat s$. Only $y\le1$, $u<1$, full rank and $R\ge2$ need further work. Let $K$ denote one plus the sum of the normalized noise bounds, with bounded second moment, enlarging it to cover our new estimate.

On the remaining budget use $N\asymp n/B$ fresh independent blocks of a common even size
$$
 B\asymp\min\{R,\max(2,\hat s^{-2})\}.
$$
Round so that $2\le B\le R$ and at least one block fits. With fixed budget fractions this only costs constants for sufficiently large $n$. Conditional on the pilot the size is fixed.

For a scalar label multiply it by the vector of bounded time-cell weights defining the training table. Its conditional expectation given $X$ is the row $F(X)=\Phi(X)V$. Within each block average these vectors separately over the two halves, producing rows $L$ and $U$. Use the symmetrized mean of $L^\top U$ over blocks as $G_B$. Because the halves are independent conditional on the input and the input functions are orthonormal, $\mathbb E G_B=V^\top V$ conditionally on the pilot.

**Additional fitting constraint.** For a candidate table $V'$ include the smallest nonnegative $K'$ satisfying, on all unit vectors $b,c$ in the fixed time-cell space,
$$
 |b^\top(G_B-(V')^\top V')c|
 \le K' r\left[\sqrt B\|V'b\|\|V'c\|+
                  \|V'b\|+\|V'c\|+B^{-1/2}\right].                  \tag{2}
$$
Minimize the largest of the normalized errors, including this one. The true model's value has bounded second moment uniformly in $B$.

Indeed, expand around the two conditional means. The input-only term is $V^\top$ times the empirical deviation of the feature second moment times $V$. Its middle matrix has RMS norm $O(N^{-1/2})$ by bounded features. Terms with one noise factor have RMS $O((NB)^{-1/2})$ after stripping the deterministic factor $V$ on their other side, by conditional centering and bounded variances. The term with two noise factors has RMS $O((NB^2)^{-1/2})$ by independence of the halves. These are bounds on fixed-size matrices and hold uniformly in the test vectors. Independence of the halves avoids any fourth moment assumption on a single label.

For $s$ larger than a sufficiently large constant times $Kr$, the pilot guarantees $\hat s\asymp s$. Apply (2) for the true and fitted tables to the bounded coefficient vectors representing $s_i e_i$ as in [the independent proof](switch_smooth.md#3-a-separate-estimate-of-the-latent-metric). Using $\tilde V u_i=s_i T e_i+O(Kr)$ and dividing by $s_i s_j$ gives
$$
 s h\lesssim K r\left[s\sqrt B+1+\frac1{s\sqrt B}\right]
 \lesssim K\left(r+\frac r{s\sqrt R}\right).
$$
For smaller $s$ boundedness implies the last inequality directly.

The input shape estimate costs $O(Ky^a)$. The earlier quadratic estimate and skew completion bound the motion cost by $C K H^{d-1}(r+r^u s^{1-u})$. The new estimate and the same completion give $C K H^{d-1}(r+r/(s\sqrt R))$. The [last-column bound](switch_metric.md) also gives $C K H^{d-1}(r+rH^{-(d-2)}/s)$ by integrating the last column with the unit trajectory bound. Take the smallest. The remaining optimization is
$$
 \min\{r^u s^{1-u},r\rho/s\}\le r^\gamma\rho^{1-\gamma},
 \qquad s_* = r^{1-\gamma}\rho^\gamma .
$$
The two terms meet at $s_*$. The term $rH^{d-1}$ is absorbed by $y^a$. This proves the upper bound after truncation and taking the RMS.

## Lower bound with adaptive measurements

The shape construction of [Section 5](switch_smooth.md#5-a-weakly-visible-function) still gives $y^a$. Conditional on past observations the next block size is fixed and the new input is independent. Each observation's squared change between neighboring bump alternatives is bounded by $C H^{-2(d-1)} b_0^{2\beta}$ times the indicator of their differing cube of side $b_0$. This bound is uniform over commands and times. Integrate over the block input, multiply by the block size and apply the relative entropy chain rule. Summing over all blocks gives the earlier bound for $n$ labels, even with adaptive schedules.

It remains to prove the second term for $u<1$. Write $Q=H^{d-1}r^\gamma\rho^{1-\gamma}$. First suppose $y\le1$ and $Q\le1$, so $r\le\rho$. Use the [chain with a compensating feature](switch_smooth.md#6-a-weakly-visible-scale). Choose the first $d-2$ edge speeds $\lambda/H$ and the last speed $\omega=\lambda H^{d-2}s_*$, with fixed small $\lambda$. Then $\omega\le\lambda$ since $s_*\le\rho$. Use disjoint signed bumps of side comparable to $(r/\rho)^{2/p}$, of combined norm $\nu$ comparable to $c(r/\rho)^{2\beta/p}$. The reserve box has $J\asymp(\rho/r)^2$ equal cubes. The new last speed is $\omega/\sqrt{1-\nu^2}$. The key relations are
$$
 \nu^2\asymp c^2(r/s_*)^u,\qquad
 s_*^2\nu^2\asymp c^2 r\rho,\qquad
 H\omega\nu^2\asymp c^2 Q .
$$
If $H^{d-1}s_*$ is at most a sufficiently large fixed constant, then
$$
 Q/y^a=(H^{d-1}s_*)^{1-a}(r/s_*)^{u-a}\lesssim1.
$$
Otherwise the forecast separation on the original feature supports is at least a constant times $c^2 Q$ by the same angle calculation. All sign choices have the same projection there.

On every allowed training query the conditional mean change on the original supports has magnitude at most $C s_*^2 H^{d-2}\nu^2\lesssim c^2 r$, using $\rho H^{d-2}\le1$. On a bump cube it is the sign of that cube times a known function of magnitude at most $C s_*\nu\lesssim c\sqrt{r\rho}$.

### Reducing the adaptive experiment to scalar Gaussian shifts

Give the observer **more** information. At each scalar observation give a unit-variance Gaussian whose mean is zero in the base world. In the mixture it is the constant $a_0=C c^2 r$ on the original region and the value $a_1\theta_j$ on bump cube $j$, where $a_1=C c\sqrt{r\rho}$ and the signs $\theta_j$ are independent and fair. Use a fixed sufficiently large $C$. Each response in the original experiment can be simulated by multiplying the new observation by the desired signed coefficient divided by its bound, adding independent Gaussian noise to restore variance one and adding the known base mean. The multiplier depends on the current query and input, with the unknown sign factored out. It is the same function of the history under either hypothesis. This works sequentially within a block.

For a pair of sign vectors let $L_\theta,L_{\theta'}$ be the likelihood ratios to the base. Conditional on the past and chosen block size $b$, the mean under the base of the product of their likelihood increments, integrated over the new uniform input, is
$$
 (1-v)e^{b a_0^2}+\frac vJ\sum_{j=1}^J e^{b a_1^2\theta_j\theta'_j},
$$
where $v$ is the fixed volume of the reserved box. Both exponents are bounded since $b\le R\le n$ and $R r\rho\le1$. Expand the second exponential to first order and use $b^2\le bR$ on the remainder. This expression is bounded above by
$$
 \exp\left\{ b\left(C_1(a_0^2+R a_1^4)
            + v a_1^2 J^{-1}\sum_j\theta_j\theta'_j\right)\right\}.
$$
The coefficient in parentheses is independent of the history and of $b$. Pad to exactly $n$ observations if necessary. Dividing the likelihood product at each block by the exponential of this coefficient times the cumulative budget gives a nonnegative supermartingale. There are at most $n$ blocks. Thus the expectation of the full pair product has the same upper bound with $n$ in place of $b$, regardless of the dependence of block sizes on earlier answers.

Average over the sign products. As in the earlier calculation,
$$
 \log(1+\chi^2)\lesssim n a_0^2+n R a_1^4+n^2a_1^4/J
 \lesssim c^4(1+R\rho^2+(\rho/r)^2/J)\lesssim c^4.
$$
For sufficiently small fixed $c$ the mixture is indistinguishable with constant probability. Testing on the common projected separation proves the required lower bound. If $Q>1$ use the smaller horizon at which $Q=1$ and the nesting of test sets. If $y\ge1$ the shape bound suffices. This proves (1).

## Context

Products of conditional averages and the allocation of repeated measurements are established topics. [Sun, Apley and Staum](https://doi.org/10.1287/opre.1110.0932) analyze estimation of variance of a conditional expectation with a nested design. [Kouye and Mazo](https://arxiv.org/abs/2210.08807) study exploration and repetition in estimating sensitivity indices. Here the conditional mean is a vector of time-weighted readings. Its weakest active direction can shrink with the horizon, and scale error in that direction perturbs future rotation speed. The issue is how that effect interacts with the cap on readings at one input.
