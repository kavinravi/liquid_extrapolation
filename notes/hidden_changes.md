# How much does it cost to hide the recalibration times?

15 December 2026 UTC. The [known boundary problem](margins.md) assumes a timestamp for every change of sensor scale. Here a learner sees only the readings and the signed gains. It knows neither the current calibration nor when it changed. How close can its final estimate get to a filter that knows all the calibrations?

## Result

Use the [two-channel experiment](ranks.md#setting-and-result) with the [score assumptions](margins.md#result-for-known-change-locations). In particular, under the reference law $P$ both ideal channels are independent uniforms on $[-1,1]$ across the entire record. The actual density of an ideal pair given its sign and gain is
$$
 1+\theta_i\tanh(g_i\psi(U_i,V_i)/\sqrt n)
$$
relative to these uniforms. The stationary sign at times $1,\ldots,n$ has adjacent correlation $a=\exp(-\kappa/n)$, $\kappa\ge0$. The known gains are independent, identically distributed and exogenous with $0<c\le|g_i|\le C$ and **zero mean**. Each of at most $J$ contiguous segments has its own unknown strictly increasing map of each channel. The maps and partition are fixed independently of all draws. They can change together or separately. There is no rounding, spacing requirement or minimum jump.

Let $R(n,J)$ be the minimum worst-case mean squared error in predicting the final sign posterior $F$ that uses the ideal readings. This also equals the minimax excess sign loss relative to the calibrated posterior. The worst case ranges over the unknown maps and cuts. It averages over the randomized gains. For $1\le J\le n$,
$$
 \boxed{\displaystyle
 R(n,J)\asymp\frac1n
 \begin{cases}
 1 & J=1,\\
 \log\log(16n) & J=2,\\
 J\log(en/J) & 3\le J\le n .
 \end{cases}} \tag{1}
$$
Constants are uniform for sufficiently large $n$ and can depend on $\psi,c,C,\kappa$. For known cuts and exactly $J$ segments the rate is $J/n$. Hiding just one change is different from hiding two. The exceptional case $J=2$ allows **one** unknown change.

There is a **single causal filter** attaining the third line simultaneously for every $J\ge3$, without knowing $J$. At $J=1,2$ it still achieves $O(\log(en)/n)$. This filter assigns a score once at arrival and never revises it. The sharper first two upper bounds use all readings available at the terminal query to revise earlier measurements. None of the lower bounds assumes recurrence or a limit on computation.

The rate pattern has a close precedent. [Gao, Han and Zhang, Theorem 4.1](https://arxiv.org/pdf/1705.06386#page=10) obtain it for recovering an unrestricted piecewise constant Gaussian mean vector. Here the target is a **single nonlinear posterior** with weak observations. The transformations act on the data used to compute that very target. The argument below gives reductions in both directions, with the random signs of the gains doing substantive work. The causal algorithm adapts [partition tree weighting](https://arxiv.org/abs/1211.0587) to a comparison between successive readings. Online aggregation of distribution forecasts with different losses also has a substantial literature, including [V'yugin and Trunov](https://proceedings.mlr.press/v105/v-yugin19a.html). No priority claim is intended.

## Why coordinate error is sufficient

For the first channel write $X_i$ for the transformed observation and $B_i$ for its distribution function under $P$. Monotonicity gives $U_i=2B_i(X_i)-1$ almost surely, including for maps with jumps. Similarly define $Y_i$ and $D_i$ for the second channel. Suppose a method blind to the gains estimates the two coordinates in $[-1,1]$, with
$$
 \left\|\sum_i\big[(\widehat U_i-U_i)^2+(\widehat V_i-V_i)^2\big]\right\|_{L^2(P)}
 \le A .
$$
Put $s_i=\psi(U_i,V_i)$ and $\widehat s_i=\psi(\widehat U_i,\widehat V_i)$. Given both channels under $P$, the increments $g_i(\widehat s_i-s_i)$ are independent and centered. The fourth moment of their maximal absolute partial sum is at most $K(\sum_i(\widehat s_i-s_i)^2)^2$ conditionally, by the martingale maximal inequality and expansion of fourth moments. The score is Lipschitz. The [running sum bound](evidence.md#bounds-on-the-recursion) after scaling by $1/\sqrt n$ and the [likelihood comparison](ranks.md#upper-bound) therefore give
$$
 \mathbb E_{\rm actual}(\widehat F-F)^2\le K' A/n. \tag{2}
$$
Here $\widehat F$ is the same posterior recursion computed with the estimated coordinates. Centering the gains is critical to this reduction. The marginal case with nonzero mean gain may already pay a constant with a single fixed calibration.

## A causal estimator without a supplied count

For clarity consider the first channel. Process the second separately. The goal at time $i$ is $p_i=B_i(X_i)$. The observable comparison
$$
 Z_i=\mathbf 1\{X_{i+1}\le X_i\}
$$
has conditional mean $p_i$ under $P$ given the data through $i$, except at a change. Its value becomes available only when the next reading arrives. Use no label for the last prediction. This comparison is unaltered by an arbitrary strictly increasing map applied to the whole channel.

**Experts.** Pad the time axis to the next power of two, leaving the extra positions unscored. Use its full binary tree of consecutive intervals. A candidate partition starts at the root. At each nonsingleton node independently either stop or split, with equal probabilities. Singletons stop. For a leaf of length $m$ use the empirical distribution of the immediately preceding $m$ readings at every position of that leaf. The same reference sample is used inside that leaf. Use $1/2$ if this preceding block is missing. Each forecaster uses only the past and the current query.

Maintain weights over these partitions proportional to their prior times
$$
 \exp\left(-\tfrac12\sum_{j<i-1,\ j\equiv i\ {\rm mod}\ 2}(p_j^{\rm leaf}-Z_j)^2\right).
$$
Use their weighted average prediction $\widehat p_i$. Two separate records of losses for even and odd indices handle the delay. At time $i$ the most recent needed label is $Z_{i-2}$, already known at $i-1$. Return $\widehat U_i=2\widehat p_i-1$. Since $\exp(-(p-z)^2/2)$ is concave in $p\in[0,1]$ for $z\in\{0,1\}$, multiplying the one-step weighted average inequalities on each parity gives for any partition with $L$ leaves
$$
 \sum_{i<n}(\widehat p_i-Z_i)^2
 \le\sum_{i<n}(p_i^{\rm leaf}-Z_i)^2+8L\log 2 . \tag{3}
$$
Indeed its initial mass is at least $2^{-(2L-1)}$ on each parity. These constants are for a simple mixture, without optimizing the loss transform.

There is no need to enumerate partitions. At each interval store the exponential weight of its own predictions. Its subtree weight is the average of that weight and the product of the two children's subtree weights. At prediction time mix its own prediction with the prediction in the appropriate child using those two contributions. At a singleton use its own value. A loss update touches only one path. Two parities double the loss storage. Sorted preceding blocks can be built by merging completed child blocks. With binary searches this uses $O(n\log^2(2n))$ time and $O(n)$ storage, keeping only active blocks and the latest completed blocks by scale. This is an operation bound. A batched simulation may store extra arrays to test predictions and record individual decisions.

**A good partition.** Split whenever a node containing data and its immediately preceding block are not both wholly inside a single true segment. Stop in any case at singletons. At length $m$ at most a constant times $J$ nodes split, since some boundary must lie inside the union or the previous block is missing. At most $2^{\lceil\log_2 n\rceil}/m$ can split at that scale. Sum the smaller of these two bounds over dyadic scales to obtain $L\le KJ\log(en/J)$. The leaf with missing past is ultimately a singleton. Unused padded leaves have no loss.

For a nonsingleton of this partition, condition on the query. The preceding $m$ independent samples have the same distribution, so the empirical probability has fourth moment of error $O(m^{-2})$ by the binomial expansion. Thus for this comparator
$$
 \left\|\sum_{i<n}(p_i^{\rm leaf}-p_i)^2\right\|_2\le K L
$$
by summing the second norms of squared errors. Singletons cost at most one.

**From comparisons to probabilities.** Write $A=\sum_{i<n}(\widehat p_i-p_i)^2$ and let $A_*$ be the corresponding quantity for this comparator. Expand (3). The terms involving conditional means at changes contribute at most $2J$. The remaining cross term is twice a martingale sum with factors $\widehat p_i-p_i^{\rm leaf}$ and differences $Z_i-\mathbb E_P[Z_i\mid X_{1:i}]$. Its second norm is bounded by $K(\mathbb E_P A+\mathbb E_P A_*)^{1/2}$ by orthogonality. Consequently
$$
 \|A\|_2\le K(L+J)+K\sqrt{\|A\|_2+L},
$$
implying $\|A\|_2=O(J\log(en/J))$. Include the last reading at unit cost. Apply (2) to both channels to prove the causal upper bound. Even if the sign process creates dependence in actual data, independence was used only under $P$.

## The cost of at most one change

For $J=1$ use ranks as in [the known location result](margins.md), which also gives the lower bound. For $J=2$ estimate each channel independently. Use a single split $\widehat k$ maximizing
$$
 \sqrt{k(n-k)/n}\ \|\widehat B_{1:k}-\widehat B_{k+1:n}\|_\infty
$$
over $1\le k<n$, where hats denote empirical distribution functions. Use the two fitted distributions to estimate $p_i$ at the observed points. This is a terminal estimator. Ties can be settled by taking the first maximizer.

Let $r$ be a true split, arbitrary in case there is no change. For each threshold $x$, write the vector of indicators as $b(x)+e(x)$ with $b_i(x)=B_i(x)$. Let $M$ be the maximum over both true segments and all their nonempty prefixes and suffixes $I$ of
$$
  |I|^{-1/2}\sup_x\left|\sum_{i\in I}e_i(x)\right|.
$$
Then $\|M\|_4\le K\sqrt{\log\log(16n)}$. Here are details. For at most $m$ independent observations with a common law the expected maximum unnormalized deviation over thresholds at time $m$ is at most $K\sqrt m$. Subtract an independent copy by Jensen, randomly swap each pair, and use the triangle inequality. Given either sample the signed sums over thresholds form a subset of partial sums of independent fair signs in sorted sample order. The ordinary second-moment maximal inequality gives the same bound in second norm. The supremum norm of the centered process is a nonnegative submartingale as the prefix grows. Applying that maximal inequality again bounds the expectation of the maximum over every prefix through $m$ by $K'\sqrt m$. This maximum changes by at most one when a single sample changes. Bounded differences give a sub-Gaussian upper tail after scaling by $\sqrt m$. Group lengths into dyadic ranges, repeat in reverse order, and take a union bound over $O(\log(2n))$ ranges. Integration of the tail gives the asserted fourth norm.

Write $P_k$ for Euclidean projection onto vectors constant on the two sides of $k$, and $P_0$ for projection onto constants. Every interval in the common refinement of $r$ and $k$ is a prefix or suffix of a true segment. Thus the projected noise onto this refinement has norm at most $\sqrt3 M$ simultaneously in $x,k$. In particular every empirical contrast $\|(P_k-P_0)(b+e)\|$ differs from its noiseless version by at most $\sqrt3 M$. Let $\widehat x$ attain the selected empirical contrast. If
$$
 T=\sqrt{r(n-r)/n}\|B_{1}-B_n\|_\infty
$$
exceeds $4\sqrt3 M$, then $|B_1(\widehat x)-B_n(\widehat x)|\ge\frac12\|B_1-B_n\|_\infty$. Indeed the selected noiseless contrast is at least $T-2\sqrt3M$, and is bounded by the contrast at $r$ for that same threshold.

At $\widehat x$ fitting at $\widehat k$ is least squares among one-split models. The distance from $b$ to that fitted vector is at most twice the norm of the projected noise on the common refinement. This follows by expanding the squared residual inequality against $b$. Hence $\|(I-P_{\widehat k})b(\widehat x)\|\le2\sqrt3 M$. For fixed $\widehat k$ the error vector $(I-P_{\widehat k})b(x)$ is a single fixed vector times $B_1(x)-B_n(x)$. Consequently its sum of squared **coordinatewise** suprema is at most $48M^2$. If $T\le4\sqrt3M$, the same bound follows directly using $P_0$ in place of the fitted split for the approximation error. For the fitted noise $P_{\widehat k}e(x)$ the sum of squared suprema is at most $6M^2$ by constancy on each side and the projected noise bound. This controls evaluation at the distinct, data-dependent thresholds $X_i$. Equation (2) gives the second upper bound in (1).

## A scalar posterior can reveal the cost of many unknowns

The likelihood of every actual sign experiment with respect to its reference $P$ is bounded below by a fixed positive constant, by [Jensen's inequality](ranks.md#upper-bound). We can therefore prove lower bounds for estimating the same function $F$ under $P$. There the observed transformed data are independent of the gain vector.

For a deterministic bounded score sequence $s$, let $F_g(s)$ denote the posterior function with increments $g_i s_i/\sqrt n$. Put $\nu^2=\mathbb E g_i^2$. Under the gain law the functions $g_i/\nu$ are orthonormal. Their coefficients in this scalar output are $b_i(s)=\mathbb E_g[g_iF_g(s)]/\nu$. There is a constant $\epsilon>0$ such that if bounded score sequences $s,s'$ differ on at most $\epsilon n$ positions, then
$$
 \mathbb E_g |F_g(s)-F_g(s')|^2
 \ \ge\ c_0 n^{-1}\|s-s'\|_2^2 . \tag{4}
$$
Here the bound on scores can be taken to be $\|\psi\|_\infty$.

Indeed $\partial_{s_j}b_i=\mathbb E_g[g_i g_j H_j]/(\nu\sqrt n)$, where $H_j$ is the sensitivity to increment $j$. The [compact-state argument](margins.md#a-direction-hidden-from-every-estimator) still holds for each bounded deterministic $s$, because the gains now give independent centered inputs. The diagonal is at least $c_1/\sqrt n$. Off the diagonal, set increment $i$ to zero in $H_j$, then set increment $j$ to zero, subtracting both terms and adding back their common restriction. These other three terms integrate to zero after multiplying by $g_i g_j$. The double difference is $O(1/n)$ by the uniform bound on mixed derivatives. Thus each off-diagonal derivative is at most $K n^{-3/2}$ in absolute value. Integrate this matrix along the segment from $s$ to $s'$ and restrict rows and columns to the changed coordinates. The off-diagonal part has operator norm at most $K\epsilon/\sqrt n$. Taking $\epsilon$ sufficiently small and using Bessel's inequality proves (4). This proof only requires a sparse difference in the two score sequences, with no smallness restriction on the amplitude of either sequence.

Take a prior on maps that differ from the identity only within the first $\lfloor\epsilon n\rfloor$ positions. Under $P$ use two independent posterior draws of the maps given the transformed readings. Neither draw needs to condition on gains because the gains are independent. Half the expected squared difference of their two answers, averaged over the same gains, is the Bayes risk. By (4) this is at least $c_0/n$ times the Bayes squared error for recovering all the ideal scores from the transformed readings. Importantly, the comparison applies to **any** predictor using those readings and gains.

## Lower bounds for hidden intervals

Choose a small interior rectangle where $\psi_u$ has a fixed sign and magnitude at least a positive constant, exchanging the two coordinates if needed. Use first-channel maps with inverse $x\mapsto x+\delta w(x)$, where a smooth cutoff $w$ is one in a smaller rectangle's horizontal range and zero near the endpoints. More precisely choose $w$ equal to one on a closed subinterval and supported in the interior, and use a fixed positive-area rectangle $E$ inside that subinterval times the vertical range. For $0\le\delta\le\delta_0$ small enough the inverse is strictly increasing with derivative bounded between $1/2$ and $3/2$. Whenever a transformed pair lies in $E$, the ideal scores reconstructed using amplitudes $\delta,\delta'$ differ by at least $c_2|\delta-\delta'|$, by the derivative bound. The probability of $E$ under $P$ is uniformly positive. The relative entropy of a transformed pair under $P$ to the unaltered pair is at most $K\delta^2$, by bounding it by the chi-squared divergence of the density $1+\delta w'$.

We use the elementary multiple testing bound for a uniform choice among $M$ possibilities. If the average relative entropy to a common reference law is at most $(\log M)/4$, the probability of misclassification is at least $1-1/4-\log(2)/\log M$. Indeed the mutual information is at most that average by subtracting the divergence of the mixture, while the entropy of the index given the data is at most $\log 2$ plus the error probability times $\log M$ by introducing the error indicator.

**At most one cut.** Take lengths $m_j=2^j$ between $\sqrt n$ and $\epsilon n$ and change just the first $m_j$ readings using $\delta_j=\sqrt{\rho\log M/m_j}$, where $M$ is the number of lengths. For sufficiently small constant $\rho>0$ the entropy condition holds relative to no change. There are order $\log n$ possible lengths. With probability tending to one, each prefix of those lengths contains at least a fixed positive fraction of observations in $E$ under any of the hypotheses. This follows by a bounded-variable tail bound and a union over lengths. Given the observations, compare any two candidate reconstructions on the **shorter** prefix. Their amplitudes differ by at least $1-1/\sqrt2$ times the larger amplitude. Their squared Euclidean separation is at least $c_3\rho\log M$. If a reconstruction of the score vector were closer than half the minimum distance to the correct candidate, nearest-candidate classification would succeed. Thus the Bayes squared error is at least a constant times $\log M$. Dividing by $n$ using (4) proves the second lower bound.

**Two or more cuts.** Divide the first $\lfloor\epsilon n\rfloor$ positions into $q=\lfloor(J-1)/2\rfloor$ disjoint groups of size $l=\lfloor\epsilon n/q\rfloor$, leaving unused positions unchanged. In each group independently choose one of $M=\lfloor l/m\rfloor$ disjoint subintervals of length $m=\lfloor\log l\rfloor$. Apply the same small fixed positive amplitude $\delta$ there and zero elsewhere. This uses at most $2q$ cuts. For $l$ sufficiently large, $\log M$ has order $\log l$ and the common-reference entropy within each group is at most $K\delta^2 m\le(\log M)/4$. Other groups are independent and cannot help classify that group's choice under $P$.

Under each hypothesis, with probability tending to one as $l$ increases the **true** active subinterval contains at least a fixed positive fraction of points in $E$. On that event its score vector has squared separation at least $c_4\delta^2 m$ from every alternative in that group because the other active intervals are disjoint. There is no need for simultaneous coverage of all alternatives. Applying the same classification argument in each group and adding gives Bayes risk at least $c_5 q\log l$ for the score vector. This has order $J\log(en/J)$ for $3\le J\le c_6 n$ with $c_6>0$ sufficiently small. For larger $J$, monotonicity at $\lfloor c_6 n\rfloor$ already gives a constant after division by $n$. This completes (1).

## Scope

The upper calculation does not observe the latent signs or calibration events. It uses an actual known score. A fixed learned score with bounded derivative can use (2) for changes relative to its own output if the multiplying gains still have mean zero and the rates are nonnegative. An error in the learned score or an empirical mean gain that stays nonzero can remain important. Different model weights or conditional use of the gain inside a measurement network require separate checks. If transformations can be chosen in response to the realized gains, the centering step in (2) can fail. The lower bound does not establish the cost for one particular test sequence, and the rate match with piecewise constant mean estimation does not establish priority.

## Reducing memory

A deterministic reduction gives the same upper rate with $O(\sqrt n\log^2(2n))$ stored numbers. At each dyadic scale keep only the latest completed block summary. Form a block by merging the preceding two child summaries. They have the same sample size and compression level. Once a merge exceeds a cap $K$ that is a power of two, keep every other item in sorted order. The two child empirical distributions give equal weights to each item. The extra error in any cumulative probability from one reduction of $2K$ items is at most $1/(2K)$. The sup error of the merged empirical distribution before this step is at most the maximum of the child errors.

Thus a level of depth $l$ above the singletons has error at most $l/(2K)$. Choose $K$ at least $\sqrt n\lceil\log_2(2n)\rceil$ and within a factor two of this value. This adds $O(1/\sqrt n)$ to each leaf's empirical probability error against exact rank and $O(1)$ to the squared comparator bound up to constants. Inequality (3) applies directly to those approximate experts. It does not require their mixture weights to stay close to the exact algorithm. Each running node also needs two previous loss totals per parity and the preceding prediction. When an observation comparison becomes available, propagate the change in log mixture weight from child to parent before discarding completed nodes. Retain the most recent sorted block for each scale. With $O(\log(2n))$ active scales this gives the stated space bound. A smaller cap may function well, with no such guarantee from this calculation.

Adding one count in each tail, $(r+1)/(m+2)$ for $r$ preceding values below the query among $m$, changes the probability by at most $1/(m+2)$. This also preserves the Brier loss proof. A natural alternative weights experts by their Bernoulli likelihood on the same comparisons. The squared-loss proof above concerns the exponential of negative half squared error. The likelihood variant is a separate empirical comparator.

## Likelihood weighting on successive comparisons

There is also a guarantee for the **uncompressed** likelihood comparator just described. Use $(r+1)/(m+2)$ and the same padding, tree prior and parities. For each $i<n$ let $p_i'$ be the conditional success probability of $Z_i$ under $P$. Only at most $J-1$ of these differ from $p_i$. Write $\ell(z,q)$ for negative Bernoulli log likelihood. For any sequence of predictions $q_i$ available through time $i$, set
$$
 D(q)=\sum_{i<n}\{\ell(Z_i,q_i)-\ell(Z_i,p_i')\}.
$$
Use conventional endpoint values with impossible events omitted. The likelihood product of the mixture telescopes on each parity, so $D(\widehat p)\le D(p^{\rm leaf})+4L\log2$ for the good partition. Furthermore
$$
 \mathbb E_P\exp\left[-D(q)/2+\tfrac12\sum_{i<n}(p_i'-q_i)^2\right]\le1 .
$$
Conditionally the expectation of the square root likelihood ratio is the affinity of two Bernoulli distributions. This is bounded by $\sqrt{1-(p_i'-q_i)^2}$ by Cauchy–Schwarz applied to the difference of the two probabilities, hence by $\exp(-(p_i'-q_i)^2/2)$. Iterate this inequality. The positive part of $\sum(p_i'-q_i)^2-D(q)$ has bounded second norm by the exponential tail. Thus a second-norm bound for the positive part of the comparator log loss suffices.

At a change the comparator pays at most $\log(m+2)$ where $m$ is the current leaf length, bounded by the length of the ending segment inside the logarithm with the same additive two. Even singletons with absent history satisfy this bound. Summation costs $O(J\log(en/J))$ by concavity. At an ordinary query in a good nonsingleton leaf, conditional on the query alone let $p=p_i$ and $q=(R+1)/(m+2)$, with $R$ binomial with parameters $m,p$. Uniformly in $p$,
$$
 \left\|\frac{(p-q)^2}{q(1-q)}\right\|_2\le K/m .
$$
For the $1/q$ term use $\mathbb E|p-q|^8\le K(1+mp)^4/(m+2)^8$ by expansion, and $\mathbb E q^{-4}\le K'(m+2)^4/(1+mp)^4$ by splitting at $R=mp/2$ and using the binomial lower tail. Cauchy–Schwarz proves the claim for this term. Reflect for $1/(1-q)$. Singletons cost a bounded amount with the same smoothing.

The conditional mean of each ordinary log loss difference given the data through $i$ is at most this chi-squared divergence. Its conditional second moment is at most a constant times the divergence since $x\log^2 x\le K(x-1)^2$ on the positive axis. Sum the second norms of the means, then use orthogonality for the centered martingale terms. A whole good leaf contributes at most a constant to the sum of mean norms and to the sum of expected variances. Over all leaves this gives $O(L+\sqrt L)$ plus the change costs above. Apply the exponential inequality to the mixture, replace $p_i'$ by $p_i$ at cost $O(J)$ and use (2) as before.

This argument allows an efficient nonlinear streaming layer with a different update on the same statistics. The error rate only bounds its **calibration cost**. The experimental question is whether the constants make it effective on practical input lengths.
