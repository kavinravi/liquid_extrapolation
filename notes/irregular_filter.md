# Compressing irregular evidence at any total signal strength

15 December 2026 UTC. The [two-sum filter](bridges.md) has excess squared loss $O(d^{-3})$ using $d$ linear measurements, with a constant depending on total signal strength. A longer record with an unknown observation scale can carry much more signal than expected. Here we give a uniform version. The filter spends its resolution according to two quantities, how much new signal an interval contains and how likely a change is inside it. A determinant identity explains why earlier errors can be tolerated.

## Result

Take an initially fair hidden sign $\theta_0$. At step $i$ flip independently with probability $(1-a_i)/2$, $a_i=e^{-\lambda_i}$, then observe
$$
 X_i=b_i\theta_i+Z_i,\qquad Z_i\overset{\rm iid}\sim N(0,1).
$$
The noise is independent of the signs. Allow a known arbitrary schedule, independent of the signs and Gaussian noises, with $\lambda_i\ge0$, $\sum_i\lambda_i\le K$ and real $|b_i|\le B$. Either quantity may vanish at any step. Put $q_i=b_i^2$. The total $Q=\sum_i q_i$ can be as large as $n B^2$. All claims hold conditional on the schedule.

For any $d\ge1$ there is a deterministic choice of at most $d$ linear measurements and a decoder with
$$
 \boxed{\qquad
 \|F-\widehat F_d\|_{L^4(P)}\le C_{K,B}d^{-3/2},\qquad
 F=\mathbb E[\theta_n\mid X].
 \qquad}
$$
Here $P$ is the true observation law. In particular excess squared loss is at most $C d^{-3}$. Forming the measurements and decoding takes $O(n)$ scalar operations and at most $O(d)$ two-by-two matrix multiplications. The constants are independent of total signal, mesh ratio and length. If $K,B>0$, the worst-case squared error order over this class is sharp even for adaptive linear measurements for $d\le\gamma n$, since it contains the constant-rate [hard law](evidence.md#the-dimension-theorem) at a fixed positive total signal. A single known schedule can be easier.

These are exact real-arithmetic statements. The supplied schedule is essential. Evaluating a controller that itself inspects the test readings would exceed the information budget. An exogenous controller can be evaluated separately.

## Two identities for the exact filter

For an interval following step $i$, use as reference independent standard Gaussians on that interval. The usual transition matrix has diagonal $(1+a_j)/2$ and off-diagonal $(1-a_j)/2$. Multiply it on the right by the diagonal observation likelihoods $\exp(\pm b_j X_j-q_j/2)$. The product $M$ of these matrices from $i+1$ to $n$ has
$$
 \det M=\exp\left(-\sum_{j>i}(\lambda_j+q_j)\right).
$$
Write $h$ for the mean sign under an incoming prior and $L_h$ for the likelihood of the suffix under this prior relative to the reference. Let $F_h$ be the outgoing mean. The normalized two-coordinate product gives the exact differences
$$
 F_h-F_k=(h-k)\frac{\det M}{L_h L_k},\qquad
 \frac{\partial F_h}{\partial R}=(1-h^2)\frac{\det M}{L_h^2},\qquad h=\tanh R .
$$
For example, the numerator of the first difference is the determinant of the two starting probability rows times $\det M$ times two. Each denominator is the sum of the appropriate unnormalized row.

If $h$ is the true filtered mean at $i$, then conditional on the prefix the suffix has density $L_h$. The first identity and $L_0\ge\exp(-\sum_{j>i}q_j/2)$ by sign symmetry give
$$
 \mathbb E[|F_h-F_0|\mid X_{1:i}]\le
 \exp\left(-\sum_{j>i}(\lambda_j+q_j/2)\right).
$$
Thus one can **reset to a fair sign** before a suffix containing enough signal. For the derivative $G_i=\partial F_h/\partial R$, cancellation of the entire likelihood gives an equality,
$$
 \mathbb E[\sqrt{G_i}\mid X_{1:i}]
  =\sqrt{1-h^2}\,\exp\left(-\tfrac12\sum_{j>i}(\lambda_j+q_j)\right).
$$
The derivative lies in $[0,1]$. It is the product of the final $\tanh$ derivative and the derivatives of the intervening half-log-odds transitions, each in $[0,1]$. In particular $G_i$ increases with $i$ on a given path. Also, changing $R$ by $z$ multiplies the derivative by at most $e^{2|z|}$. To see this, write $L_h=(e^R L_++e^{-R}L_-)/(2\cosh R)$ using the likelihoods conditional on a pure incoming sign. Substitution cancels $\cosh^2 R$.

## Forming and allocating the blocks

1. For sufficiently large $d$, keep the shortest suffix with total $q$ at least $12\log d$, or the whole record if there is less signal. Start it with a fair sign. The fourth power of the reset error has expectation $O(d^{-6})$ by the first identity and $|F_h-F_0|\le2$. The marginal law of the retained record agrees exactly with its law from a fair start.
2. Starting from the end, group consecutive steps until their $q$ sum reaches one. Repeat, keeping any final shorter group. Call the most recent group $j=0$, then $1,2,\ldots$. Each group has total signal at most $1+B^2$. At least $j$ units of signal follow group $j$. There are at most $C_B+12\log d$ groups. The same analysis works for any retained suffix with $O(1+\log d)$ signal.
3. Give group $j$ the integer budget $m_j=\lceil d/(16(j+1)^2)\rceil$. Within a group of total signal $Q_j$ and total rate $\Lambda_j$, give each step weight
$$
 w_i=\tfrac12(q_i/Q_j+\lambda_i/\Lambda_j).
$$
If one sum is zero, copy the other term into its place. When both vanish the group can be omitted. In cumulative weight coordinates mark all interior multiples of $1/m_j$. A step straddling a mark is retained as a singleton. Cut at marks that coincide with step boundaries. Assign zero-weight steps to a neighboring piece. This gives at most $2m_j-1$ blocks, and every nonsingleton has total signal at most $2Q_j/m_j$ and total rate at most $2\Lambda_j/m_j$. Equivalently assign every non-straddling positive-weight step to its bin, and remove zero-weight steps before partitioning. At most $m_j$ bins can be used and at most $m_j-1$ singletons straddle marks. The total number of measurements is at most $4\sum_j m_j\le d$ for large enough $d$, since $\sum_{l\ge1}l^{-2}<2$. For smaller $d$ a zero output suffices on enlarging the constant.
4. In each block keep the exact transition of its boundary signs $l,r$. At a step with cumulative rate $s$ through the step from the left and block rate $t$, use
$$
 L_i=\sinh(t-s)/\sinh t,\qquad R_i=\sinh(s)/\sinh t,\qquad
 U_i=L_i l+R_i r.
$$
For $t=0$ only equal endpoints occur. Use $L_i=0,R_i=1$. The transition law gives $U_i=\mathbb E[\theta_i\mid l,r]$ by the same [bridge calculation](bridges.md#use-the-two-ends-of-a-block) with integrated rates. A singleton is exact. Use measurements $z_L=\sum b_i L_i X_i$, $z_R=\sum b_i R_i X_i$ and transfer
$$
 M^{\rm approx}_{lr}\ \propto\
 (1+lr e^{-t})\exp\left(l z_L+r z_R-lr\sum_i q_i L_i R_i\right).
$$
Only a common scalar is omitted. In the proof use the full Gaussian likelihood including that scalar. Multiplying gives precisely the filter with conditional means $b_i U_i$ and independent unit noise given all block boundaries.

## Local control relative to each endpoint pair

In one group let $m=m_j$ and **condition the hidden path on both group endpoints**, choosing any pair of positive probability. This includes two different signs when their probability is arbitrarily small. The exact and approximate conditional observation likelihoods relative to standard Gaussian $\mathcal N$ on this group are $A=\mathbb E K_\theta$ and $C=\mathbb E K_U$, where
$$
 K_v(X)=\exp\left(\sum_i b_i v_i X_i-\tfrac12\sum_i q_i v_i^2\right).
$$
We show for any fixed finite $p\ge1$ that
$$
 \|A-C\|_{L^p(\mathcal N)}\le C_p m^{-3/2},\qquad
 \|\log A-\log C\|_{L^p(P)}\le C_p m^{-3/2}.
$$
The $P$ norm uses the actual marginal observations. Constants in the rest of the argument may depend on $K,B,p$.

For a nonsingleton subblock $I$ of positive signal $Q_I$, condition further on all subblock endpoints and set
$$
 V_I=Q_I^{-1}\sum_{i\in I}q_i\,\mathbb E_*[(\theta_i-U_i)^2].
$$
Here $\mathbb E_*$ is conditional on these endpoints, while the next expectation averages over internal endpoints keeping just the group's endpoints fixed. Then $\mathbb E V_I\le C/m$. Indeed using the left endpoint as the estimate costs at most four times the probability of a flip inside $I$. Before conditioning on the right end of the group this probability is at most $\Lambda_I/2$. The probability of a specified different right sign is $(1-e^{-\Lambda_j})/2\ge c_K\Lambda_j$, and of an equal sign at least one half. Use $\Lambda_I\le2\Lambda_j/m$. At zero rate the variance is zero. Set $V_I=0$ for singletons and zero signal.

Apply the [two independent paths likelihood calculation](bridges.md#likelihood-comparison) within the group, replacing $b^2$ inside each dot product by $q_i$. Given the internal endpoints the block residuals are centered and independent across blocks. For the independent second copy use primes. The conditional estimate of the squared likelihood error, after averaging the signed exponential difference, is bounded by a constant times
$$
 \left(\sum_I Q_I^2 V_I\right)
 \left(\sum_I Q_I^2 V'_I\right)+
 \sum_I Q_I^2 V_I V'_I .
$$
Every exponent in that calculation is bounded by a constant times $Q_j$. The two copies of the internal endpoints are independent. Only nonsingletons contribute, with $Q_I\le C/m$ and $\mathbb E V_I\le C/m$. The expectation is $O(m^{-4}+m^{-3})$. This proves the $L^2$ estimate and also proves it with every $b_i$ multiplied by any fixed constant. The partition is unchanged under that common scaling within the group.

### Moment comparison without dimension dependence

Here is an elementary way to pass to the higher moments used below. For any finite signed measure $\mu$ supported on a bounded Euclidean ball let
$$
 f_c(x)=\int \exp(c u^\top x-c^2\|u\|^2/2)\,\mu(du),\qquad
 T_k=\int u^{\otimes k}\,\mu(du).
$$
For any even integer $p\ge2$ and fixed $c>\sqrt{p-1}$,
$$
 \|f_1\|_{L^p(\mathcal N)}\le C_{p,c}\|f_c\|_{L^2(\mathcal N)}.
$$
In fact $\|f_c\|_2^2=\sum_{k\ge0}c^{2k}\|T_k\|^2/k!$ by the Gaussian product identity, using Euclidean tensor norms. For the $p$th moment expand $\exp(\sum_{i<j}u_i^\top u_j)$ under $\mu^{\otimes p}$. With $k_{ij}$ the multiplicity of edge $ij$, and $d_i$ the sum of multiplicities incident at $i$, each resulting absolute term is at most
$$
 \frac{\prod_i\|T_{d_i}\|}{\prod_{i<j}k_{ij}!}
 \le \|f_c\|_2^p\left(\frac{p-1}{c^2}\right)^{\sum_{i<j}k_{ij}}.
$$
For the first inequality sum over the coordinates in each dot product. Each coordinate index appears in two of the tensors. Cauchy–Schwarz over that index replaces those two arrays by their Euclidean norms in the index, with all other indices fixed. Repeat for every index. For the second use the squared norm expansion above and the multinomial bound $d_i!/\prod_{j\ne i}k_{ij}!\le(p-1)^{d_i}$, writing $k_{ji}=k_{ij}$. The resulting finite product of geometric series converges. The expansions are justified by bounded support, also under total variation of the signed measure. This comparison is enough here and does not require optimal constants.

Apply it to the difference of the mixing laws of $(b_i\theta_i)$ and $(b_i U_i)$ conditional on the group endpoints. The preceding $L^2$ result at the larger common scale proves every fixed positive moment bound by monotonicity of norms. Both $A,C$ and their reciprocals have bounded Gaussian moments of every fixed positive order. For powers at least one or negative powers, apply Jensen to the positive mixture of likelihoods and use $\sum q_i\le1+B^2$. The true group marginal density has the same moment bounds. Hölder's inequality with
$$
 |\log A-\log C|\le|A-C|(1/A+1/C)
$$
now proves the asserted estimate under $P$. The maximum absolute entrywise log error $E_j$ of the two group transfer matrices, ignoring their common zero entries, satisfies the same bound since their boundary transition probabilities agree and there are only four entries.

## Propagation to the terminal prediction

Work on the retained suffix from a fair prior. The exact filter using just these observations will be the reference in this step. The preceding moment estimate gives
$$
 \left\|\sum_j E_j\right\|_8
 \le C\sum_j m_j^{-3/2}
 \le C d^{-3/2}(1+\log d)^4 .
$$
In particular the probability of $\sum E_j>1$ is at most $C d^{-12}(1+\log d)^{32}=O(d^{-6})$. On this exceptional event use boundedness of both estimates.

On the complementary event replace exact groups by their approximations in chronological order, always retaining the **exact** future. A product of nonnegative matrices perturbed by entrywise factors in $[e^{-E_j},e^{E_j}]$ changes each positive path sum by factors bounded by the exponentials of the summed errors. In particular the half log odds at the end of the newly replaced group change by at most $E_j$ in this replacement. Both old and new half log odds there are within one of the entirely exact calculation. This uses positive sums for both possible terminal signs, guaranteed by a fair start and positive no-flip probabilities.

Let $i_j$ be that group's last index. Applying the derivative comparison to the exact future shows the terminal difference in this replacement is at most $e^2 E_j G_{i_j}$. From the exact square-root expectation, $0\le G_{i_j}\le1$ and the signal in its future, $\|G_{i_j}\|_8\le e^{-j/16}$. No independence of the errors is needed. The fourth norm of the total difference on the good event is at most
$$
 C\sum_j\|E_j\|_8\|G_{i_j}\|_8
 \le C d^{-3/2}\sum_{j\ge0}(j+1)^3 e^{-j/16}
 \le C' d^{-3/2}.
$$
Combining with the exceptional event and the reset estimate proves the result.

## A uniform gain derivative

For use when fitting the law, multiply all $b_i$ by a common positive parameter and differentiate $F$ in its logarithm, at the parameter producing the data. Holding the readings fixed, this derivative is
$$
 \sum_i b_i X_i G_i .
$$
Its fourth norm is bounded by $C_{K,B}$ even if $Q$ grows. Form the groups above on the **whole** record. Within group $j$, monotonicity of $G_i$ and summation by parts bound the group contribution by $2G_{i_j}$ times the largest absolute partial sum of $b_i X_i$ within the group. Conditional on the hidden path these partial sums have total absolute drift at most $Q_j$ and Gaussian variance at most $Q_j\le1+B^2$. The maximum therefore has uniformly bounded eighth moment by the Gaussian maximal inequality. Apply Hölder and sum $\sum_j e^{-j/16}$. This estimate is for the derivative at the correct parameter under its own distribution. A change of measure is needed when evaluating a wrong filter.

## Uniform training and deployment bound

Return to the [two-duration calibration problem](signal_power.md#learning-the-power-while-compressing-the-next-record). We can now let the unknown power range over the **whole interval** $0\le p\le1$, at every $n$. The same minimax excess mean squared error holds,
$$
 R_{N,n,d,D}\asymp\min\!\left\{1,\frac{\log^2(nh_0)}{ND^2}+d^{-3}\right\},
 \qquad 1\le d\le\gamma n,\quad \log(nh_0)\ge1.
$$
At $d=n$ omit the $d^{-3}$ term. The lower bound already holds on the smaller class with $A\le1/2$. For the upper bound let $v=g(nh_0)^{1/2-p}$ denote the true effective gain. Estimate $\log g$ and $\alpha=p-1/2$ by the same two group averages on the log scale, clipping them to their allowed ranges. In the preliminary mean clipping now use $[g_-e^{-D_{\max}/2},g_+e^{D_{\max}/2}]$. Put
$$
 R=\frac{\log^2(nh_0)}{N D^2},\qquad
 \Delta=\log\hat v-\log v .
$$
For $N\ge2$ the second and fourth moments of $\Delta$ are bounded by $C R$ and $C R^2$ by Gaussian averaging and Lipschitz clipping. Both $v/\sqrt n$ and $\hat v/\sqrt n$ are bounded by a constant depending on $g_+,h_0$. Assume $R$ small and $d$ large. In the other cases boundedness suffices with a larger constant.

Choose $d_0=\min(d,R^{-1/3})$ and $T=24\log d_0$. Retain the shortest suffix carrying estimated total signal at least $T$ or the entire record if that is impossible. Its **estimated** signal is at most $T+C$. Use the preceding two-sum construction on this suffix with the fitted law and the full measurement budget $d$, without a second truncation. The group count is $O(1+\log d)$ as required. When $d=n$ instead evaluate the exact fitted filter on the suffix and set $d_0=R^{-1/3}$.

On the event $|\Delta|\le\min(1/4,T^{-1/2})$, a truncated suffix has true signal at least $T/2$. The squared risk from resetting is therefore $O(e^{-T/4})=O(d_0^{-6})$ by the first identity. If the whole record was kept there is no reset error. Under any intermediate gain $w$ between $v$ and $\hat v$, the true marginal law of the retained observations has a likelihood ratio with uniformly bounded second moment. In fact, including the latent signs first, conditional Gaussian shifts give the second moment
$$
 \exp\left(\frac{n_{\rm kept}}n(v-w)^2\right)\le\exp(C(T+1)\Delta^2)\le C'.
$$
Marginalizing only decreases it by Jensen. Cauchy–Schwarz therefore transfers the uniform fourth-norm compression estimate at $\hat v$ to squared error $O(d^{-3})$ under the true law, or zero for the full filter. The same argument transfers the fourth-norm gain derivative at each intermediate law to a bounded second norm under the true law. Integration over log gains on this **same suffix** costs $O(\Delta^2)$ in squared error.

Finally the excluded calibration event has probability $O(R^2(1+T)^2)=O(R)$ by the fourth moment and $T\le8\log(1/R)$. Use boundedness here, average the good-event bound, and use $d_0^{-6}\le d^{-6}+R^2$ for $d<n$. For $d=n$ this term is $R^2$. This proves the upper bound. The construction has no prior indication whether the next record will have almost no signal, a constant amount of signal or a growing amount of signal.
