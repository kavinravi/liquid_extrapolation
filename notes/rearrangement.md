# Reordering commands without changing any column

14 December 2026 UTC. The [full-range lower bound](edge_rate.md) concerns independent uniform drives. We can change its rate with a permutation in each column of the command bank. This is a design of training **inputs** before asking for the responses. Reusing labels attached to the old trajectories would be incorrect.

## Experiment and guarantee

Start with an $N$ by $k$ table of independent uniform draws on $[-1,1]$. Each row will be a record from rest. Hold each command for $h$. Reserve half the rows intact and use the others for the following operation, carried out by [the code](../reversals/__init__.py) at $k=24$.

1. Choose an integer $1\le m\le k-2$. In the selected rows, keep the original first column. Permute columns 2 through $m$ to have the same rank order as column 1.
2. Permute column $m+1$ in the opposite order. Keep column $m+2$ and any later ones untouched.
3. Measure the new histories. At every token position the entire empirical input distribution is unchanged. Only the dependence between positions is different.

Under the [same assumptions on gain, field, observations and tests](edge_rate.md#setup-and-result), take $m$ equal to the smaller of $k-2$ and $\lceil 2\log N/(ah)\rceil$. At bounded $k$ the trivial bound can always be used. Define
$$
 b=\frac{\log N}{N},\quad d=e^{-ahm},\quad E=b^2+\epsilon .
$$
For sufficiently large $N$ there is an estimator whose full-amplitude minimax errors are bounded above by
$$
 C D \quad\text{and}\quad C\min(1,D/\tau), \qquad
 D=d^3+\min(E^{2/3},E/\tau)
$$
for mean speed and tracer respectively. This is an achievable bound. We do not claim optimality in $N$. Conversely, **no design** with length-$k$ records starting at rest under the same amplitude constraint can avoid the speed lower bound of order $e^{-3ah(k-1)}$. The inaccessible band in the [edge proof](edge_rate.md#how-close-can-a-random-reversal-get) applies to any such inputs, including adaptively chosen ones.

For example choose $k=2+\lceil (2/3)\log N/(ah)\rceil$, noiseless data and a fixed minimum command duration. Randomly ordered inputs have worst-case error decaying slower than any inverse power of $N$. Reordering the very same commands permits error $O(N^{-2}\log^2 N)$. In terms of the total command count $M=Nk$ the latter bound is $O(M^{-2}\log^4 M)$. Matching input histograms and training tokens cannot control for this effect.

## Proof

Use the feasible-model argument and notation of the [full-range proof](edge_rate.md#compare-two-feasible-explanations). Every observation discrepancy of the two models is at most $2\epsilon+M^{-4}$. We want to control the functions $P=F_2-F_1$ and $Q=q_2-q_1$ outside the central residual interval. All high-probability statements below can have failure probability $O(N^{-10})$ by taking the constants sufficiently large. All are uniform over feasible models.

### The unchanged records

The untouched half gives
$$
 |c_2-c_1|+\sup_{[-1,1]}(|P|+|Q|)\le C E .
$$
For a direct uniform version of the [gain proof](passive_rate.md#removing-knowledge-of-the-gain-with-a-third-command), cover the first-input interval with bins of lengths between $C_0b$ and $2C_0b$. With high probability every bin has a first input and has one followed by a same-sign second input. This follows by the union bound and exponential probability of an empty bin. For an interval next to a boundary one may use two separated bins on its inner side. Linear interpolation or extrapolation over this mesh has bounded weights and error $O(b^2)$ for a function with bounded Lipschitz derivative. First apply this to $A_2-A_1$ as defined in the full-range proof. To estimate the gain, fix the small constant $t$ used in the gain proof. Require the same bin property on $[-6t,6t]$ retaining only pairs with second drive in $[-t,t]$. The retention probability is constant. Interpolate the bound (3) of the gain proof to get (4) uniformly with remainder $O(E)$. The weights can be taken nonnegative on $[-3t,3t]$, leaving the coefficient of $|\Delta|t^2$ independent of $t$. One triple in the specified fixed box then gives the claimed gain error by the same substitution. With known gain this step is omitted. The first observations now bound $P$ and the retained same-sign pairs bound $Q$ at their first inputs. Interpolate $Q$ exactly as for $A_2-A_1$.

### How the ordered columns sample residuals

Let $n$ be the selected row count. Consider rows in increasing first-column order, up to rank $\lfloor n/3\rfloor$. With high probability the first $m$ commands of each are nonpositive and the next command is positive. At the last rank considered, these columns are in $[-.4,-.25]$ and $[.25,.4]$ respectively. These bounds follow by binomial concentration for the two fixed quantile brackets and a union bound over $O(\log N)$ columns. Throughout the first $m$ steps the state and drive lie in $[-1,0]$. Thus all these transitions use only the calibrated residual range. Contractivity makes the error in the fitted pre-reversal state at most $CE/(1-e^{-ah})$.

Let $r_i$ be the true starting residual at reversal in rank $i$. Scalar comparison makes the pre-reversal state nondecreasing in rank. Hence $r_i$ is nonincreasing, with $r_{\lfloor n/3\rfloor}\le .8$ and every $r_i\ge .25$. Different histories have inputs but no state resets during these $m$ commands.

To extract $Q$ as well as $P$ keep ranks whose next untouched command has magnitude below a fixed $\eta_0>0$. One can take $\eta_0<\min((1-e^{-ah})/8,e^{-Lh}/8)$. After the reversal each state lies at least $2\eta_0$ from either boundary by the state displacement and the remaining residual. Thus the last observed command probes the central range. The retention indicators are independent across ranks and independent of the first $m+1$ columns. A union bound gives a retained rank in every run of $q=\lceil C_1\log N\rceil$ successive ranks including the first and last windows.

Simultaneously, in every sorted column any $q+1$ successive order statistics span at most $C_2 b$, including distances from the endpoints. Indeed partition the range into bins of width between $C_3 b$ and $2C_3 b$. By taking $C_3$ large relative to $C_1$, every bin has more than $q+1$ observations with high probability by the binomial lower tail and a union bound. Two such bins suffice to bound any indicated span. The high-ranked reversal values are ordered in the opposite direction, so this argument applies to that column as well.

If the input trajectories of two ranks differ by at most $v$ in each entry, their states from rest differ by at most $v$ at any time. At separation $v$ the difference of their derivatives cannot increase the separation by monotonicity of $g$. Thus successive retained residuals differ by at most $2C_2 b$. In the first retained row, all first $m$ drives are within $C_2 b$ of $-1$ and the reversal is within $C_2 b$ of $+1$. Its residual is at least $2-d-2C_2 b$ by comparison to the constant extreme. The final retained row has residual below one for large enough $N$. These rows cover the upper extension with mesh norm $O(b)$. The bottom third in reversed rank order, changing the signs in the argument, does the same on the other side.

### Use the measurements

At every retained residual the pre-reversal state error and gain error are $O(E)$. Its observation thus gives $|P(r_i)|\le CE$. The next drive probes the central region, where $P$ is already bounded. Its measurement and the lower slope of $F_2$ then imply $O(E)$ state error just after the reversal. Consequently $|Q(r_i)|\le CE$. All implications use the fitted field and the true field on the actual observed rows, with no oracle access to the residuals during training.

A mesh with maximum gap $C_4b$ permits bounded-weight linear interpolation using two points at least $C_4b$ apart within distance $4C_4 b$. At an end both points can be on the same side. Their Lipschitz derivative error is $O(b^2)$. Hence $|P|+|Q|\le CE$ on $[-2+d,2-d]$, allowing this same interpolation at a distance $O(b)$ past the extreme retained point. Apply the [field and occupation argument](edge_rate.md#pass-from-observations-to-arbitrary-schedules) with edge thickness $d$ and error $E$. The interior contributes $O(\min(E^{2/3},E/\tau))$ and the edge contributes $O(d^3+E)$. The bad event is negligible even after taking an RMS. This proves the guarantee.

## Limits

A learner selecting from all compatible fields is an existence argument. The [implemented estimator](passive_method.md) uses splines and a profile objective, and can react to duplicate drives or poor conditioning. The proof does not say that a generic neural encoder can discover or use these pairs. Reordering changes the empirical distribution of entire histories and the responses they elicit. Scores on extreme reversals, typical fresh commands and ordinary ID samples answer different questions. The [numerical protocol](rearrangement_protocol.md) keeps them separate.
