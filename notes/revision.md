# One terminal estimator for every number of calibration changes

15 December 2026 UTC. The [streaming construction](hidden_changes.md) has two open practical issues. The best rates at zero and one unknown change use different estimators. The [initial simulation](hidden_test.md) also found cases in which a short rolling window was much better than either streaming tree. At a terminal query we can revise earlier scores. The following selection rule works without knowing the number of changes, the calibration functions, the signed gains or the target labels. It uses only order comparisons.

## Pair the observations for selection

On each channel separately, pair positions $(1,2),(3,4),\ldots$. Put one member of each pair in each of two lists, in pair order. The assignment is fixed or randomized independently of the data. A final unpaired position may receive coordinate zero at unit cost. For each list do the following.

1. Given **only this list**, compute $M$ candidate vectors of estimated cumulative probabilities at its own observations. A candidate can use the entire list, with no access to its partner list. Cumulative probabilities lie in $[0,1]$.
2. For each reading form the binary target indicating that its partner reading is at most this reading. Select the vector with smallest total squared error to these binary targets.
3. For that list, return twice the chosen probabilities minus one in original time order.

Do this for both lists. One can average the final coordinate estimates from several assignments before filtering. All reading comparisons use only the prefix through the requested query. The selected scores for the open history may change when a new reading arrives.

For either list write $p_i$ for the true marginal cumulative probability at query $i$, $Z_i$ for its comparison and $p_i'$ for its conditional mean under the independent reference law given the entire query list. The $Z_i$ are conditionally independent. Except on pairs crossing a boundary, $p_i'=p_i$. Hence $\|p-p'\|^2\le J-1$ for the Euclidean norm. This comparison does not require the two marginal transformations to belong to any finite-dimensional family.

**Selection bound.** Conditionally on the query list, fix any candidate $v$ and consider the other candidates $u$. With probability at least $1-e^{-x}$, simultaneously
$$
 2\langle u-v,Z-p'\rangle
 \le \tfrac14\|u-v\|^2+2(\log M+x).
$$
For example, Hoeffding's exponential bound for a sum of independent centered terms of ranges $2|u_i-v_i|$ gives moment generating function at $1/2$ at most $\exp(\|u-v\|^2/8)$. Take a union bound. Expanding the empirical loss inequality against $v$ now gives
$$
 \|\widehat p-p'\|^2\le 3\|v-p'\|^2+4(\log M+x).
$$
Replace $p'$ by $p$, integrate the exponential tail and take second norms, obtaining
$$
 \left\|\|\widehat p-p\|^2\right\|_{L^2(P)}
 \le C\left(\min_v \left\|\|v-p\|^2\right\|_{L^2(P)}+J+\log M\right). \tag{1}
$$
The minimum compares fixed procedures, each of which may depend arbitrarily on its own list. There is no independence assumption between the two directions of selection, between different assignments, or between the candidates. Add the bounds for the two lists and use convexity for averaging over assignments.

## A fast candidate for one unknown change

Use the [single-change argument](hidden_changes.md#the-cost-of-at-most-one-change) on a list of length $m$. Its proof does not need a search over every combination of time and threshold. It needs a threshold which, in the high-signal case, captures a fixed positive fraction of the distribution change.

First search splits $k$ in
$$
  \{2^j,\ m-2^j:\ j\ge0,\ 2^j<m\}.
$$
For each, compute the largest normalized two-sample cumulative probability difference over all thresholds. Pick the threshold with largest such contrast. Now search all times by the ordinary least-squares contrast for this **one** threshold. Use empirical distribution estimates on each side at the best time.

To verify the first step, suppose a true split $r\le m/2$ has normalized noiseless contrast $T$. Choose the largest power of two $k\le r$. The ratio of noiseless contrasts at the best threshold is
$$
 \sqrt{\frac{k(m-r)}{r(m-k)}}\ \ge\ 1/2.
$$
Reflect for a split nearer the other end. The uniform noise bound from the single-change proof is still valid. If $T$ exceeds a sufficiently large multiple of that bound, the best threshold on the smaller grid carries at least a quarter of the true cumulative distribution difference. At that threshold the second stage is least squares over **all** split times. Thus the same proof works with different constants. If $T$ is small the same trivial approximation bound applies. Use one sort of amplitudes, then $O(\log m)$ vector prefix sums of indicators in sorted order in stage one and one time-ordered prefix sum in stage two. This takes $O(m\log(2m))$ time. For ties in the absolute contrast, choose the first in a fixed order. There are almost surely no tied readings under the reference law.

## Consequence for the sign posterior

Include at least these three candidates on each list.

* The empirical distribution over the entire list.
* The single-change rule just described.
* One of the [streaming trees](hidden_changes.md#a-causal-estimator-without-a-supplied-count) run on that list.

Each list inherits at most $J$ segments. In the constant case its whole-list estimator has total squared error bounded in second norm by a constant by the binomial moment calculation. For one hidden cut, the second method has bound $O(\log\log(16n))$. For $J\ge3$ the streaming estimate has bound $O(J\log(en/J))$, also when $J$ exceeds the list length, since a trivial bound is then enough. Replacing a within-segment empirical distribution value at rank $r$ by $r/(m_{\rm seg}+1)$ changes it by at most $1/m_{\rm seg}$, preserving the first two rates. A constant number of further bounded candidates changes only constants in (1). The dyadic tree can be padded as before.

Consequently a **single procedure independent of $J$** achieves all three rates in [equation (1)](hidden_changes.md#result) for centered exogenous gains, by the [coordinate error reduction](hidden_changes.md#why-coordinate-error-is-sufficient). With the three required candidates its time cost is $O(n\log^2(2n))$ per terminal query. The lower bounds already permit the predictor to know the count limit. Revealing that limit cannot improve the order. This argument extends to fixed smooth fitted scores with centered exogenous multipliers when the target is their own original-coordinate output. It does not eliminate errors of those fits.

For the empirical comparison also try recursively splitting the two sides at the time above if its normalized contrast exceeds a cutoff, up to twice the dyadic depth. These are ordinary binary segmentation heuristics. This proof imposes no oracle guarantee on them individually. The selection rule deliberately charges a constant for comparing them.
