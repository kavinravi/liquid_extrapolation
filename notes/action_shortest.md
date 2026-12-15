# Certifying the first possible error

14 December 2026 UTC. Post-hoc analysis. The [all-word study](action_complete.md) settles whether each of the 384 fitted probability-state controllers can make a mistake in exact real arithmetic. For 381 it provides a particular word. We now ask for the **minimum length of any such word**, over all starting markers and all commands. The initial marker counts as one token. A word of length one reads the decoder at the initial state. The result is about these learned binary32 coefficients interpreted as exact reals. Rounding at each arithmetic operation, perturbed commands and controllers with attention are outside this calculation.

## Proof obligations

An entry of length $m$ in the [new file](../results/sweeps/action_shortest/scores.csv) needs two independent checks.

1. Its particular word ends with the wrong color and has a strictly positive opposing logit gap. Use the [existing directed arithmetic](action_complete.md#a-finite-witness-for-failure) at scale $2^{144}$. This gives the rational lower bound in the file.
2. Every marker and all words of lengths through $m-1$ have a **strictly correct** color. Use the algorithms below. If a proposed word is beaten, shorten it and check again. No tie is accepted.

The first pass uses heuristic search to get an upper bound. For a linear recurrence, keep candidate suffixes with high rival scores at the marker or after a bounded prefix. In the other models, start from all markers and keep paths with high rival state masses or opposing decoder scores, grouped by the true state. Previously verified words remain available. Search can affect cost. Only the two checks above can establish a minimum.

## Linear models

Let $\mathcal H_{t,i}$ contain the real probability vectors that can occur at true state $i$ after **at most** $t$ operations from any marker. Precompute bounds $U_{t,i}(S)$ on the mass in specified subsets $S$. At $t=0$ this mass is the indicator of $i\in S$. To upper bound $h v$ for a column vector $v$, sort its entries in descending order and let $S_j$ be the indices of the first $j$. Then
$$
 h v\ \le\ v_{(n)}+\sum_{j=1}^{n-1}(v_{(j)}-v_{(j+1)})\,U_{t,i}(S_j).
$$
For eight states store every subset. For larger machines store singletons and complements. Bound the mass in a requested subset by both the sum of singleton upper bounds and one minus the sum of lower bounds for excluded coordinates, taking the smaller of the two. Update each stored bound by taking the maximum of its previous value and these support estimates applied to $T_a\mathbf{1}_S$ for every incoming true edge $j\xrightarrow{a}i$, using bounds at $j$ before the edge. Clipping an upper bound to one is safe.

Search **backwards**. Initially take each possible true final state with its decoder column for the rival minus the correct color. Each node records the current true state $i$, a suffix of commands and a vector $v$ bounding the final gap from any incoming distribution $h$ by $hv$. A new edge prepended to the suffix replaces $v$ by an upper bound on $T_a v$ and moves to a true predecessor. The command matrix is nonnegative. Check the current starting marker $h=e_i$ directly. If the support estimate using the remaining prefix length is negative, all prefixes ending at this node have been proved safe. Otherwise visit **every** predecessor while length remains. This is an induction over the suffix tree. It does not require the hard rule of the learned model to agree with the target.

The [verifier](../scripts/action_shortest.py) uses integer scales $D=2^{28}$ for both the estimates and their arguments. Compute each matrix enclosure by outward rounding the existing directed softmax bounds. For a signed column take upper coefficients for positive terms and lower coefficients for negative ones, then round up once. Sort these resulting column bounds, whose ordering is exact. Telescoping gaps are nonnegative. Their sum is at most $32D$ in stored units by the magnitude check on each column. Each mass bound is at most $D$. Upper matrix row sums are at most $2D$. These bounds keep sums and differences below the signed 64-bit limit, including the constant term in the support formula.

## Powers and logit mixtures

Use a forward search in [probability ratios](action_complete.md#a-finite-witness-for-success). Ratios $x=h/h_p$ with a positive pivot coordinate $p$ are sufficient to compute each next state and the sign of each color gap. A different pivot can be chosen after each update. For nonnegative boxes $l\le x\le u$ with $l_p=u_p=1$, choose a pivot $d$ for the output and bound every output ratio independently. For power $q$ the next ratio for coordinate $j$ is
$$
 \left(\frac{\sum_i x_i T^a_{ij}}{\sum_i x_i T^a_{id}}\right)^q .
$$
For a mixture of logits $L^a=6 W^a$ the next ratio is
$$
 \exp\!\left(\frac{\sum_i x_i(L^a_{ij}-L^a_{id})}{\sum_i x_i}\right).
$$
Both require extrema of a ratio of linear forms with positive denominator coefficients. The numerator can be signed in the second case. For the minimum, start at the lower corner. Visit coordinates by increasing ratio of numerator coefficient to denominator coefficient, setting each to its upper bound in turn. The minimum occurs among those $n+1$ vertices. Indeed at the optimal ratio $r$, minimizing the numerator minus $r$ times the denominator gives zero. Take the upper endpoint on negative coefficients and lower on positive ones. Ties allow either choice. The maximum uses decreasing order. Monotonicity of the power on nonnegative arguments and of the exponential completes the bound.

Each layer expands every node by every command. Group boxes only when they have the same true state and output pivot. Further partition by the indices and rounded magnitudes of two rivals to reduce overestimation. Merging takes the componentwise hull. It can only enlarge the region. Test the signed decoder gap on each entire box. If the bound allows a mistake, undo that merge by taking every incoming edge and recomputing its image with the fixed suffix to the queried output. Keep the complete parent list even when several boxes have the same label. Continue backwards on any uncertain images. Once a path reaches an initial marker it gives one concrete sequence, which the high-precision test must strictly resolve. A wide enclosure or a memory limit triggers a new search at another resolution and carries no implication about correctness.

### Arithmetic

The [box checker](../scripts/projective_search.py) uses scale $B=2^{26}$. For a power, direct numerator and denominator rounding outwards in opposite directions **before sorting**. Evaluate all ordered vertices. Round each dot product outward to scale $B$, then do integer division with directed rounding at that scale. Repeated squaring with outward rounding gives the power. For a mixture of logits, round the individual logits down once and allow one grid unit on each side of their difference. Divide the signed dot product at scale $B^2$ by the sum of the coordinates at scale $B$ to obtain a directed argument at scale $B$.

For a nonpositive exponent write its absolute integer argument as four base-256 digits. Each digit at each place has its own pair of bounds on the exponential obtained by repeated squaring as in the all-word check. Multiply the four factors with directed rounding. For positive arguments invert the opposing bound with directed division. The pivot ratio itself is exactly one. The exponent magnitude is checked against $16B$ in grid units, so four digits suffice.

In grid units each propagated box has upper coordinate sum at most $48B$ before use. The score used to choose a pivot has magnitude below $8B$, and the signed numerator coefficients at most $16B$. Thus even a selection or weighted sum at the largest allowed scales stays below $768 B^2=3\cdot2^{60}$. A sorted partial sum corresponds to a box vertex. Repeated squaring checks a maximum operand of $32B$ before multiplication. A bound exceeding the accepted range stops that calculation. All rounding and range checks are integer operations. An arbitrary deterministic pivot or grouping is sound when the resulting boxes and checks satisfy these conditions.

## Rechecking

Run on CPU from the repository root with assertions enabled. The first command independently rechecks the original all-word results including the three passes. The second reads the saved minimum witnesses and checks that the search covers every shorter length, including the subtrees excluded by the bounds. The third tests against direct enumeration on small controllers, including erasure, powers and logit mixtures. It also checks individual boxes against all vertices using independent rational calculations.

~~~sh
export CUDA_VISIBLE_DEVICES=''
python -m scripts.action_complete
python -m scripts.action_shortest
python -m pytest -q tests/test_action_shortest.py
~~~

To reproduce the search, use `python -m scripts.action_shortest --generate /tmp/short-words` with a new output directory. Suffix expansion counts concern the linear proof. Box counts include refinement work. They are diagnostics of this implementation. The checker does not infer proof from the number of search nodes.

## Counting every shortest failure

Extend the check through the first failing length $m$. During backwards search, a strictly negative upper bound rules out a whole subtree, including equality. During forward search, every ambiguous merged region at $m$ has to be split back to concrete words or strictly safe subregions. Recheck **every** surviving mistake with the directed high-precision test. Require uniqueness within a fit, a strict margin, agreement on $m$ and inclusion of the original shortest witness. Keep the unsuccessful grid choices and restart the enumeration when precision is insufficient. [The census](../scripts/action_census.py) recorded 28 such retries across the models. These counts include separate entries for the same sequence on different fits.

Let $W$ be the resulting set for a fit with $n$ possible initial markers. If $a(w)$ commands in $w$ are waits, the probability of an error **at the first possible length** under the ordinary independent command law is
$$
 p_m=\frac{\sum_{w\in W} 2^{m-1-a(w)}}{n\,5^{m-1}}.
$$
Under the rare-operation law replace the summand by $98^{a(w)}$ and $5$ by $100$. Save both as fractions. In a fresh batch of 128 ordinary words, the probability of at least one failure at $m$ is $1-(1-p_m)^{128}$. These formulas are conditional on a given fit. They make no prediction about how many longer words give mistakes, or whether a test that inspects later positions detects those.

We reconstructed training pairs and ordinary test pairs for all 96 task and seed groups. On ML2, the stored training, 24-token and 192-token keys agreed within every group across all ten models. A [digest of the reconstructed keys](../results/sweeps/action_census/banks.json) matches the digest over those groups from the 960 original receipts. The 24-token input is the initial part of the 192-token case. Count training examples that contain an offending prefix separately from examples whose single observed label is exactly at its end. Leave both counts empty when $m>24$. The empirical hits on training examples are descriptive because those examples were used to fit the model.

A full recheck of the [2,057 pairs](../results/sweeps/action_census/errors.csv) and [381 sets of counts](../results/sweeps/action_census/scores.csv) writes into a new directory.

~~~sh
out=$(mktemp -d)
python -m scripts.action_census "$out/census"
diff -r results/sweeps/action_census "$out/census"
~~~
