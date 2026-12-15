# One extra probability coordinate can change exact extrapolation

14 December 2026 UTC. This question arose during the [action replication](action_protocol.md), after inspecting its design and partial fit summaries. The result uses only the task tables. It makes an all-length statement in **exact arithmetic**, without adversarial perturbations or a required positive margin uniform in length. It complements the [robustness obstruction](sharpening.md).

## Claim

The 12-state erasure law in [the generator](../research/evaluate.py) cannot be executed correctly for **every** start and finite word by the linear stochastic model on 12 coordinates, with a linear color decoder. Every transition matrix is row stochastic and the identity command has strictly positive entries. The initial state for marker $i$ is $e_i$, as in [the actual model](../research/policies.py). The decoder selects color 1 for a strictly positive score and color 0 otherwise. A bias is allowed since all states have mass one. The row softmax of any finite logits satisfies the positivity condition.

Thirteen coordinates suffice for this law. More generally $n+1$ suffice for **any** deterministic $n$-state transition law with state colors. This uses an extra unmarked coordinate. The construction loses margin geometrically and is unsuitable for noisy or fixed-precision execution. There is no claim that optimization finds it.

## The obstruction

Let $S$ be the set of legal starts, one per true state. Let $P_w$ multiply row distributions by the learned matrices for the word $w$ in order and let $d$ be the column of score differences. Let $C(w)\subseteq S$ be the starts whose true terminal color on $w$ is one. Suppose the learned model is always right.

The matrix of the wait action is strictly positive, so every initial distribution converges under repeated waits to one stationary distribution $\mu$. Indeed the common part of the rows has mass $b=\sum_j\min_i P_{\rm wait}(i,j)>0$, and removing it leaves contraction in total variation by at most $1-b$. Iterating gives a Cauchy sequence by geometric summation, a unique fixed point and convergence from every start.

If $C(w)$ is nonempty and proper, two legal starts have opposite colors after arbitrarily many initial waits followed by $w$. The limiting score must be both nonnegative and nonpositive. Thus
$$
  \mu P_w d=0 \qquad (\varnothing\ne C(w)\ne S).
$$
If $C(w)=S$, every entry of $P_w d$ is strictly positive by correctness **with no waits**. Their convex combination $\mu P_w d$ is strictly positive. This step uses the fact that every coordinate is a legal start. It also works for general initial distributions whenever $\mu$ lies in their convex hull.

For prefixes $v_i$ and suffixes $w_j$ form the matrix
$$
 H_{ij}=\mu P_{v_i}P_{w_j}d .
$$
It factors through the model's state coordinates, so its rank is at most the width. Write $A_i$ for the image of all true states under $v_i$, and $B_j=C(w_j)$. If $A_i\subseteq B_i$ and each $A_i$ intersects both $B_j$ and its complement for $j\ne i$, then $H$ is diagonal with strictly positive diagonal. Its rank equals the number of word pairs.

### On the benchmark

The true transitions, in state order $0,\ldots,11$, are the identity, the cycle
$(10,4,6,8,7,1,0,11,5,2,3,9)$ and the erasure
$(0,3,2,1,6,7,0,3,2,1,6,7)$. The one-color set is $\{1,3,4,5,6,10\}$.

Starting from $S$, close under direct images by the three maps. Starting from the one-color set, close under preimages. Record a realizing word for each set, prepending the letter for preimages. The first collection contains 475 distinct sets and the second 608. They share 60 four-element sets. Among these, 20 contain a given common state for a suitable choice of that state. Take those sets as both $A_i$ and $B_i$. Distinct sets of the same size containing a common point automatically give the required off-diagonal condition. Hence $20\le\operatorname{rank}H\le12$, a contradiction.

This proves the existence of a mistake on a finite word for every admissible 12-coordinate model. It does not give one universal finite length at which all models must fail. Making the softmax approximate an exact transition table sufficiently closely can postpone failure past any fixed finite horizon.

## Adding an unmarked coordinate

For an arbitrary deterministic transition $\delta_a$ on $n$ states take $\mu$ uniform on $n+1$ coordinates and $0<\lambda<1/n^2$. Define for each action $a$
$$
 P_a(i,:)=\mu+\lambda(e_{\delta_a(i)}-\mu),\quad 1\le i\le n,\qquad
 P_a(n+1,:)=\mu-\lambda\sum_{i=1}^n(e_{\delta_a(i)}-\mu).
$$
Here states are numbered from one. Every row sums to one. The last row is at least $(1-\lambda n^2)/(n+1)$ coordinatewise and all other entries are positive too. Each column sums to one, hence $\mu P_a=\mu$. After $w$ the state from $i$ is exactly
$$
 \mu+\lambda^{|w|}(e_{\delta_w(i)}-\mu).
$$
Choose score differences $d_i=+1$ or $-1$ according to the color, and $d_{n+1}=-\sum_{i=1}^n d_i$. Then $\mu d=0$ and the final score is $\lambda^{|w|}d_{\delta_w(i)}$. This is strictly correct on every finite word. A multiclass version uses the same centering of each column of a one-hot decoder. All positive stochastic rows can be written as softmaxes by taking their logarithms. A common uniform distribution outside the convex hull of the $n$ starts is what breaks the lower argument.

The lower bound concerns the positive linear model with all 12 coordinates marked. It puts no restriction on hard transition tables, nonlinear normalization, logit updates, an unconstrained RNN, a token Transformer, or states whose start vectors leave room for an unmarked component. We have not proved a lower bound for compressing the marker alphabet to arbitrary learned embeddings. The comparison concerns the smallest possible enlargement of this specified representation.


## A family where even a free start encoder needs the extra coordinate

There is a related three-action family for which the threshold is exact **even with arbitrary initial probability vectors learned for the markers**. This part concerns a different law from the 12-state benchmark. Take $n\ge3$, with at least one state of each color. Use a full cycle, a transposition of two neighbors on that cycle, and the map sending state 1 to state 2 while fixing every other state. Assume all learned transition matrices are strictly positive. In the argument above use $n$ consecutive cycles as a wait. This is a true identity with a positive learned matrix.

The first two actions generate all permutations, since conjugating the transposition by powers of the cycle gives all neighboring swaps. Conjugating the third action gives each individual reassignment $i\mapsto j$ fixing all other states. These generate every map together with permutations. Collapse each fiber to a distinct representative within that fiber, then permute those representatives to their desired images. Thus every subset can be the one-color preimage of a suffix, and every nonempty subset can be the image of a prefix.

Let $X$ have the $n$ encoded starts as rows and width $m$. If all words are correct, the columns $X P_w d$ realize every binary labeling of the rows. Hence $\operatorname{rank}X=n$. Otherwise orient a nonzero left null vector so it has a positive entry and request label one exactly at its positive entries. Its inner product with the scores is strictly positive, a contradiction even if negative examples can tie. This proves $m\ge n$.

Suppose $m=n$. Write $\mu=\alpha^\top X$. The coefficients sum to one. If any coefficient were negative, the labeling positive precisely on the positive coefficients would be mixed. The wait argument would force its limiting score to vanish, while the inner product is strictly positive. Hence every coefficient is nonnegative. The limiting distribution lies in the convex hull of the encoded starts, restoring strict positivity for every homogeneous one-color suffix.

Now take $A_i=B_i=S\setminus\{i\}$ for every state $i$. Distinct sets overlap and neither contains the other. The diagonal argument gives rank $n$. But every suffix alone has mixed labels, so **each column $P_{w_j}d$ is orthogonal to $\mu$**. These columns span at most $n-1$ dimensions, a contradiction. The upper construction supplies the matching $n+1$ coordinates.

The use of every binary labeling is what forces the conclusion for arbitrary start encoders. The erasure experiment has only 608 attainable subsets out of 4,096. The stronger free-encoder argument is a separate worst-case family. The wait argument needs convergence to a common stationary distribution for one true identity word. If an architecture uses exact permutation matrices this assumption can fail.
