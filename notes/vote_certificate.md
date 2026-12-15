# Can state voting repair every word?

14 December 2026 UTC. Diagnostic after the [voting replication](vote_replication.md). I have seen ID and mean terminal scores at length 192. The long results have been computed. Try to check the actual fitted parameters on all finite inputs, starting with the same notion of correctness and arithmetic as the [original study](action_complete.md). Include all 2,048 structured controllers regardless of ID. Keep finite counterexamples, invariant regions and unresolved cases separate. A search may use each model's own weights, the target law, training and test examples and previous failures. Count no newly selected diagnostic as a prospective predictive test.

## A bound for a majority vote

In the earlier proof $x_i$ denotes a ratio of nonnegative state masses to the mass at the pivot, the unit entry. Write $D=\sum x_i$ and
$$
A=D-\frac{\sum x_i^2}{D}.
$$
Since $p_i=x_i/D$, the new ratio after a vote is
$$
\frac{V_i(p)}{V_{\rm pivot}(p)}=x_i\frac{A+x_i}{A+1}.
$$
The pivot remains one. The nuisance quantity $A$ is nonnegative and **increasing in each coordinate**, since its derivative is $(1-p_i)^2+\sum_{j\ne i}p_j^2$. Evaluate it at the lower and upper corners of a box. For fixed $A$ the displayed expression increases with $x_i$. For fixed $x_i$ it increases with $A$ below one and decreases above one. This gives safe scalar lower and upper bounds using only two corners for $A$, including boxes that cross one. Evaluate again for two votes.

The map has quadratic suppression of small errors, since the sum of off-pivot ratios $s$ gives $A\le 2s$ and $x'_i\le3s x_i$ off the pivot. This observation says little if the learned rows themselves have substantial error.

## Finite failures

The [search](../scripts/vote_search.py) first propagates candidate words in binary64, retaining trajectories with large wrong coordinates or low correct color margins for each discrete state. Include the initial marker. For row voting and ordinary linear propagation, also try a marker followed by a power of two waits. Check every failure afresh with [directed arithmetic](../scripts/vote_check.py) on the exported binary32 weights treated as exact. Lengths are upper bounds. The purpose is a strict failure somewhere.

Use the [earlier ratio checker](action_complete.md) on power and logit updates and on each stochastic matrix before a state vote, at scale $2^{144}$. On a linear kernel with voted rows, bound $p_i(1-\sum p_j^2+p_i)$ directly from nonnegative row intervals. In exact arithmetic the sum of outputs is one. After voting rows there is no further nonlinear update. For blocks of waits, repeated squaring of the positive interval matrix checks the long jump directly. Clip upper entries at one. The wait is the true identity.

At a read-before-vote step check the uncorrected transition output. Decode the marker itself in the initial one-hot state. Lower-bound the difference in **probability** for a mixture by using directed enclosures for each pure state's color softmax and averaging linearly. Clamping before the logarithm cannot change a strict winner among two probabilities summing to one since the larger is at least $1/2$. For ordinary observation check the linear difference in **logits**. Margins in the certificate file therefore have two different units. For a proposed failure check the rival's margin.

## Invariant sets for all lengths

First try caps, one per true state $i$. If $h_i\ge 1-e_i$, write the state as $(1-e_i)$ times the basis vector plus $e_i$ times any distribution. For action matrix $T$ with true destination $j$, the mass outside $j$ before correction is at most
$$r=1-(1-e_i)T_{ij}-e_i\min_k T_{kj}.$$
Use lower bounds for both matrix entries. The largest mass outside $j$ after a vote is at most $3r^2-2r^3$, since the chance of at least two draws of $j$ alone gives a lower bound on its winning probability. For power $q$ the bound is $r^q/(r^q+(1-r)^q)$ by putting all rival mass on a single coordinate. Both bounds are increasing. Starting with zero errors, raise each destination cap to contain the resulting upper bounds, rounding up in units of $2^{-32}$. Accept only exact closure with strictly positive lower color margins. Check pre-vote observations with the larger of the stored and incoming pre-vote error bounds. These caps concern the trained model with clean symbols.

Otherwise use boxes of probability ratios as in the earlier checker. The [new verifier](../scripts/vote_check.py) checks all marker inclusions, margins, state transitions and entire image inclusions. It uses the ratio formula above after ordinary stochastic multiplication. A read-before-vote observation is checked on each incoming edge before correction and on the initial markers. For the other observations check nodes directly. The proof is by induction on arbitrary finite words. The ratio pivot is exactly one. Since the matrix entries are strictly positive, each transition has a positive normalizer.

The search tried grouping trajectories by true state alone and then by maximum-coordinate distance in ratios. Only the **verified bounds** enter the proof. Graphs for some trained models need several boxes for the same true state. The smallest grouping tolerance needed here was .002. Allowing more than 512 rounds of enclosure growth closed the remaining echo8 case with 81 nodes. For mixed echo12 seed 11194 with a mixture and two state votes, a straightforward enclosure of two self loops became too loose. The interval update can use different extremizers for several occurrences of the same probability. For action 2 in state 7 split the permitted ranges of coordinates 0 and 4 into five equal parts each. For action 0 in state 2 do the same for coordinates 9 and 10. Verify all 25 closed subboxes on each such edge against one common destination. Use integer multiples of five to encode the exact endpoints, including the common boundaries. This covers the original box. The proof for this case has 790 nodes. These refinements change no learned state, update or observation.

A failed search alone would leave the answer open. These conclusions concern the fixed weights and exact real operations. They allow neither input noise nor perturbations of intermediate states. They imply no guarantee about the GPU implementation on arbitrarily long words. In particular, the 98% wait panel, the chosen short words and the official evaluation do not constitute all possible words.

To check the saved results use the first command. To generate proofs in an empty destination, use the second. Regeneration can use a different valid grouping on a different machine.

~~~sh
CUDA_VISIBLE_DEVICES="" python -m scripts.vote_complete
CUDA_VISIBLE_DEVICES="" python -m scripts.vote_complete --generate /tmp/liquid-vote-recheck
~~~
