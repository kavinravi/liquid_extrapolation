# Checking every trained structured controller on every finite word

14 December 2026 UTC. Post-hoc analysis of the [960-fit experiment](action_protocol.md). We consider all 384 stochastic transition controllers, including ID failures. The first intervention test certified **none of the original controllers as correct** under its sufficient conditions for a small probability cap with repeated disturbances. That left open whether any original controller was already correct on clean inputs. Here we settle the clean question for these fitted weights in real arithmetic.

## What is being checked

Treat the exported binary32 weights as exact rational numbers. On an initial marker $i$, set $h=e_i$. For a discrete command $a$, let $L^a$ be six times the corresponding learned matrix. For the linear, square and fourth-power models take the row softmax $T^a$ of $L^a$ and update by
$$
 h'_j=\frac{(h T^a)_j^q}{\sum_k(h T^a)_k^q},\qquad q=1,2,4
$$
respectively. The logit model uses $h'=\operatorname{softmax}(h L^a)$. The output is the argmax of $8hD$, with $D$ the learned decoder. We only accept strict class inequalities. The question is whether every finite word from every marker has the right terminal color. Since all prefixes are legal words, this also covers every intermediate prediction. It concerns the [original recurrence](../research/policies.py) with its learned parameters. The [corrections](action_execution.md) are evaluated separately.

## A finite witness for failure

For 380 controllers the first stored nominal error in the original bank supplies a candidate. For a further square model on the mixed 8-state system, seed 2659, a search that retained paths with large ratios of competing states to the desired coordinate found another. Start at marker zero, apply command 1, then 61 waits, then $2,2,1,1$. This disagreement uses only 67 tokens, including the marker. It was found after checking the longer probes. We check every proposed word independently against the actual law and the real-valued scores.

The arithmetic uses [directed bounds on exponentials](../scripts/simplex_certificate.py) from repeated squaring at scale $S=2^{144}$. For the logit update bound each component of $h L^a$ by choosing the appropriate endpoints of the current component intervals according to coefficient sign. Shift all logits by the largest upper bound before exponentiation. Divide each lower exponential by the sum of upper bounds, and each upper exponential by the sum of lower bounds, rounding outward. All interval endpoints after this step are multiples of $1/S$. The initial one-hot vector is exact.

For non-logit updates use the ratios below with scale $S$. This avoids a precision loss in two of the longer examples where direct positive powers amplified the width of an interval that bounded the common scale as well. The reference state changes only the choice of normalizing coordinate during verification. It supplies no input to the model.

## A finite witness for success

For discrete reference state $i$ work with ratios $x_j=h_j/h_i$. This is well-defined at the corresponding initial marker and after each positive update. One certificate node is a box $x\in[l,u]$ with $l_i=u_i=1$, nonnegative endpoints, and reference label $i$. An edge for symbol $a$ goes to a node whose reference state is the true successor $d$. Check inclusion of the image of the **entire** box in its destination. The ratio update is
$$
 x'_j=\left(\frac{\sum_k x_k T^a_{kj}}{\sum_k x_k T^a_{kd}}\right)^q.
$$
For lower bounds substitute a lower numerator column and an upper denominator column from directed softmax enclosures. For upper bounds use the reverse. For the pivot itself the ratio is exactly one.

For positive vectors $a,b$ the minimum of $x^\top a/(x^\top b)$ over the box occurs among the vertices obtained by starting at $l$ and successively changing coordinates to $u$ in **increasing order of $a_k/b_k$**. Indeed, if $r$ is the minimum, $x^\top(a-rb)$ has minimum zero. A minimizing vertex can take upper bounds on negative coefficients, lower bounds on positive coefficients, and either on ties. Equivalently add a coordinate's excess while its ratio is at most the running ratio. Once the next ratio exceeds it the subsequent ones cannot reduce it. Reverse the order for maxima. Use exact integer comparisons and outward rounding after exponentiation. This checks a box of dimension $n-1$ without enumerating $2^{n-1}$ vertices.

For the decoder, minimize the signed linear margin on the box by taking each lower or upper endpoint according to coefficient sign. A positive value divided by $\sum u_j$ gives a valid lower bound on the normalized score difference. The same test with the opposing label checks a finite counterexample. For success check the initial states, every node's strict margin, the labels of the outgoing edges and all box inclusions. An induction on word length then proves correctness. Several nodes can represent one discrete state. These regions are proof objects and add no coordinates or steps to the actual recurrence.

## How the candidate boxes were found

Exploration used representative trajectories, ratio extrema and increasingly small neighborhoods after the initial fixed-cap test and finite probes. A single coordinate bound per target failed on two remaining square models. A graph starts at the one-hot states. For each next command, merge the image of a representative into its nearest existing representative for the same target when their maximum coordinate distance is within tolerance, otherwise add a new representative. Propagate lower and upper ratio bounds along the graph until they stop changing on a grid of spacing $2^{-28}$. The three chosen tolerances are .002 and .003 for the square models and .7 for the fourth-power model. The exploration uses binary64. Its approximation errors can affect search success only. The [integer checker](../scripts/ratio_certificate.py) takes no centers, tolerances or approximate scores as inputs.

All three passing models are on the 8-state permutation system. Mixed seed 2519 with power two uses 2,998 nodes. Staged seed 2543 with power two uses 13,967. Mixed seed 2671 with power four uses eight. The remaining 381 controllers have certified wrong outputs. These statements apply to the extracted weights on the four given laws. They do not imply general success rates for these architectures, certify floating-point GPU execution, or extend to attention or generic recurrent controls.

Run the following from the project root. The default verifies the saved proof boxes, finite words and all original trial identities. The optional search is for reproducing the construction in a separate empty directory.

~~~sh
CUDA_VISIBLE_DEVICES="" python -m scripts.action_complete
CUDA_VISIBLE_DEVICES="" python -m scripts.action_complete --generate /tmp/action-recheck
~~~
