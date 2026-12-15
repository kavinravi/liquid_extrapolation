# Testing a local majority update

14 December 2026 UTC, before fitting. The [action failures](action_shortest.md) show a practical tradeoff. Sharpening every transition can maintain a concentrated state, yet high powers also amplify differences when the state is diffuse during learning. For a binary probability vector the probability of winning a vote of three is $3p^2-2p^3$. For $n$ colors choose the first sample when all three differ. The distribution over winners is
$$
 V(p)_i=p_i(1+p_i-\sum_jp_j^2).
$$
Indeed the first draw wins unless the other two agree on a different color. Entry $i$ also wins after a different first draw followed by two $i$'s. The output sums to one. At the uniform point its derivative on zero-sum perturbations is $(1+1/n)I$. A power of two followed by renormalization has derivative $2I$ there. Near a vertex both suppress small errors quadratically. The deterministic update uses no stochastic samples. We divide the output by its sum to limit floating-point drift.

For the [pilot](../configs/vote_pilot.json) keep the entire staged curriculum, decoder, softmax, optimizer, parameters and data from the [action protocol](action_protocol.md), with a fresh fitting and evaluation seed. Use one, two or four successive votes on the state after multiplication. As an input-only control apply two votes to each row before multiplication, leaving the recurrence linear. Compare with power one and two. Report ID, ordinary length transfer, all other development conditions and times. Use these 24 CPU trials for feasibility and model selection only. Budget one CPU thread, 55 minutes and 2 GiB. A later test must use fresh fitting and evaluation draws.
