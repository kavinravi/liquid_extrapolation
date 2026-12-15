# Can the hidden sign be measured?

15 December 2026 UTC. This verifies the [endpoint calculation](pulse_symmetry.md) using both binary detection and estimation of all three coefficients. No neural fitting. Use one low-priority CPU thread with CUDA hidden. Allow 45 minutes and 2 GiB. Preserve the complete inputs, outputs and summaries.

## Exact gaps

Set $k=6$, $\theta=-\pi/4$, $s=1/2$ and noise SD .05. Compare the two hypotheses from the proof with $\varepsilon=2^{-j}$ for every $j=3,\ldots,32$. Use opposing positions 1 and 2 unless stated. Use both nominal return endpoints and a limited early-read budget as follows.

* **Equal** uses equal deficits $d=\arcsin\varepsilon$, endpoint and local coefficient zero. Also check every pulse placement at 6 and 10 on a grid of initial angles. Verify the exact ghost direction on both starting letters by direct complex simulation.
* **Local** uses equal deficits, endpoint, opposing positions 1 and 6 and local coefficient $1/4$.
* **Early** uses equal deficits with read advance $\pi/4$, $\varepsilon$ or $\varepsilon^2$ and local coefficient zero.
* **Unequal** uses the endpoint, local coefficient zero and deficits $d,d-\Delta/2$ for $\Delta=d,\varepsilon^2,\varepsilon^3$. Earlier sensing and a slight pulse mismatch provide different interventions.

Compute the gaps and sample counts for 90% classification in the stated simple binary experiment using the exact Gaussian formula. Verify against direct high-precision returns. Report slopes across the smallest sizes and examples of the absolute costs. Also evaluate the combined information for equal pulses with local coefficient $1/4$ and positions 1 and 6, using a fraction of early observations equal to $0, \varepsilon^6, \varepsilon^4, \varepsilon^2,1$ at time $\pi/4$. This uses continuous information per label before integer allocation.

## Multivariate recovery

At $j=4,6,8,10,12$ consider the following five balanced designs. Use a fixed $e=\varepsilon$. Each row in a design uses an independent Gaussian mean over the stated number of replicates. For short-hand let $a,b$ denote the reinforcing pairs $(1,5),(2,6)$ and $c,f$ the opposing pairs $(2,5),(1,6)$. In the equal-pulse designs both deficits are $d$.

1. **Mid** uses $a,b,c$ at time $\pi/4$ and the direct inversion of the three scalar multipliers.
2. **Near** uses $a,b,c$ at $T$ and $T-\varepsilon^2$, inverting the differences. It uses twice as many scalar means as Mid.
3. **Mismatch** uses $a,b$ at $T$, and $(1,2)$ in both orders of $d,d-d/2$, inverting their difference.
4. **Local** uses $a,b,c,f$ at $T$. Estimate $2\beta_H+\beta_Q$ and $\beta_L$ from the reinforcing responses, then $\beta_Q$ from the difference of the opposing responses. Project $\beta_L$ using the specified lower bound $1/4$.
5. **Blind** uses $a,b,c,f$ at $T$ with $\beta_L=0$. Report the prediction of the constrained inverse that picks the positive branch of $\beta_Q$ and the average of the two true indistinguishable extrapolation targets as an oracle lower bound. Retain both possible signs drawn in exact pairs.

Draw 16 blocks using seeds 20501 through 20516. Within each draw 256 independent parameter triples, with $2\beta_H+\beta_Q$ uniform on $[-.5,.5]$, $|\beta_Q|$ uniform on $[.1,.8]$ and $|\beta_L|$ uniform on $[.25,.75]$ with random sign, overridden only under Blind. Pair both possible signs of $\beta_Q$ and share Gaussian errors within those pairs and across conditions. Clip the three coefficients to the cube. Evaluate absolute parameter error, squared error and prediction error for an opposing pair away from the last position with deficit $\arcsin(.5)$, read at the midpoint. Report uncertainty over the 16 blocks.

Use $n=\lceil C\sigma^2\varepsilon^{-p}\rceil$ replicates per scalar with $C=1,100,10000$. Set $p=4$ on Mid, 6 on Mismatch and 8 otherwise. These rates come from the proof. The noise is applied to stable differences from known reference signals so it remains representable. Verify monotonicity, all noiseless inverses when identifiable, and the independent high precision results before the numerical study.
