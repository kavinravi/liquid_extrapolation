# When the learned rule is correct but its execution fails

This is a CPU mechanism pilot on one fixed hidden-state system and one training seed. The [protocol for replication](action_protocol.md) distinguishes these development observations from later fits. The two verification problems below are independent. A model can reliably execute the wrong rule. A correct discrete rule can also be implemented unreliably.

## What the pilot shows

A marker selects one of eight states. Each of three commands changes that state deterministically. The desired output is just its color. Training reveals one color in each sequence of length 24. The model receives no indication of where the label is. See [the experimental specification](action_protocol.md) for word generation. The [pilot](../configs/sparse_pilot.json) had four schedules. Mixed and staged have identical training examples in different orders. Uniform places the mark anywhere, tail only at positions 12 through 24. There are 24,576 training examples per fit.

Only **three of 24** fits passed the short final-accuracy threshold of 95%. All three had perfect final accuracy on the ordinary active words at 192, yet just 48% to 64% on the same number of original operations spread across 192 positions. In the 16 structured fits, **five** learned the correct argmax transition and readout at every state, including two that missed the short threshold. All five admit both a clean failure of their original recurrence and a weight-based intervention with an all-word guarantee for the real-valued model. No tuning example is consumed by the power selection algorithm. Its design was informed by the pilot.

| Schedule | Trained power | Length of a proven failure | Wrong logit lead exceeds | Chosen q | Long token errors before | Fixed power 16 | Row logit scale ×16 | Errors at chosen q | Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Staged | 1 | 4 | 0.578 | 32 | 47,573 | 26,450 | 24,354 | 0 | 0 |
| Staged | 2 | 19 | 0.482 | 16 | 31,467 | 0 | 0 | 0 | 0 |
| Mixed | 1 | 5 | 0.344 | 64 | 47,694 | 32,400 | 31,485 | 0 | 0 |
| Mixed | 2 | 37 | 1.873 | 8 | 29,567 | 0 | 0 | 0 | 0 |
| Mixed | 4 | 19 | 2.065 | 32 | 31,396 | 0 | 1,707 | 0 | 0 |

Each long column counts wrong colors at all 98,304 positions from 8 starts × 3 word types × 4,096 tokens per fit. Positions are strongly correlated. The examples for the proven failures are prefixes of the original evaluation bank and include the marker. A shorter failure may exist. The row-temperature control multiplies the transition logits by 16 and propagates linearly. These are **fixed** controls. Simpler deterministic execution also solved every case in the table. The training-only suffix lookup recovered all 24 transitions and 8 colors on mixed, staged and uniform. It abstained on tail. None of these findings establishes a neural advantage over lookup or hard extraction.

![Hidden-state probability falls while the predicted color remains confident. Hard execution and the selected powers remove the five errors on the long probes.](../results/sweeps/hidden_state.png)

Full [trial table](../results/sweeps/sparse_pilot/report/trials.csv), [split metrics](../results/sweeps/sparse_pilot/report/metrics.csv), [correction scores for every structured fit](../results/sweeps/sparse_pilot/scores.csv), [discrete checks](../results/sweeps/sparse_pilot/proofs.json) and [five self-contained witnesses](../results/sweeps/sparse_pilot/witnesses.json). Float64 re-execution of the fitted recurrence had no class flips relative to the saved CPU predictions. The independent harness replay was bit-exact.

## A weight-only sufficient condition

The [model](../research/policies.py) learns matrices $W_a$ and a decoder $V$. Let $T_a$ be row softmax of $6W_a$, $A_a(i)$ the column of its largest element in row $i$, and $C_i$ the index maximizing the corresponding row of $V$. Given a state $h$ in the probability simplex and command distribution $u$, compute

$$
p=h\sum_a u_a T_a,\qquad h'_k=\frac{p_k^q}{\sum_j p_j^q},\qquad z=8h' V.
$$

Select a power using only $W,V$. Use separate comparison against the task after selection. For the logit arm this procedure changes the order of normalization as well as the power.

For all $i$ define $H_i=\{h:h_i\ge 1-\epsilon\}$ inside the simplex. Its points have total variation distance at most $\epsilon$ from basis vector $e_i$. Similarly $U_a$ is a cap of radius $\eta$ around command $a$. Fix $\epsilon=0.01$, $\eta=0.001$ and allow an additional arbitrary state perturbation within the simplex of total variation $\rho=0.001$ after each step. The initial position must be in the correct cap. The perturbations may depend on the full past.

1. Check that the linear logit $C_i$ strictly beats each rival throughout $H_i$. The extrema occur at its vertices $(1-\epsilon)e_i+\epsilon e_k$, including $e_i$.
2. For desired next index $d=A_a(i)$, bound every $p_j/p_d$, $j\ne d$, on $H_i\times U_a$ by the maximum at pairs of vertices. Indeed $p$ is bilinear in the inputs. Express each as a convex combination of vertices. The ratio becomes a convex combination of the vertex ratios with weights proportional to their positive denominators times the two mixture coefficients. With three commands and $n$ states there are $9n^2$ pairs counting all caps.
3. Let $R$ upper-bound all these rival ratios. If $R<1$, choose the first integer in $\{1,2,4,8,16,32,64\}$ satisfying

$$
(n-1)R^q\le \frac{\epsilon-\rho}{1-\epsilon+\rho}.
$$

Then $h'_d\ge [1+(n-1)R^q]^{-1}\ge 1-\epsilon+\rho$. Perturbation leaves the state in $H_d$. Induction now proves correct color tracking of the learned discrete system for every finite word. Failure of the sufficient test is inconclusive. Strict row and readout maxima alone imply existence of some small positive radii and some finite power by continuity over finitely many rows. They need not meet the fixed radii and power budget above.

4. Start from every pair of identical initial indices in the learned and reference machines. Explore every reachable pair under the same commands, checking the two colors at each pair. Exhaustion proves identical outputs for all finite clean words. A first breadth-first mismatch gives a shortest failing word for the **hard** rule. With the cap test it also certifies the failure of the modified soft rule on that word.

Linear propagation has a limitation. If the learned identity operation has a strictly positive stochastic matrix $T$, let $b_j=\min_i T_{ij}$ and $b=\sum_j b_j>0$. Every row has the same mass vector $b_j$ plus a nonnegative remainder of mass $1-b$. Subtracting two propagated distributions cancels the shared part, hence their total variation contracts by a factor at most $1-b$. After sufficiently many waits, states for two different colors are arbitrarily close. No decoder can robustly separate both under a fixed positive disturbance radius for unbounded lengths. This argument alone does not force finite-time mistakes with exact unperturbed arithmetic.

## Arithmetic and reproducibility

[The bound checker](../scripts/simplex_certificate.py) treats float32 weights as exact dyadic rationals. For $0\le x<2^{32}$ and $M=2^{64}$ it brackets $\exp(-x)$ between $(1-x/M)^M$ and $(1+x/M)^{-M}$. It squares 64 times with outward integer rounding at scale $2^{144}$. Each softmax uses its row maximum shift, numerator and sum bounds in opposite directions. Vertex comparisons, the power inequality and the decoder remain rational. This argument covers the mathematical recurrence for saved weights. It gives no blanket guarantee for GPU rounding, underflow, non-simplex perturbations or unknown input encodings.

[The counterexample checker](../scripts/soft_witness.py) propagates nonnegative lower and upper vectors through a selected word. Matrix multiplication and positive integer powers preserve this order. The map is homogeneous, so one common positive rescaling of both bounds at each step preserves the class calculation. At the endpoint the decoder uses the low or high side according to coefficient sign, then a bound on the normalizing sum. A strictly positive lower bound on the rival's lead certifies a mistake. Run from the project root using the compact evidence alone.

    CUDA_VISIBLE_DEVICES="" python -m scripts.soft_witness results/sweeps/sparse_pilot/witnesses.json

With the original run directory the analysis can be rebuilt into fresh paths.

    export CUDA_VISIBLE_DEVICES=""
    python -m scripts.action_analysis results/local/sparse_pilot results/local/new-answers
    python -m scripts.soft_witness results/local/new-witnesses.json --from-study results/local/sparse_pilot

The original fitting and readout ideas overlap [state-regularized recurrent networks](https://proceedings.mlr.press/v97/wang19j/wang19j.pdf) and [DeepDFA](https://iris.uniroma1.it/retrieve/8dc33490-2a52-4856-9cda-91a282db78e5/Umili_postprint_DeepDFA__2024.pdf). For related error correction and state-cover arguments see [Rethinking State Tracking](https://arxiv.org/html/2605.07755v1) and [Length-Independent State Tracking Under a Parallel Scan](https://arxiv.org/html/2609.32447). Here the check concerns one specific stochastic recurrence, a fixed perturbation set and the actual fitted weights. No novelty claim is implied.

## How much does a structural hint buy?

The [longer suffix test](identification.md) uses 12 fresh draws for each of four fixed systems. A training row contains one terminal color. The assisted algorithm knows only that *some* command is an identity and tries each symbol. Mixed resamples a curriculum of short and long prefixes. Uniform draws the labeled position uniformly. Tail gives labels only at positions 12–24. Numbers below count exact recovery of the entire table and decoder out of 48 draws. Row budgets are nested. The same 48 draws appear in every column.

| Schedule and structural assumption | 384 | 768 | 1,536 | 3,072 | 6,144 | 12,288 | 24,576 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed, direct | 0 | 0 | 3 | 16 | 43 | 48 | 48 |
| Mixed, assisted | 0 | 7 | 28 | 47 | 48 | 48 | 48 |
| Uniform, direct | 0 | 0 | 0 | 5 | 26 | 46 | 48 |
| Uniform, assisted | 0 | 1 | 15 | 46 | 48 | 48 | 48 |
| Tail, direct | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tail, assisted | 0 | 0 | 0 | 0 | 10 | 31 | 48 |

For the negative control we replaced identity with the inverse cycle. The assisted rule rejected the identity hypothesis in all 48 full-size draws of each schedule, including tail. No false table was returned anywhere in the 4,032 solver evaluations. Direct matching recovered the two earlier schedules in every full draw on this control but still abstained on tail. Abstention leaves open other identification methods.

One [165-row checkable subset](../results/sweeps/identification/subset.json) establishes uniqueness for a full eight-state tail draw in the assisted model class. Those rows were selected from the 24,576 observations by the identification algorithm. [All outcomes](../results/sweeps/identification/draws.csv) · [Counts by law](../results/sweeps/identification/summary.csv) · [Solver](../scripts/identify.py)

## From sparse training labels to all-length guarantees

For the original eight-state mixed and staged pilots, [the capacity check](boundary.md) shows the observations determine the same input-output rule even if up to **11** reachable states are allowed, without an identity assumption. The 12-state counterexample makes this conditional result sharp. The training-derived rule gives the same verdict for all five neural fits. A simpler table can therefore solve them once this evidence has been recovered.

A [separate integer executor](integer_execution.md) promises correct outputs for all finite words under every allowed rounding and a one-unit command and state error at every step. For the original five fits, **all five passed at 5–8 bits**, and three at 4 bits. At five bits the minimum powers were 24, 8, 27, 6 and 19 in the row order of the first table. These are stored coordinate widths. Temporaries use Python integers and may be much wider. State radius is two units, so the normalized tolerance changes with bit width. The two failures at four bits are failures of this invariant up to power 64. [All integer tests](../results/sweeps/sparse_pilot/integers.csv) · [Integer implementation](../scripts/byte_certificate.py)
