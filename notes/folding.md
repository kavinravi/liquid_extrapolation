# A clock for a Transformer after training

16 December 2026 UTC · [Original fitting experiment](blend_forecasts.md) · [Interval attention](interval_attention.md) · [Implementation](../folding/__init__.py) · [Checks](../tests/test_folding.py)

Can the ordinary model use measurements of a new device over long steps **without changing any of its weights**? In the earlier simulator study we saw that splitting the queries into two equal parts helped. Here we take the same fitted Transformers, freeze their weights and evaluate on fresh simulated devices and commands. There is no more optimization, supervision or model selection. This is a new evaluation of the same fitted models. It cannot provide independent replication across new training draws.

We first identify what the ordinary model computes when each command is repeated. We then test which parts matter at the external command rate. We keep calibration fixed. The [prior clock experiment](interval_attention.md) learned the model with a clock and used local keys throughout. In this test all weights, including contextual key projections and time embeddings, come from the original model trained with ordinary ALiBi.

## What a repeated token contributes

Consider a causal Transformer with two blocks, pointwise feedforward networks and per-token normalization. Positions affect the model only by the ALiBi bias with head slope $\lambda>0$. Embed command $j$ with duration divided by its number of copies $k_j$, all of which are identical at input. Let $n_j=\sum_{i\le j}k_i$. At the end of group $i$, summing over identical first-block keys and values is exact if the position bias for group $j\le i$ becomes

$$
 \lambda(n_j-n_i)+\log(1-\exp(-\lambda k_j)).
$$

The omitted $-\log(1-\exp(-\lambda))$ is constant across the row. This is the same geometric sum as in [the interval calculation](interval_attention.md), with counts as durations. With equal multiplicities throughout, the log term cancels. Doubling the slopes and halving the duration input already reproduces the first block at the endpoints when each command is split in two.

The **second** block can attend to the hidden representation of the first copy. It sees a different causal prefix. We can recover that representation without forming a larger first attention matrix. For doubles, the earlier copy's share of its group's first-block weight is $p=1/(1+\exp(\lambda))$. For singles use $p=1$. Let $w$ be the diagonal of the grouped attention probability, $v$ the current value and $A$ the attention result, all before the output projection. The mass of the last copy to delete is $d=w(1-p)$. Deleting it and renormalizing gives
$$
 A_\mathrm{early}=A+\frac{d}{1-d}(A-v).
$$
All remaining logits shift by the same amount when the query moves back one step. This proves the identity, since queries within the group have identical embeddings. Project the increment without a bias. Apply the first feedforward sublayer at both positions. In the last block evaluate queries and the feedforward sublayer **only at endpoints**. Use the two keys and values inside each group, adding $\log p$ and $\log(1-p)$ to its position bias respectively. The latter masks the extra key of a singleton. This recovers every original endpoint with the contextual second block intact.

The method called Exact therefore uses two first-block feedforward evaluations, two final keys and values, one final query and one final feedforward evaluation per command. It is an arithmetic control. It does **not** establish recovery at one evaluation per sublayer. The shorter approximations below do less work. All arithmetic claims assume exact real numbers and hold for the specified blocks, identical copies and no dropout. Literal expansion is also checked numerically with uneven group sizes. Both the reference and Exact use the same prefix features and ridge solver.

## What to evaluate

Use all 32 seeds in both original cohorts, the four tasks and the same ten splits as [before](blend_forecasts.md). Use a fresh panel of 1,024 examples per task with case seed 148001 held fixed over training draws. Longer durations .56 to .64 lie above the training maximum .325. Use two copies when the individual query duration exceeds .325, one otherwise. Keep the original 12-sample calibration path. Evaluate the original Ridge Transformer and six original Ridge alternatives on exactly these examples. They use GRU, power GRU, affine relaxation, liquid feedback, two stages in both blocks and a standalone liquid network. Source files, input trial identities and weight digests are checked separately. No query labels or original responses are used in the intervention.

* Duration changes only the embedded time to its subinterval value. Span changes only the position offsets. Mass includes the count correction with the original time input. Span and Mass should agree up to rounding on Longer and may differ on Uneven.
* First and Last halve the long token's duration and change the position bias only in the indicated block. End changes both. Each attends only to the last representation of each command.
* Partial uses the exact first attention increment to approximate the earlier hidden state. Add this projected increment to the final hidden state, reusing the endpoint feedforward output. Average the normalized hidden states before projecting the single key and value. The equal-weight average approximates the head-dependent and query-dependent weights. Both Partial and End use one feedforward evaluation per block per command. Partial needs the diagonal and one extra linear projection.
* Pool also computes the earlier feedforward output. It still pools two normalized hidden states for one last key and value. Exact keeps both as derived above.

## Predictions and checks

1. **Recovery with one update.** Primary method End. Require a reliable reduction from unmodified Ridge SwiGLU on Longer and its increase from ID, and beating the no-calibration lower bound on both Longer and Difference. Require all four outcomes on Exchange, Valve and Lag separately for common recovery. Report Direct separately. A gain for Exact alone would leave open whether the hidden state inside the interval is essential.
2. **What mattered.** For evidence that both clock changes matter require End to beat Duration and Mass on Longer. To attribute improvements to the two placements also require End against First and Last there. Test whether Partial improves over End and whether the trained two-stage model still improves over both. Check comparisons against all other pretrained controls before attributing any gap to a specific mechanism.
3. **Recovery on other inputs.** Repeat the comparisons on changed rates and unequal subdivisions. Better accuracy on the two equal copies alone cannot establish this. The equal input to the unmodified Transformer is an exact reference for a numerical check at Longer. Record the maximum difference and require less than .0001 on the forecasts for Exact against literal repetition. Require the same tolerance against the original on ID and Equal for all nine methods.

Use the identical [paired sign, interval, validation and size rules](blend_forecasts.md#which-results-support-a-claim) and family of outcomes for the sixteen methods, one family of $4(120\cdot16+16\cdot4)=7,936$ comparisons. Variation is over weights conditional on the new common inputs. Preserve predictions, replay and timings. Operation counts and per-example latency are measured on ordinary steps, with the same tensor shapes and code paths across durations for a given length. Do not infer actual speedups against literal repetition from operation counts. Numerical and causal checks run on CPU with CUDA hidden. Use the four free ML2 RTX PRO 6000 cards for two batches of 1,024 checkpoint evaluations and replays. Allow 50 minutes and 35 minutes per worker per cohort, 35 GiB scratch, 18 GiB compressed. Stop on contention.
