# Where does the benefit of a predicted midpoint enter?

16 December 2026 UTC · [New histories and state substitution](../scripts/splice_transfer.py) · [Comparisons](../scripts/splice_contrasts.py) · [Independent substitutions](../tests/test_splice.py)

The [pause experiment](pause_transfer.md) showed an effect in the simulated spring. After eight long waits, the timed feedback Transformer made a mistake on 8.06% of attempts to stay near its measured position. When given two half intervals for the last wait with a predicted intermediate reading, it missed 3.61%. A timed GRU showed a similar improvement. A model can use the added token in two ways at the final decision. Attention can read different information from the history. The recurrent state carried to the query can also change. Which matters more?

## Inputs and alternatives

Use the same frozen schedule weights and all 32 draws. On each of the four hidden systems, draw 256 new histories with stream [499056, seed]. The code tests used seed numbers 912351, 912355 and 912359. Apply eight commands from rest with continuous levels uniform in [−1,1] and durations uniform in [.56,.64]. Observe true positions after each command. Keep the same two alternatives, .25 above and below the current position after clipping the center to [−.75,.75]. Predict which will bring the system closest to the current position. The final wait is either ordinary or long with a common random quantile, as in Pause. The model only gets to forecast this final command once per option.

Compare four presentations of the previous wait on SwiGLU, timed feedback, timed GRU and timed affine. The last three have the same pointwise first block sublayer as SwiGLU and their respective recurrent sublayer in the second block.

* **Measured.** Keep all eight commands unchanged.
* **Split.** Present the last command in two halves. Insert the model prediction of the midpoint using only the first half and earlier history. This needs another forward pass.
* **Linear.** Use two halves with the arithmetic mean of the two endpoint readings at the midpoint. The final reading of the *past* wait is already available when choosing the next command. This uses one extra prefix token and no additional call. The model must be able to revisit that last wait.
* **Stale.** Use two halves with the starting reading repeated at the midpoint. No new observation, interpolation or forecast is needed.

## Cross the paths

The query's raw observation, command and duration never change. Denote its residual after the second attention sublayer by $z$ and the normalized input by $x$. With recurrent update $F$, the output head sees $z + F(x,h,t)$, where $h$ is the state just before the query. Reconstruct each of the two original predictions from these parts to absolute error at most $2\cdot10^{-12}$ in double precision. For three additional conditions on each recurrent model, keep the head and weights fixed.

* **State.** Use $(z,x)$ from Measured and $h$ from Split.
* **Context.** Use $(z,x)$ from Split and $h$ from Measured.
* **Internal.** Keep $(z,x)$ from Measured. For the past wait only, apply its update twice with the same normalized representation and half the physical time. This preserves the content of the original input, including its duration feature. Recalculate gates from the evolving state. Timed affine must reproduce the original prediction to the same tolerance. This checks whether two internal updates can account for an improvement.

Earlier attention can contribute to the state in every case. The substitution measures the route by which the information reaches the head at the final command. Each mixed representation can be off the training distribution. This experiment cannot separate the way a network learned its representations from all other explanations for its scores.

## Decisions chosen before new evaluations

The main test is Spring, timed feedback, long query. Require **Split** to beat **Measured** on both wrong-choice probability and mean avoidable loss. To support the state route, require State to beat Measured, Split to beat Context, and State to beat Context, each on both metrics. The mirror criterion exchanges State and Context. For either account to be specific to lengthening the query also require these differences on long minus ordinary. Define the interaction as the gain from using the split state under measured context minus the gain under split context. It can be positive even if no single account passes. Do not infer equality from a failed comparison.

For a cheaper improvement require Linear to beat Measured on both long decision measures and report its performance against Split. Apply the same decision to Stale and Internal. For comparisons to SwiGLU hold the presentation fixed. Test all methods and systems. A mechanism seen on several gated models is not evidence for a unique advantage of liquid feedback.

Use every pair of presentations within methods ($3\cdot21+6$), every pair of methods within a presentation ($4\cdot6+3\cdot3$) and the three interactions. Cross those 105 comparisons with four systems, three losses (wrong, avoidable loss and outcome RMSE) and three horizons (ordinary, long and change). Apply a single Holm correction to **3,780** two-sided exact sign probabilities. Use draws as the 32 paired units and omit ties from the sign test only. Use probability one for any comparison with a failed ordinary gate. Require adjusted probability at most .05, a majority of all draws, a signed unadjusted 95% Student interval on the mean in that direction, and a difference of .02, .0005 or .001 respectively. Except for the interaction require also 10% of the absolute higher mean.

Both halves of the frozen test run with CUDA hidden on one low priority ML2 CPU thread. Each has a limit of twenty minutes per pass. Require exact replay of all inputs, hidden physical states, predictions, predicted midpoints and scores before examining either half. Keep the raw files and original checksums. Allow 1 GiB scratch and 1 GiB compressed.

~~~sh
python -m scripts.splice_transfer sweeps/schedule_confirm_a sweeps/splice_a --record
python -m scripts.splice_transfer sweeps/schedule_confirm_a sweeps/splice_a
python -m scripts.splice_transfer sweeps/schedule_confirm_b sweeps/splice_b --record
python -m scripts.splice_transfer sweeps/schedule_confirm_b sweeps/splice_b
python -m scripts.splice_contrasts
~~~
