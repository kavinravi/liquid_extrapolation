# Which use of time breaks at long holds?

16 December 2026 UTC · [Earlier pilot](retrofit.md) · [Clock calculation](folding.md) · [Frozen model edits](../longhold/__init__.py) · [Evaluation](../configs/hold_pilot.json) · [Checks](../tests/test_longhold.py)

## Exploratory comparison

The [adaptation pilot](sweeps.md#can-a-trained-transformer-teach-its-own-new-sublayer) found that every tested network missed the bound for ignoring calibration at eight pieces. Several of the same networks succeeded with one token for each piece. Run the same 14 probes on the same eight draws with the same 128 pairs per law as before. Measure whether recovering the effective clock without a parameter update can close the gap. This reuses the pilot data to develop hypotheses. Reserve the other 24 frozen model draws for testing a fixed rule. Their original two-piece performance was previously examined on other test examples.

Keep all seven original networks. Include [End](folding.md) on the ordinary Transformer and 27 changes across the six recurrent networks. Each model retains the original learned weights, the original prefix encoder, twelve measurements and the same ridge solve. The initial training used simulated measurements and ordinary short commands. There is no adaptation. Four laws times eight draws times 35 models gives 1,120 evaluations.

For a command of length $d$, let $n$ be the smallest power of two with $d/n\le .325$. The three main extrapolation probes have counts 2, 4 and 8. The counts are functions of individual inputs and use no information about future commands. They presuppose knowing the upper end of the training range.

* **Duration** supplies $d/n$ to the embedding. The recurrence gets $d$. Each attention layer sees the original positions.
* **Mass** uses [grouped positions](folding.md) with count $n$ in both attention layers, retaining $d$ throughout. **End** also changes the embedding to $d/n$.
* **Short** keeps End but shortens the recurrent interval to $d/n$. The ordinary GRU has no elapsed-time argument, so this would duplicate End. For the network without attention, Duration already does what End would do.
* **GRU Power** takes the weights of the ordinary GRU. Use End and raise its retention gate to $n$ at each update. This is exact only for a fixed gate and proposal. The separately trained Power model saw true time in its gate during training.

## A correction for serial filters

One reason the two-stage architecture might fail is that the first filter passes only its final value to the second filter. We test alternative calculations inside the two feedforward replacements with End. Treat each normalized block input as fixed over its copies. This is an approximation, since attention can vary between copies.

For one coordinate, write $v$ for the first target, $s$ for its starting state and $p=\exp(-x)$ for retention over one piece. That stage's endpoint at piece $k$ is $v+(s-v)p^k$. The **Mean** variant gives their uniform average to the response filter. It obtains this by a geometric sum, making one evaluation of each filter. For **Decay**, use this mean to predict each second-stage retention $q=\exp(-y)$. The second-stage target logit depends linearly on every first-stage coordinate. Replace the term contributed by each $p^k$ with its weighted mean
$$
w(x,y,n)=\frac{\sum_{k=1}^{n} q^{n-k}p^k}{\sum_{k=1}^{n}q^{n-k}}
=\exp[-x-(n-1)\min(x,y)]\frac{S(|x-y|,n)}{S(y,n)}
$$
where $S(a,n)=(1-e^{-na})/(1-e^{-a})$ and $S(0,n)=n$. Use the weighted logit followed by the original tanh. The weight calculation is exact for constant rates and a linear target. Applying the nonlinearity after averaging and using a fixed second rate are approximations. The weighting has quadratic width cost independent of $n$. Also test Decay only at the first or last block.

**Local** is a more expensive control. It evaluates every second-stage rate and target within each command at up to eight positions in parallel. It uses exact exponential composition for that constant block input. It cannot recover different attention contexts for different pieces. Count it separately from the one-evaluation approaches. Literal copies through the entire network remain the other reference. Time all models under the harness. A token count alone cannot measure compute.

## Checks and limits

Verify the clock formulas in double precision, including equal rates, variable copy counts within a sequence, nonlinear local integration against actual repetition, ordinary inputs and causality. [Verify](../scripts/hold_verify.py) every weight and input assignment, require no optimizer updates, replay every prediction exactly and require maximum drift strictly below .0001 versus each matching original on ID and all ordinary repeated presentations. Recheck the earlier seven controls and End against the prior pilot. Keep per-draw timing, errors, discrepancy with repetition, decomposition into shared and distinguishing components, and failures. Report the three delayed laws and Direct individually. Crossing the no-measurement bound is a sufficient signal that the predictor uses the calibration. Missing it is inconclusive.

Use four available RTX PRO 6000 cards on ML2 with meters, no desktop CUDA. Allow up to 80 minutes per worker and 45 for replay. Reserve 16 GiB for raw output plus 8 GiB compressed. Stop on contention. This remains a simulation study.
