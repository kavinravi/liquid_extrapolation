# Can one Transformer use a new device's calibration?

16 December 2026 UTC. [Background](context_prior.md) · [Code](../contexts/__init__.py) · [Configuration](../configs/context_pilot.json) · [Checks](../tests/test_contexts.py)

The preceding work trained a separate network per system. Here one set of weights must handle fresh systems. Each device responds faster in one of two known modes. The meaning of the mode label varies across devices. A model gets twelve noisy readings during calibration. Then the physical system starts again from rest. Use the history to predict a new command sequence without further measurements or gradient updates. No reinforcement learning is used.

## Information and shifts

Compare four system families based on the [controlled laws](plant_pilot.md). Train separately by family. Each episode draws fresh rates $a$ and $b$ uniformly and independently over [1.3, 3.2] and [1.1, 2.9]. It also draws a fair bit $s$. For a binary setting $m$ use the actuator coefficient $f=a(.35+1.3|m-s|)$. Exchange uses that coefficient in the original coupled equations. In Lag and Valve replace the actuator rate $a$ by $f$. The output is the delayed scalar. Direct returns the actuator from Lag, omitting sensor delay. The bit and rates remain constant across the calibration and the later query but are never shown to the model.

Twelve independent calibration commands each have a level uniform on [−1, 1], fair binary setting and interval uniform on [.175, .325]. Give the model the end readings with independent additive Gaussian noise of standard deviation .005. Reset both physical coordinates to zero. Apply twelve fresh independent commands and predict every requested end reading, without measurement noise in the targets. The system begins at rest in both paths. Training uses the ordinary interval range on both paths.

Evaluation changes the **intervals of the later query only**. Share duration quantiles between ID at [.175, .325], Mild at [.41, .49] and Longer at [.56, .64]. Share commands, calibration histories and systems across every grid. Split each longer query in half for Equal, or into a random order of one eighth and seven eighths for Uneven. Score the same twelve endpoints. The causal model can use all calibration records in each query and only the commands up to the endpoint it predicts. It cannot use a sensor response from any query. Splitting does not repeat the calibration.

We store 12 calibration tuples once, as metadata in the first query vector. The adapter maps them back to 12 separate tokens, then appends query tokens. The five inputs are command, setting, measured value, calibration flag and interval. The last two kinds of sensor information are zero for every query. The blind controls zero out just the measured values. All models use the same direct head and receive the same numbers of context and query tokens. The benchmark's token and supervision counters count predicted query positions. Each training example has twelve supervised positions and costs 24 transformer tokens. The forward operation count includes the entire prefix.

## A check for use of the calibration readings

Draw 256 new episodes per test draw. Pair each with a second episode with the identical two sets of commands, durations, system rates and realization of calibration noise. Flip the orientation bit. Randomize which member comes first. The only input difference is the twelve measured responses. The system ID, index of the pair and hidden bit are unavailable to the predictor. The experimental unit is still the training draw, with the 256 pairs supplying one score.

For two true responses $a,b$ at the same query, any prediction $p$ that ignores those measurements has

$$
\frac{(p-a)^2+(p-b)^2}{2}
=\left(p-\frac{a+b}{2}\right)^2+\left(\frac{a-b}{2}\right)^2 .
$$

The RMS of the half difference over the exact evaluation bank is therefore a lower bound on error for **every** model that ignores the measurements, even an oracle given both possibilities. Falling below this floor requires some useful transfer of information. It does not establish that the predictor inferred the physical parameters or that another model cannot also transfer. Failure to cross the floor is inconclusive.

For two different predictions $p,q$, split their mean squared error into the error in the midpoint and the error in the half difference. Report both as RMSE. Swapping paired predictions is equivalent to giving the wrong calibration because all other features agree. Report error under this swap. Compare the ordinary validation gate of RMSE below half of zero prediction, absolute error, the increase above ID and the ratio to the floor. Ratios use the new floor for each grid. Check the explicit blind networks against the bound. The predeclared primary outcomes are absolute Longer error and beating the bound at Longer without sacrificing ID qualification.

## Scope and resources

Use four training draws 75087–75090, the first consecutive block starting at or above 75001 to distribute the 16 tasks and seeds evenly across four GPUs. The 16 model settings in the configuration include four combinations of feedback to the proposal and rate, a same-parameter SwiGLU graft and two blind controls. Use two width-48 attention blocks, 2,048 AdamW steps with 128 warmup, .003 peak, batch 32. Each fit trains on 65,536 fresh independent episodes. Report the full grid before designing any confirmation. Include system identification controls fitted to the short calibration records before interpreting the outcome.

Run 256 fits on the four available ML2 RTX PRO 6000s, up to 50 minutes per worker plus 15 minutes verification, 15 GiB scratch and 10 GiB compressed. Stop on contention and preserve checksummed inputs, weights, predictions, times, errors and failures. No local GPU.
