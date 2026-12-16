# Can a model make an occasional long correction and keep doing it?

16 December 2026 UTC · [Inputs, predictions and replay](../scripts/pause_transfer.py) · [Numerical methods](../scripts/pause_controls.py) · [Contrasts](../scripts/pause_contrasts.py) · [Tests](../tests/test_pause.py)

**What we have already seen.** On [Spring with a measured history](history_transfer.md) timed feedback chose the wrong correction in 2.25% of cases with a shared last command. SwiGLU missed 10.07%. On the [three-command ordering task](scheduling.md) the same weights gave worse results for feedback than for SwiGLU. On the original sequences of 24 long commands this held even for one-step predictions supplied with all true previous readings. Mean Spring one-step errors were .1823 with feedback and .1695 with SwiGLU, while autonomous errors were .2785 and .2119. Thus access to measurements alone is an incomplete explanation.

We test whether the lead occurs specifically on an isolated change in duration. A successful result would identify a use case such as making one correction before a long wait after regularly spaced observations. Simulated systems and previously trained models carry over. All cases are new. The setup, decision criteria and software tests precede running the trained models on these inputs. We used 921399–921412 for cost and input checks. Both source cohorts are evaluated before examining any new comparative results.

## Change the timing before the query

Retain all 32 draws on the four hidden systems in [Schedule](schedule_confirmation.md). Evaluate eight Transformers, SwiGLU, GRU, timed GRU, timed affine, timed feedback, fixed-clock feedback, two-stage in both blocks, and low-rank feedback. Include the previous linear and quadratic command filters and fitted second-order equations. No new fitting or validation. Use the recorded eligibility gate on the same 32 draws.

Draw 128 independent histories per seed using stream [274288, seed]. From rest apply eight independent commands uniform on [−1,1]. Use the same modes and command levels in all conditions. Durations are ordinary [.175,.325] for the first $8-k$ commands and long [.56,.64] for the last $k$, with $k=0,1,8$. Use the same uniform quantiles for both distributions. Predict two alternatives after one further ordinary or long hold, also with identical duration quantile. Each forecast of this new hold requires one query invocation. Consider two goals.

* **Hold.** Come as close as possible to the current reading. The two available commands are .25 above and below that reading after clipping the center to [−.75,.75].
* **Zero.** Come as close as possible to zero. The commands are always −.5 and .5.

The first test repeats the corrective action with fresh ordinary histories, now drawn without matching. The second removes any relation between the alternatives and the current measurement. The forecast inputs include the true sensor reading before each command. Break ties in predicted distance in favor of the smaller setting. Report error rate, excess absolute error above the better option (regret in sensor units), and RMSE of both forecasts. Keep the best achievable loss and mean gap between actions to identify changes in difficulty. Even a fixed command sequence can lead to different positions at different durations.

## Hold the physical trajectory fixed

* **Measured.** The model gets the reading after every past command including the most recent one.
* **Missing.** For Zero only, replace just the most recent reading by the model's own forecast from the original prefix. Neither the goal nor the available command levels depend on this missing reading. At fixed history this isolates the value to the model of replacing that estimate by a measurement. In this deterministic simulation, the command history alone is sufficient in principle.
* **Split.** For $k=1,8$ replace the final long command in the history with two equal, familiar lengths. Keep the original measurement at the end. At the halfway point insert a model forecast using the earlier history and the first half-command. All other history tokens stay fixed. This costs an additional forecast and changes the positions in attention. There is no new measurement.
* **Dense.** As Split, but use the true midpoint reading. Comparing these two forms isolates the value of substituting one earlier measurement for an estimated midpoint. The numerical references need only the commanded inputs and time. They always integrate the same eight physical commands. No method sees a measurement after the corrective move starts.

There are 17 combinations of preceding commands, view and goal, and two query durations. Inspect all 34. All protocols use the same true candidate outcomes at fixed law, draw, preceding durations, goal and query duration. We check the equality of the two simulated representations of the last command and match the achievable losses and action gaps across methods and views. Keep the inputs, forecasts, intermediate estimates where applicable and physical states in the private run archives.

## What would support a specific use case?

The main question concerns Spring, Hold, Measured. Expect timed feedback to beat SwiGLU after eight ordinary commands on long wrong-direction rate and long regret **and their changes from an ordinary query**. To claim that the advantage shrinks under repeated long commands require a positive difference of advantages from $k=0$ to $8$ on long wrong-direction rate and regret. Also test the intermediate $k=1$, the simpler Zero goal, and other sensors. A comparison that fails on the later condition is insufficient evidence for an interaction. A reversal requires the later comparison itself to pass in reverse. A result about timed feedback as a specific mechanism additionally needs the same successes against the timed GRU and timed affine variants. Report performance against numerical methods.

To attribute an improvement to updating the history more often without observing it more often, require Split to beat Measured on long error rate and regret at the same $k$ and goal. For a benefit of the extra midpoint measurement require Dense to beat Split on both. Test the value of a fresh current measurement by comparing Measured and Missing on Zero. We are comparing single decisions under different histories. Past commands are chosen externally. Testing stability in closed-loop operation would require running a policy.

## Tests and resource bounds

Use a single family of 20,700 tests. For each system and each of the 17 conditions compare timed feedback and two-stage against all nine alternatives and each other (19 pairs). The history comparisons include the three pairs among $k$ on Measured for each goal, Measured versus Missing for each $k$ on Zero, and all three pairs among Measured, Split and Dense for $k=1,8$ on each goal. This gives 21 pairs. Make each comparison within each of the eight Transformers and for the gain of each of the two grafts over SwiGLU. Include the corresponding interactions for timed feedback against timed GRU and affine. Multiply $17(19)+21(8+4)=575$ by four systems, three losses and three metrics (ordinary, long and long minus ordinary).

Use the 32 paired training draws as independent units. Give any comparison with a failed ordinary gate probability one. Use a two-sided exact sign test omitting ties and Holm adjustment at .05. Also require a strict majority of all draws and an unadjusted paired 95% Student interval strictly on the side of the mean. Require .02 for wrong directions, .0005 for regret and .001 for RMSE. Outside interactions also require 10% of the absolute worse mean. A positive interaction means a larger advantage over the designated control in the first condition.

Use only CPU with CUDA disabled. One ML2 thread at low priority, at most 40 minutes per pass and cohort, scratch 4 GiB and compressed 3 GiB. Run the numerical controls on one local CPU thread, at most ten minutes per pass and 1 GiB. Replay all inputs, outputs and scores exactly in both cohorts and controls before analysis. No early stopping or replacement of draws.

~~~sh
python -m scripts.pause_transfer sweeps/schedule_confirm_a sweeps/pause_a --record
python -m scripts.pause_transfer sweeps/schedule_confirm_a sweeps/pause_a
python -m scripts.pause_transfer sweeps/schedule_confirm_b sweeps/pause_b --record
python -m scripts.pause_transfer sweeps/schedule_confirm_b sweeps/pause_b
python -m scripts.pause_controls --record
python -m scripts.pause_controls
python -m scripts.pause_contrasts
~~~
