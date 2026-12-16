# When should we replace a Transformer's feedforward layer?

16 December 2026 · Working research brief · [Architecture and timing](sweeps.md#a-clock-and-state-feedback-in-the-transformer) · [Simulation](sweeps.md#when-an-actuator-is-hidden-behind-a-sensor) · [Study index](../results/sweeps/index.csv)

**Try a timed recurrent sublayer when a model must forecast a delayed reading after a known input changes, with a strict limit on the number of predictions it can make in between.** This rule predicted gains over an ordinary Transformer on three types of simulated device. A large gain on such a problem can coexist with a loss on the same device when we forecast the actuator directly.

Consider a device given three commands in succession. We know the levels and timing. A sensor reacts to an internal state that responds before the sensor does. Starting with a single reading, can a model predict the result of each order and select an order that comes close to a requested final reading? Can it do that when each command lasts twice as long as anything in training?

## The intervention

The models are two-block causal Transformers. Attention, residual paths, ALiBi and the task head are shared. Ordinary SwiGLU maps each token independently inside its feedforward slot. Its recurrent replacements maintain state there. In one, a small network sees the current representation and the previous state, then chooses a positive rate and a target for each hidden coordinate. The update moves toward the target by a fraction $1-\exp(-r\,\Delta t)$, where time is in units of an ordinary training interval. The physical clock can be disabled without hiding time from the rest of the network. In a second design, [the original SwiGLU projections](../grafts/__init__.py) acquire state and time dependence without adding a parameter. The GRUs in these new comparisons are also **inside the Transformer**.

## A prediction that held up and one that failed

On three simulated sensors behind an unobserved actuator, the timed feedback Transformer made better forecasts than ordinary SwiGLU on [all 32 new training draws per system](sweeps.md#which-delayed-readings-benefit-on-new-systems). The question was set before examining these results. The reduction was 58% on a linear response, 66% on a nonlinear valve and 50% on a system where the actuator and sensor affect each other. The median across draws was 56%, 57% and 54%. One unusually bad SwiGLU forecast inflated the valve mean. The result survived subtracting the ordinary-duration advantage on all three. The advantage diminished on each system when we exposed the actuator in training. A time-aware GRU was competitive throughout. On an oscillating system the feedback model made worse decisions than the ordinary Transformer.

![Forecast and ordering benefits, including the direct and oscillating controls](../results/sweeps/schedule_map.png)

**The same rule failed for choosing the order of three commands.** With a different graft, two stages in both blocks, the share of requests within tolerance on the valve rose from 46% to 62% on longer holds. The improvement in regret after accounting for ordinary performance fell just short of the adjusted threshold. For a different, fixed range of requests, this two-stage comparison passed both tests on the linear and nonlinear systems. About two thirds of those requests lie outside the attainable range. The optimum there is to choose an extreme.

[Try a request on any of the 32 draws](../results/sweeps/requests.html) in a browser. Move the target or select one of the six orders. The examples are the first problem in each draw. The bars use every problem and a uniform distribution over the span of its true readings. [Full comparison](sweeps.md#which-requests-benefit-from-better-ordering).

## Predicting the wins

Give an instrument a series of ordinary commands. Fit a filter to the recorded effects. Does the previous command matter more than the current one? Before training, we used the answer to [choose between feedback and SwiGLU](sweeps.md#can-we-tell-where-feedback-helps-before-training). The 18 new conditions included different mixtures of a measured sensor and its actuator as well as a chain of three lags.

![Feedback choices and actual gains across 18 conditions](../results/sweeps/response_selection.png)

Of the 256 cases flagged, 249 met our criterion for a meaningful win. But the filter missed another 192. Always choosing feedback beat it on 30 of the 32 training draws. We have a useful clue to where gains are likely and a failed policy for choosing an architecture. A more direct test worked. On both Lag and Valve, resetting the unobserved actuator at each switch sharply diminished the benefit while preserving the first response from rest.

The choice of output also matters. On a chain of three lags, two-stage recurrence lost to SwiGLU when predicting the first stage but reduced error by 77% on the third. When predicting the difference of the last two it beat timed feedback, timed GRU and timed affine on both long-interval error and growth from ordinary intervals.

## A single correction after measurements

Two springs can reach the same position after the same last command, one moving up and the other moving down. To keep the spring near its current position, a model has to decide whether to raise or lower the setting. We gave the earlier Transformers eight readings from the simulator and asked them to predict each outcome after one long command. None had been trained on this decision.

![Opposite corrective moves and how often each model picked the wrong one](../results/sweeps/history_choice.png)

On this [matched test](sweeps.md#can-history-tell-us-which-way-to-move), feedback cut wrong choices from 10.07% to 2.25%. It won against ordinary SwiGLU on all 32 draws. Swapping only the recurrent state between paired histories at prediction time more than doubled the normalized forecast error. A timed GRU was competitive and the fitted equation solved every case. This use of history can coexist with poor planning across several commands. The two tests differ in how much the model observes, how long it has to predict and the choices available.

### Revisit the last wait

The result [repeated on unpaired histories](sweeps.md#when-the-last-wait-is-unusually-long) with ordinary durations. Feedback made 2.47% mistakes versus 9.72% for SwiGLU. We could not establish that this advantage shrinks as long waits accumulate. We did find a way to improve the corrective choice after eight long waits. Revisit only the last one as two halves. Supply a forecast of the midpoint and retain the true measurement at the end.

![Changing the history with no new sensor reading](../results/sweeps/splice_paths.png)

In a [fresh test of 8,192 cases](sweeps.md#how-does-the-midpoint-reach-the-prediction), feedback errors fell from 7.71% to 3.28%. Substituting only the revised recurrent state brought them to 4.47%. Changing only the attention context brought them to 6.30%. The direct comparison fell short of establishing which path contributes more. Timed GRU also benefited, reaching 2.64%. Averaging the two endpoint readings gave feedback 5.58% with no additional forecast call. Updating the recurrent cell twice on the unchanged input did not help the choice. The improvement was also present for an ordinary final wait.

### A decision that requires the deadline

For a spring away from the command limits, the best way to hold position depends only on the direction of travel across the tested waits. That means one can solve this version without knowing the deadline. Instead offer fixed commands −.5 and .5 and vary the target. We can calculate exactly how well a policy can do if it always picks the same command at both deadlines, even if it knows all four true outcomes.

![Deadline choices on four sensors and three histories](../results/sweeps/horizon_choices.png)

In this [secondary analysis](sweeps.md#does-the-choice-actually-need-the-deadline), timed affine and two-stage Transformers beat both limits in 12 of 12 conditions. Timed feedback and timed GRU did so in 11. SwiGLU did so in three, all with ordinary histories. Each history condition uses the same physical systems and weights. A fitted equation also passed all twelve. A simple linear scaling of the true short-time response passed none. The largest failures came when the model was asked for a *short* prediction after a run of long commands.

### When the sampling interval goes back to normal

A higher command must give a higher final reading on all eighteen new conditions. The model predicts each reading separately. When the sensor measures the third lag, ordinary SwiGLU reversed the sign on .78% of ordinary queries after ordinary waits. After eight long waits that rose to **72.12%**. Feedback reversed 3 of 4,096, two-stage 14 and timed GRU 15. On the original three sensors, error also rose, but the [full prediction failed](sweeps.md#when-a-short-wait-follows-a-long-history). It required a consistent rate above 10%.

![Wrong signs and mistakes with a variable goal](../results/sweeps/sign_return.png)

Sorting the two forecasts by their known order fixes all the sign mistakes. It leaves the harder task of choosing a command for a particular goal. On the third lag after eight long waits, two-stage beat the best fixed choice at the two deadlines. Feedback did so after revisiting just the last prior command as two halves. Timed GRU also did.

**What if the device never moved?** Keep every command and reading at zero, then ask which of two settings would raise the reading more. On the third lag after eight long waits, ordinary SwiGLU reversed the effect [4,096 times in 4,096 examples](sweeps.md#can-the-clock-alone-reverse-a-prediction-at-rest). Feedback missed 12 and timed GRU 15. With an empty history, SwiGLU got all of them right. Replacing only the past attention keys with those from shorter waits reduced its errors to 8.69%. Changing the values alone left the error at 100%. This isolates an effect of time in the attention mechanism. The physical sign itself can be hard-coded.

![Timing errors at rest under sixteen attention interventions](../results/sweeps/rest_keys.png)

### Predicting a reversal

Two items agree now. After a short wait one will read higher. Will it still do so after a longer wait? Across [two matched pairs](sweeps.md#when-will-two-items-reverse-order) with identical true short readings, exactly one must switch. A model needs information from earlier commands to tell which. The primary test, measuring just the third lag, failed for all neural methods.

![Timing errors split by the kind of decision](../results/sweeps/deadlines_rank.png)

For a sensor averaging the first and third lags, timed feedback missed 2.05% of long choices. Timed GRU missed 28.94% and timed affine 28.17%, mostly on opposite kinds of cases. Both comparisons passed before and after correcting for short-interval error. The result against ordinary SwiGLU was inconclusive. Two shorter calls almost erased the timed GRU gap, and fitted filters solved every case. The way the pairs are constructed matters, so we designed a [test that changes history while preserving the physical state](detour_transfer.md).

**What breaks the result?** We can drive the device to exactly the same physical state by changing the preceding commands. On [new examples](sweeps.md#can-different-histories-reach-the-same-state), reducing the size of the difference alone moved feedback errors on Average from 2.27% to 2.70%. Changing the history while retaining that smaller difference and every hidden coordinate raised errors to 41.64% when the two items ended with the same setting. A fitted linear filter still made only 1.67% mistakes. The network is sensitive to how the state was reached.

### When both early readings are necessary

Run two simulated trials from rest. Measure how the channels respond when driven together and when driven in opposite directions. At the longer deadline each reading alone is exactly uninformative about the winner. Even after learning arbitrary functions of each one, adding the two scores and applying a threshold costs at least 25% errors. The [two-input test](sweeps.md#learning-a-joint-decision-before-any-reversal) used no training example in which the winning channel had already changed.

Last-layer feedback with a supplied slope projection had 14.94% late errors across 32 training draws. Without attention it had 15.68%. With neither attention nor recurrence, the pointwise control missed exactly half. Ordinary attention, GRU and nearest neighbors also cleared the additive limit. The evidence supports learning an interaction. It gives no reason to require a particular recurrent cell.

Changing the rates broke every method's full test. Even projecting perfect early levels would make 37.28% errors overall. A [separate calculation](joint_information.md) shows an informed rule could reach 6.49–6.70% expected error from the same two noisy observations on that population.

## Earlier evidence

* **A fixed problem, new training.** On 24 new draws of a familiar switching problem, feedback reduced long-interval forecast error by 65% compared with the ordinary Transformer. GRU, timed GRU and the input-conditioned affine update had larger mean errors. Low-rank feedback tied full feedback under the decision rule. Even with unchanged SwiGLU parameter count, adding feedback to timed carry helped in all 24 draws. [Every comparison](../results/sweeps/graft_contrasts.csv).
* **The cost changes the recommendation.** Two ordinary Transformer updates reached .0274 RMSE. A single feedback update reached .0279 in 8.1 versus 13.8 ms per 128 full paths on the tested hardware. Given two updates, the GRU and feedback hybrids reached .0081 and .0073. A third update made every one of the 168 fits less accurate. [Times and errors](sweeps.md#two-updates-can-beat-three).
* **A different system.** Four draws per system suggested a larger benefit on delayed sensors than on direct observations. On a simulated nonlinear valve, a larger follow-up pilot found that two-stage recurrence in both blocks put 58% of requests within tolerance versus 33% for SwiGLU. When predicting the actuator directly, the ordinary Transformer already reached 98%. [Ordering pilot](sweeps.md#do-better-forecasts-change-a-choice-of-commands).
* **A reality check.** A small regression on filtered commands beat the learned neural predictors on several systems. When a known mode changed an internal rate, those filters struggled. Adding mode-dependent coefficients to a [second-order equation](second_order.md) recovered the linear systems to numerical precision. A strong architecture result within the neural family can fall short of demonstrating a new way to solve the application.
* **Recorded sensors.** On [two chronological tests](sweeps.md#can-the-simulator-result-predict-a-recorded-response), the original one-step approach failed. Forecasting changes directly improved the means. The same two-stage graft with and without a physical clock was nearly tied at ordinary times. At longer intervals the clock cut RMSE by 25–42% in the six direct comparisons. Providing elapsed time to the ordinary Transformer removed much of the apparent advantage. A radial regression on settings and the initial observation still had the lowest mean on each record.

## Does one trained model use readings from a new device?

Give a trained model twelve calibration readings from a device it has never seen. Then restart the device and ask it to forecast a different set of commands. Pairs of simulated devices respond differently to the same switch setting. Only the calibration readings distinguish the pair. A predictor that ignores those readings has an [exact lower bound on error](context_pilot.md).

In a [four-draw pilot](sweeps.md#can-one-trained-transformer-use-twelve-observations-from-a-new-device), all 56 Transformer fits given the direct signal beat this floor at unfamiliar durations. None of the 168 fits on three delayed sensors did. On the delayed sensors, even giving the wrong device's readings changed error by less than .00048. Selecting one of 180 simple simulations succeeded on all four families. The signal was there. The way the model learned to use it mattered.

![Paired example and all 224 unblinded fits](../results/sweeps/calibration_pairs.png)

**There is a way through this failure.** Train the same Transformer to produce sixteen possible responses to commands. At test time, fit a linear combination to the twelve readings. With ordinary feedforward layers this [calibrated Transformer](sweeps.md#the-calibration-method-and-the-clock-solve-different-problems) beat the blind floor on all twelve delayed fits at ordinary durations, none at longer durations and all twelve again with two substeps. Several recurrent grafts kept twelve of twelve at one long update. The two-stage version reduced mean error from .1751 to .0434. The numerical model bank still reached .0407.

![Effect of calibration on the blind error threshold](../results/sweeps/calibration_basis.png)

### When the instrument reports a difference

What if a new instrument only reports the difference between two sensors? Twelve noisy differences are all the model gets. It has never trained on any mixture. The new commands still last about twice as long as the longest training commands.

In a [32-draw study](sweeps.md#forecasting-a-difference-after-training-on-one-sensor-at-a-time), the Transformer with two-stage recurrence in both feedforward layers beat ordinary SwiGLU, timed GRU and a bank of 180 filters in every draw of each delayed system. All used the same calibration solver. Relative to the filters the gain was **32%, 30% and 24%**. On the direct signal a simpler affine model had the lowest learned mean. A reference that knew the true physical family was much better on all four.

![Forecasts of a new type of signal on four simulations](../results/sweeps/mixed_sensors.png)

**Where that lead holds.** Choose [any fixed weights](../results/sweeps/wiring.html) on the two sensors. Two stages beat the filters on pooled squared error in every evaluated panel. Let the weights vary arbitrarily from one pair to another and the guarantee breaks. A [secondary calculation](wiring_tolerance.md) found that the lead on the delayed panels survived up to 16° variation around equal subtraction at constant gain. One panel fails at 16.63°. This is a property of the saved simulations.

### What if we already have a trained Transformer?

We [changed the clock of the original Ridge Transformer](sweeps.md#can-a-frozen-transformer-use-a-longer-clock) with all 48,496 parameters frozen. On a full sequence of long commands, halve each duration in the input and double the attention distance penalties. This approximates two ordinary updates in a single step. On Exchange, Valve and Lag it cut error by **41%, 40% and 41%**. All three crossed below the error limit for ignoring calibration. With new response rates the change still helped but those three stayed above that limit. Training with the two-stage graft cleared it on all three.

![The effects of changing duration and attention together with the Transformer weights frozen](../results/sweeps/frozen_clock.png)

We also gave the frozen Transformer [a small parallel branch in each feedforward layer](sweeps.md#a-branch-learned-from-repeated-commands-crosses-the-calibration-bound). Its only targets were the Transformer's own features after two half commands. We evaluated longer durations than any it had seen, using new simulated devices. The correction cut error by 37–41% and cleared the calibration bound in 72 of 72 delayed cases. The limit mattered. At four times the short duration, the correction still cut error by 17–22% but cleared zero of those 72 bounds. The Transformer trained with two stages from the start cleared them all.

### What broke at eight times the duration?

The two-stage Transformer used the elapsed time both in the input and to advance its state. We [divided the input duration by eight](sweeps.md#keeping-full-recurrent-time-recovered-eightfold-forecasts) while retaining the full interval in both feedforward layers. Mean error fell 65% on three simulated delayed systems. The original cleared none of the 72 calibration bounds. The edit cleared them all and met a .010 tolerance against eight actual updates on each system. Direct showed the same crossing. Shortening both intervals and changing attention to span eight positions gave much worse predictions. At twice the duration the input edit alone actually hurt on 68 of the 72 delayed comparisons.

![Two uses of the elapsed time in the same frozen network](../results/sweeps/long_clocks.png)

Filters with the right steady response still won. We found a [mathematical sensing problem](transient_bound.md) in which four short commands are both necessary and sufficient to predict a later reading with error below .05, even while the sensor is still responding. This uses a specified set of filters and bounded noise. It sets a precise question for the neural networks.

### Can attention do this alone?

Yes, with the fitted readout. Changing its distance penalty to use elapsed time restored 12 of 12 on the delayed sensors. In this [32-configuration pilot](sweeps.md#does-attention-alone-need-a-different-clock), the best attention-only design reached .0444 long-interval error, close to the original two-stage model's .0434. A new graft integrating a two-stage delay exactly reached .0336. It beat the fixed simulation bank in each draw of Exchange and Valve. The simulations won every draw on Lag. A reference that knew the correct family and noise distribution reached .0067 overall.

![Which features affect accuracy, subdivision and latency?](../results/sweeps/calibration_time.png)

Subdividing a command changed individual predictions by less than one millionth for the exact lag design. Putting it in both blocks cost 2.30 ms per forecast, compared with .80 ms for the best attention-only method. The exact nonlinear state update, Warp, and the affine update had nearly identical errors here.

## Can one network make decisions about a new kind of device?

Yes, under specific conditions. The [shared forecasting study](sweeps.md#choosing-a-program-for-a-device-the-model-has-never-seen) trained a Transformer across four kinds of simulated devices. It only learned to forecast. At test time it received twelve noisy calibration readings. We asked it to predict the endpoint of each of six command orders on a new device, then chose the order closest to a goal. The model had never received a goal in training.

![Excess error and results against the blind bound and ordinary Transformer](../results/sweeps/order_transfer.png)

Across three unfamiliar kinds of devices the two-stage graft reduced excess error by **53%** against ordinary SwiGLU. On all 32 training draws it beat even an oracle that knew both possible devices and every outcome but had to pick the same action for both. It also beat timed GRU and feedback on long commands and the additional penalty for making commands longer.

The pattern of individual wins is informative. Three familiar delayed sensors, a three-stage cascade and a fixed transport delay passed both comparisons against ordinary SwiGLU and beat the blind bound. On the directly observed actuator the benefit changed little with duration. For a sensor reporting the difference between two responses, every method missed the decision criterion. The same five wins appeared with time-aware attention alone and with fixed filters. This points toward representing response time and using a short calibration as the important ingredients. The experiment leaves the value of specifically nonlinear feedback open.

**A stronger Transformer control matters.** [Sixteen matched designs](sweeps.md#what-if-the-clock-is-part-of-attention) included a Transformer using earlier commands in its attention keys, a clock in its weights and ordinary feedforward layers. Against this control, a local two-stage model cut regret on familiar delayed systems from .0196 to .0134. After adjustment for Short, the gain missed our .005 margin. On unfamiliar systems the control had lower regret in all 32 runs, .0810 against .0941. Most of that reversal came from the three-stage cascade. Giving the graft the same contextual keys removed almost the whole gap.

**Delayed onset alone failed as a predictor.** On [new shapes with identical times to half response](sweeps.md#does-delayed-onset-itself-explain-the-five-wins), no method met the combined criterion on the pooled delayed averages. Two stages reduced mean regret by 45% relative to ordinary SwiGLU but fell short of the evidence needed against the best blind planner. Switching from an average to a difference made the margin over the blind planner smaller when targeting a specified reading and larger when maximizing the reading. Choosing a use case also requires specifying the goal.

## What if the instrument can report only one bit?

Consider two possible questions with independent, equally likely answers. Even a recorder given the true answers, if it sends one bit before learning the question, must make at least 25% errors. The [one-bit comparison](one_bit.md) also gives a limit for loss weighted by the consequence of the mistake.

Give the recorder the question first. On a [simulated two-input system](sweeps.md#choosing-one-measurement-for-a-future-question), we used forecast features to choose when to measure. Just the sign of that reading drove the decision. The two-stage Transformer made 14.03% errors on familiar delayed devices. Using the timestamp for the wrong question increased errors to 37.41%. A fixed two-stage filter did better at 11.75%. The model passed both limits separately for the new cascade and transport delay. It did not do so on the full set of unfamiliar systems. The comparison demonstrates the value of choosing an observation to suit a decision.

![Error and normalized loss when the question precedes measurement](../results/sweeps/one_reading.png)

A harder [switching preference test](sweeps.md#can-the-model-tell-when-to-switch-inputs) exposes a failure of the average. The two-stage model made 28.6% errors overall but 54.6% on the devices where the best input changed. None of 36 methods met the planned condition for recognizing those reversals.

**How many opportunities to measure does a recorder need?** We [solved a narrower version](sampling_times.md) for bounded transport delays, two independent unknown gains and a deterministic choice of time once the question is known. With two available times the worst error is at least 30.12%. Three suffice to guarantee 21.79%. The [trained model](sweeps.md#how-many-sampling-times-are-enough) cleared both passive limits for every allowed delay on just 45.30% of the programs. A geometric rule covered 100%.

If we can [rotate the calibration commands at random](spin.md) independently of the question, even losing one of the three times need not push average loss above the one-bit limit. This requires a new experiment each trial. In the [missing-time test](sweeps.md#what-happens-if-one-sampling-time-is-unavailable), the two-stage model failed on every draw. With [a correction based on the known geometry](sweeps.md#does-the-position-of-the-reading-explain-the-failure), a Transformer using relative-time attention and ordinary feedforward layers passed all 32. An analytic control achieved smaller loss.

## Can the model get past a linear readout?

We [trained on the early part of a pair of responses](sweeps.md#can-a-model-anticipate-a-reversal-it-has-never-seen). A choice based on predicted level and slope at the last training time beat the best straight decision boundary fitted directly to the later answers. Fixed-clock feedback made 24.43% errors against the best line's 26.08%. The gain appeared on all 32 paired draws. This is a property of nonlinear prediction with an explicit continuation rule. Ordinary attention also passed and a nearest-neighbor rule had the smallest mean at 23.72%.

![Errors overall and on devices that change order](../results/sweeps/early_decisions.png)

The stronger capability remains open. Timed feedback missed at least one of two decisions on 54.30% of devices that changed order. Even its average gain over the line vanished under a change of rates. On the slowest family the two readings were identical across opposite late answers, making a reliable decision impossible.

### A separate source of information

With [two different inputs from rest](sweeps.md#learning-a-joint-decision-before-any-reversal), an additive decision must miss at least one in four late choices. Ordinary attention and recurrent grafts both beat that limit. Even [extra training labels for the ratios](sweeps.md#can-a-learner-recover-the-ratio-from-the-last-noisy-pair) failed to make this reliable across a change in response rates.

What if we have readings from other devices? In a [new simulation with unknown gain](sweeps.md#when-can-unlabeled-devices-change-the-answer), every method observing just one device must make at least 26% late errors in expectation under the chosen gain distribution. Ranking the target against 127 independently sampled devices kept errors below 22% across five populations, with simultaneous 99% limits. This uses two additional early readings from each reference and a known relationship between the two channels. Changing the proportion of switching devices in the reference set broke the guarantee.

![Cost of the two-reading test as the number of available references varies](../results/sweeps/peer_cost.png)

### Can the model tell when a training run will overtake a rival?

We [tried the same sensor predictors on recorded validation curves](sweeps.md#should-the-slower-training-run-continue). Use epochs 10 and 20 to decide which run will lead at 40. On 4,698 cases with a small, shrinking lead, projected fixed-clock feedback missed only 1.81% of true reversals. It also got 98.22% of stable cases wrong. Keeping the current leader beat it on both average error and accuracy lost in 34 of 35 datasets. This failure motivates a [second test](ranking.md) with models trained directly on early validation histories.

## Where did calibration help on measured trajectories?

Suppose a magnetic core is driven through a known flux path. The forecast is the field strength relative to the last measurement. We can use the observed history to fit a correction for this particular excursion. On [four reserved materials](sweeps.md#can-a-transformer-predict-magnetic-hysteresis-at-longer-intervals), this fit cut 16-step forecast error by 19–20% for each of four Transformer designs when training used the same excitation frequencies at a finer sampling interval. We had predicted it would help more after training at higher frequencies. All 24 paired draws for every design favored the same-band training setting instead.

![Dense and high-frequency training on four measured materials](../results/sweeps/flux_transfer.png)

The best mean trajectory result used interval attention, a calibrated readout and ordinary SwiGLU. It still got the direction of the final change wrong in 40% of returns to the starting flux. Four [attempts to identify a special use for recurrence from the past waveform](../results/sweeps/magnetic.html) did not transfer. Training and testing are separate within each material. These results leave the question of a single model for a new material open.

## Does a simulation-trained model transfer to measured levels?

On a [pair of tanks](sweeps.md#from-simulated-commands-to-a-measured-pair-of-tanks), a two-stage Transformer ensemble used twelve measurements to forecast the next three level changes. All neural training happened in simulation. The model received the planned pump settings. Its joint error was 15.5% lower than ordinary SwiGLU and 14.1% lower than the best of seven numerical alternatives. It won both comparisons in all four pilot draws. Giving it the wrong sensor history more than doubled error. Holding the next pump settings at their previous value also erased the benefit.

The result has a clear limit. One sensor accounts for 94% of the squared error of predicting no change. On the other sensor that simple prediction still won. The ten repeats use one schedule.

![Joint and individual errors on two water levels](../results/sweeps/tank_pilot.png)

In the [32-draw test with single encoders](sweeps.md#can-a-single-shared-encoder-forecast-the-measured-tanks), two stages again beat all seven numerical alternatives. They beat ordinary SwiGLU in 27 draws, a 17% mean improvement that missed the multiple-testing threshold. Four other timed Transformer variants did beat both ordinary SwiGLU and all seven alternatives. A variant with a state-dependent rate and its simpler affine counterpart had almost identical means. The second sensor remained a failure for all 27 trained models.

The limits are more pronounced on [multiple independent controls](sweeps.md#a-different-result-with-several-changing-inputs). Ordinary SwiGLU beat two stages in all 32 draws for temperatures and for mean pressure. A static fit beat both on mean pressure. On [ranking two logged water responses](sweeps.md#ranking-two-measured-water-responses), both models made few errors but the last reading alone gave lower mean loss. [Compare all 405 pairs offline](../results/sweeps/devices.html), including test outcomes, mean differences and GPU costs.

## What happens when the commands change on a real device?

The [battery experiment](sweeps.md#which-part-of-the-model-transfers-to-new-battery-pulses) gave two history encoders an identical task. Use twelve observed voltages to set six coefficients, then forecast changes under known commands on new devices. With unfamiliar schedules a Transformer lowered error from 72.47 mV to 49.46 mV against a smaller MLP. There was an advantage on every held-out device after averaging over fits. It shrank to 2.77 mV on familiar schedules. Changing only the number of calls along the same path gave no reliable advantage in degradation for any pair of methods.

![Test-device improvements for familiar and unfamiliar schedules](../results/sweeps/pulse_encoders.png)

All ten Transformer encoders passed both the test for lower error on the new schedules and the test for a smaller rise against their respective MLP. Ordinary SwiGLU shared this result. None had the required margin against the direct Transformer. The liquid graft failed its primary test. The two encoder families differ in parameter count and how they share weights across observations.

We [matched the parameter counts and moved a step by one position](sweeps.md#moving-a-current-change-by-one-position) in newly sampled histories. The Transformer’s lead grew by 9.33 mV, even with the command path and future voltages unchanged. Doubling the MLP’s capacity gave the same pattern. Linear interpolation repaired most of its error on these histories. A shared network taking the mean of features of the readings and their changes also worked. The useful property here is tolerance to changes of position. The architecture can be simple.

![The input step shifts by one position when a sample is replaced. The Transformer and several simpler methods handle the shift.](../results/sweeps/moved_readings.png)

## What would make the case stronger?

The [training-time test](training_budget.md) gives the ordinary models up to 3.5 times as many training steps. In the [memory experiment](sweeps.md#holding-one-response-fixed-while-erasing-the-memory-of-earlier-commands), removing memory across switches preserved the single-command response but removed the feedback advantage in the mean. On Valve the median gain went from 63% to −6%. The [forecasting rule](response_rule.md) uses ordinary training histories to choose an architecture before either network is trained.

The [recorded voltage benchmark](voltage_confirmation.md) reserves 24 devices and four new nominal current schedules. A short least-squares fit reduced error from 164 to 58 mV there. The [difference test](gap_confirmation.md) constructs a new reading from pairs of recorded signals, including an unseen time grid and command waveform. On the familiar waveform the best of two regression controls for single signals lost their head-to-head comparison on differences. Canceling its constant term largely eliminated that loss. A claim about an architectural capability needs to survive these controls as well as [additional training](course_pilot.md) and new draws.

No results here establish a financial forecasting advantage, closed-loop operation of real equipment, reinforcement learning, or general reasoning improvements. We are testing how a known input schedule interacts with memory, time and observability.
