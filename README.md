# Liquid extrapolation

A common PyTorch evaluator for testing how sequence models handle longer inputs, unfamiliar time intervals, new physical regimes and repeated operations. Bring a whole model, swap one recurrent cell into the same Transformer, or load saved weights. **23 development tasks** use the same data, scores and logging for each comparison.

[Model integration guide](notes/harness.md) · [Findings and figures](notes/study_results.md) · [Every research attempt](results/study/inventory.csv) · [Reproduction](notes/reproduction.md)

The [ML2 compute ledger](results/telemetry/README.md) tracks GPU-hours for training, evaluation and replay. [Explore the costs offline](results/telemetry/usage.html) by study and model, or select just the work since the restart. [Measurement details](notes/gpu_usage.md) give the coverage and limitations of board energy and utilization.

## New architecture experiments

**Which liquid mechanism matters?** On simulated mechanical drag, replacing both Transformer feedforward layers with a state-dependent clock gave .0335 error after a reversal. Freezing the rate of those same weights gave .0824. A separate model that recalculated its rate 2,048 times reached .0328. A small bank with the same liquid law and no attention reached .0213. This is a [four-device pilot](notes/sweeps.md#what-remembers-the-direction-of-the-last-movement) with [all five response laws and 740 fits](results/sweeps/stick_pilot/fits.csv). The [four-position test](notes/rate_cone.md) asks when even an unlimited number of fixed rates cannot fit the shape of a movement.

Start with the [research brief](notes/capabilities.md). We are testing **when a Transformer can use a longer time interval in a single update**. On three simulated systems with an unobserved actuator and a delayed sensor, timed feedback beat ordinary SwiGLU in **32 of 32 new draws per system**. Mean forecast error fell 58%, 66% and 50%. The advantage shrank in every system when training included the actuator reading. A time-aware GRU was competitive. For two of the systems, using a simple fitted response curve still gave better results.

[Working paper (PDF)](paper/one_update.pdf) · [Which readings benefit?](notes/sweeps.md#which-delayed-readings-benefit-on-new-systems) · [How much did better forecasts help decisions?](notes/sweeps.md#better-forecasts-and-better-orders-can-come-apart) · [Try the six orders offline](results/sweeps/requests.html)

![Comparison of forecasting and decision results across all ten measurement designs](results/sweeps/schedule_map.png)

**Measured magnetic cores.** Train at 50 and 80 kHz, then take forecast steps four times as long. Across [four materials and 24 training draws](notes/sweeps.md#can-a-transformer-predict-magnetic-hysteresis-at-longer-intervals), a Transformer that encodes the excitation path and fits a readout to eight recent field changes lowered trajectory RMSE **50.8%** against ordinary SwiGLU, 29.5% against a bank of physical operators and 23.7% against boosted trees. It uses ordinary SwiGLU in both blocks. Liquid feedback added no verified gain. The advantage weakened after training at 200 to 800 kHz. None of four [rules for choosing a model from the recent history](results/sweeps/magnetic.html) beat both fixed alternatives.

**What can four readings tell us?** For a specified family of simulated sensors, [three clean samples from each reference](notes/probe_curve.md) let us fit an experiment and forecast the entire response of a new mixture through time 2.4. Four noisy measurements suffice for worst-case error below .049. Three do not. A single threshold decision matters. [Every affine readout of four measurements](notes/affine_obstruction.md) must risk more than .05859 with commands fixed in advance. That includes our original ridge Transformers, regardless of how well their command encoders are trained.

**How many switches teach every longer pattern?** In a simulated two-stage family, [529 clean traces](notes/return_basis.md) of 32 equal intervals teach all 4.29 billion mode sequences of that length. Any number of tests with just one switch can still leave two devices indistinguishable. On a [choice among 601 million schedules](notes/return_orders.md), one noisy three-interval test that switches back reduces the best worst-case expected loss by **43.7%**. This gives us an exact reference for learning from short tests.

**Eightfold command duration.** In a trained two-stage Transformer the same interval enters both the input embedding and the state update. [Dividing only the input duration by eight](notes/sweeps.md#keeping-full-recurrent-time-recovered-eightfold-forecasts) lowered mean error **65%** on three simulated delayed systems. It put the model below the limit for ignoring the calibration readings on all 72 comparisons, up from zero. It also met a .010 RMSE tolerance against eight separate updates. The same edit at twice the ordinary duration made most predictions worse. Simple filters with a known limiting response still beat the edited model on these long holds.

**Changing the frozen Transformer after training.** Represent each long command by half its duration and double the attention distance penalties in both blocks. This [one-update rule](notes/sweeps.md#can-a-frozen-transformer-use-a-longer-clock) cut error by **40–41%** on three simulated delayed systems without changing a weight. On all three the model now beat the limit for ignoring calibration. When the response rates also changed, the trained two-stage graft still crossed the limit and the frozen rule fell short.

**Adding a small branch after training.** A [frozen Transformer taught its own recurrent correction](notes/sweeps.md#a-branch-learned-from-repeated-commands-crosses-the-calibration-bound) using repeated random commands and no new sensor labels. On 24 further draws the liquid correction cut error **37–41%** on three delayed simulations at twice the short duration. It beat the limit for ignoring calibration on 72 of 72 comparisons, up from zero. GRU and linear additions were equivalent within .010 RMSE. Changing the clock alone did slightly better on average. When we also changed the response rates, the liquid correction missed all 72 bounds.

**Learning from single sensors, then forecasting a difference.** After just twelve combined readings, a Transformer with two-stage recurrence in both feedforward layers [forecast the difference between two unfamiliar simulated responses](notes/sweeps.md#forecasting-a-difference-after-training-on-one-sensor-at-a-time). Across three delayed systems it beat ordinary SwiGLU, timed GRU and 180 fixed filters on all 32 draws per system. Error fell 24–32% against the filters. A reference given the true system family still did better. [Vary the sensor weights offline](results/sweeps/wiring.html) to see where the comparison reverses.

**Can a forecast support a new decision?** With twelve calibration readings, one shared Transformer [chose among six command orders](notes/sweeps.md#choosing-a-program-for-a-device-the-model-has-never-seen) on three unfamiliar simulated device families. Replacing both feedforward layers with two-stage recurrence cut mean excess error by **53%** relative to ordinary SwiGLU. On five of seven individual families the same graft beat the blind decision limit and ordinary SwiGLU on both long-command regret and its growth. Time-aware attention alone and fixed filters passed those same five tests. [Measured water levels](notes/sweeps.md#can-a-single-shared-encoder-forecast-the-measured-tanks) gave a more mixed result.

In a [matched comparison with time-aware attention](notes/sweeps.md#what-if-the-clock-is-part-of-attention), the local two-stage model gave lower decision loss on familiar delayed systems. The attention-only model with contextual keys gave lower loss on unfamiliar systems in 32 of 32 runs. Keeping the keys contextual in both models left no clear decision advantage for the graft.

[Compare 405 pairs of models offline](results/sweeps/devices.html) across 31 questions about simulated systems and recorded measurements. Each row shows the paired tests and the comparison with a reference. See [what happened when we changed the shape of the response](notes/sweeps.md#does-delayed-onset-itself-explain-the-five-wins) and [when one sign can answer a question](notes/sweeps.md#choosing-one-measurement-for-a-future-question). A model can beat a competitor and still miss the application criterion.

**Where does the gain occur?** We made [predictions before training](notes/sweeps.md#can-we-tell-where-feedback-helps-before-training) by measuring how long it took the instrument to react to a command. Among 256 new cases selected for feedback, 249 met the win criterion. The rule also missed 192 wins. Always choosing feedback was better on that panel. Erasing the hidden actuator’s memory sharply reduced the benefit in two systems even after accounting for ordinary performance.

**The kind of decision matters.** On a simulated spring the feedback Transformer made worse plans for three commands. When given eight measurements and one correction to make, it chose the wrong direction in 2.25% of cases versus 10.07% for SwiGLU. The latest reading and command were identical across two possible histories. A time-aware GRU reached 2.67% and a fitted equation made no errors. [Matching histories and exchanging memory between them](notes/sweeps.md#can-history-tell-us-which-way-to-move)

**Can a model learn before the first reversal?** A [two-reading experiment](notes/sweeps.md#can-a-model-anticipate-a-reversal-it-has-never-seen) trained forecasters only on early levels and slopes. With an explicit projection, fixed-clock feedback chose the wrong input 24.43% of the time, beating even the best straight boundary fitted to the late answers on each of 32 draws. A nearest-neighbor rule achieved 23.72%. No method passed the test of getting both decisions right on the devices that changed order.

Giving each reading [a different excitation](notes/sweeps.md#learning-a-joint-decision-before-any-reversal) and resetting in between changed what was possible. Last-layer feedback missed 14.94% of late decisions, beating the 25% limit for separate additive scores. Without attention it still reached 15.68%. Ordinary attention and neighbors also passed. **All 34 methods failed the full test on shifted rates.** Even perfect early levels gave 37.28% errors with the chosen projection. An observer who knew the test distribution could reach [6.49–6.70% in expectation](notes/joint_information.md).

With [other devices as references](notes/sweeps.md#when-can-unlabeled-devices-change-the-answer), a simple comparison of ratios worked even with an unknown gain on the common channel. On five simulated populations, 127 unlabeled references kept late errors below 22% while any single-device decision incurred at least 26% under the chosen gain distribution. Both figures include simultaneous uncertainty bounds. The rule needs two short tests per reference and failed when the proportion of switches changed.

We [reused those references to rank the predictions of frozen models](notes/sweeps.md#can-a-frozen-model-use-the-same-references-twice). With both unfamiliar delays and new rates, the same liquid Transformer made 20.49% wrong decisions with ranking and 29.02% by extending a trend. Both rules used identical peer calibration. The ranking worked on all five populations for seven architectures trained on signed responses. A direct comparison of the measurements also passed.

On [4,698 close races between real training runs](notes/sweeps.md#should-the-slower-training-run-continue), the original fixed-clock predictor almost always picked the run catching up. Its mean error across datasets was 72.75%. Keeping the leader at epoch 20 gave 26.62% errors at epoch 40. None of the models transferred from simulation improved both error and accuracy lost over that simple rule.

Training on actual curves exposed another limitation. In [3,500 pools of ten runs](notes/sweeps.md#picking-one-training-run-out-of-ten), 24 of 40 neural rules improved the average error of final accuracy forecasts. None picked better runs on average than keeping the leader at epoch 20. Scaled feedback missed the best run at epoch 50 in 30.60% of pools, compared with 24.09% for the leader.

On a known switching simulator, replacing the final feedforward sublayer with a state-dependent relaxation reduced rollout RMSE from .0806 to .0279 across 24 fresh training draws. The same Transformer with a GRU in that slot reached .0657. The gap shrank with two updates per interval. [Architecture comparisons](notes/sweeps.md#a-clock-and-state-feedback-in-the-transformer) · [Timing and numerical checks](notes/sweeps.md#two-updates-can-beat-three)

![Rollout latency and error with different numbers of updates](results/sweeps/graft_cost.png)

**When a deadline changes the right answer.** With two possible settings, we can calculate how often even the best fixed choice must fail across a short and a long deadline. On four simulated systems with three histories each, timed affine and two-stage Transformers beat both error bounds in 12 of 12 conditions. Timed feedback and timed GRU passed 11. Ordinary SwiGLU passed three, all after ordinary histories. A fitted equation also passed all twelve. This [secondary analysis](notes/sweeps.md#does-the-choice-actually-need-the-deadline) led to a test of [what happens when the sampling interval returns to normal](notes/sweeps.md#when-a-short-wait-follows-a-long-history).

The [new controlled systems](notes/sweeps.md#when-an-actuator-is-hidden-behind-a-sensor) ask whether the gain is concentrated on delayed sensor readings, whether it leads to better command choices and when a small fitted equation already solves the problem. The [calibration challenge](notes/context_pilot.md) gives one trained model a short history from a new device and tests whether it uses information that is only present in that history.

On three simulated delayed sensors, a [Transformer with a fitted readout](notes/sweeps.md#the-calibration-method-and-the-clock-solve-different-problems) beat the best possible error for a predictor without calibration in all twelve pilot fits at familiar durations. It fell short in all twelve at longer durations. A two-stage recurrent sublayer retained the capability in all twelve, as did several other recurrent alternatives. The ordinary Transformer recovered with two updates per command.

On [two recorded schedules](notes/sweeps.md#can-the-simulator-result-predict-a-recorded-response) a two-stage recurrent graft was sensitive to how the clock entered each update. A simple curve predictor still had lower mean error than every neural method.

**On [24 held-out battery devices](notes/sweeps.md#which-part-of-the-model-transfers-to-new-battery-pulses), the history encoder mattered.** A Transformer estimating six response coefficients from twelve readings reduced voltage error from 72.47 to 49.46 mV against a smaller MLP on unfamiliar pulses. It won on all 24 devices after averaging seeds. Ordinary SwiGLU worked as well as the recurrent alternatives in this role. The direct liquid graft missed the threshold for a gain.

We then [moved the sampling times around an input step](notes/sweeps.md#moving-a-current-change-by-one-position) on 1,293 further recordings. Moving that step by one position increased a parameter-matched MLP’s error by 9.54 mV and the Transformer’s by 0.21 mV. A larger MLP had the same problem. Interpolating the observed history back to the training grid largely repaired it. A simple network pooling readings and their changes also worked.

**When only [the difference between two voltage histories](notes/sweeps.md#can-a-model-trained-on-individual-devices-use-just-their-difference) was available**, all nine models using a linear calibration rule learned on single devices beat persistence on three schedules. With that rule, liquid feedback inside a Transformer improved error from 68.77 to 60.17 mV and wrong directions from 21.24% to 17.99% versus ordinary SwiGLU on one schedule. Two other recurrent grafts also passed. No neural model beat the simple linear control on both measures. [Arbitrary signed mixtures](notes/sweeps.md#how-far-does-the-ability-to-combine-measurements-extend) and [one-bit comparisons](notes/sweeps.md#is-it-worth-knowing-the-question-before-recording-one-bit) expose limits of this transfer.

On [one measured pump schedule](notes/sweeps.md#from-simulated-commands-to-a-measured-pair-of-tanks) a two-stage Transformer ensemble trained only in simulation used twelve level readings to reduce joint error by 15.5% versus ordinary SwiGLU in a four-draw pilot. The gain was concentrated on one sensor. Predicting no change still won on the other.

An [exact example](notes/root_floor.md) gives a sharp error floor for a scalar model that repeats the same nonexpanding transition twice. One extra hidden coordinate removes the error at full times. Two possible systems can still agree on every training label and disagree halfway. In the [12-seed experiment](notes/sweeps.md#when-one-extra-memory-coordinate-changes-the-answer), one additional bit of measurement reduced joint error from 0.2600 to 0.0060. A table lookup with the same information did even better.

![The two hidden systems agree at full times and separate at half time](results/sweeps/lifting.png)

For models already trained at one duration, the [explicit](notes/staged.md) and [implicit](notes/implicit.md) constructions give sharp accuracy bounds under a stated distance constraint. The [same-weight experiments](notes/sweeps.md#which-intermediate-states-should-a-recurrent-cell-evaluate) show when extra calls help. Ordinary interpolation often gives comparable accuracy at the same call count.

The [post-release report](notes/sweeps.md) separates performance on long intervals from performance with more updates. In a 12-seed switching study, changing how one GRU gate uses elapsed time reduced coarse rollout RMSE from **0.1601 to 0.0683**. The two-stage hybrid reached 0.0619. At a fixed count of 24 updates, both were less sensitive than ordinary GRU to uneven spacing. These results concern one system. See the [paired timing test](notes/time_gates.md) and [gate derivation](notes/gate_interpretation.md).

In the [sparse-label study](notes/sharpening.md) five models learned the right transition table yet each made a provable error on a short word. The [finite-state analysis](notes/boundary.md) also pins down when all future colors follow from the observed labels. The [oscillator study](notes/aliasing.md) gives a continuous counterpart. Two systems agree on every regular training sequence and can require very different predictions at new times.

The [bounded switching challenge](notes/resonance.md) separates stability from the ability to preserve a small signal. There is a [worst-case limit on independent block summaries](notes/pulse_blocks.md) and a [limit from training precision](notes/sweeps.md#when-precision-of-the-data-sets-the-limit). An intervention with just 52 labels resolves the ambiguity under ideal assumptions. Its exact parameter recovery fails with ordinary simulator rounding.

Results on [Silverbox](notes/sweeps.md#results-on-the-two-published-silverbox-test-records) and [Coupled Electric Drives](notes/sweeps.md#held-commands-on-a-measured-motor-system) temper the synthetic results. The motor measurements reversed most of the interpolation gains seen on synthetic systems. On a [dryer and heat exchanger](notes/sweeps.md#fast-commands-and-sparse-temperatures), shifting the input window helped at fourfold output sparsity. None of eight direct feedback versus GRU comparisons passed.

[New study index](results/sweeps/index.csv) · [Design and resources](notes/sweep_protocol.md) · [Experiment log](notes/sweep_log.md) · [Two-pass equations](notes/integral.md)

## Try it on CPU

From the project root on Linux or WSL with [dependencies installed](requirements.txt), this checks three architectures on five synthetic tasks. It tests input and output shapes, causality, example isolation and gradients without fitting weights.

```sh
CUDA_VISIBLE_DEVICES="" python -m harness check configs/harness_smoke.json
```

For a complete, intentionally short run with checkpoints and reports, use the following commands. The smoke configuration uses four updates per fit. The second configuration scores ten of those checkpoints without training.

```sh
export CUDA_VISIBLE_DEVICES=""
python -m harness list
python -m harness run configs/harness_smoke.json --out results/local/harness-smoke --resume
python -m harness report results/local/harness-smoke
python -m harness run configs/harness_checkpoint.json --out results/local/harness-checkpoint --resume
python -m harness report results/local/harness-checkpoint
```

Look first at `report/summary.csv` and `report/paired.csv`. Check short-task performance and the number of qualified pairs before interpreting the change on longer inputs. Keep the trial files for exact replay. Interrupted attempts remain on disk. Resuming verifies the study identity before continuing. Use a new output path when changing code, environment or configuration.

## Plug in a model

Copy the [smoke JSON](configs/harness_smoke.json) and edit `models`. Entries can name a built-in, a local network factory or a cell inside the shared trunk. Both [example implementations](examples/plugins.py) run as written. No registry edit is needed.

```json
{
  "baseline": "swiglu",
  "standalone": "examples.plugins:recurrent",
  "decay": {"cell": "examples.plugins:Decay", "placement": "last", "kwargs": {"rate": 2.0}}
}
```

For an existing PyTorch network, pass it directly to `evaluate`. The example creates a randomly initialized network to illustrate the interface. Reuse the same bank for each model.

```python
from harness import build_model, evaluate, get_task

task = get_task("switching")
bank = task.batches(seed=8001, eval_size=64)
model = build_model(task, "examples.plugins:recurrent", width=32)
result = evaluate(model, task, bank=bank, batch_size=32)
print(result.id_ok, result.primary, result.metrics["dt2"])
```

The [guide](notes/harness.md) covers tensor shapes, every task and endpoint, fit budgets, pairing, CPU and GPU workers, resumption, raw traces, audits and replay. The [eight-task screen](notes/sweeps.md#the-first-240-fits-on-four-gpus) completed all 240 fits on four RTX PRO 6000 Blackwells. Of those, 182 passed the in-distribution check. All 173,165,520 predictions replayed exactly. Use `python -m harness plan configs/harness_screen.json` to count work before launching.

## What we learned

- **One clear coarse-interval result.** On a switching system across 12 new paired seeds, a state-dependent relaxation hybrid reached 0.0908 rollout RMSE vs 0.1685 for GRU and 0.2060 for SwiGLU. Four inference substeps reduced the first two errors to 0.0157 and 0.0159. The distinct CfC arm reached 0.2860 on the coarse grid. The broad two-family hypothesis failed.
- **Perfect random accuracy can hide short failures.** All 16 point GRUs were perfect on random active words at length 192, yet a repetitive sequence broke each one. The earliest observed failures came at length 24. For 16 point CfCs a [conditional numerical argument](notes/real_certificate.md) supports arbitrary-length tracking on two small actions. This result weakened on larger tasks. Dense labels also let a simple transition table solve every tested task in the follow-up.
- **Scope matters.** A task-informed damped cell excelled on a linear oscillator and lost on nonlinear systems. A temporal convolution led on a measured circuit. The [report](notes/study_results.md) includes controls, uncertainty, costs, failures and limitations.

![Switching error with a coarse grid and four inference substeps, and the target and rate feedback ablation](results/study/switching.png)

## Evidence and checks

The [12-study index](results/study/inventory_summary.csv) covers 4,296 original ml2 attempts. Six overflowed and are retained as failures. The [checkpoint replay](results/study/replay.csv) reproduced all 4,290 completed development prediction arrays exactly on ml2. The original locked H1/H2 conditions have been evaluated once. They are excluded from the reusable evaluator and cannot serve as fresh confirmation.

The [integration checks](results/study/harness/verification.json) are separate. They include [forward, gradient and causality checks for all 471 supported model–task pairs](notes/reproduction.md#check-every-built-in-pairing), a 368-fit GPU wiring check, CPU smoke fits, checkpoint-only runs and independent replay. Run `CUDA_VISIBLE_DEVICES="" python -m pytest -q` for the local tests. To include every measured-data check, provide the archives for [ParWH](notes/measured.md), [Silverbox](notes/silverbox.md) and [Coupled Electric Drives](notes/drive.md).

[Original plan](plan.md) · [Pilot](notes/pilot_results.md) · [Math](notes/foundations.md) · [Related work](notes/literature.md) · [Research log](notes/research_log.md) · [Cluster log](notes/cluster_log.md) · [Short project update](notes/collaborator_update.md)
