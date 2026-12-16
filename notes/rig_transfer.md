# Can a one-input encoder separate several changing controls?

16 December 2026 UTC · [Original training](commission.md) · [Data checks](../scripts/rig_data.py) · [Frozen models](../scripts/frozen.py) · [Predictions](../scripts/rig_transfer.py) · [Analysis](../scripts/rig_contrasts.py) · [Tests](../tests/test_rig_transfer.py)

Predict the next three sensor changes on two real instruments. The known settings may change independently. The network has learned to encode just one varying level and a binary setting in simulation. Apply that encoder separately to each level and estimate one linear readout per sensor. Does that work with twelve sensor observations? Does the choice of sublayer still matter? The earlier [water tank study](tank_transfer.md) motivates scoring **each sensor on its own scale**. Fix this protocol before either main cohort of neural models is fitted and before inspecting the measured responses. Header, command, shape, clock, hash and finiteness checks are complete.

## Records and timing

Use the thermal measurements from [Indiran's open-loop pilot plant](https://doi.org/10.5281/zenodo.22753301), version 1. The workbook has 3,131 observations spaced by half a second. Use the four settings in column order with ranges from zero to 440, 38, 38 and 230 in file units. Use the other four signals as separate temperature responses. Retain the original values. The SHA-256 digest of the downloaded workbook, checked against the repository MD5, is in the data reader.

Use the three multistep records from [Phan et al.](https://doi.org/10.17632/r92bsc5ksw.2), version 2 under CC BY 4.0. The [accompanying paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13635002/) describes the signals. Extract only Multi_step.xlsx from the low, medium and high flow archives. Verify each component digest from the release. Each run has 1,201 observations sampled once per second. The two settings use the range 0 to 20. The two outputs are gas and water pressure. Exclude the continuous input waveforms that have no constant segments.

Map each input range linearly to $[-1,1]$ using these constants. Take a recorded setting to apply from that sample to the next. Reserve the last sample for observation only. A hold lasts until any setting changes. At **every** boundary with twelve prior and three following holds, use the twelve end readings through the current time and score the changes from the current reading to the next three hold ends. The entire planned command sequence is given. No future reading enters the fit. Treat a command as known only at and after its own start in the encoder.

| Record | Forecast origins | Full input rank, twelve holds | Full input rank, twelve samples |
|---|---:|---:|---:|
| Thermal | 15 | 15 | 0 |
| Low | 156 | 156 | 82 |
| Medium | 124 | 124 | 31 |
| High | 123 | 123 | 32 |

Rank here is that of the centered settings at the twelve intervals. This table uses no measured response. The neighboring forecasts overlap. The 418 origins do not constitute 418 independent systems.

## One network applied to every control

Use all 27 eligible Ridge variants from each of the 32 main training draws in the commissioning study. Reuse the five [initializations](../scripts/tank_maps.py) from the tank test as additional controls. Verify the source, configuration, trial ID and weight hash. Run in double precision on CPU in evaluation mode. There is no weight update. A network sees a level, mode zero and elapsed time. The median of the preceding twelve hold lengths corresponds to .25 training time units. Concatenate the 16 features per control at each endpoint, use the [intercept and ridge readout](../scripts/tank_maps.py) with .001 diagonal regularization of the feature-count normalized Gram matrix, and difference the predictions against the end of calibration. The state runs continuously across the boundary. The level of one sensor cannot influence another's fit. No model sees a sensor name, apparatus identity or flow label.

**Hold** uses one call per hold and is primary. **Dense** uses the most recent twelve recorded sample intervals instead of the twelve whole calibration holds. Preserve the clock conversion and the query. A contrast with Dense mixes command diversity, observation spacing and time span. **Mean** gives the average normalized input alone, preserving all timing and responses. **Switched** cyclically shifts the control labels only during the three future intervals. **Previous** substitutes the last calibration setting for all three planned settings. **Split** makes four calls per future interval at a quarter of its duration. **Quarter** and **Double** rescale all durations by .25 and 2 respectively. Apply each change alone.

The seven fixed comparators are persistence, an ordinary least squares time trend, a static command fit, a drift and cumulative input fit, a bank of driven relaxations with free initial transients, the [180-response dictionary](context_controls.md) and the [392-response pool](commission.md). The last five use the same readout as the networks. The relaxation constants are geometric from .25 through 32 times the median hold. With the mode fixed at zero some dictionary columns coincide. Keep them to maintain the original weighting. No grid is selected based on measurements.

## What counts as useful transfer

For origin and horizon combined into index $i$ and channel $s$, let $d_{is}$ be the measured change and $v_s=\mathrm{mean}_i\,d_{is}^2$. Report $\sqrt{\mathrm{mean}_{i,s}[(p_{is}-d_{is})^2/v_s]}$. Persistence scores one. The per-channel scores, their maximum, a joint unweighted ratio, the final horizon in the original scale of normalization and the change on subdivision must accompany this metric. Recalculate the denominators after each deletion. Require nonzero energy on every contributing sensor.

Any prediction identical across channels of the same record has its optimum at $\sum_s d_{is}/v_s$ divided by $\sum_s 1/v_s$. Use the corresponding error as an oracle lower bound for an anonymous forecaster without response history. This is a restriction on the information available to the estimator. It says nothing about an estimator that has channel IDs, past data outside the calibration window or access to engineering metadata. Also score the cyclically wrong sensor history.

The primary claim concerns the Ridge two-stage Transformer in both blocks. Require lower Hold error than persistence, ordinary Ridge SwiGLU and each of Mean, Previous and Switched for a useful advantage with distinct commands. A claim of calibration beyond common responses requires beating the oracle bound and the wrong history. A claim of learning requires beating its own initialization. A claim that a neural solution leads requires beating every numerical alternative. Require a within-record win on each apparatus separately for a cross-apparatus claim. Treat wider advantages than these tests establish as open. Gains relative to Dense alone cannot establish the cause.

Use each record separately and the equal average of the three pressures for five panels. Compare all pairs except fixed versus fixed on Hold, Dense, Split, Mean, last horizon, worst channel and Hold minus Dense. Within each neural or initialization method compare Hold with the oracle floor, Dense, Mean, Split, Switched, Previous and wrong histories. This gives $5(720\cdot7+32\cdot7)=26{,}320$ comparisons. Use [the tank decision rule](tank_transfer.md) with one Holm correction across this entire set, including failures. Require the training ID gate for every draw including the source fit of each initialization. The thresholds are .02 and 10% of the worse method for errors, .05 absolute for the interaction. Require no sign reversals in the mean after removing each contiguous quarter of origins, using array_split in chronological order, and also after removing each flow for the pooled pressure panel. These checks test sensitivity. The 32 paired synthetic training draws measure variation with fitting on these fixed scenarios. They do not provide uncertainty over other equipment.

## Replay

With GPUs hidden and one CPU thread, run the following in the archived source environment. Supply the checked files in the indicated local data directory as cstr24.xlsx and pressure/release2.zip. Run again without the recording flag. Both predictions and scores must match exactly. Use one low-priority CPU thread, at most 60 minutes per run, 3 GiB total. Preserve raw predictions privately. Record the compact scores and receipt for each cohort as rig_a_scores.csv, rig_a_receipt.json and their b counterparts.

~~~sh
python -m scripts.rig_transfer sweeps/commission_a public/rigs sweeps/rig_a --record
python -m scripts.rig_transfer sweeps/commission_b public/rigs sweeps/rig_b --record
python -m scripts.rig_contrasts
~~~
