# Can a trained Transformer design the four-reading test?

16 December 2026 UTC · [Question and bounds](transient_bound.md) · [Why a threshold matters](affine_obstruction.md) · [Known solution](probe_curve.md) · [Configuration](../configs/probe_pilot.json) · [Training code](../probes/__init__.py) · [Checks](../tests/test_probes.py)

## Motivation

A classical recurrence continued three noiseless readings per reference well enough to design an experiment for an entire family of mixtures. The fitted rule uses one nonlinear decision about the final reading. Earlier ridge models all missed the target. They used four readings in place of the twelve at training and retained a linear readout.

Here the four-command threshold and the robust fit are available to every teacher. The question is whether a learned encoder supplies sufficiently accurate **reference trajectories** to let that procedure work. A deployment uses only an input sequence, a threshold and the resulting weights. It need not run the Transformer again. We know the existing analytic solution. This is an exploratory comparison of how to acquire a working rule from short observations.

## Fixed reference conditions

Use all 150 elementary references from [the analytic study](probe_curve.md). Each training series has three holds. A short unit step supplies the first three readings on that sensor. Starting at rest, superposition gives the response to any three levels on the same time grid by weighting these three readings with the changes of level. Training sets contain random levels in [−1, 1]. This generates many examples but adds no independent sensor readings.

| Design | Hold durations used in separate three-step traces | Readings per reference | Errors |
|---|---|---:|---|
| Three | .325 | 3 | Clean |
| Nine | .125, .225, .325 | 9 | Clean |
| Noisy | .125, .225, .325 | 9 | Independent uniform [−.005,.005] |

For Noisy draw the errors once per training seed, then reuse each measured value every time it enters a training target. The 150 output indices are consistent across training and queries. No rates, type indicators, later labels, mixtures, test-device responses or actual controls from a mixed sensor enter training. A reference's identity is its output position. The rates and grid design are known to the experiment designer.

## Models and budget

The [25 methods](../configs/probe_pilot.json) train jointly on all channels. The first eight are ordinary SwiGLU, both standalone recurrent models and the prior Transformer variants with Affine, Liquid, GRU, a time-aware power GRU or two-stage recurrence. Twelve use the local [interval architecture](interval_attention.md), with SwiGLU, Affine, Warp, Frozen, End or Lag, crossed with the [algebraic limit](settle_pilot.md). In these interval hybrids we replace the FFN in both blocks. Replace the final projection in every neural case with a 150-output projection. All use width 48 before the usual standalone adjustments. The timed attention units use .25 as before.

Five additional models fit physical filters directly to each channel by the same AdamW schedule. Direct uses one pole. Cascade integrates two poles. Mixed interpolates the input and the hidden first response as the drive for the second response. End replaces integration of the first state with a held endpoint. Signed permits negative weights. These are much smaller models with a steady-state restriction. None knows the component type or its rates. Analytic continuation is a separate CPU reference.

Train for 2,048 updates at batch size 16, peak learning rate .003, using the earliest eight consecutive seeds from 156400 giving six task-seed pairs per worker. All methods and reference conditions share levels for the same training seed. Check the generated labels against the original observations and against independent integration for clean references. Use all 600 trials, including any failures. Limit each of four ML2 workers to 130 minutes and verification to 50 minutes. Reserve 30 GiB of scratch space and 20 GiB compressed. Keep raw inputs, weights, learning traces, predictions and per-worker power readings. Stop launching on contention. Analysis runs on CPU.

## Evaluation and decision

Report error on three fresh random holds at .325, a separate four-command path panel and all requested step times including 2.4. Supply a single hold or eight equal pieces for each target time. In the single-hold condition the harness includes a later token for the causality checks. Score the first output only. For eight holds score the eighth. Preserve the entire sequence. The query grid contains all positive times from the continuous certificate plus any reference and probe times it missed. Use RMSE at times above .975 for the extrapolation comparison. Also retain the RMSE over all times, at 2.4 and on the 150 individual channels. The earlier harness gate compares ordinary error to half the zero predictor. A pass there is insufficient for the decision below.

For each teacher estimate four reference step responses at the calibration cadence from the four-step unit sequence. Try both the unmodified predictions and replacing the first three by the actual .325 reference observations, noisy when applicable. Use the same [linear program](../scripts/probe_curve.py) for the commands, threshold and readout as for the analytic rule. Use the held-out predictions at duration 2.4 from either presentation. Fix command levels to thousandths and threshold and weights to five decimal places. Keep both cases for every method and seed. When estimating the decision boundary and worst-case error, use the **actual** family of sensors with independent bounded errors. Do not assume the reference curves supplied by a teacher are correct.

The primary capability is a verified gain decision for every allowed channel and a certified worst-case absolute error under .05 at 2.4. Report separately a gain test that is unresolved, a refutation by witness, an unresolved interval and a verified success. Classify gains before assessing predictions conditional on a correct bit. Retain the error conditional on ideal wiring information to distinguish a bad probe from a bad forecast. For any success also attempt the uniform time certificate with precisely the same predicted program, the same 65 times as before, zero at the origin and robust per-time fits. This second criterion requires the upper bound on every interval to stay below .05. Neither mean trajectory error nor always predicting one on the positive class counts as success.

The CPU reference for Three is the known solution. Repeat the same reconstruction using the .325 measurements from Nine and Noisy without supplying any rates. Retain a failed reconstruction explicitly. A method passing this pilot needs confirmation on additional seeds, layouts of reference sensors and stronger matched baselines before we attribute a new capability to an architecture. A proof for a specific emitted rule can stand independently.
