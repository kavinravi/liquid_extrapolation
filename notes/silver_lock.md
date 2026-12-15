# Measured oscillator protocol

Recorded locally on 14 December 2026 UTC, after the first estimation-only fits and the [history diagnostic](../results/sweeps/silver_history/scores.csv), before fitting [these seeds](../configs/silver_replication.json), before any clocked-pair fit on this system and before opening the test records for scoring or inspection. This is a local design record without an external timestamp. Evaluation and fitting source files are included in the harness study digest.

## Scope and fitting

Use the [same Silverbox estimation loader](silverbox.md), 384 updates at width 32, 32 windows per batch, 64 time steps per window, all targets included in the loss. Same inputs and labels per seed, same optimizer and learning schedule. Twelve independent training seeds. One record on a single circuit, repeated training windows possible across seeds. Hold model and preprocessing fixed for the test. The development phase checks use the published estimation data. Equal window counts do not imply equal training time.

Include all thirteen arms even if some fail ID. Compare a temporal convolution, point GRU, five Transformer variants (GRU, CfC, feedback, SwiGLU and two-stage), three pointwise oscillator references (paired, nonlinear change and damped), and three [clocked pairs](paced.md) (mean, mean square, and local square). Include four deterministic [regression references](../scripts/circuit_reference.py). These fit all six complete training periods, each eligible time once, with relative ridge penalty 1e−6 and intercept unpenalized. FIR uses 64 excitation lags including the current sample. Poly adds squared and cubed excitation. ARX uses eight excitation and seven strictly past output lags. NARX adds cubes of the same seven output lags. Only the latter two use past outputs as regressors **during fitting**. Evaluation uses predicted values from a zero initial history, without ever conditioning on measured outputs.

## Unseen records and initialization

Read [the published split](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L204-L220) using [the fixed archive digest](silverbox.md). Full uninterrupted causal prediction is primary. Start each record at zero. Discard the first 50 outputs in each, use the actual first 50 excitations, and score the raw voltage error. Each eligible sample appears once per metric. Use the following zero-based half-open ranges.

| Condition | Range in SNLS80mV | Scored samples | Purpose |
| --- | --- | ---: | --- |
| Multisine | [105712,127400) | 21,638 | New realizations and transients |
| Arrow | [100,40575) | 40,425 | Full varying-amplitude record |
| Prefix | First 32,000 of arrow | 31,950 | Published no-extrapolation prefix |
| Tail | Last 8,475 of arrow | 8,475 | Primary high-amplitude segment |

The tail is a derived subset, not a separate official record. It uses the entire preceding history of the arrow and has no additional warmup. The amplitude ramps and phase distribution can also change. The tail does not imply every excitation lies outside the training range. There are no irregular sampling claims on this source. Overlap of prefix or tail with arrow precludes counting them as independent tests.

As secondary diagnostics use lengths 64, 256, 1024. Reset at the start of each window, warm up with 32 true excitations, and score the next length minus 32 outputs. Align the first scored index at 50. The last partial window is right-padded by repeating its last excitation and the padded outputs discarded. Keep the same arrow history across the prefix/tail boundary. The [evaluator](../scripts/silver_transfer.py) stores every normalized prediction including warmup and padding, source hashes, inputs and raw measurements privately. Length 0 in tables denotes uninterrupted prediction. Tiled full causal attention retains every preceding key. [Tests](../tests/test_silver_transfer.py) check equivalence to the unmodified network, causal prefixes, split coverage and boundary indexing.

## Decisions

Primary endpoint is **uninterrupted tail RMSE in volts**, lower is better. Test these nine directional hypotheses using paired differences in RMSE for the same training seed. Each comparison asks whether the first model improves on the second.

1. Feedback vs GRU in the Transformer.
2. Feedback vs SwiGLU in the Transformer.
3. Two stage vs GRU in the Transformer.
4. Nonlinear change vs basic pair.
5. Nonlinear change vs point GRU.
6. Integral square vs local square.
7. Integral square vs integral mean.
8. Integral square vs nonlinear change.
9. Integral square vs temporal convolution.

Use one Holm family across the nine two-sided sign-flip tests over 12 training seeds and paired Student intervals at 95% without adjusting the intervals. Require positive lower bound, adjusted p below 0.05, a mean tail reduction of at least 10% of the comparator mean, no mean reversal on the prefix, and all pairs passing both ID gates. A nonfinite trajectory or missing pair precludes success, retain it as a failure and give the comparison p = 1 for adjustment. Do not remove seeds that fail ID. Report all four records or regions, all seeds, all reset schedules and the deterministic references. Interpret these only conditional on the single circuit and protocols. The deterministic NARX baseline placed first on the first development history check. No useful overall advance on this circuit can be claimed without also beating this reference on full-stream tail error. No comparison to published leaderboards or novel-architecture claim.

Open both test records only after auditing the complete replication and checkpoint replay. Record a single run of the evaluation. Further experiments motivated by its results will treat this benchmark as observed.
