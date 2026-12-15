# An independent measured oscillator

The [Silverbox benchmark](https://www.nonlinearbenchmark.org/benchmarks/silverbox) is a measured electronic analogue of the Duffing oscillator. See Wigren and Schoukens, *Three free data sets for development and benchmarking in nonlinear system identification*, ECC 2013, pp. 2933–2938. This is an independent measured system from the [parallel Wiener–Hammerstein circuit](measured.md). It provides amplitude and excitation shifts. The sampling interval is constant. It cannot test irregular-time extrapolation.

## Development boundaries

Recorded 14 December 2026 UTC before fitting on this source. Use V1 as excitation and V2 as response in SNLS80mV.mat inside [the public data archive](https://drive.google.com/file/d/17iS-6oBUUgrmiAcrZoG9S5sOaljZnDSy/view). The archive has 5,793,999 bytes and SHA-256 2398dda503ac4c30f46c7a1ba09d8a8864d001cc71bbeb59f207a054cc592d8c. Only the digital files are needed. Do not distribute the data with the code. The [published loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L140-L223) specifies the standard split, ten realization starts and sampling rate. All slices below use zero-based half-open indexing.

The estimation record is [40650,105712), the first 75% by integer truncation of [40650,127400). Use six complete 8,192-sample phase realizations starting at 40986, 49678, 58370, 67062, 75754 and 84446 for fitting. Draw full 64-sample windows uniformly without replacement among the 48,774 eligible starts, without crossing a phase boundary. Training windows may overlap. Hold out up to 60 disjoint 64-sample windows beginning at 93138 (ID) and 101830 (next) as two phase checks entirely within the estimation record. They use no training samples. The official multisine test [105712,127400), arrow [100,40575) and auxiliary Schroeder record are outside the development loader's inputs.

The input is (V1 − 0.006) / 0.022, using rounded moment estimates from within the estimation data. The label is V2 / 0.055. Time is represented by 0.24 per sample as on the other circuit, equal to one normalized sample. No output lags or future measurements are given. Train with all 64 targets and evaluate the last 32 after a 32-input warmup. The second phase check is the primary development metric. The input bank is common to all seeds at evaluation, regardless of case seed. The reported RMSE is in normalized units, with the additional metric volts equal to 0.055 times this number. Quarter metrics describe chronological quarters of each evaluation array. There is no inference across independent physical plants.

Use [one pilot seed](../configs/silver_pilot.json) with the same data budget for all models including causal convolution, parallel finite impulse response filters, delay MLP, point recurrent controls, standard attention, the two successive scans, [integrated rate and target variants](../cascade/integral.py), and state-only modes. No official test result will be used in selection. The deterministic checks verify train bounds and scoring, and reconstruct each prediction from checkpoints.

    export CUDA_VISIBLE_DEVICES=""
    export SILVERBOX_ZIP=/path/to/SilverboxFiles.zip
    python -m silverbox.evaluate check configs/silver_pilot.json
    python -m silverbox.evaluate run configs/silver_pilot.json --out results/local/silver_pilot
    python -m silverbox.evaluate report results/local/silver_pilot

The [adapter](../silverbox/evaluate.py) limits registration to this command. It reuses the released evaluator and changes the measurement block names and voltage conversion in this process only. The archive digest is in the task metadata. This windowed check differs from the standard full-series test and should not be compared to leaderboard values.
