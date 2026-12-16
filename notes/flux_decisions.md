# How to compare the magnetic response models

16 December 2026 UTC · [Tasks](flux_pilot.md) · [Disjoint groups](flux_groups.md) · [Path update](fieldpath.md) · [Paired analysis](../scripts/flux_contrasts.py) · [Checks](../tests/test_flux_contrasts.py)

This specifies the units, effect sizes and multiplicity family before the second 3C92 pilot. We have seen the first 3C92 pilot and numerical baselines. The neural roster and scientific predictions will be fixed using 3C92 before reading H on any additional material. No 3C92 results enter the comparison.

For each of the four reserved materials train each of 24 neural methods on the Dense data and separately on the Fast data. Test both at identical slow excitation windows. Each fit uses 1,024 AdamW updates with a batch of 64, width 32 and peak learning rate .003, as in the higher-rate pilot. Use six consecutive training seeds from each of four blocks. Starting at 141001 choose the earliest six giving exactly twelve task-seed pairs per worker. Restart after each block. This yields starts 141469, 142160, 142232 and 143681. All eight tasks and all models use the same seeds, with all models on one task-seed pair sharing training examples and worker. Multiple rows, overlapping windows, component measurements or device materials do not add more training draws. No part of selection may use the additional materials' validation errors.

The nine [earlier controls](flux_controls.md) and three signed [fixed basis fits](field_profiles.md) at 32 ticks and .0001 bring the total to 36 methods. Treat each such reference as fixed. It has no variation across neural seeds. The learned references use a single training bank generated with the stated development seed. A result against them is conditional on that bank. Every pair containing at least one neural method enters one family, giving 564 comparisons.

## What changes and how to average

Measure three things separately.

* **The forecast** uses RMSE of changes along 16 slow intervals with no intervening measurements of H. Repeat on the smaller set of separate waveform groups. Also report RMSE on the same regular endpoints reached by inserting three linearly interpolated points per segment or three actual intermediate B values. The latter gives the forecaster more information.
* **The return** uses terminal RMSE on waveforms that return to the same B and direction with comparable incoming slope. Repeat on the separate waveform groups.
* **The direction of the change in H on return** uses three error rates. Report the fraction of sign mistakes with ties costing one half, the corresponding separate group average, and the average giving equal weight to the two classes of agreement and opposition to the incoming direction. The balanced version leaves out target ties. Blindly predicting no change scores .5.

For each RMSE compare logarithms within material and training draw. For sign errors compare raw fractions. For model A against B take B minus A, so a positive score favors A. Average scores equally over materials within a training draw. For logarithmic scores the geometric relative reduction is one minus the exponential of the negative mean score. This treats a doubling and a halving symmetrically when aggregating. The raw table uses the training material's field scale. Physical units and timings remain in the per-fit tables.

Compare Dense, Fast and the difference of paired scores Fast minus Dense for each of the nine measurements above. This difference tests which training distribution favors a method relative to another at one test distribution. An improvement on the harder-duration experiment alone does not identify a cause. A gain attributed to the fast-to-slow shift also requires a positive difference. Training frequency, excursion size and other properties may all differ between bands.

## Decisions

All 24 training draws of both models must beat half of the validation persistence RMSE for each relevant material and training band. Persistence, Slope and Tangent are always included as fixed benchmarks, regardless of accuracy. Validation excludes positive claims about an unreliable fitted method but never drops any outcome. Use exact two-sided sign tests on the 24 paired means, dropping exact ties. Give ineligible comparisons input probability one. Apply Holm at .05 over all **15,228** comparisons. Also require an ordinary paired 95% Student interval in the same strict direction, a strict majority of draws and a strictly consistent direction on every material after averaging draws. Report both positive and negative decisions under the same requirements.

Require at least a 10% multiplicative reduction (absolute mean log contrast at least $-\log .9$) or a five percentage point sign improvement. Impose the threshold again after omitting each material in turn. Use the same rule for differences, which on the log scale measure the ratio of error ratios. A result for regular forecasts must pass on both the full and separate panels. A claim about the return endpoint must likewise pass both versions. To claim improved decisions require all three sign comparisons. These are practical research thresholds with no operational interpretation. Statistical uncertainty refers to fitting variation on the given recordings. Four materials do not support inference about a population of unseen magnetic materials.

Report all observed costs, numerical drift, short-clock probes and validation counts alongside the comparisons. Exact subdivision is a statement about arithmetic and representation. A method can preserve every endpoint of the prediction and still miss the field change.
