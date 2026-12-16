# Can a starting measurement predict a gain from feedback?

16 December 2026 UTC · [Base comparison](field_profiles.md) · [Waveform groups](flux_groups.md) · [Masks](../results/sweeps/flux_anchor.csv) · [Analysis](../scripts/flux_anchor.py) · [Tests](../tests/test_flux_anchor.py)

On 3C92 we examined seventeen trajectory descriptors. They were total travel, excursion, reversal count, mean offset, offset relative to excursion, net displacement relative to travel, speed, curvature, interval length, historical range, change induced by feedback in an untrained bank of states, size of its linear response, relative change, amplitude of the linear state at the start, two measures of motion against that state and the absolute value of the last observed flux density. We compared the trajectories of the fixed positive and zero feedback fits using 32 ticks and .0001. At Fast, positive feedback lowered error on 54 of 60 waveforms in the upper half by absolute starting flux density and 38 of 60 in the lower half. The RMSE reductions were 36.33% and 14.67%. At Dense they were 1.00% and .83%. This is exploratory, conditional on a chosen operator bank and fitting pair.

The last value of the excitation is available before any forecast and works without knowledge of future settings or any material response. Use a fixed rule on the four reserved materials. The high group has absolute starting flux density **above .1 T**. Include every regular test trajectory from the split. Take the same groups for Fast and Dense. The split used only excitation values and prior waveform assignments. File SHA-256 e47edaf9e69f7d010018bfc9454cb74c3d344126d070eb431c95e57c6b6288d6.

| Material | Lower | Higher | Separate lower | Separate higher |
|---|---:|---:|---:|---:|
| 3C95 | 57 | 78 | 48 | 66 |
| FEC007 | 59 | 13 | 36 | 6 |
| FEC014 | 54 | 60 | 43 | 52 |
| T37 | 30 | 30 | 21 | 24 |

Test only the fixed numerical comparison at the primary leak and penalty. Compute the RMSE reduction relative to zero feedback and the fraction of waveforms with strictly lower MSE, counting ties as half. For the separate analysis give each surviving group equal weight per stratum and split a group's weight evenly over its rows in that stratum. Report high minus low for each score and band. Also compare that gap on Fast minus the gap on Dense. A positive gap means the advantage grew with starting magnitude. Require it on each material and by ten percentage points on average after omitting any single material. Apply the same validation requirement as in the main protocol, within each relevant band. Require the **Fast** result and the band difference for **both** measures, on the full panel and again on the separate waveform groups. Use the within-material median split as a sensitivity analysis. A success under the median split cannot replace a negative .1 T result.

This localization prediction supplements the original test. It does not rescue a failed overall prediction. A conclusion about a numerical basis does not automatically extend to a trained feedforward graft. No independent errors, material-level significance test or causal effect of the starting measurement are assumed. The sample above threshold in FEC007 is particularly small.
