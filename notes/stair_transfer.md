# Can four seconds of response tell which tank record will be closer to its target?

16 December 2026 UTC · [Scoring](../scripts/stair_transfer.py) · [Paired analysis](../scripts/stair_contrasts.py) · [Checks](../tests/test_stair_transfer.py) · [Training](commission.md)

Two anonymous recordings show the same five-point request for an increase in water level. Which will be closer to the requested level at 8, 12 or 16 seconds? Each forecast uses the level at the rise and the next four readings at one-second intervals. The model must assign a ranking at each deadline. We can test these rankings against both recorded outcomes. This is a retrospective test. Comparing two experimental runs cannot establish the effect of intervening on a running controller.

## Evidence available before the test

Use [Gómez-González et al., data v2](https://doi.org/10.5281/zenodo.23529910) and the [description of the apparatus](https://doi.org/10.1038/s41597-026-07686-2). The [authors' code](https://github.com/pedropgg/TwoTank-Dataset-Code) and the README inside the release document the adaptive controller. Use the revised time field and definitions in version 2. SHA-256 of Dataset_v2.zip is e31b41da2376d885774891606d346b26926d93db8483d9d7ac6bfcc23e24128e.

Before freezing the protocol we checked archive integrity, documentation, column names, reference timing, sample counts and the pattern of sensor dropout flags. We have not used level trajectories, error curves, trained encoders or rankings on this release. The flags themselves disclose which observations were zero. The dataset has **one** laboratory system tracking one staircase of 16 equal increases. It is a separate apparatus from the [pump study](tank_transfer.md).

Pair Baseline with PassiveOutflow at each common electrovalve opening from 10 to 100 percent by tens. This matches the automatic valve setting and varies a manual drain. The unmatched zero opening and four disturbance records have no equivalent comparison and are excluded. Use the last eight rises, to 55 through 90 percent. This gives 80 paired windows and 240 decisions. Treat the reference as the known input. The physical pump effort, controller state, valve opening, drain type, run name, file order and calendar time are never given to the encoder. Pump effort is affected by the observations. Using future pump values would leak future information.

Let the level minus the new request at the rise be $y_0$. For each second thereafter let $y_t$ be the level minus that same request, in percentage points. Use $y_0$ through $y_4$ to predict $y_8,y_{12},y_{16}$. Include all sensor dropouts as logged. Two supplementary panels split the 80 pairs by whether either run has any flag from 0 through 16 s inclusive. There are 30 clean and 50 flagged pairs. **No prediction may depend on which panel the pair belongs to.** A panel that uses future sensor availability cannot be selected in deployment. The controller received the zero readings too. Neither an interpolation nor a claim about the underlying water height is justified during those outages.

## Frozen predictions

Use all 27 compatible [commissioning](commission.md) models and five matching initializations as in [the frozen evaluation](../scripts/frozen.py). Each has 32 paired training draws. Each test example is a step, with no earlier observations. Simulate the request as a constant command +1 and subtract the features of a constant zero command. Use setting zero and .25 units per second. The last three intervals last 1.0 unit each, greater than the training maximum of .325. Repeat them as four .25 steps each in a second calculation, scoring the same deadlines. No extra observation is supplied.

For a feature difference $F$ with $d$ columns, use its first four rows $A$ and three deadline rows $B$. Apply the linear map
$$
M=BA^\top(AA^\top+.001dI)^{-1}
$$
to $(y_1-y_0,\ldots,y_4-y_0)$, then restore $y_0$. Both runs use the same map independently. It is fitted on the first seconds of a single response. This is a change from calibrating on twelve observations and then resetting the device. The constant request and sampling imply the same matrix applies to every record. A positive result can establish the usefulness of a learned linear extrapolation rule on this schedule. It cannot establish adaptive control or nonlinear inference on the measurements.

Use the same map for the 180 generic filters and 392 physical responses. Also compare predicting the target, the initial level, the most recent level, the median of the last three, and the latest nonzero level among the five (latest level if all zero). Compare a fitted straight-line trend through the five samples extrapolated from the last reading, and ideal settling of the remaining error with a three-second time constant. The latter uses the documented tuning constant as a simple baseline.

Three stronger controls have labeled data. For each held valve opening use both runs from the **other nine** openings at the **first eight** rises. The 144 examples have no test-level request and no recording in common with that held pair. This is a split by setting and position in the staircase. There is no claim of calendar order between different files. Regress the three future errors on the five observed errors divided by five with an unpenalized intercept and ridge penalty .1 on summed squares. Also predict absolute errors directly by the same regression (clip below at zero), and use the mean absolute errors at the five closest Euclidean neighbors with stable tie resolution. The last two controls predict distances only. All methods are scored on distances. Use the same training examples for each deadline.

## Expectations and decisions

At each deadline prefer the smaller predicted absolute error. Score a wrong preference as 1, correct as 0 and a tie in either the ranking or true proximity as 1/2. Differences within $10^{-8}$ percentage points count as ties. A predictor with no observation has mean error 1/2 by averaging the two presentations. Equivalently, score both orders of the same anonymous pair by splitting ties equally. A fixed guess about which valve is better would have access to a forbidden input. Still report how often the Baseline run is closer as a diagnostic. Tracking regret is the extra absolute error in percentage points relative to choosing the closer reading. Predicted ties incur half the difference. True ties cost zero. Also report RMSE for predicted absolute distance, early and late mistakes and the fraction of ties.

Primary comparisons concern the two-stage graft in both blocks against blind choice, last reading, ordinary Ridge SwiGLU, timed attention, physical and supervised controls on the **full** panel. Require improvements in both ranking error and regret for a practical decision claim. Require a positive reduction in the penalty of one long update versus four short ones for a duration-specific claim. A dependence on sensor outages or a failure on the clean panel limits any interpretation about physical dynamics.

For each of the three panels, compare every neural method against every other method, excluding fixed versus fixed. Test ranking error, regret, distance RMSE, split ranking error and the change in ranking error from split to single. Also compare each neural method with its own split ranking. Use one Holm family of $3(5(496+32\cdot12)+32)=13{,}296$ two-sided exact sign tests. Use the [existing decision rule](../scripts/tank_contrasts.py) with all 32 training draws passing the synthetic ID criterion, a strict majority of wins, 95% paired t interval and mean pointing the same way, adjusted p at most .05, and sign retained after omitting any one valve pair or one rise. Require a difference of at least .05 for the interaction or the larger of .02 and 10% of the worse mean for other measures. Rerun every prediction and score exactly. The 32 draws assess sensitivity to synthetic training **on these fixed recordings**. Overlapping valve comparisons, deadlines and repeated conditions do not count as independent new instruments.

Run the following on a CPU for each replayed training study, with the matching training source available. Use a new output directory. Preserve the archive privately, then rebuild the analysis from the two checked score tables and receipts.

~~~sh
python -m scripts.stair_transfer "$study" "$data" "$out" --record
python -m scripts.stair_transfer "$study" "$data" "$out"
python -m scripts.stair_contrasts
~~~
