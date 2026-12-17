# Which part of the Transformer carries the reversal?

17 December 2026 UTC · [Original pilot](stick_pilot.md) · [Replay](../scripts/stick_intervene.py) · [Tests](../tests/test_stick_intervene.py)

Specify these tests before training the reversal pilot. For each of the 20 device–seed combinations recover the exact checkpoints, input and training banks, and original outputs for nine models. Verify them with the harness. Use the first attempt only and require it to have succeeded. Recompute the final outputs on CPU. Stop if the maximum difference from the original GPU endpoints reaches .0002. Use the CPU rerun for both arms of each comparison. Keep all 768 short and long responses in each panel.

## Hold the weights and earlier updates fixed

Test Adaptive, Viscous and Quadratic in the paired 128 s experiment. Apply each intervention to just the **final** transition, both on the familiar short rows and on the long counterparts. Run it in the first block alone, in the second block alone and in both together.

* **Swap** exchanges incoming states between opposite histories at the same duration. Each pair has identical final commands. Leave the earlier outputs and attention history unchanged. The first block may change the query in the second block. Report the remaining discrepancy from the original forecast for the other history. A small discrepancy relative to the untouched between-history gap localizes the prediction difference to the exchanged state. It does not imply accuracy.
* **Remove** closes the stationary interval by bringing negative offsets to zero for Adaptive. Set the radius to zero for Viscous and Quadratic. Keep the target, rate scale, contextual gate and incoming state.
* **Freeze** evaluates the instantaneous inverse time constant once on entry to the final hold, then retains that rate and target for the full interval. For Viscous and Quadratic this means $a[1-(r/|c-h|)^p]_+$, with $p=1,2$ respectively, and zero when coincident. This specific decomposition treats the commanded center as the target. Viscous can also be written as constant-rate relaxation toward a state-dependent clipped target.
* **Limit** replaces the last state by its infinite-time projection. Accuracy on the short rows tests what is lost by moving instantly. Accuracy on the long rows tests whether they are already close to saturation.
* On Adaptive also substitute the **Input** law in both blocks. This keeps the original weights and replaces the state-to-target distance by the distance from zero.

For the unmodified final transition record the proportion of channels with a stopping interval, the fraction moving, the fraction for which changing the prior history toggles motion, and the fraction stationary under both histories. Also record the proportions of paired states differing by more than $10^{-5}$ before the hold and in the infinite-time limit. Compare projected pair separation with the RMS distance still to the projection after 128 s. These summaries weight channels equally and cannot establish importance to the output on their own.

## Spend additional transition calls

For full feedback, timed GRU and Frozen, take the existing fits trained with either one or four steps per command. Repeat the final **long** command in 4, 32 or 512 equal parts at inference. Keep the short partner at its original cost. This includes a .25 s per-part condition, the maximum training duration. The four-step fits may take 2,048 internal updates. Report if this erases any difference from the exact branch.

The interval attention mass for identical local tokens composes by summing a geometric series. For a fixed terminal query this preserves the weighted values after a split. In the first block this query is unchanged. Its terminal branch is driven by local tokens, so after subdividing the recurrent update we can reuse the original attention calculation. Induct in the second block using the new query and the same local keys and values. This saves the repeated quadratic attention cost. The independent tests explicitly expand short sequences and compare the outputs. The diagnostic runs on CPU and measures model error. Wall time for the full diagnostic is not a synchronized inference latency.

Report changes in terminal error, short and long error, error on half the long contrast, the mean component and the original capability crossings. Keep the original ordinary qualification gate for every intervention. Changing trained weights and retraining a different cell answer different questions. The pilot includes both frozen-weight interventions and separately trained ablations. Neither uniquely identifies a physiological time constant.
