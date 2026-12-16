# Predicting differential measurements with single-device training

16 December 2026 UTC. [Data](gap_data.md) · [Models](../differentials/models.py) · [Low rate](../configs/gap_cal_low.json) · [High rate](../configs/gap_cal_high.json)

The [paired simulations](context_pilot.md) showed that ordinary prompting on a delayed sensor can fail even when the calibration history contains useful information. The [combined-sensor study](blend_forecasts.md) describes why a response linear in the calibration measurements must preserve signed superposition. Its neural results are still unknown. Here the calibration and future command paths are contiguous and only relative voltages are available. Use the same input information for all 32 methods except the blind control. None receives device identity, the absolute voltage, type or separate components of a difference measurement.

## What can be linear when the model is nonlinear?

Use two Transformer blocks of width 48. Compare SwiGLU, GRU, power GRU, affine, liquid feedback, its fixed-clock twin and two stages in both blocks. **Direct** prompts the causal model with twelve tuples of command, zero, relative voltage, observation flag and interval, followed by the query tuples with the signal and flag zero. **Blind** is the same liquid model with measurements zero throughout. All see the true intervals through the embedding.

The other two learned trajectory heads reuse the same encoders and add the two [standalone recurrent controls](context_basis.md). A sixteen-output head gives $f_j$ on the concatenated command stream, where only the nominal inputs and the intervals are nonzero. Let $A_j=f_j-\bar f$ for calibration positions $1\le j\le 12$, where the mean uses those twelve positions. Let $B_j=f_j-f_{12}$ for query positions. Center the observed relative readings into a twelve-vector $r$ using the same time average. This amounts to allowing a free constant level over calibration. No query value contributes to the centering.

* **Project** calculates $B A^\top r/16$ directly. This is linear in the measured differences and nonlinear in the scheduled commands. The command features need not have unit length or be orthogonal.
* **Ridge** computes $B A^\top (A A^\top +.016 I)^{-1}r$, using the same double-precision solve as the simulation. Backpropagate the ordinary prediction loss through the solution. Both rules make the same prediction on a difference history as subtracting the predictions from the separate histories, in exact arithmetic. They can be wrong while satisfying this identity.

For **Fixed**, use the six [predeclared physical response features](pulse_calibration.md) with coefficients predicted from twelve observations. Compare SwiGLU, GRU, affine, liquid, two-stage and MLP. This controls for the benefits of separating command propagation from the way the model uses a history. The coefficient function need not be linear in the measurements.

## Selection and limits

Use single-device PsRP 1 validation errors only. Take the lower average over all methods, seeds and devices between rates .001 and .003, breaking ties toward .001. Keep all methods and charge infinite error for any failed fit. Use the same optimizer, training bank size and sequence budget as the [absolute voltage study](pulse_calibration.md). The training draw seeds 86043–86046 are the first consecutive block of four starting from 86001 balanced across the four cards. Keep the two balanced, disjoint blocks of twelve starting from 87001 for confirmation (87011–87022, 87091–87102). Lock the comparisons and numerical references before accessing any differential or Rapid scores. Do not tune on either endpoint.

Run 128 validation-only fits per rate. Allow at most 25 minutes training and 10 minutes replay per worker and rate on the four idle ML2 RTX PRO 6000s only. Set aside 10 GiB scratch and 7 GiB compressed. Keep all training losses, measured costs, input banks, weights and forecasts private. Record every attempt including failures. Stop on contention. Verify exact replay.
