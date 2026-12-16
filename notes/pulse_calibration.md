# How much of the response should a Transformer have to learn?

16 December 2026 UTC · [Recorded data and split](pulse_data.md) · [Models](../voltages/response.py) · [Small step size](../configs/pulse_cal_low.json) · [Large step size](../configs/pulse_cal_high.json)

We have defined the splits and checked for future information in the inputs. No prediction errors on these data have been inspected. The direct comparison asks whether the feedforward graft can help extrapolate to new durations and schedules. The second comparison asks if using a short history to estimate the coefficients of a known response family is a better way to solve the task. A win for a different output rule requires a different interpretation from a win for the graft.

## Three ways to use a history

In **Direct**, use the sixteen [calibration history models](context_pilot.md) on the pulse task. Predict each change of voltage directly from the output of the causal Transformer. The observed history ends one contiguous record at the forecast start. Simulation continues that record. There is no reset in this application.

For an alternative readout let $u$ be the known nominal current and initialize four traces $z_j$ to its earliest value in the twelve-second history. For each subsequent interval of duration $d$ seconds use a separate exact first-order relaxation

$$
z_j\leftarrow z_j+(1-\exp(-d/\tau_j))(u-z_j).
$$

For a query at time $q$ after forecast start $t$, the six readout features are $u(q)-u(t)$, $\int_t^q u(s)\,ds /16$ and the four $z_j(q)-z_j(t)$. Current at an endpoint refers to the interval ending there. The prediction is a linear combination of these six numbers in units of 0.1 V. These are useful features for an immediate change, accumulated input and delayed responses. They do not constitute a fitted electrochemical model.

* **Fixed** predicts six coefficients from the last observed token and uses them unchanged on every query in its window. Use time constants 0.5, 2, 8 and 32 seconds. In **Learned**, also predict four logits $r_j$ from the same token and multiply each time constant by $4^{\tanh r_j}$. Both versions are invariant in exact arithmetic to any subdivision of a constant command. They encode the past with a Transformer or a two-hidden-layer MLP with 144 SiLU units in each layer on the flattened twelve observations. All query computations use explicit features.
* **Moving** predicts a new set of six coefficients at each query token of the causal Transformer. It uses the four fixed time constants. The coefficients can change in response to a new input. Changing the update grid can now change the prediction. The contrast to Fixed uses the same trained parameter count and weight initialization.

Use SwiGLU, liquid feedback, GRU, affine, two-stage in both blocks and MLP encoders on Fixed and Learned. The first four are used on Moving. Add Fixed controls with earlier voltage differences hidden from SwiGLU, liquid, GRU and MLP. Together with two corresponding Direct controls, these isolate whether a model uses earlier voltage information beyond the most recent value. Check separate least-squares estimates on the same features. Compare against persistence in all cases.

## Calibration

Cross the 36 methods with two peak learning rates (.001, .003), training each model on four seeds 81003–81006. These are the first consecutive four seeds starting at or above 81001 with an even worker assignment. Use width 48, 1,536 AdamW updates of 32 sequences, 96 warmup steps. The MLP shares optimizer settings. There are 49,152 draws with replacement, each with eight supervised query points. The total number of physical measurements available is much smaller than the count of training tokens.

Use all 12 validation cells on the ordinary grid only. Average the cell-balanced RMSE over all fits at each learning rate. Choose the rate with the lower mean, breaking an exact tie toward .001. A failed run has infinite error. Do not eliminate poor methods. Freeze all method comparisons before computing scores on either group of test windows. The separate test block will use seeds 82547–82570, the first 24 consecutive seeds starting at or above 82001 with even worker assignment.

Require four free ML2 RTX PRO 6000s and stop on contention. Allow 20 minutes training and 10 minutes replay per rate per worker, up to 8 GiB of scratch and 6 GiB compressed for both rates. Preserve all forecasts, weights, per-step logs, timings, failures and replay results. Keep all measured values and individual predictions private. No local GPU.
