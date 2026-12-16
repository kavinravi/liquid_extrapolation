# One signal from any mixture of 24 held-out devices

16 December 2026 UTC · [Recorded pulses and data license](gap_data.md) · [Original difference study](gap_confirmation.md) · [Simulated mixtures](wiring.md) · [Analysis](../scripts/mixture_contrasts.py)

The simulated results suggest a specific prediction. A Transformer with two stages of relaxation in both feedforward slots and a Ridge readout will beat ordinary SwiGLU with that readout even for the least favorable fixed combination of sensors. Here we test this on **recorded voltages**. Validation and the numerical references for single devices and pairs, including Mirror on Rapid, are [already known](../results/sweeps/gap_controls_test.csv). No neural test results or 24-way mixture scores have been opened. This is an additional study with the same recordings. Keep all previous comparisons unchanged.

## What the observer sees

For each of Ordinary, Novel and **Rapid** choose a nominal command code including direction uniformly, then one of four window indices uniformly (only one for Rapid). For each of the 24 test devices independently draw one recording uniformly from those with that code. All have at least four per code. Combine the relative histories using **one fixed real vector** $c\ne0$. Flip the sign of the instrument with probability one half. Use the identical coefficients and sign for the changes at all four forecast endpoints. Give only the combined history, times and nominal commands to the forecaster. Hide levels, weights, individual readings and sign. Any rule that ignores the history must have at least the MSE of predicting zero, even if it knows the coefficients before the flip. The history can reveal the sign.

These are digital combinations of separately recorded changes. Achieved currents and conditions can differ. There is no assumption of simultaneity, common state of charge or physical wiring. Weights stay fixed across records and times. Uniform improvement concerns expected squared loss on this distribution. It allows losses on particular examples. The paired ring and average of individual RMSEs in the original study have different weights.

## Exact expectation over combinations of recordings

Take all 18 Ridge and Project models in the [32-model study](gap_calibration.md). Given identical commands each is linear in the readings. Include [persistence, the selected linear control, the odd part of Refit and Mirror on Rapid](gap_controls.md). Taking the odd part cancels the affine intercept. Exclude Direct, Fixed and nonlinear decoders. Use the linear extension of single-device forecasts in double precision. Verify identical schedule features within groups. Check actual signed forecasts against subtraction with the original discrepancy limit of .01 mV for each grid. This does not bound floating-point roundoff at arbitrary inputs.

Condition on code, window and endpoint. Let $a_i$ and $v_i$ be the mean and population variance of single-device prediction errors in mV over matching recordings of device $i$. By independence the second-moment matrix is $aa^\top+\operatorname{diag}(v)$. Average equally over codes, windows and endpoints to get $E$. Do likewise on the target changes to get $T$. This accounts for the whole Cartesian product without sampling additional partners. The relative RMSE is
$$
r(c)=\sqrt{c^\top E c/(c^\top T c)}.
$$
Require positive definite $T$ with smallest eigenvalue above $10^{-10}$ times the largest. Check symmetry and directly evaluate Rayleigh quotients on extremizing directions. Report five risks.

* **All** uses the largest possible $r$. Its square is the largest generalized eigenvalue of $(E,T)$.
* **Balanced** restricts to $c$ summing to zero. Use an orthonormal basis of that subspace.
* **Pairs** takes the maximum over all 276 simple differences. Check it cannot exceed Balanced, which cannot exceed All.
* **Mean** takes the ratio for the all-ones vector.
* **Sphere** uses the ratio of root mean square errors for uniform random unit directions, averaging in squared units first, $\sqrt{\operatorname{tr} E/\operatorname{tr} T}$.

A better worst case can hide losses on some instruments. For methods A and B, the smallest MSE reduction as a fraction of persistence MSE equals the smallest generalized eigenvalue of $(E_B-E_A,T)$. Compute it in both directions for All and Balanced. A negative value exhibits a counterexample. A positive value guarantees strict improvement. Preserve the directions privately and release aggregate scores only.

## Evidence

The primary prediction is that **Ridge with two stages in both blocks** beats Ridge SwiGLU on Rapid on All and has positive uniform improvement on All. Require both against persistence for useful access to history. For a practical advantage require both against the selected linear method, odd Refit and Mirror. Check Ridge GRU, power GRU, affine, liquid, fixed-clock liquid and both standalones before attributing an effect to the graft. For transfer across schedules repeat on Ordinary and Novel. Use Balanced, Pairs, Mean and Sphere to localize failures.

Use the same 24 paired seeds, two-sided exact sign tests excluding ties and ordinary two-sided paired Student 95% intervals. Require a strict majority of all seeds, an interval wholly on the side of the claim and Holm probability at most .05. Require at least .05 in the relative RMSE and 10% of the larger mean for scalar risk differences, or at least .05 average normalized MSE reduction for uniform improvement. Apply the same thresholds to evidence of losses. A negative minimum establishes failure of uniformity only. For a claim covering every evaluated fit require strict positive margins on all 24 draws. Require all 24 validations below half the single-device persistence error for each neural method in a contrast. Use probability one for incomplete qualification, no information and purely numerical comparisons. The inference concerns training variation, conditional on these recordings and this distribution.

Use one family of $9[2\binom{21}{2}+\binom{22}{2}]=5{,}859$ comparisons, five unordered scalar and four ordered matrix comparisons per pair. Report all outcomes after exact replay and identity checks. Use one low-priority CPU thread with CUDA hidden, at most 45 minutes per host per pass and 2 GiB additional storage. No new GPU work.
