# When does a delayed response predict better choices?

16 December 2026 UTC · [Preceding action test](commission.md) · [New simulations](../scripts/arrival_transfer.py) · [Paired comparisons](../scripts/arrival_contrasts.py) · [Checks](../tests/test_arrival_transfer.py)

We know the first seven results. Five had a smaller penalty for longer commands with two stages in the Transformer than with ordinary SwiGLU and beat the blind action bound. These included all three trained delayed laws and two unfamiliar delayed laws. The directly observed actuator missed the growth comparison. The remaining sensor measured a difference and failed even the comparison with the blind decision limit. Time-aware attention and both physical response banks passed the same five tests. This pattern suggested the present design. Those comparisons cannot establish what caused the pattern.

## Prediction before opening the new tests

1. For **averages of delayed responses**, the frozen Ridge two-stage model will beat the best possible planner denied measurements and ordinary Ridge SwiGLU on long-command regret, and have less growth from short commands than ordinary SwiGLU. Require each result for the equal average across the three kernels. Require each kernel separately for a claim across shapes.
2. That advantage in growth will be larger here than for the fast response. It will also be larger than for immediate-onset responses with the **same time to half response** if the onset shape matters beyond the time scale. Compare the changes directly.
3. Reversing one sensor's polarity will reduce the margin over the blind planner. Again test the difference directly. For a claim robust to scaling of the decision target, require the same change on a second task that asks only for the largest possible reading.
4. Test these predictions for timed attention and for fixed filters too. A claim about an advantage of two stages over those methods requires the long regret and growth comparisons against those methods. A win over ordinary SwiGLU alone cannot support it.

These are new devices, commands, noise draws and physical laws. The training draws are the same ones that suggested this test. The result is conditional on the original trained population. It cannot substitute for a replication over fresh fits.

## Controlled change of the response

Let $x$ be the age of a command boundary, in units of cumulative exposure since that boundary. Choose one of three step responses $F(x)$, all with $F(0)=0$ and $F(1)=1/2$.

| Shape | $F(x)$ with $z=x^k$ |
|---|---|
| Exponential tail | $1-2^{-z}$ |
| Rational tail | $z/(1+z)$ |
| Finite support | $\min(1,z/2)$ |

For the endpoint after command $i$, the contribution of command $j\le i$ with amplitude $u_j$ and exposure $d_j$ is
$$
u_j [F(x+d_j)-F(x)],\qquad x=\sum_{\ell=j+1}^{i} d_\ell .
$$
The omitted history is at rest. This superposition is an exact calculation. All weights are nonnegative and sum to at most one. Subdivision of a command leaves earlier endpoints and the reading at the original end unchanged. Kernel shape and hidden rates are unavailable to the predictor.

Each sensor combines **two** such processes. Both receive the same input $u$ and switch $m$. Set $d_j=\Delta t_j(0.5+|m_j-s|)/h$. Each process has its own fair binary orientation $s$, independently sampled, and half-response scale $h$. Draw one scale uniformly from [.24,.36] and the other from [.56,.84]. Compare Fast ($k=1$, both scales halved), Immediate ($k=1$) and Delayed ($k=2$). Only Delayed has zero initial slope and a rising initial impulse response. The last two have the same exposure to half response for both switch positions. Fast tests a change of scale at fixed shape. The words immediate and fast do not imply an instantaneous response.

In the average arm the reading is $(y_1+y_2)/2$. In the difference arm it is $(y_1-y_2)/2$. Keep calibration noise fixed at the same additive draw of standard deviation .005 for every sensor. Reverse both hidden orientations for the twin, preserving all commands, random draws and noise. Each comparison changes the complete observation process including calibration. The sign change can reduce signal size and change which action is optimal. It does not isolate one of those explanations. Report RMS clean calibration, mean span, zero-span share and absolute and normalized error. The second task removes dependence on how large the fixed requested values are in sensor units, but calibration signal-to-noise ratios can still change.

## Actions and comparisons

Use the [original protocol](commission.md) with 64 pairs per training draw, independent generator namespace 961217, twelve calibration readings, six permutations of three levels, alternating modes, five goals, the Short and Longer duration distributions and the same goal for both twins. Draw continuous values in double precision. Evaluate the same 27 frozen Ridge encoders, five initializations, and the 180- and 392-response banks with their registered readout. Use double precision on CPU. Compute predictions from the same command-dependent linear map for all 18 sensor definitions. Require the original ID gate on all draws. For the second task select the largest predicted endpoint, giving ties to the first order. Normalize its shortfall from the maximum by the same span, assigning zero for zero span. Minimize the average of the true normalized shortfalls across each pair to obtain its blind bound.

For each of 18 combinations and six pooled panels, compare every method to ordinary Ridge SwiGLU and the two-stage model, removing self comparisons and duplicate pairs. Test Short and Longer regret, growth from Short, Longer peak shortfall and its growth, Longer trajectory RMSE and its growth, and fraction outside .05 tolerance on Longer. Compare each method with the appropriate blind limit on Longer regret, peak shortfall, RMSE and tolerance failure, and with wrong calibration for Longer regret. This gives $24(65\cdot8+34\cdot5)=16{,}560$ tests.

For each shape and the average over shapes, compare Delayed average to Fast average, Immediate average and Delayed difference on four changes. For each alternative to ordinary Ridge SwiGLU compare **the increase in error from Short relative to that of SwiGLU** for regret and peak shortfall. For every method compare **Longer error minus its blind optimum** on each task. Negative values favor Delayed average in both cases. This adds $4\cdot3(33\cdot2+34\cdot2)=1{,}608$ tests. In the CSV, benefit is the reference minus the selected value. A positive interaction therefore favors Delayed average.

Use one Holm correction across all **18,168** two-sided paired sign tests. Average shapes within each of the same 32 draws. Use the [commissioning evidence rules](commission.md), including ID checks, intervals, majority and effect size. For peak shortfall use the regret rule. For differences of differences use .005 absolute with no relative criterion because either value may cross zero. No treating the 64 pairs or the related shapes as independent training runs.

Use one low-priority ML2 CPU thread with GPUs hidden for up to 30 minutes per pass, 4 GiB of private storage per cohort. Retain exact commands, parameters, noise, readings, action predictions, maps, targets, times and checksums. Repeat every array and score. Open comparisons only after both cohorts pass replay. Run per cohort in the commissioning environment, then combine the checked score and receipt files locally.

~~~sh
python -m scripts.arrival_transfer "$study" "$out" --record
python -m scripts.arrival_transfer "$study" "$out"
python -m scripts.arrival_contrasts
~~~
