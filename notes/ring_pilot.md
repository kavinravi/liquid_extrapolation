# Can a liquid feedforward layer retain the shape of a magnetic loop?

16 December 2026 UTC · [Models and budgets](../configs/ring_pilot.json) · [Input reduction](../scripts/ring_extract.py) · [Tasks](../rings/data.py) · [Checks](../tests/test_rings.py)

We want to predict the magnetic field required to follow a specified periodic flux trajectory, with no field measurements as inputs. During training the steel experiences sinusoidal drives at four frequencies. At test time we change the rate or replace the sinusoid with a modulated waveform. A model can fit a narrow curve well but miss how it differs between rising and falling flux. Measure both the field error and the enclosed area.

## Specimens and separation

Clémentine Delaunay, Luigi Solimene, Olivier de la Barrière and Carlo Stefano Ragusa provide the [experimental loops on Zenodo, v1](https://zenodo.org/records/17579041). Their [experimental paper](https://www.sciencedirect.com/science/article/pii/S0921452626010616) describes the material, the difference between modulated and biased loops and the CC BY release. See also earlier work on [predicting magnetic hysteresis with neural operators](https://arxiv.org/abs/2407.03261). These experiments use a distinct data source from the MagNet tests in this project.

Use the two Ring35 and Ring20 Dataset_Txt ZIPs without modification. Check the [original hashes](../scripts/ring_extract.py). The CSV header names time in seconds, flux density $B$ in tesla, field strength $H$ in A/m and the derivative of flux density in T/s. The README mentions the middle two in reverse order. Validate the units and agreement of numerical and recorded derivatives for each trajectory. The supplied derivative never enters a predictor. Drop the duplicate endpoint and take 256 original observations per period, using the floor of each sampling index. Retain their times, the measured period and the full resolution trapezoidal integral. No averaging with a later sample. The analysis uses this private reduction of 451 public measurements. To regenerate it, run the following command with both archives in DATA.

~~~sh
python -m scripts.ring_extract DATA results/local/inputs/rings.npz --record
~~~

We checked the specimen metadata and flux inputs to design the pilot. Before model fitting, the only operations on held-out fields are data conversion, integrity and harness checks. No decision uses a held-out field score. Use only the nominal .35 mm specimen and the following disjoint sets.

| Set | Waveform | Rate or amplitude | Recordings |
|---|---|---|---:|
| Train | Sinusoid | 50, 100, 200, 400 Hz | 42 |
| ID | Sinusoid | 150, 250, 300, 350 Hz | 12 |
| Slow, primary | Sinusoid | 10, 20 Hz | 6 |
| Fast | Sinusoid | 1,000 Hz | 18 |
| PWM | Pulse-width modulation | .75 T fundamental | 35 |

Set aside 2,000 Hz sinusoids, all quasi-static loops, all remaining PWM amplitudes, biased loops and all recordings of the .20 mm ring. The two thicknesses are each represented by one physical specimen. Seeds vary training and the order of phases. They do not provide independent measurements of new steels.

## Inputs and model comparisons

The supply is already periodic. Repeat one sampled period twice. Score the **second** period of 32 points. Each evaluation record is presented with four fixed phase offsets (indices 0, 2, 4 and 6 on the 256-point grid). During training choose the measurement and phase start independently and uniformly, supervising both cycles. No field value, loop integral, filename, phase, full-cycle amplitude or future sample is a model feature. A backward difference at the first point uses the previous sampled point of the periodic drive. The setting assumes a known repeating input and does not test an unpredictable first cycle.

Train 26 models on each of four encodings with the same draws, 416 fits altogether. Use four seeds, 832 updates with 16 two-cycle inputs per batch and width 32. Divide field labels by 100 in training and return physical units when scoring. The original Transformer controls and the [state-dependent branches](stick_pilot.md) share exactly the code of the simulated reversal pilot. The new rule can keep two histories distinct under the same held value. We test whether this is useful with real signals whose values change over the cycle.

* **Time** receives flux and elapsed time, without an explicit derivative. The dimensionless clock is the interval divided by one thirty-second of a 200 Hz period.
* **Speed** adds half the inverse hyperbolic sine of the backward slope in units of 500 T/s. This is an engineered feature of the same observations.
* **Travel** keeps the slope but advances the clock by eight times the absolute flux change in tesla, floored at $10^{-5}$.
* **Step** keeps the slope and advances exactly once per sample.

Hold inputs and clocks fixed within each architecture comparison. The primary comparison uses Time. Show the other encodings even if one of them removes an apparent advantage. Separately fit regressions on instantaneous features, stop, Dahl and filtered rate operators, and gradient-boosted decision trees. These controls can use the backward difference and integrate the supplied trajectory causally, without observing a field value. They train on all phase offsets of the same 42 loops.

## What counts

The primary error is the square root of the mean squared field error in A/m across all Slow measurements, offsets and second-cycle positions, reported separately for each seed. Show the ID gate (less than half the zero predictor's RMSE), first-cycle error, difference across cycles, individual record errors and each secondary condition. Keep all fits, including any ID failures. Report the cost of each model. These are pilot comparisons without a significance claim. Compare Adaptive with Input, Positive, Frozen, timed GRU, full feedback, ordinary and interval SwiGLU, Instant, the best other neural predictor and the physical regressions. A better instantaneous projection or a time-independent recurrence changes the interpretation of a win.

The signed closed trapezoidal integral estimates the [energy lost per volume and cycle](https://www.mdpi.com/2076-3417/16/23/12098). With circular indexing, put $w_i=(B_{i+1}-B_{i-1})/2$. The sampled integral $A=w^\mathsf{T}H$ is in J/m³. Report sums of absolute errors divided by sums of absolute reference integrals against both the 32-point and original high-resolution measurements. Give the discrepancy between these references, especially for the rapidly switching drive, and count negative predicted integrals.

For one trajectory the closest field vector with zero sampled work differs from the truth by $w A/\|w\|^2$. Its pooled RMS gives an oracle error bound on every method with zero work on **each** sampled loop. Count a crossing if a qualified model has lower field error than this bound by at least $10^{-5}$ A/m. This bound tests a concrete loss of loop geometry. It is not a bound on every feedforward model. Slopes alone can produce nonzero work. Judge the liquid mechanism by the interventions above even if many architectures cross.
