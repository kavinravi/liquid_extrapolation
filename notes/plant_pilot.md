# Does the clock help on new controlled systems?

16 December 2026 UTC. [Prediction](held_duration.md) · [Generator](../plants/__init__.py) · [Independent checks](../tests/test_plants.py) · [Configuration](../configs/plant_pilot.json)

A new draw is one *system*, one initialization and a new set of training and evaluation histories. Each model learns one system from examples at training intervals. The proposed **rule for choosing an architecture** transfers between systems. We do not transfer the fitted weights. All pairs share the draw and exact command history. Hold out all new systems used for confirmation until after this exploratory pilot.

## Four laws and two kinds of control

Start at rest. At each token independently draw a command $u$ uniformly on $[-1,1]$ and a binary mode $m$ uniformly. Only Exchange uses or receives the mode. For the three nonoscillating laws draw $a$ uniformly from $[1.3,3.2]$ and $b$ from $[1.1,2.9]$ independently, once per draw, and use the same coefficients in those laws. In each, the sensor obeys $\dot y=b(z-y)$. Hold the commands fixed over an interval.

* **Lag** has $\dot z=a(u-z)$. A hidden linear actuator feeds a linear sensor.
* **Valve** has $\dot z=a(1+0.8z)(u-z)$. This is a synthetic nonlinear response. Its speed varies with the hidden state even under a fixed command.
* **Exchange** has $\dot z=a(0.35+1.3m)(u-z)-\dot y/2$. Both coordinates affect each other and a known switch changes the external rate.
* **Spring** has $\dot y=a z$, $\dot z=a(u-y-2 b z)$. Draw frequency $a$ uniformly from $[1.6,2.8]$ and damping ratio $b$ from $[.25,.55]$. This control allows overshoot and motion away from equilibrium.

Lag, Exchange and Spring use analytic updates. Valve uses an analytic actuator and ten-point Gauss–Legendre integration against the exponential response of the sensor. Numerical checks compare the four with an independent adaptive integrator and split intervals. On the valve a separate stress test at duration .64, both endpoint values of each rate and a rectangular grid of 30,600 actuator and command pairs gave less than $5\times 10^{-10}$ discrepancy under half or 7/8 cuts, in double precision.

**Hidden** observes and forecasts $y$. **Visible** observes and forecasts $(y,z)$ and scores the same $y$ trajectory. This changes supervision, the input and the output width. It tests whether access to a second channel during training plus autonomous prediction of that channel changes the result. Never reveal later true observations in rollout. **Direct**, on Lag and Valve only, removes the sensor lag and forecasts $z$ alone. This changes the target while retaining a scalar input and output and the actuator's exact dynamics. Time and command sequences are identical across all ten conditions.

## What counts as extrapolation?

Fit on 24 holds of independent duration uniform on [.175,.325]. Evaluate on 24 fresh commands. Share duration quantiles across training-range ID, mild [.41,.49] and longer [.56,.64] intervals. Test each longer path three ways.

1. **Longer** takes one update per command.
2. **Equal** makes two equal updates in the training range. All inputs other than durations and the evolving predicted reading repeat.
3. **Uneven** divides each hold into 1/8 and 7/8 in independently randomized order. This preserves physical endpoints, command exposure, token count and query positions relative to Equal. Both durations move outside training. Relative to Longer it changes computation.

Score the same 24 physical endpoints of the first channel in all three cases. The extra intermediate labels never enter training or autonomous prediction. Compare root mean square error and the increase from ID, and the difference between uneven and equal. One-step and joint errors are supporting diagnostics only. The harness ID gate compares **joint** one-step and joint rollout to 80% of persistence error. The endpoint split tests compare two implementations of inference on the same weights.

## Pilot and resources

The 20 alternatives share two attention blocks, width 32, AdamW peak .003, 48 warmup, 384 updates, batch 32, 128 evaluation cases and the usual harness defaults. The four draws 67001, 67002, 67005 and 67009 are the first ascending combination of four starting at 67001 that balances the ten tasks on four GPUs. No selection on test examples. This is a descriptive screen to choose a follow-up. The primary predictions are a smaller increase on Longer with the timed GRU than the same unit GRU, with timed than fixed two-stage in both blocks, and with timed than fixed feedback in the final block, on the three hidden relaxing systems. Also check that this gives lower absolute error. Look for reduced gaps on the visible and direct controls. Treat Spring as a test of the proposed boundary. All 800 fits on the four available RTX PRO 6000s of ML2, up to 25 minutes per worker plus 10 per replay, up to 8 GiB scratch plus 6 GiB compressed. New directory, full traces, targets, predictions, hardware measurements, first attempts, failures and replay.
