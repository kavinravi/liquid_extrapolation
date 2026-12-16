# How much of the simulator can a small dynamical model recover?

16 December 2026 UTC. Supplemental diagnostic after the [ordering pilot](schedule_pilot.md), before seeing the [confirmation](schedule_confirmation.md) draws. The comparison family in the latter stays unchanged.

The command-only filters from the ordering pilot were very accurate on Lag and Valve. They made more mistakes than most of the Transformers on Exchange. They use the mode as an additive feature but cannot change the rate of an existing memory with the mode. A simple competing model should be allowed to do that.

## A physical prior and a limit on interpretation

Assume a scalar sensor, a known equilibrium equal to the command $u$, and either one or two relaxing coordinates. Let $m$ denote an observed binary regime, fixed within a hold. For the first-order fit use $\dot y=r_m(u-y)$. For the second-order fit use

$$
\dot y=v, \qquad \dot v=k_m(u-y)-d_m v.
$$

All rates and coefficients are positive and are held fixed within a mode. Both models start each path from rest and use no later readings. If no mode is provided, there is one set of coefficients. Neither predictor reads the task's name or generator parameters. Their assumptions give them a structural advantage. The two-stage network and the quadratic filters do not implement this exact family.

The models contain the true linear systems. In [Exchange](plant_pilot.md), let $f=a(.35+1.3m)$ and substitute $z=y+\dot y/b$ into the actuator equation. The result above has $k_m=fb$ and $d_m=f+1.5b$. The velocity remains continuous when the command or the mode changes. The corresponding coefficients in hidden Lag are $k=ab$, $d=a+b$, and in Spring $k=a^2$, $d=2ab$. Direct Lag is first order. Valve depends on state, so it tests the consequences of an incorrect linear assumption.

Only the first response from rest is needed for identification under ideal conditions. For $u\ne0$ write $q(t)=y(t)/u$. In the second-order family $q'(0)=0$, $q''(0)=k$ and $q'''(0)=-dk$. In the first-order family $q'(0)=r>0$. The two analytic responses cannot coincide on an open interval unless order and all coefficients agree. This is a uniqueness argument for exact functions. It does not imply accurate recovery from a small number of noisy observations or extrapolation for systems outside this family.

## Estimation and checks

Use just the first sample of each of the 24,576 training paths, with the first seven eighths for fitting. Use the remaining eighth to choose the lower mean squared first-response error, breaking ties in favor of order one. Fit each regime separately, assuming common order. Use unweighted nonlinear least squares with initial $r=2$, $(k,d)=(4,4)$ and bounds [.01,40] on each parameter. No tuning on any evaluation data. Keep the two estimates as well as the chosen one. Report fit and selection errors, command rollout errors, the six-way ordering results and raw prediction hashes. Use the same scalar task for hidden and visible as in the earlier filters.

At each hold evaluate the real matrix exponential analytically, including repeated roots and oscillatory responses. Check against a general matrix exponential and against the physical generator. Refit independently and verify that predictions agree. Use one low priority CPU thread with no local accelerator, a 30-minute limit per cohort and at most 5 GiB of local output per cohort. All predictions and times stay private. Results from the four-draw pilot are descriptive. Failure to beat a correctly specified estimator prevents a broad claim about practical advantage on that family.
