# Does history matter after conditioning on the present reading?

16 December 2026 UTC. [Generator](../observables/__init__.py) · [Tests](../tests/test_observables.py) · [Configuration](../configs/memory_pilot.json) · [First controlled experiment](plant_pilot.md)

Reading the actuator directly changes the shape of a response. Showing both coordinates changes the training target. Here the user gets one reading throughout and we vary how much history is needed to predict it. The main intervention erases the hidden difference between coordinates at a change of command while preserving the exact current observation and the full response from rest.

## An exact negative control

Use the same Lag and Valve equations with $a=2b$ and $b$ uniform from .9 to 1.6. Give the forecaster the scalar $w=d y+(1-d) z$, where $y$ is the sensor, $z$ is the actuator and $d$ is 0, .25, .5, .75 or 1. Give neither the coefficients nor the mixing weight to the model. A separate model learns each drawing and observation.

For linear Lag,

$$
\dot w=(1-d)a(u-w)+d[b-(1-d)a](z-y).
$$

At $d=0$ the first term is a first-order relaxation at rate $a$. At $d=.5$, the second term vanishes and the first term is a first-order relaxation at rate $b$. In both cases the next reading for a given command follows exactly from $w$ and the interval. The two-dimensional system is unchanged, and one state can be ignored when forecasting. For Valve the rate depends on $z$, so the half mixture no longer cancels the second term in general.

The other three mixtures in Lag illustrate a possible pitfall. A hidden state need not create the same sort of memory in each observation. The coefficient of $z-y$ is negative at .25 and positive at .75 and 1. The impulse response can change shape with either sign. At $d=1$ the instantaneous effect of a new command on the reading is zero. A model could therefore benefit from a better approximation of the response to one command even in the absence of any need to remember past commands.

## Keeping the step from rest exactly the same

In **Keep**, continue the physical state. In **Reset**, at each actual change of command replace $(y,z)$ by $(w,w)$ before integrating. This operation leaves the reading invariant. A repeated command inside a hold never causes a reset. For every first command of arbitrary duration and for every command starting at equilibrium, Keep and Reset agree. In Reset each single new-command response is a function of $w$, the new input and elapsed time. Keep may additionally depend on the prior difference between actuator and reading. Repeated substeps in Reset can still require that extra information.

Reset and Keep give identical observed trajectories for $d=0$ on both systems and for $d=.5$ on linear Lag. Verify the identities and omit these three duplicates. Test the remaining 17 combinations. Use the same durations, controls, independent histories, challenge grids and metrics as in the [controlled pilot](plant_pilot.md). The hidden physical difference is never provided as input. Test code independently integrates the scalar control, checks the full response from rest and verifies the repeated-command cases.

## Expectations and limits

If the earlier benefit reflects memory across changes, the reduction in Longer RMSE from SwiGLU to timed feedback should be larger for Keep than Reset, especially at $d=1$. Expect the same pattern after subtracting the ordinary-duration gap. At the exact cancellation in linear Lag expect the advantage to be closer to direct observation than to the pure delayed reading. If the effect survives erasing history, look at the hold map itself. If the effect follows the fraction $d$ even through the cancellation, observability alone is an inadequate rule. Compare physical feedback with its fixed clock and with a timed affine cell, a GRU with and without transformed gates, both-block two-stage and low-rank feedback. Use split feedback to check the role of the state in each coefficient.

This is an exploratory mechanism test. A reset changes the distribution of readings in addition to the need for memory. Normalized errors provide a check on scale. The artificial jump need not describe an actual physical instrument. No assertion of equal treatment effects or statistical confirmation follows from four draws.

Use the 12 choices and shared training budget of the [decision pilot](schedule_pilot.md), width 48 and 768 updates, with seeds 74198–74201, the first consecutive block of four starting at or above 74001 balanced across devices. Only the forecast tasks are used. Each has 128 evaluation examples. Run 816 fits on the four available ML2 RTX PRO 6000 cards with up to 40 minutes per worker plus 15 minutes verification. Set aside 10 GiB of scratch and 8 GiB compressed. Save all training and test records, weights, predictions, times and failures. Stop on contention.
