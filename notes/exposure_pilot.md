# Learning interval means with a recurrent sublayer

14 December 2026 UTC. This pilot follows the [five-command test](order_reversal.md) and the [two-pulse reconstruction](two_pulse.md). We know the laws, the adverse pair of words and results from a separate [tracer study](volume_pilot.md). The goal is to find out whether training an ordinary sequence model on random histories at a **single cadence** recovers the response to new commands and the effect of order. This is development.

## Supervision and shifts

Measure mean speed minus one. This is the mean flux deviation from a pipe filled with concentration one, fed the same constant concentration. The actuator starts at zero. No actuator state or response is provided as an input. This supervision makes the speed visible at the training cadence, unlike the experiment that infers it from a transported tracer. It does not include any within-interval data or pulse calibration.

Use the four [fields](../pulses/systems.py), three symmetric and one asymmetric. Draw one bank per seed shared by all fields. Each input is a drive drawn independently and uniformly on $[-1,1]$, and a positive duration. Training and ID use 24 commands at $1/8$. Compute binary64 responses on stored binary32 inputs, round to binary32 and fit mean squared path error. ID requires RMSE below half the zero predictor's RMSE.

- Primary test uses 96 **fresh commands** at $1/32$ so the horizon stays fixed. Also test 48 fresh commands at $1/16$.
- Repeat each ID drive four times at $1/32$. Reaggregate by the mean of each block of four and compare against the model on ID. Double each ID duration in a separate test.
- Extend each ID history by 72 commands at the same rate. On another 24-command test change to a random sign held for six commands at a time.
- Include the four fixed 31-command histories in the [order test](order_reversal.md). Report final RMSE, both signed differences and the difference of the differences. Identical predictions on these four histories across seeds are not independent test cases.

## Same weights, different evolution

For a context of dimension $p$, use an affine map to $3d/2$ features, SiLU, then an affine map to $3d$ logits. Centers $m$ use tanh. Rates $a,b$ use $.1+12\sigma(x-1.7)$ and $.05+12\sigma(y-1.1)$ respectively. All states start at zero. Hold the coefficients fixed during a single command and evolve each channel by one of these equations.

1. Diagonal affine, with $\dot h_i = (a_i+b_i m_i^2)(m_i-h_i)$.
2. Paired affine, with $\dot h_i = a_i(m_i-h_i)+b_i(h_j-h_i)$, where $j$ is the other channel in a pair. Its generators need not commute across commands.
3. Nonlinear feedback, with $\dot h_i = (a_i+b_i(m_i-h_i)^2)(m_i-h_i)$. This family includes the cubic field if a center can copy the drive and the rates are right. The absolute and asymmetric laws are misspecified controls.

Each model returns the **interval mean** of the evolving channels. A fourth model keeps the third evolution and substitutes the right endpoint for the mean. All four use the same initial coefficient network at fixed seed and context type. These dynamics preserve the cube by the inward-pointing field on each face. The affine models can compose by blockwise affine maps. The cubic solution follows the [actuator integral](volume.md), with $\beta=b/a$. For the pair write $\dot h=a\odot m-Kh$ with diagonal $a_i+b_i$ and off-diagonal $-b_i$. Center at $K^{-1}(a\odot m)$. The two eigenvalues are positive and distinct because the determinant and trace are positive and the discriminant is $(K_{11}-K_{22})^2+4 b_1 b_2$. Interpolate the functions $e^{-x t}$ and $(1-e^{-x t})/(xt)$ on these two eigenvalues for the state and its mean.

Apply these rules in two settings.

- **Direct recurrence** uses only the current scalar drive as context. Read out a convex combination of the channels with one learned gain in $(0,.9)$. This puts the diagonal arm within the [affine lower bound](order_reversal.md). Also test a nonlinear multivariate readout with the same channel count for each mean rule. Nonlinear readout can break exact reaggregation as well as the obstruction.
- **Hybrid** replaces the last FFN of the evaluator's two-block token Transformer with the rule. Keep residuals, layer normalization, ALiBi, the duration feature and head shared in construction. Include ordinary SwiGLU, GRU, CfC, affine and liquid controls on the same trunk, and point GRU and liquid controls. Contextual models are outside the lower bound. Repeating a command can change their context.

Use the [pilot configuration](../configs/exposure_pilot.json) on a single low-priority CPU thread with CUDA disabled. Limit it to 60 minutes and 5 GiB. Check analytical solutions against independent integration, gradient propagation, parameter matching, subdivision, causality, bank pairing and replay. No significance tests on the pilot. Any larger study needs its own prospective comparison list and resource check.
