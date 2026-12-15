# Two-letter training, three continuations

15 December 2026 UTC. This pilot tests [the timing mechanism](return_timing.md) with learned coefficients, random commands, noisy data and unknown initial phase shifts in each **return generator**. The [timing proof](timing_horizon.md) assumes known phases, a carefully selected pair of initial angles, and one label per reset. Here there are two measurements per reset. No statistical conclusion about adaptive designs follows from these fits.

## Data

Start with two independently chosen angles uniform on $[-\pi,\pi]$ and $w=0$. Each new letter is a fair bit. Choose $(x,y)=(z,v)$ or $(v,z)$ respectively for 0 or 1 and carry out the same full transfer. In the return generator replace $y$ by
$$
 e^{i\eta_b} y G(R),\qquad
 G(R)=1+\frac{g(R-1)}{1+\kappa(R-1)^2}.
$$
Use $R=|y|^2$ on the primary simulation. The anchor system has $\eta=(.17,-.24)$, $g=.72$, $\kappa=0$. The learner sees none of these constants. The additional line and soft laws have only been used for simulator checks.

Every training history has two letters. The first token carries the two angles in radians and a start bit. Later tokens carry zeros in their place. Each token gives a bit, a measurement fraction and the scheduled return time in units of a quarter turn. Label each with the real part of $zv$ at the requested fraction, adding independent Gaussian noise of standard deviation .05 in training only. The next step always starts from the **completed** return. Use the same angles, bits and noise across three designs.

* **Nominal** has two full returns and both labels at their ends.
* **End** shortens the first return to $\arccos\varepsilon$ with $\varepsilon$ uniform on $.08$ to $.16$. The second remains a full return. Both measurements occur at the end.
* **Mid** uses the exact same durations as End and moves the second measurement to the midpoint of the second return.

All ID examples are fresh draws of the corresponding design without noise. Use 256 held-out histories per split. Matched across designs, take nominal histories of lengths 2, 8 and 16. Also use length 2, 3, 4 and 8 with **every** return shortened using independent draws either on the small interval or on $.35$ to $.60$. Record the end of every step. For each magnitude also use a repeated letter followed by the opposite bit, with a nominal final return observed at its end or halfway point. The primary endpoint is terminal RMSE with four large changes. ID requires path RMSE below half the target RMS. Include the terminal zero forecast, individual results and comparisons with simpler controls.

## Learners

Use the two-block causal Transformer with four heads, ALiBi and width 32, with SwiGLU, GRU, CfC, affine or liquid second sublayers. Embed the two starting angles with sines and cosines. Each ordinary baseline sees the fraction and normalized duration. Also compare the same five trunks predicting **one** coefficient per letter, $1.2\tanh(\mathrm{head})$, in place of $g$ in a shared rotation model with $\kappa=0$. In these models the fraction controls only the sensor. The learned angular offsets are shared over time, initialized at zero. A three-parameter scalar control learns two offsets and a single $g$ initialized at zero with scale two. Compare a fixed $g=0$ and a phase-only scan with the learned offsets, nominal angle sums and a final sine attenuation for the observed return time. Neither control learns $g$.

The rate models are given the rotational structure, including the direction from $y$. To isolate the **extra rate feedback** compare three rules for setting $R$ at fixed weights.

1. **State** uses the squared norm of the model's own $y$.
2. **Power** keeps three real numbers $(Q_z,Q_v,Q_w)=(1,1,0)$ and uses $Q_y$. After the return it mixes $Q_x,Q_w$ with symmetric two-by-two matrix having diagonal $\sin^2 t$ and off-diagonal $\cos^2 t$, leaving $Q_y$ fixed. This part is a linear scan of the commands alone. It omits interference in the rate variable. The motion itself remains nonlinear in every arm.
3. **Local** always uses one, except just after a switch, when it uses the preceding $\sin^2 t$.

For either training letter, even with arbitrary durations and both starting angles, all three values agree. Compute them by a single expression through step two to remove any training signal from roundoff. Nominal histories keep $R=1$ throughout. Check identical losses and gradients for all learned controllers, and evaluate the same fitted weights under all three continuations and against all three synthetic systems. The alternative systems change only the source of $R$. These deterministic interventions are paired measurements on one fit. No additional seed credit.

## Scope

One seed 18301. Fit each of 13 arms under each design for 512 updates of 128 independent histories, with 32 warmup updates, the released training settings and a common case seed. Verify gradients, exact replay, target timing and conservation against integration. Allow one local low-priority CPU worker with CUDA disabled for up to 30 minutes, 2 GiB for all output. Do not use comparisons on this pilot seed as independent tests.
