# Damping and gain

Development diagnostic, 14 December 2026 UTC. Use exactly the pilot seed, commands, labels and optimizer of [the switched oscillator](resonance.md). Change only the update scale and representation of the learned damping in the two families with nonlinear damping. Evaluate all choices and retain every outcome. The earlier fit gave small ID errors but substantially underestimated the eventual amplitude in the nonlinear problem. A small per-cycle error may have a large effect on sign separation over many cycles.

The original three-parameter turn uses $\eta=2\sigma(4w-1)$ with $w$ initialized to zero. Compare $2\sigma(kw-1)$ and $(\sqrt{2/(1+e)}+kw)^2$. For each of the four positive free model damping coefficients use $(\exp(-1/2)+kw)^2$ in place of $\exp(4w-1)$. The squared forms admit exact zero and can also leave the original bounded range for the turn. Their derivatives vanish at zero damping. The initial function agrees in real arithmetic in each pair. See [configuration](../configs/gain_pilot.json) and [equality tests](../tests/test_amplitude.py).

## Fitting from observations

For a training-only system identification control use [third position regression](../scripts/pulse_reference.py). From rest the first two positions are $u_1,u_2$. Let $i,j$ denote the second and third modes, $C=D s_i/s_j$, $a=u_1^2$ and $b=u_2^2$. The third position is
$$
q_3=u_3-Cu_1/\sqrt{(1+\eta s_i a)(1+\eta s_j b)+\eta D s_i^2 a/s_j}.
$$

For each pair of modes regress $(u_1/(u_3-q_3))^2$ on $(1,a,b,ab)$, restricting to $|u_1|\ge0.2$ to avoid tiny denominators. The coefficients are $C^{-2}$ times $(1,\eta s_i(1+C),\eta s_j,\eta^2s_i s_j)$. Estimate $D$ from the mean of the two same-mode gains and $G$ from the gain at $(1,0)$. Use these to estimate $s_j$, average the estimates from the $b$ term divided by the intercept and $s_j$, and clamp $\eta$ below at zero. This control knows the form of the exact recurrence. It uses training commands and the third scalar label, no hidden states or rollout labels from the challenges. Nonzero noise can bias the inverse response regression.
