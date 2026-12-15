# Intermediates for evaluating a fitted transition

14 December 2026 UTC. Record before examining any new prediction from the proposed two- and four-call rules. The [earlier interpolation results](sweeps.md#changing-fractional-time-without-retraining) are known. Reuse 240 checkpoints from [this synthetic study](../configs/fractional_replication.json). These are development results. Exclude all measured and final tests.

The one-step residual is $D(h)=F(h)-h$ at a fixed, encoded command. Let $d_1=D(h)$ and $d_2=D(h+d_1)$. The two-call staged rule returns
$$
h+\tfrac{t}{2}[d_1+D(h+(t-1)d_1)].
$$
For the four-call rule put $a=t(7-t)/12$, $b=t(t-1)/12$, $r=(t-2)(5-t)/2$. Evaluate
$$
\begin{aligned}
d_3&=D(h+(t-2)d_1+\tfrac{(t-2)(t-3)}2(d_2-d_1)),\\
d_4&=D(h+(t-1)d_1+\tfrac{t-1}{7-t}\{r(d_2-d_1)+(d_3-d_1)\}),\\
h'&=h+a(d_1+d_4)+b(d_2+d_3).
\end{aligned}
$$
For both rules the initial proposal, time-independent clock input, weights and activation at $t=1$ are fixed. These formulas preserve nonexpansivity when $F$ is nonexpansive under the fixed context. Four calls have this guarantee in $[1,3]$ and two calls in $[0,2]$. Use two calls at $t<1$ for the four-call rule. For the comparisons to ordinary polynomial interpolation, use the matching Newton degree on each side of the boundary. In mixed batches with durations both below and above one, evaluate both alternatives and select the relevant entries. Report actual calls and elapsed time. Use the actual stored durations in all cases. Test elapsed time zero, one, two, and the first derivative in the learned parameters and initial hidden state at one. Also compare with exact rational coefficients for nonlinear examples and check order on a smooth analytically solvable flow.

### Comparisons

Evaluate the event Transformer GRU and feedback, their two pointwise controls, and the affine event recurrence. The affine model is a control because both formulas equal the corresponding Newton rules there. The free GRU and feedback models have no global nonexpansivity guarantee. Use the same six splits and metrics as in the [earlier replication](fractional_replication.md). Keep every predicted trajectory. Recheck the training-grid outputs and the original quadratic results, and keep any nonfinite or missing outcomes. The question is whether the location of the internal calls matters on a learned nonlinear recurrence.

Use one family of 24 directional tests. On each of four systems for each of the two Transformer cells compare the two-call staged rule against Newton two, four-call staged against Newton four, and four-call staged against two-call staged. The last comparison changes compute. Use the earlier decision criteria unchanged, including the practical improvement of 10% on 1.5 steps and no reversal on either mixed sequence length. Control the 24 comparisons together with Holm. All other outcomes are secondary. No newly trained weights or extra labels enter this comparison.

### Separate mathematical example

For a one-dimensional system use the smooth unit-speed law $\dot y=\tanh((c-y)/w)$ at $w=1/32$ and fixed center $c$. Its exact map at unit time is 1-Lipschitz. Examine the effect of a small perturbation under repeated half-step commands. Start at zero, use center 1.25, then its reflection around half of the quadratic prediction from zero. Repeat that pair. This choice deliberately places the Newton quadratic at a two-cycle. Compare with the true half step, the two-stage rule and linear interpolation under the identical commands. This is an existence example. It is not evidence on random controls or any fitted model.
