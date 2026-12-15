# A bounded extrapolation problem where contraction is the wrong bias

14 December 2026 UTC. Development pilot after the [common-metric comparison](contractive.md). Stable modes can give an unstable switched system. This basic fact has a long history, including [Liberzon and Morse](https://www.eng.yale.edu/controls/1999/basic.pdf). [Miller and Hardt](https://arxiv.org/abs/1805.10369) analyze the memory consequences of contractive recurrences. [Hahn](https://www.mhahn.info/files/transformers-proof.pdf) and [Castin et al.](https://arxiv.org/abs/2312.14820) give useful context for attention sensitivity. This experiment isolates sensitivity to a shrinking pulse on a switching schedule with a **bounded visible target**, including in a system with strong nonlinear saturation.

## Data

Each new seed selects $D$ in [0.50, 0.65], $G$ in [1.25, 1.50] and, for the nonlinear task, $\eta$ in [0.35, 1]. The linear task takes $\eta=0$. Starting at $q=v=0$ take the following update at every command, displaying only $q'$ and receiving no response measurements as input.
$$
s_m=(G/D)^{m-1/2},\quad \rho=\sqrt{D/(1+\eta(s_mq^2+v^2/s_m))},\qquad
(q',v')=(u+\rho v/s_m,-\rho s_m q).
$$

A command specifies a mode $m$, a pulse $u$ applied **after** a quarter turn, and an invariant duration. Different choices of mode use different metrics. In the coordinates $(\sqrt{s_m}q,v/\sqrt{s_m})$ the autonomous part is a clockwise rotation with radial decay. Write $a=-\log(D)/2$ and $b=\eta a/(1-D)$. The scalar radial equation $\dot r=-ar-br^3$ and angular velocity $-\pi/2$ give this update over one unit. This is a continuous motion followed by a discrete input. The [test](../tests/test_resonance.py) compares it to ODE integration. At fixed mode the zero-input map is a contraction by at most $\sqrt D$ in its own metric. The radial derivative is $\sqrt D(1+\eta r^2)^{-3/2}$, no greater than the tangential gain. In the nonlinear task the norm after an autonomous step is bounded by $\sqrt{D/\eta}$ in that metric, uniformly over previous states. This also bounds all trajectories under bounded pulses because there are just two metrics.

For training and ID, use 24 independent commands. Each mode is fair, with pulse zero with probability 0.35 and otherwise uniform in [−0.6, 0.6]. Include a 97-command random control. The pulse challenge starts with one input $q_0=\pm H G^{-n}$ from rest in mode 0, followed by $n$ cycles of modes 1 then 0 with **no** further inputs. $H$ is uniform on [0.20, 0.55] and signs use paired copies. Use $n=1,4,8,12,16,24,32,48$. The 32-cycle terminal RMSE is primary. Reverse both mode labels with the same pulses for cycles 16, 32 and 48. Preserve full trajectories. Model inputs never contain $D,G,\eta,H$, a cycle count, a measured target, or a future event. They can contain implicit information about the schedule through a shrinking pulse. Reversal and the random tests check for reliance on such a cue.

## Why two input signs matter

At cycle boundaries the second coordinate is zero. Substitution gives
$$
q_{j+1}=-\frac{G q_j}{\sqrt{1+K q_j^2}},\qquad K=\eta \sqrt{G/D}(1+G).
$$
The linear case multiplies position by $-G$. In general, writing a recurrence for $1/q_j^2$ yields
$$
q_n=\frac{(\pm)(-1)^n H}{\sqrt{1+K H^2(1-G^{-2n})/(G^2-1)}}.
$$
All position labels are bounded by $H$. The two terminal targets have a separation bounded away from zero even though the two initial inputs converge. Reversing the modes gives a gain no larger than $D^2/G$ per cycle. The input signals have the same lengths and the same amplitude. Every challenge lies within the pointwise training support. At large $n$ the narrow scale of the signed pulse, its long zero suffix and the schedule all make the joint distribution unusual.

Suppose a model has a terminal response to the first pulse that is $L_n$-Lipschitz along these two inputs. Put $M_n=|q_n|$. The triangle inequality and the mean squared error of the pair give
$$
\mathrm{RMSE}_{\pm}\ \ge\ (M_n-L_n H G^{-n})_+ .
$$
For any fixed system, reducing this error to a fixed small fraction of $M_n$ requires $L_n$ of order at least $G^n$. Uniform stability and even polynomial sensitivity are insufficient. No large target or exploding hidden state is necessary in the data. There is no lower bound here for an unrestricted neural model that does learn to amplify the sign. A discontinuous decision rule is also outside the premise. These statements hold in exact real arithmetic. The finite tests start from the actual rounded float32 command and use float64 integration for labels. They verify the above expression before training.

### Implications for the hybrid

A pointwise encoder with a common nonexpansive transition and a Lipschitz readout has a bounded $L_n$. A causal attention context can change later transitions when the pulse changes. For the specific fixed-depth encoder used here that dependence also has a simple bound. Work in the maximum of the per-token Euclidean norms. Bounded inputs, fixed trained parameters, a positive epsilon in layer normalization, and bounded depth give uniform bounds on all values, queries and keys, since attention takes convex combinations. The bilinear score change is bounded by a constant times the largest token change. Masks and relative biases are identical on the two paths, including which steps are event starts. On any allowed row the softmax derivative maps a perturbation $w$ to $p_i(w_i-\sum_jp_j w_j)$, with 1-norm at most $2\|w\|_\infty$. This bound is independent of row length. The weighted value change is therefore bounded uniformly in length. Residual sums, bounded-domain smooth nonlinearities and fixed linear maps preserve such bounds. A token Transformer of this type has a bounded $L_n$.

For an exact [contractive cell](contractive.md), the state stays in a compact ball under bounded contexts. The contraction factor for a nominal unit step is at most $\exp(-0.01)$ and the image of zero is uniformly bounded. The transition is Lipschitz in context on that ball. The distance between the two executions thus satisfies $\Delta_{i+1}\le c\Delta_i+C H G^{-n}$ with $c<1$. Even the looser bound $c=1$ in this recurrence gives $O(n H G^{-n})$. This also explains the difficulty for a positive-rate input-only relaxation with bounded proposals. State-dependent gates can have large derivatives. Bounding activations alone is insufficient to apply this argument to GRU or full feedback.

## Pilot

Compare [the listed models](../configs/resonance_pilot.json), including attention and pointwise cells, the contractive model, learned nonorthogonal coordinates, unconstrained two-state matrices with or without learned quadratic damping, and structured oscillators. The latter differ in allowing metric changes and nonlinear damping. Their hypothesis class is deliberately informed. All fits share the same 384-update training budget. Use the [training-only reference](../scripts/pulse_reference.py) to check what is possible using just three labels. Distinguish numerical blow-up, inadequate ID performance, loss of sign sensitivity and excessive gain. Do not treat the balanced signs, intermediate time points or pulse amplitudes as independent training seeds. One seed is exploratory.
