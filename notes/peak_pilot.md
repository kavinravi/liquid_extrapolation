# Can a trained Transformer keep a mechanical adjustment through hundreds of smaller motions?

17 December 2026 UTC · [Error bounds](peak_bound.md) · [Inputs](../latching/data.py) · [Models](../latching/cells.py) · [Training plan](../configs/peak_pilot.json) · [Checks](../tests/test_latching.py)

Test a concrete capability suggested by the bounds. A moving interval pushes a scalar position up or down. A brief command can move the position only partway. Smaller movements inside the clearance leave it there. The model has to recover the driving signal, follow short transients and preserve the right level after a long reversal. These are two simulated systems. The task is motivated by play in a mechanism. No data from an actual mechanism enter the experiment.

## What the predictor observes

The command $x\in[-1,1]$ and a nuisance reading $u\in[-1,1]$ are mixed by a planar rotation, drawn anew for each seed with angle uniform on $[-.85,.85]$ radians. Each step supplies the two mixed voltages, a speed setting $m\in\{0,1\}$ and duration $t$. The model is never given $x$, the rotation angle, a position observation, a future command or a mechanical parameter.

Start $y=0$ and use the interval $[x,x+1]$. The generator applies the inverse rotation to the **stored float32 input** before integrating in double precision. Inside the interval the position is stationary. Outside, the distance $e$ to the nearer edge decreases as follows.

* **Slide** has $\dot e=-k e$.
* **Drag** has $\dot e=-k e(1+\beta \sqrt e)$. The solution is $e(t)=e(0)D^2/(1+\beta\sqrt{e(0)}(1-D))^2$, $D=e^{-kt/2}$.

Use $k=k_0+k_1m$ with independent uniform draws on [1.1, 1.55] and [.4, .8], and $\beta$ uniform on [.55, 1.75]. The same draws apply to both systems, and all models see the same examples for a system and seed. The model learns the mixing and motion separately for each draw.

Train on length 12 with independent uniform commands and nuisance inputs, setting both to zero jointly with probability .18. Durations are independent uniform on [.3,1] and modes are uniform. Regress position after every event with squared error. Use width 32, 1,536 updates of batch size 32, learning rate .003 and 80 steps of warmup. Eight seeds 160050–160057, case seed 160004. No test-time refitting. Keep results for all 912 fits on the four ML2 GPUs. No hyperparameter winner selection within the pilot.

## What changes

Use 96 ordinary examples, copies with every duration doubled and multiplied by 16, and 96 fresh histories of length 48 with ordinary durations. These ordinary and shifted trajectory comparisons complement the long memory test. Qualify on the ordinary trajectory if RMSE is strictly below half the zero predictor's RMSE.

The [finite construction](peak_bound.md#finite-indistinguishability-with-bounded-sensitivity) uses pairs of long histories with a common suffix. For $m_*=d+1$ take levels $x_j=j/m_*$. For each positive index $j$ present the adjacent levels $x_j$ and $x_{j-1}$ on different runs. Give each lower level $x_{j-1},\dots,x_0$ in descending order for $R$ holds each, padding with zeros to make a suffix of $m_* R$ holds. Prepend one neutral command before the pair. For a reversed experiment initialize with a unit command instead, then negate the subsequent commands. The ideal terminal levels are the two initial levels in the rising case and their complements in the falling case. A model that remembers only positive peaks cannot solve both.

Use the nuisance $.7\sin(5x)$ and speed setting $1_{\{|x|>.6\}}$ at each level. Hence every occurrence of each command has identical features. Duration is 16 throughout these pairs. Require every true terminal reading to be within .000002 of its ideal value. The two panels are fixed before training.

| Panel | Independent channels in lower bound | Pairs including reversals | Events per history | Repetitions $R$ | Perturbation per channel | Lower bound |
|---|---:|---:|---:|---:|---:|---:|
| Four | 4 | 10 | 217 | 43 | 1/32 | .1 |
| Eight, primary | 8 | 18 | 992 | 110 | 1/64 | 1/18 |

The readout uncertainty applies once, after the final state update, independently in either direction to every normalized coordinate. In the affected branches the prediction is affine in the state for fixed local context, with coefficient vector $w$. The two extremal predictions are obtained by reading $z\pm\epsilon\,\mathrm{sign}(w)$. Do not clip after this perturbation. The harness carries the requested signed radius in a separate query lane. It is zero in training. It is excluded from all attention, rate and memory calculations. The decoder receives it only to make the prescribed final measurement. Archive clean, upper and lower forecasts in successive groups. The tests enumerate all 16 sign patterns for several four-coordinate branches.

Report **the largest absolute error against the ideal terminal levels**, over all endpoints and both signs. The certified comparison requires the ordinary qualification and a result more than .00001 below the specified bound on the same draw. Count crossings across all eight seeds. This is evidence on the specified finite family, subject to numerical verification on learned weights. It does not guarantee accuracy on every possible waveform. Report separately the clean error, worst rising and falling errors, the largest readout sensitivity in the panel and the minimum separation between neighboring predictions.

## Feedforward replacements

The main Transformer uses the existing causal trunk with four heads and two residual blocks. Its first feedforward sublayer is SwiGLU. Both attentions use ALiBi and see the current and two preceding tokens. Each token embeds the two sensor values, mode and bounded duration feature $1-e^{-t}$. The ordinary path at the terminal readout therefore sees at most five inputs, which coincide across both histories in every pair. A linear head reads the final residual. No hidden position passes from the recurrent branch to a later token's attention.

Replace the **last feedforward sublayer** with a bank of 1, 4 or 8 channels. The motion coefficients see only the current two mixed readings and setting. A positive gate $.2+1.6\,\sigma(G\,\mathrm{context}+b)$ modulates the state, followed by a learned projection back to width 32. The context is the normalized residual after the second attention. This gives self-attention a contextual role in the readout while preventing access to earlier tokens through the coefficients. Direct models remove the Transformer and use the same state and a linear readout.

For the scalar updates, learn a direction in the two voltages for every coordinate, initialized at evenly spaced directions starting along the first sensor. Learn a radius $r\in(.08,.92)$ and speed $\nu>.2$ from affine maps of the current readings and setting. The center $c$ is one half plus the projected voltage, restricted to $[-r,1+r]$. Each coordinate begins at zero.

* **Adaptive** uses $[a|c-z|-\nu]_+(c-z)$ as the derivative, with $a=\nu/r$. Its instantaneous rate depends on the hidden state. **Timeblind** substitutes unit time in this branch, leaving duration in the contextual stream.
* **Free** generalizes the excess-distance equation to $\dot e=-\nu e(1+\eta e)$ with learned positive curvature. Its closed form is $e(t)=e(0)e^{-\nu t}/(1+\eta e(0)(1-e^{-\nu t}))$. Adaptive corresponds to $\eta=1/r$, and **Viscous** uses zero curvature. Viscous matches the Slide response family, assuming it learns the right sensor direction. No candidate uses the Drag square-root law. **Instant** clips immediately.
* **Frozen** holds Adaptive's initial rate throughout and clips the resulting state to [0,1]. **Positive** removes stopping by changing the offset to $\nu+.01$ and clipping the target to [0,1].
* **Input** uses the distance of the center from .5 instead of its distance from the state. **Affine** uses a strictly positive input-only rate. Both relax towards the clipped center. **Threshold** implements the competing write mechanism with a common learned voltage direction, initially uniform thresholds and learned upward and downward speeds. These three are independent input-only controls under the theorem. The equal-width mechanism comparisons use shared initial tensors where the parameterization permits it.
* **Power** and **Liquid** use the same number of recurrent coordinates with full coupling. The first is a timed GRU. The second reads the whole prior vector to emit a rate and target for each coordinate. Both map the recurrent state from [−1,1] into [0,1] before reading. Train additional eight-value versions with four equal internal updates per command. The readout perturbation is in these normalized coordinates.

The bound applies to an independent input-only bank with at most $d$ coordinates on the corresponding panel. The coupled cells, state-dependent laws and Instant are alternatives that can cross. Direct models evaluate the contribution of the surrounding Transformer. Also report ordinary full-context architectures, full-width local controls and Adaptive with global attention. Ordinary networks lack the designated bounded readout and the global branch has an additional history path. Use their **clean** errors as context. Neither the certificate nor the comparator restriction applies to them.

The structure and the domain are related by design. A successful state-dependent solution could also be described using a moving target. Compare against the simple physical clipping operation. Even a clean crossing does not by itself credit a liquid rate. To argue that within-hold feedback matters, check Frozen and the cheaper static or input-only alternatives. To argue that attention contributes, also check Direct. These development seeds can guide a new comparison, without an inferential claim from the pilot.
