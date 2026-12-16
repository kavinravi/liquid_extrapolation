# Learning an interaction with unknown sensor scales at test time

15 December 2026 UTC. The [rank bound](ranks.md) for an ideal interaction and its [simulation](rank_test.md) motivate a test with learned scores. The [trigonometric study](harmonic_replication.md) left only 12 of 16 Cosine fits qualified on Poly. The polynomial choice below is informed by that failure. Treat Poly as development data. This pilot uses one fresh training and evaluation seed for each law. Three laws are new to these model comparisons.

## Four sensors

Use the keys, gain values, real sign process, conditional density, 16-step training sequences and evaluation grids of [the preceding study](harmonic_replication.md). All four laws use the uniform square as reference. The standardized score $\psi(u,v)$ determines the half log likelihood ratio $g_j\sqrt h\,\psi(u,v)$.

* Poly retains $7P_3(u)P_3(v)$, where $P_i$ is the ordinary Legendre polynomial.
* Twist uses $c\sin(2\pi uv)$ with $c^{-2}=(1-\operatorname{Si}(4\pi)/(4\pi))/2$. This follows by integrating the squared sine over both coordinates.
* Even uses $\sqrt6\cos(\pi u)\,v$. It violates oddness in $u$ but preserves both marginal laws, since $\cos(\pi U)$ is symmetric about zero for $U$ uniform on the interval.
* Single uses $\sqrt3\,v$. Only the second marginal carries information. This is an adverse control for an architecture that requires interactions.

All three new scores are odd in $v$. Draw $u$ and $|v|$ independently with the reference laws, then choose the sign of $v$ by the likelihood ratio. As before the model sees the key, two readings and duration. Train on the physical signs with squared loss at every position. The training readings have the canonical scales. The model does not see the score, latent parameters, rank coordinates or transformations during training.

## Architecture

Let $B_d(x)$ contain $\sqrt{2j+1}P_j(x)$ for $j=1,\ldots,d$. Use the score $B_d(u)^\top W B_d(v)$ with independent normal coefficients of standard deviation $.25/d$. This makes the initial expected second moment $.25^2$ for every degree. No coefficient or basis element receives a label identifying which term carries signal. Every such function has mean zero conditional on either channel under the independent reference law. Full adds separate coefficients for $B_d(u)$ and $B_d(v)$, initialized at zero, so it begins with exactly the same output and can learn main effects. Under Single the interaction alone has **zero** leading alignment even though its terms need not vanish on any individual reading.

Use 12 [arms](../configs/interaction_pilot.json). Compare the learned scalar Feedback tables with degrees 3, 8 and 16, Full at 8, Linear at 8 and the original Cosine table. Include early SwiGLU and early Feedback. Use identical degree-eight initial score coefficients for the late Transformer variants with Feedback, Linear, GRU and liquid relaxation. Feed the score in the same place as in [the measurement experiment](feature_pilot.md#architecture-intervention). No other features change.

The late Feedback implementation uses log odds. A positive rate $r$ and step $h$ give a log ratio $t=\log\tanh(rh/2)$ of switching to staying. With half log odds $z$, the prior is
$$
 \tfrac12\{\log(\exp z+\exp(t-z))-\log(\exp(-z)+\exp(t+z))\}.
$$
Use log-sum-exp and add the evidence. For $rh<10^{-6}$ use $\log(rh/2)$ and for rate logits below $-20$ approximate the log softplus by its input. This avoids dividing by a pair of masses which may both round to zero. Test the forward and gradient against ordinary Feedback away from saturation and check a case where the previous implementation fails. This is a prospective numerical change. Keep the four previous failures as recorded. The scalar table continues to use the original implementation.

## Deployment tests

For Mild and Weak use the same fitted model and readings. A terminal query can rank all readings available through its current time. Ignore intermediate predictions for this intervention. Apply the [two independent sensor transforms](rank_test.md) to the ideal readings before rounding. Use four equal segments, with one and 16 as further conditions for Weak. Draw independent channel shifts from NumPy default_rng([29873, seed, index in the law list in the code, Weak indicator]) in batch, time, coordinate order. Use the two shifts at the beginning of each segment. Compare direct use of these changed scales with joint use of both channels' within-segment rank midpoints. At four segments also compare pooled and frozen-at-arrival ranks. The model always gets the same weights, keys, durations and number of readings. Recompute the unaltered prediction with the same CPU device as the interventions. Save every terminal prediction, target, history, shift and transformed input. Verify exact equality of the ranks with and without the monotone changes. Check unshifted predictions against ordinary device results. Use no transformed cases when fitting or choosing a checkpoint.

Inspect qualification on ID, terminal posterior RMSE on Weak, alignment under the reference distribution, and the effect of unknown scales at four segments. Use seed 29783 for development, 768 optimizer steps with the standard width and batch size 32. Use one low-priority CPU worker with GPUs hidden for at most ten minutes for fits and 18 further minutes for replay and analysis. Allow 2 GiB for private data.
