# Learning a sensor and its clock together

15 December 2026 UTC. Development follow-up to the [joint prediction bound](learning_changes.md) and [replication of interaction learning](interaction_replication.md). Start from **sign labels only**. Ask whether the observation, the time exponent and the state feedback can be learned together from short records. Keep calibration canonical in this pilot.

## Six laws

Use $G=1.5,\ h_0=1/16$, with half the records at $h_0$ and half at $2h_0$ in random order for training, ID and Long. Use 16 readings for training and ID, and 128 for Long. Use the other grids from [the sign experiment](evidence_pilot.md), in particular 64 equally spaced readings over one time unit for Mild and 256 for Weak. Draw a fair initial sign. At each subsequent reading use flip probability $(1-\exp(-\kappa h))/2$. At each time draw $U,V$ independently uniform on $[-1,1]$ and sample $S=+1$ with probability
$$
 \tfrac12(1+\theta\tanh(G\sqrt{h_0}(h/h_0)^p\psi(U,V))).
$$
Oddness in $V$ makes this equivalent to drawing a fair independent polarity $S$ and then sampling from the tilted density. Use the three powers $.425,.5,.575$ on each of two new standardized scores.

* Curve has $\psi=2\sin(\pi V)\cos(\pi(U+V^2/2))$ and $\kappa=.65$. Each channel alone is uninformative. The polynomial basis below can only approximate this response.
* Mix has $\psi=V+\sqrt5 P_2(U)V-\sqrt7 U P_3(V)$ and $\kappa=3.25$. The second marginal is informative. This score is exactly representable. Changing the sensor also changes the switching rate, so compare architectures within each system.

Input is $(S,\log(h/h_0),\sqrt h,S\sqrt h,U,V,h)$ in binary32. Supply none of the unknown parameters, the fitted response, the sign or the posterior as an input. Compute posterior evaluation targets in binary64 from the rounded coordinates and durations, then round once. Treat this as an approximation for the unrounded experiment. Check against exact enumeration on short records. Retain the unrounded draws, latent signs and every split.

## Architecture

Use [16 arms](../configs/signed_pilot.json). Early SwiGLU, GRU, liquid relaxation and Feedback process all seven inputs. All other models use the **same** initial 36-parameter measurement $\phi=\sum w_{ij}B_i(U)B_j(V)$, with $B_i=\sqrt{2i+1}P_i$, $i=0,\ldots,8$ and $j=1,3,5,7$. Use effective coefficients twice their stored values, initialized independently with effective standard deviation $.25/6$. This encodes one parity and allows the second main effect. No coefficient is labeled. Use
$$
 \Delta=S\phi\sqrt{h_0}(h/h_0)^{\widehat p},
 \qquad \widehat p=.5+.25\tanh(4t),\quad t_0=0.
$$
Compare learned scaling with fixing $\widehat p=.5$.

* Six late Transformer arms retain the first four inputs and the duration in the same attention trunk. Supply $S\phi,\Delta$ at the final sublayer using [late placement](innovation_pilot.md) and [stable log odds](interaction_pilot.md). Compare Feedback with Linear, Disk, liquid relaxation, GRU and Feedback with fixed scaling. These arms also have access to duration through the trunk.
* Six scalar models have no attention. With $r=.05+\operatorname{softplus}(8b)$ initialized at $b=0$ set
$$
 z_i=\Delta_i+c^{-1}\operatorname{atanh}(\exp(-r h_i)\tanh(c z_{i-1})),\quad z_0=0,\qquad y_i=\tanh z_i .
$$
Use $c=0$ (the continuous limit, linear memory), $.5$, $1$ (the true update), $2$ and learned $c=\exp(\log(4)\tanh(4d))$ initialized at $.5$. Include fixed scaling at $c=1$. Accumulate in stable log odds with a final rescaling. Only the scalar arms with $c=1$ and matching clock and measurement can implement the given filter directly in these coordinates. Incorrect curvature may trade off against learning a different rate, score or power.

## Checks and costs

Use seed 32959 for screening, a common bank within each task, width 32 where applicable, and 768 optimizer steps on batches of 32 with all 16 sign labels per history. Retain every loss, gradient norm, weight set, prediction, model size and cost as in the harness. Require preflight checks and same-device replay. Report ID qualification, terminal posterior RMSE and sign loss on each split. Inspect the fitted exponent and, for scalar models, transition rate, strength and observation error against $G\psi$ by quadrature. Keep the broad baselines even when they fail ID. This pilot supplies no data for inference. Use a single low-priority CPU thread with GPUs disabled, at most 18 minutes for fits and 12 more for analysis, and 3 GiB for private data.
