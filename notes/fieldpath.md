# Can an entire Transformer ignore extra samples on a straight segment?

16 December 2026 UTC · [First pilot](flux_pilot.md) · [Operator bank](flux_controls.md) · [Implementation](../fieldpath/__init__.py) · [Tests](../tests/test_fieldpath.py) · [Grid](../configs/flux_field.json)

The first magnetic experiment exposed a problem with a local solution to the dynamics. The [contact graft](flux_contact.md) could follow a moving limit exactly, yet inserting intermediate samples of the same straight input changed its predictions. Attention and learned limits were changing with tokenization. The controls that used a Transformer just once for initialization did preserve the prediction. Here we retain attention on the **whole causal stream**, including the known excitation up to each prediction. Can the model use state-dependent dynamics in its feedforward sublayers and preserve the forecast?

This second pilot uses **3C92 only**. We have already seen its development outcomes. In a follow-up CPU screen we compared 48 subsets of state, input and velocity features, each with four regularization levels, on the same first draw as the operator bank. One comparison motivated the signed feedback experiment below. With three powers of $B$, instantaneous and filtered velocity, a 32-tick leaking displacement state, a second copy of these columns multiplied by temperature and diagonal ridge penalty .0001, Fast training gave 3.662 A/m long-step RMSE for feedback +.85, 5.589 for zero and 7.646 for −.85. The first variant still missed 44.6% of return signs. These are exploratory results on a numerical model. All coefficients and predictions were retained. No response of the four reserved materials entered the design.

## Velocity and elapsed time in a feedforward sublayer

The general idea of a state driven by both motion and elapsed time has precedents in [differential models of hysteresis](https://dsbaero.engin.umich.edu/wp-content/uploads/sites/441/2019/06/HysteresisSemilinearDuhemTAC2005.pdf#page=3). [Farsang et al., 2026 preprint](https://arxiv.org/abs/2609.35441) give nonlinear Riccati state space models and the associative matrix representation. See also our [earlier rate interpolation](cadence_pilot.md). We use a particular coupling to measured increments, with an intervention on feedback that fixes both the equilibrium and its local rate.

In each coordinate let $p,s$ denote two learned token functions. Let $R$ range geometrically from .5 to 160 mT. With time measured in the original ticks, define
$$
 d=e^{\tanh p}\Delta B/R,\quad
 \ell=e^{\tanh s}\Delta t/32,\quad
 u=|d|+\ell,\quad m=d/u,\quad a=\rho m.
$$
When $u=0$ use $m=0$. During a straight input segment $d$ and $\ell$ scale together with duration. The velocity is fixed. At $q=0$ initialize the first historical sample. Evolve a coordinate over a segment with $r=u/\Delta t$ by
$$
 \dot q=r(m-q)\frac{1+a q}{1+a m}.
$$
On $[-1,1]$, both factors $1+a q$ and $1+a m$ are at least .15 for $|\rho|\le .85$. Solutions stay between their initial point and the target. The slope of the vector field at the target is $-r$ for all three choices of $\rho$. A state still pointing against the new target approaches it more slowly under positive feedback and more quickly under negative feedback. This sign changes the rate away from equilibrium.

The coordinate $(q-m)/(1+a q)$ decays exactly by $e=\exp(-u)$, by differentiation. Solving for the new $q$ gives
$$
 q'=\frac{(e+a m)q+(1-e)m}{1+e a m+(1-e)a q}.
$$
The denominator interpolates between $1+a m$ and $1+a q$. The map composes by a two-by-two matrix product up to an overall multiplier. We train the direct recurrence. Linear uses $\rho=0$. Positive and Opposed use $+.85$ and $-.85$. Frozen evaluates the initial effective rate once and uses ordinary exponential decay at that rate. Static removes $\ell$ and multiplies $d$ by $.5+\mathrm{sigmoid}(s)$. Its parameters can still depend on speed. Two further local logits scale the response by a product of sigmoids. Use the same contextual SiLU gate and output projection as in the earlier [interval experiment](interval_attention.md).

### An observable distinction under constant drive

Consider a **single coordinate**, initialized at zero with fixed nonzero $m$ and exposure $u>0$ repeated at each step. Allow an arbitrary nonconstant affine instrument reading $y_n$ of this one state. With $b=\rho m^2$,
$$
 q_n=m\frac{1-e^n}{1+b e^n}, \qquad
 \frac{y_{n+2}-y_{n+1}}{y_{n+1}-y_n}
 =e\frac{1+b e^n}{1+b e^{n+2}}.
$$
Here $e$ is the decay factor above. The ratio decreases strictly for positive $\rho$, stays fixed for zero, and increases strictly for negative $\rho$. Equivalently, writing $D_n=y_{n+1}-y_n$, the sign of $D_{n+1}^2-D_n D_{n+2}$ identifies the sign of feedback. A sum of arbitrary many decaying modes with nonnegative weights and a common output orientation cannot produce the positive sign. Its differences up to a global sign are a nonnegative exponential mixture, for which Cauchy–Schwarz gives $D_{n+1}^2\le D_n D_{n+2}$.

The time constant can be separated from this sign. Cancellation in the same expression gives
$$
 \frac{(y_2-y_0)(y_3-y_1)}{(y_1-y_0)(y_3-y_2)}
 =\frac{(1+e)^2}{e}.
$$
The right side decreases strictly from infinity to four on $(0,1)$, so the four exact observations identify $e$. This is a cross ratio of a fractional-linear image of a geometric sequence.

There is also a distinction from signed affine state models of finite dimension. For $b\ne0$ the residual $m-q_n$ is proportional to $e^n/(1+b e^n)$. Its $N$ by $N$ matrix of samples at $n=i+j$ has full rank for every $N$. Remove nonzero row and column factors. A null combination of the columns would make $\sum_j c_j/(1+b e^j x)$ vanish at $N$ distinct positive points $x=e^i$. Clearing denominators gives a polynomial of degree at most $N-1$. It must vanish identically, and evaluation at each distinct pole after clearing gives $c_j=0$. A fixed affine update of dimension $d$ with an affine sensor under one repeated input has rank at most $d+1$, by augmenting with a constant coordinate and factoring its matrix of powers. This argument concerns exact representation at arbitrary length. Approximation by finite sums can be extremely good. Neither argument applies directly to contextual mixtures, signed nonlinear readouts, noisy four-point differences, or the measured $H$ traces. In particular a prediction advantage alone cannot establish a physical feedback law.

## How all the layers preserve a subdivision

Local inputs on each future interval consist of anchor values, temperature, velocity, functions of velocity and flags. Historical tokens can also use measured changes and historical displacement. The history stays fixed. The position-dependent changes of the first three powers of $B/0.1$ enter the residual separately. The queries can see that residual, including the current $B$. Keys, values and state parameters use the local inputs. Thus future segments of constant velocity have identical keys, values and local parameters when subdivided.

Use four heads with [integrated exponential mass](interval_attention.md#an-interval-of-constant-input) at rates $1,.25,.0625,.015625$ per four ticks. The first historical token receives all earlier mass. For two pieces of durations $a,b$ and rate $\lambda$, the weights at their common terminal endpoint add to
$$
 e^{-\lambda b}(1-e^{-\lambda a}) + 1-e^{-\lambda b}=1-e^{-\lambda(a+b)}.
$$
Their identical key dot products at a shared query give the same numerator and denominator at that endpoint and all later ones. The state update above composes at fixed velocity, even though its rate changes with state. The output gate is evaluated only at the endpoint and never enters the next state. These statements hold at the first block's original endpoints, then at the second block's by induction. The carry can therefore occupy the last or both feedforward positions. SwiGLU, affine, exact two-stage lag and exact warped relaxation are controls with the same subdivision property. Frozen, index attention and contextual keys are deliberate exceptions. Earlier history determines any optional Ridge correction, so that preserves equality too. Equality is analytical for exact subdivisions. In data stored at float32, velocity differences can amplify roundoff. Score maximum and RMS changes on actual tensors. Inserting **measured** points can change the velocity, and therefore the forecast.

Subtract the final normalized feature at the anchor and use a common linear readout plus the same global slope as in the earlier pilot. Ridge additionally predicts the error of this prior by fitting changes of the features to eight observed residuals via the [existing ridge solver](../basisfit/__init__.py). Validation and future targets stay hidden. Blinding removes the eight prior field changes, keeping the anchor. The short-clock intervention changes exposure in both attention and the time-dependent state update while preserving velocity features and displacement.

## Development grid

Use [the previous split, training and evaluation windows](flux_pilot.md) exactly. All 32 models have the same parameter count at width 32. Train at .003 with 1,024 updates of batch 64 and 64 warmup steps on seeds 131167–131170 in both Dense and Fast. This is 256 fits. Inspect the full grid and all validation failures, trajectory and endpoint errors, sensitivity to insertion and decision errors separately. Preserve each fitted model, training trace, input, label, forecast, score, timing, meter sample and replay. Use only the available four RTX PRO 6000 boards on ML2, with a 75 minute limit plus 25 for verification. Stop on contention. Limit scratch to 25 GiB and compressed output to 15 GiB. Additional numerical work uses CPU with CUDA hidden.
