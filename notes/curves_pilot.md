# Fitting three unknown unit-speed laws under the same stretching distribution

16 December 2026 UTC. [Problem and theorem](curves.md) · [System generator](../curves/__init__.py) · [Models](../curves/models.py) · [Configuration](../configs/curves_pilot.json)

The earlier phase experiment specified both the coordinate assignment and a single harmonic. Here the command code is an arbitrary type label. It identifies neither the moving axis nor a simple frequency. Four symbols have an unobserved balanced assignment. Condition on the same hidden assignment across the three laws. Use a fresh system 61092 and both control radii from the [previous task](mixing_pilot.md). The Strong task at amplitude three implements the test law of the theorem. Mild at .75 is for fitting and transfer comparisons.

## Three choices of geometry

For each type choose a random orthonormal basis $a,b,c,d,e$ of five-dimensional space and uniform angle offset, independently of the unknown wiring. Write $x$ for the held angle plus that offset. Assign frequencies $h=2,3,5,7$ in a random permutation over types. Write $C_{a,b}(x)=a\cos x+b\sin x$. Each command moves the other angle by $u^\top V(x)$ for five supplied control values.

* **Circle** uses $C_{a,b}(x)$.
* **Ripple** uses $\sqrt{1-q^2}\,C_{a,b}(x)+q(h^{-1}C_{c,d}(hx)+\sqrt{1-h^{-2}}\,e)$ with an independent $q$ uniform in $[.55,.90]$ per type.
* **Loops** makes $h$ different small circles, sharing a point and tangent. For each of the $h$ consecutive arcs of length $2\pi/h$ draw a different unit vector $n$ uniformly in the span of the last three basis vectors. With $r=1/h$ and $D=ra+\sqrt{1-r^2}\,n$ set $V(x)=a+r[(\cos(hx)-1)D+\sin(hx)b]$. At each join the value and derivative are $a,b$. The derivative is Lipschitz with constant at most seven. This curve is generally not a finite trigonometric series.

On every law the norm and derivative norm are both one. On Ripple and Loops the largest curvature is at most seven. Under fresh random controls the laws have the same increment and tangent distributions, including the same distribution of the derivative on a path. These facts do not imply identical conditional functions or information about their coefficients.

## Inputs and fitted models

Use 32,768 independent four-command trajectories per system with one terminal scalar plus Gaussian noise of standard deviation .2. Share starts, queries, standard normal draws and noise across all six tasks. Initial coordinates are visible at the first token alone. Each token supplies a four-component indicator, five control values and duration. The terminal question gives a one-hot coordinate and an angle. All models use exactly the same scalar query projection. No true wiring, frequencies or basis vectors are provided.

* Compare **Raw**, **Plane** and **Series** in each of the two-block SwiGLU, Liquid, GRU and CfC hybrids. Raw predicts two sine and cosine pairs from the initial periodic features and control inputs. Plane and Series condition on type and duration and produce a velocity matrix per token as in [Live](impact_pilot.md). It multiplies the five controls and a constant plus sine and cosine of both **current predicted** angles. Plane uses frequency one only. Series uses every integer frequency through seven. Divide each pair of features by frequency for equal derivative scales. The final integration step adds duration times velocity. Supplying more frequencies increases the parameter count.
* **Full1**, **Full7** and **Static7** use four learned tables in place of the contextual velocity network, with the limit on frequency given by the suffix. Static7 always evaluates the features at the initial position. **Cross1** and **Cross7** exclude self-coupling by using only features of the opposite angle for each output. Both angles can still move. **Gate7** multiplies the two Cross7 outputs by twice a softmax of learned type-specific logits. The velocity table weights and these logits are initialized at zero and multiplied by four before use.
* **Local7** uses a one-hidden-layer SiLU network on type and duration in place of the context network for Series. **Neural** predicts both velocity coefficient vectors with a two-hidden-layer SiLU network from type and the first four periodic features at the current predicted angles. **Frozen** uses the same network at the start. All neural velocity heads initialize their final linear maps at zero.

## Measurements

Give every model 512 AdamW steps of batch size 64, width 32 and the previous optimizer settings. Use 512 fresh test paths in 256 pairs with common starts and questions, independent of training. Both short gates from the [paired experiment](impact_pilot.md#evaluation) apply. Score 2, 4, 8, **16**, 24 commands, one split into halves, all 16 split into halves, and 4 or 16 at the other strength. Evaluate longer paths in extended precision and check against double. Record every input, response, loss trace, prediction and failure. Keep all first attempts. No significance tests on this one system.

Independent checks covered norms and derivatives, including joins, exact short and long reconstruction via a fixed table on Circle and Ripple, coupled data and gradients. Timing at 61990 with random labels took about .28–2.09 s per model for training. Preflight the 126 configurations. Use two low-priority one-thread CPU workers up to ten minutes each and ten further minutes for checks and replay. Allow 1 GiB privately. No GPU or previous holdout.
