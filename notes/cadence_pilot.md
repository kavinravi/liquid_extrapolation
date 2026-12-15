# Learning with variable durations

14 December 2026 UTC. Design after the [single-cadence replication](exposure_replication.md). There a [change in the duration projection](duration_embedding.md) improved fourfold error on 575 of 576 trained models, including 383 of 384 in the planned contrasts. Freezing this projection preserves the function on every input of the sole training duration. With it fixed, exact cubic feedback beat matched diagonal relaxation on the two symmetric nonlinear laws and lost on the other two. This study removes that parameter ambiguity at training by varying duration independently of the drive.

## Architecture

Keep the width, inputs, ALiBi, two causal attention blocks, optimizer and observation task of the original study. Token models are unmodified. The hybrid models use the original last-block substitutions and time inputs. For fixed models train with only the last coordinate entering the input projection clamped to the old constant $h/s$. This gives the exact same number of parameters. The layer still has the physical duration. Unlike the single-cadence case, the change can now alter the training loss. The local models retain the previous [pointwise encoder and linear readout](interval_controls.md), without attention.

For the two new rules use the original coefficient network. Its three logits per channel give a center $m$ via tanh and two positive rates $a,b$ via $0.1+12\sigma(v-1.7)$. Initialize identically to diagonal, paired and cubic feedback in the same trunk. All updates start at zero, report the average over the current interval, and carry the endpoint.

**Hinge.** Let $e=z-m$ and $p$ be $e$ clipped to $[-k,k]$, with $k=.4$. Use $\dot e=-a p-b(e-p)$. The inner and outer slopes can vary in either order. Because magnitude decreases, a constant command crosses at most one boundary. Write $d=\mathrm{sgn}(e)k(a/b-1)$, $v=\min\{t,\log(1+b(|e|-k)_+/(ak))/b\}$, and $q=e+(e+d)(\exp(-bv)-1)$. At $t$ the error is $q\exp[-a(t-v)]$. Its area is
$$
 ev+(e+d)\left[(1-e^{-bv})/b-v\right]+q(1-e^{-a(t-v)})/a .
$$
The flow is contractive at rate at least $\min(a,b)$ since the continuous drift decreases at that rate on each piece. It preserves the cube. This is a special scalar case of piecewise-linear continuous networks. [Earlier work](https://arxiv.org/pdf/2602.15649) studies coupled recurrent systems and the general problem of finding switching times. Here we can compute the crossing directly and integrate an interval sensor with no internal time steps.

**Riccati.** Interpolate two endpoint rates. Write $s=(b-a)/2$, $r=a+s(1+m)$ and $A=(1-\exp(-rt))/r$. Use $\dot e=-(r+s e)e$. The rate is positive on the state interval. The exact endpoint error and integrated error are
$$
 e\exp(-rt)/(1+s e A),\qquad e A \log(1+s e A)/(s e A).
$$
Use the continuous value when a denominator vanishes. In the logarithm ratio use four nonconstant series terms for argument magnitude below .001. For the endpoint, $1+s e A$ interpolates between one and the initial rate divided by $r$, hence is positive. Translations to and from the center compose with this fractional linear map. The result permits a two-by-two matrix scan, as in the [RiccatiSSM preprint](https://arxiv.org/pdf/2609.35441). We train the direct recurrence. The positive endpoint parameterization, interval measurement and Transformer comparison are the controls used here. This is not a full reproduction of that architecture.

## Pilot

Use the [same four fields](../pulses/systems.py) as before, with independent draws. Training and ID holds are independently uniform from $3/32$ to $5/32$. All training examples are fresh 24-command trajectories. The primary test has 96 new commands at $1/32$, and the milder shift uses 48 at $1/16$. Test a 96-command extension on the training range, fourfold subdivision of each ID token, the ID drives held for $1/32$ or $1/4$, persistent sign controls with variable durations and the four order histories. Each plant receives the same inputs. No recent output is supplied. Use the closed-form reference for the first three fields and independent binary64 DOP853 integration per command with durations absorbed into the vector field for the asymmetric plant.

Two additional systems are reserved for the larger study. One has rate decreasing with error magnitude, $\dot x=.8(u-x)+1.5\tanh(4(u-x))$. The other follows this equation with a second compartment $\dot z=2(x-z)+6(x-z)^3$. Sense the interval average of $.6x$ or $.6(.4x+.6z)$ respectively. New evaluations on these two laws use the formulas just given. No tuning on their measured scores.

Run the [pilot](../configs/cadence_pilot.json) on one local CPU thread, 512 updates per fit and a one-hour bound. Check time subdivision, causality, parameter matching, agreement with independent integration and gradients. Log the pilot, replay every saved prediction and treat every pilot result as descriptive. Any ML2 study will use a separate protocol.
