# Remembering wasted service after a new calibration

17 December 2026 UTC · [Theory](buffer_bound.md) · [Inputs and measurements](../workload/data.py) · [Clocks](../workload/clock.py) · [Transformer](../workload/models.py) · [Schedule](../configs/buffer_pilot.json) · [Tests](../tests/test_workload.py)

## The capability

A store starts empty and has unit capacity. One port supplies work for a specified time or removes as much as it can. A short service pulse just before the first arrival can have consequences long after the total offered work and service balance. The task is to predict the remaining work after every event. The calibration for all four ports changes between examples. No true level is visible at test time.

We ask whether a single liquid coordinate inside a Transformer learns to preserve the consequence of that wasted service. The [sensitivity bound](buffer_bound.md) applies to a different mechanism, any number of independent input-driven exponential relaxations with bounded targets and no access to position. In addition to this comparison we train an ordinary clipped accumulator, more general recurrent cells and causal Transformers with access to the full history. A physical law that already solves the problem is an important comparison. All three systems are simulations.

## Episodes

Each of eight seeds, 166204–166211, defines a shared speed law $v(c)=\exp(a+bc+fc^2)$ with independent uniform parameters on $[-.1,.1]$, $[.38,.68]$ and $[-.18,.18]$. A header has one entry per port, in random order. It supplies that port's one-hot key and a setting $c$ uniform on $[-1,1]$. The four settings are independent. Each event contains a port key, a direction $x$ (1 to fill, 0 to drain) and a duration $t$. During training, draw 12 events per example with independent uniform keys and directions and durations uniform on $[.05,.4]$. Compute speed using the actual stored float32 setting. Integrate from the stored duration in float64 and round labels to float32.

Let $d=|x-h|$ be distance to the target and let $w=vt$ be the unsigned work.

* **Hard**, primary, has final distance $(d-w)_+$.
* **Soft** uses $\dot d=-v(1-e^{-d/\rho})$. The drop in speed when nearly empty or full smooths the hard constraint. Draw $\rho$ uniformly on $[.005,.02]$ once per seed.
* **Valve** uses $\dot d=-v d^{1-p}(1-e^{-(d/\rho)^p})$ with the same $\rho$ and $p$ uniform on $[.35,.72]$ once per seed. Even far from the endpoints, the speed depends on the level. Equal opposing pulses can now reduce a real difference in the backlog. This is a negative control for preserving the *same* early difference indefinitely. It also checks whether a learned rate can handle a different law.

For the last two systems, $u=(d/\rho)^p$ with $p=1$ on Soft. Integrating $\dot u=-pv(1-e^{-u})/\rho^p$ gives
$$
 u(t)=\log(1+(\exp u(0)-1)e^{-pw/\rho^p}).
$$
Tests compare the solver and the proposed flows to numerical integration of the differential equations.

Fit each architecture on each law and seed separately. Use the harness with 1,792 updates, 80 warmup steps, batches of 32, learning rate .003 and width 32. Use 57,344 independent training tables per fit. The four header targets and predictions are identically zero, so they only scale the training objective by a constant. Model and data seeds are paired. All 41 models and all 984 fits count, including failed gates. Use only the four designated ML2 boards. This pilot has no confirmatory significance threshold.

## Grafts and controls

The two causal attention blocks can always read the entire calibration. The first feedforward layer is SwiGLU. In the grafts each event can otherwise attend only to itself. Its embedding sees its key and no direction or duration. This deliberately enforces the same inferred speed in both directions. The normalized output of the second attention supplies the speed through a learned affine map and a smooth clipping of log speed to $(-2.5,2.5)$. The last feedforward layer receives direction and duration separately. It evolves a single scalar state from zero. A trained matrix projects that state back into the residual stream. An affine scalar head reads the sum. The projection starts at unit gain through the head. Thus the effect of a state perturbation can be measured exactly. A new event's calibration cannot depend on the preceding events.

**Flow** uses the [continuous liquid law](buffer_bound.md#one-bounded-liquid-coordinate) with $\rho=1/512$. Its instantaneous rate is $v/\max(d,\rho)$. **Variable** learns an exponent $p$ in $v/\max(d,\rho)^p$, initialized at .65 and restricted to $[.15,1.4]$. Integrate by decreasing $d^p$ linearly at speed $pv$ to the edge, then decaying exponentially inside. **Soft** and **Smooth** implement the last two data laws, respectively, learning the contact width between .0005 and .0805. Smooth also learns $p$ as above. These two models have an explicit advantage when the physical prior matches. Variable uses a different contact law on both.

**Frozen** and **Entry** freeze the respective Flow and Variable rates at the beginning of each event. Frozen4 and Frozen16 train and test with the rate evaluated again on four or sixteen equal subintervals. **Input** uses rate $2v$ throughout. **Blind** supplies the mean training duration to Flow. **Clip** applies the exact hard storage rule with learned speed. Within the scalar residual comparisons Flow, Frozen, Input, Clip and Blind have identical trainable shapes and initial weights. Wide uses eight channels for Flow, Variable, Frozen and Input. Read uses a physical readout of the state, removing the output projection, residual and head.

Five controls use the same masked Transformer and 32 states with an additional input projection of context, sign and log time. Evaluate a GRU, timed GRU, CfC, independent relaxation and full feedback relaxation. Rescale each hidden coordinate from $[-1,1]$ to $[0,1]$ before the final projection. Separately use eight full-history Transformers with ALiBi on events, both sign and log time in the embedding and a choice of ordinary or recurrent final sublayer. Recurrence always starts after the header. Four Direct models replace attention with exact key matching, a learned dense network for speed and a physical readout. Flat supplies all four settings in key order and the event key to the dense network. None removes the calibration.

The learned lookup, shared speed across directions and known endpoints are strong priors. Success cannot by itself establish the necessity of attention or superiority to a known physical computation.

## Reporting

Use case seed 166004 and 64 ordinary evaluation examples. Report ordinary RMSE, the effect of substituting another header, RMSE on the ordinary pulses with eight times longer commands, prediction change after subdividing each pulse into four, RMSE on fresh 96-command histories and on fresh settings with absolute values in $[1.2,1.5]$. Qualify at ordinary RMSE strictly below half that of always predicting zero. Seeds vary the device parameters, training data and initialization. Test cases are paired designs.

For the order panels, take the queried port and header from the first ordinary command. For depth zero, use the 64 amounts equally spaced from .32 to .46. Send a positive pulse and an equal service pulse, in either order, then $n$ repeats of the arrival-first pair. All occurrences of an event have the same inputs and use the same key. For depth three use the [recursive construction](buffer_bound.md#hiding-the-order-to-any-fixed-power-of-length) with amounts .25 and .03125. Convert amounts to durations with the corresponding true speed and recompute the physical targets from stored data. No target amount or speed is supplied. The terminal context is common.

| Panel | Depth | Tail $n$ | Commands | Perturbation $\delta$ |
|---|---:|---:|---:|---:|
| Short | 0 | 7 | 16 | .002 |
| Order, primary | 0 | 31 | 64 | .0001 |
| Far | 0 | 127 | 256 | .00001 |
| Deep | 3 | 31 | 148 | .000001 |

For each branch with normalized state and a final affine readout, apply a **single** readout perturbation of size up to $\delta$ per coordinate in the two extremal directions. Report clean terminal RMSE and terminal RMSE after taking the worse absolute error for each example. Perturbations are never embedded or fed to the memory. Full-history controls are scored cleanly only. The harness also keeps whole-trajectory RMSE on Order across all three copies. The designated measure of memory is the **robust terminal RMSE** on Hard Order.

For each pair $i$ let $g_i$ be half its true terminal gap. Since $2\delta$ exceeds the sharp state separation, both words can have the same noisy observation in *any* independent bounded input-driven bank in the theorem. If a decoder answers $y$ at that point, the average squared error on the two words is at least $g_i^2$. This holds separately for each calibration even if the bank depends on that header. Thus $\sqrt{\mathrm{mean}_i g_i^2}$ is a floor on robust terminal RMSE. The maximum absolute error is at least $\max_i g_i$. These bounds are for real arithmetic. An empirical crossing requires ordinary qualification and a margin above .00001 against the RMSE floor. Also report the fraction of pairs for which both worst absolute errors are below $g_i-.00001$, and the predicted gap error. Count only normalized models with the masked context or direct lookup. The theorem does not constrain general feedback or full-history attention.

Compare Graft Flow with Frozen, Input, Blind, Clip, Frozen4, Frozen16, Variable, the full and local recurrent controls and Direct Flow. Show whether the physical readout and eight-state results agree. On Soft and Valve use the same comparisons and include the learned shape controls. A success on Hard with failure on Valve would be evidence about one class of response. A better or equally good result from Direct or Clip limits what can be inferred about attention and rate dependence. No claim about measured queues follows from this pilot.
