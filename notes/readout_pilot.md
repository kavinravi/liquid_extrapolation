# One unknown reading after a long command

Development pilot, 15 December 2026. [Configuration](../configs/readout_pilot.json) · [Simulator](../readouts/__init__.py) · [Models](../readouts/models.py)

The training label is a single real number measured **after** a motion. The start is known. Each record has a new start, no example measures the unperturbed start, and neither the motion nor the reading function is given. Train only on a single command A or B held for a time in $[1,2]$. Can a model predict that same scalar if the command switches? The [earlier rotation experiment](turn_pilot.md) gave a reading at every step and used a known coordinate. Here even the sensor is shared and unknown.

## Ten systems

Start uniformly on the unit square with opposite edges identified. A moves at constant speed $d_{Ax}$ along the first coordinate and speed $d_{Ay}+q_A(x)$ in the second. B moves at constant $d_{By}$ along the second and speed $d_{Bx}+q_B(y)$ in the first. Write $C_\phi(u)=\cos(2\pi(u-\phi))$ and take
$$
 q_a(u)=m_a C_{\phi_{a1}}(u)+b C_{\phi_{a2}}(2u),
 \quad g(x,y)=C_{\psi_1}(x)+\rho C_{\psi_2}(y)+c C_{\psi_3}(x+y).
$$
Draw four speeds in row order from $[.38,.48],[.9,1.1],[.77,.97],[.31,.41]$, amplitudes from $[.30,.42],[.32,.44]$, and seven phases in the displayed order by row on $[0,1]$. Use independent uniforms with NumPy default_rng([51001,seed]). Default $\rho=.8$ and $b=c=0$. Reuse those values across all ten systems.

* Cross uses these defaults. Slow scales both speeds and amplitudes by one quarter. Linear removes both shears. Ripple has $b=.14,c=.35$.
* Full, Weak and Blind remove only $q_A$ and set $\rho$ to .8, .06 and 0, respectively. For each use positive (p) and negated (m) $d_{Ay}$. Only this sign changes.

Blind p and m have exactly the same training responses. B alone never uses the signed speed. A alone affects the unobserved coordinate and the visible coordinate changes at a constant speed independent of the sign. After A then B, however, $q_B$ reads the difference. Among estimators using just these examples the average squared error across the two worlds is at least a quarter of the mean squared difference of the test responses. Evaluate this lower bound separately from architecture performance. The starts, case draws and model initializations are all paired. There are no independent replications within this pilot.

## Inputs and outcomes

Use four equal tokens to encode the training duration. Each token gives a command bit and a step length. The two starting coordinates appear on token one only. The last-token mask multiplies the output and is excluded from prediction features. The evaluator's final-only adapter records zeros at the remaining positions. Thus the training loss is final MSE divided by four, and the recorded token and generic label counters include the three zeros. There are 32,768 scalar measurements in 131,072 training tokens. The generator evolves binary32-rounded inputs in binary64, using the exact average of each mode along the constant-speed coordinate. Mode $k$ uses its midpoint value times $\operatorname{sinc}(k d t)$ with normalized sinc. Only the final sensor value is cast back to binary32.

Use the ten case streams in the following order with zero-based index and NumPy default_rng([51007,seed,index]). First draw starts and a permuted balanced assignment of the first command. For random orders replace this assignment by an independent uniform arrangement of two A and two B per block. All stated intervals use uniform draws.

1. Train and ID each repeat one command for four steps using a single step length in $[.25,.5]$ per record.
2. **Switch** is the primary endpoint. Reuse ID and switch the final two tokens to the opposite command. Only the command values change. Keep equal weight on both starting commands.
3. Short repeats one command with a single step length in $[1/32,3/16]$.
4. Mixed uses random order with independent lengths in $[.25,.5]$.
5. Early uses random order with independent lengths in $[1/32,3/16]$.
6. Long repeats one command eight times with one length in $[.25,.5]$.
7. Compose concatenates two ID schedules with independent durations and opposite commands.
8. Chain concatenates six random Mixed blocks without restarting.
9. Fine reuses Mixed and divides every interval into four equal pieces.

Switch and Fine use the indicated source streams instead of drawing new starts. Report final scalar RMSE, zero-predictor RMSE and peak absolute error for each split, plus the RMSE between predictions on Fine and Mixed. The fixed ID criterion is less than half the zero-predictor RMSE. Keep every outcome regardless of qualification.

## Models

The twelve Transformers have identical width-32 trunks with two attention blocks, ALiBi and the first SwiGLU sublayer. Encode the initial coordinates and their sine and cosine at one cycle, one-hot command, step length and sine and cosine at four cycles per unit time. All initial features are zero after the first token. The common wrapper scales the duration by .24 for CfC and passes the original physical time to the other time-aware cells. Compare SwiGLU, GRU, liquid feedback relaxation, CfC, affine relaxation, gated delta and planar spiral against five shear variants. Also fit a standalone width-80 GRU.

In each of 16 pairs use unit vector $n=(\cos\theta,\sin\theta)$ and $m=(-\sin\theta,\cos\theta)$. A two-layer SiLU network on the normalized post-attention token emits $(u,v,c,s,\theta)$. Advance $h$ under
$$
 \dot h=u n+m[v+c\cos(2\pi n^\top h)+s\sin(2\pi n^\top h)].
$$
The exact update in **Shear** uses the same integral identity as the simulator. **Parallel** keeps one learned axis per pair and uses the predicted angle as a phase in both trigonometric terms. **Left** holds $n^\top h$ at the value at the start of the step. **Translation** restarts that coordinate at zero inside the integral on every step, removing all dependence of the displacement on the previous state. Both Left and Translation can change under subdivision even with identical coefficients. **Tangent** integrates $v+2\pi s n^\top h$ exactly, absorbing the constant into $v$ and widening the predictor to keep a comparable parameter count. This is an affine update. Exact composition for a fixed cell input does not imply invariance of the Transformer when tokens change.

Seven small controls know the coordinates, shear directions and three modes of the observation function. Learn all six real sensor coefficients, starting at zero with multiplier two. Learn four speeds from $(.43,1,.87,.36)$ in row order. **Uniform** omits the shears. **Shear1** and **Shear2** fit one and two harmonics per command, starting at zero. The last four variants use two. **Negative** starts at $-1$ for the second speed. **Zero** starts all speeds at zero. **Euler** uses the initial coordinate in each token. **Held** always uses the original starting coordinate for the start of each integral. These are different priors. Compare with a training-only fit of the dynamics and sensor before interpreting small-model optimization or an apparent inability to generalize.

## Limits

Use seed 50991, 512 AdamW steps with 32 warmup steps and batch size 64, 256 records per evaluation split. Preflight all 200 combinations, verify splits, held-input composition, causal unmasked predictions, gradients, ambiguity and agreement with independent integration. One low-priority CPU worker for up to 20 minutes plus five minutes for replay. Allow 2 GiB private storage. No GPUs. Keep protocols and fresh draws for any follow-up separate. No original held-out split is opened.
