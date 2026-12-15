# Can the model learn the evidence from two raw channels?

15 December 2026 UTC. The [sign experiments](evidence_replication.md) supplied a scalar reading and its square-root duration product. Here the model receives only the four-way sensor key, a pair of raw coordinates $(u,v)$ and $h$. In several of the new laws neither channel alone contains any signal. The sensor identity, gain sign, switching and time distributions apply across all four tests. The network receives no product, variance, score or posterior feature.

## Four observation models

Use independent draws conditional on the signs, with known data-generating parameters $\kappa=2$, gains $(1.25,-2.25,.75,1.75)$ and $a=g_j\sqrt h$. Use the [sign pilot time grids](evidence_pilot.md), including 16 training steps, 64 Mild and 256 Weak steps, independent Long, Uneven and Coarse tests and no mirror split. Generate independent fair initial signs and independent changes with probability $(1-e^{-2h})/2$. The full posterior update is the same as before with the following half log likelihood ratios. Ignore quantization below the resolution of the binary32 input.

* **Correlation.** Let $\rho=2a/(1+\sqrt{1+4a^2})$. Conditional on sign $\theta$, use standard normal marginals with correlation $\theta\rho$. The log evidence is $a u v$. Indeed $\rho/(1-\rho^2)=a$.
* **Axes.** Independent centered Gaussians of variances $1+\theta\rho,1-\theta\rho$ in order give log evidence $a(u^2-v^2)/2$. This is a rotated version of Correlation. Report it as a change in coordinates.
* **Wave.** Draw $|u|$ uniformly on $[0,1]$ and $v$ uniformly on $[-1,1]$ independently. With $\psi(u,v)=\sqrt6\,u\sin(\pi v)$, choose $u>0$ with probability $\operatorname{sigmoid}(2\theta a\psi(|u|,v))$. The log evidence is $a\psi(u,v)$. Each coordinate on its own is uniform regardless of sign. Square-root scaling is useful here but the sufficient statistic is not quadratic.
* **Radial.** Draw independent centered Gaussians with common variance $e^{\theta a}$. The log evidence is $-a+(u^2+v^2)\sinh(a)/2$. The correct increment depends on duration beyond the leading power. Rotating the input cannot reverse the sign. This is an adverse control for rotational centering.

The training objective is sign MSE at every step. Evaluation uses the terminal posterior mean on Weak, with the same ID gate, and includes all other grids. Report error to the actual sign separately.

## Architecture intervention

Keep the same width, attention and timing input as the [placement design](innovation_pilot.md). The direct replacements read both raw coordinates early. For late models train a **scalar observation function** from the pair. Each model sees this function of its current sample and its product with $\sqrt h$ in the same places that the [earlier late model](innovation_pilot.md) saw the measurement and its product. The same function is shared across sensors. It has a width-32 SiLU hidden layer with biases.

1. Raw uses an ordinary scalar output with a bias.
2. Rotated subtracts the mean of that same function over rotations by $0,90,180,270$ degrees. Every candidate then has zero expectation under the pure-noise law. Its mean also vanishes under either sign in the Radial system, which can erase the useful drift. This is an intentional restriction.
3. Stein uses a two-output map $f$ on the same hidden layer and gives a scalar
$$
 s(x)=\sum_{i=1}^2 \left[D_i(x)\partial_i f_i(x)+c_i(x) f_i(x)\right].
$$
For the standard normal null, $D_i=1,c_i=-x_i$. For the uniform square, $D_i=1-x_i^2,c_i=-2x_i$. Both have zero expectation under the corresponding noise law by integration by parts. Compute the SiLU derivative explicitly so the same map works under inference mode and ordinary backpropagation. This construction requires knowledge of the zero-signal law. In particular, the choice of the uniform base is provided for Wave. The known operator and neural control variate idea are discussed in the [derivation](feature.md). No claim of inventing Stein centering.

Use six early replacements (SwiGLU, GRU, CfC, exponential affine, exponential feedback and sign feedback). Compare Raw, Rotated and Stein at late Feedback, late Linear, and scalar table Feedback. Also use Stein with late Disk, late Bounded, late exponential feedback and late GRU. Add scalar table Linear with Stein. The table uses the previously checked factor 16. It learns the score, sensor gains and four rates. No table receives the true coefficients.

Run the [20 models](../configs/feature_pilot.json) separately in each system with a single fresh training and evaluation seed. Verify the bank, all forwards and backwards and independent replay. This is a development screen. Use one temporary low-priority CPU thread with GPUs hidden, 22 minutes of training, up to 14 more minutes for replay and diagnostics and at most 3 GiB of private outputs.
