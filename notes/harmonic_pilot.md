# Learning nonlinear evidence on the training grid

15 December 2026 UTC. The [two-channel replication](feature_replication.md) found a problem on Wave even before extrapolation. Only one of 16 Stein Feedback tables passed the full ID gate. Its mean absolute correlation with the leading score under pure noise was about .784. The nominal Gaussian scores are quadratic and can be represented by a linear vector field under the Gaussian Stein operator. Wave requires a nonlinear function. Test the hypothesis that the width-32 network trained from small weights preferentially learns low-order variation. This is an exploratory development test on Wave and Radial. No new observation laws will contribute to pilot model selection.

## Observation maps

Keep the [measurement timing](feature_pilot.md), 768 training steps, shared data, hidden dimension 32, four sensors, exponential switching and labels unchanged. The baseline Raw and Stein scalar networks and their two base measures are unchanged. Compare three interventions.

* Multiply the weights and biases of the first layer of a Raw or Stein network by six at initialization, dividing the output weights and bias by six. Include the original initialization. This changes the initial scores and the optimization problem while preserving the representable function class.
* Introduce a trainable scalar offset initially zero after an analytically centered network. At initialization the forward functions of this pair agree. The supervision then determines whether the added degree of freedom helps.
* Use 32 trigonometric features with a learned linear combination. Each feature has the form
$$
 \cos(\omega^\top x+t)-\cos(t)\chi_0(\omega).
$$
Here $\chi_0$ is the characteristic function of the null law, which is real by symmetry. For the Gaussian take $\exp(-\|\omega\|^2/2)$ and for the square the product of $\sin(\omega_j)/\omega_j$ with value one at zero. This forces exact centering in real arithmetic, even with learned frequencies. Initialize the phases uniformly on $[-\pi,\pi]$. Draw the two frequency components as independent centered normals with a common standard deviation per feature, cycling through .25, 1, 2 and 4. Learn frequencies, phases and readout. Also try fixing the frequencies and phases. The [Fourier feature approach](https://arxiv.org/abs/2006.10739) for high-frequency fitting is established. Here we test the effect of explicit subtraction of the null expectation during recurrent training. The models know the pure-noise law but receive no target Fourier modes.

## Design

Use [16 arms](../configs/harmonic_pilot.json). Keep direct SwiGLU and direct Feedback, late Feedback with original Raw and Stein, and the Feedback tables with original Raw and Stein. Test four more Feedback tables with larger initial scale (Raw and Stein) or a free intercept (Stein at both scales). Test the trigonometric Feedback table with learned frequencies, learned frequencies and free offset, and fixed frequencies. Add the trigonometric Linear table. Include late Feedback versions with the larger Stein initialization and trigonometric features. Use exactly the ordinary sensor gains and rate parameterization and losses in each paired model. The large initialization and trigonometric input are applied to the pointwise observation network only. No extra training labels, future observations or frequency targets.

Use one new development seed, 27863. Retain all individual records including failures, full ID and OOD histories, losses and signs. The main pilot endpoint is ID qualification. Inspect the usual terminal errors, concentrating on Weak. Check the learned null mean and alignment with the ideal score. Run and replay on a single low-priority CPU thread with GPUs hidden, with ten minutes for fitting, ten more for preliminary checks and analysis and a 2 GiB storage limit.
