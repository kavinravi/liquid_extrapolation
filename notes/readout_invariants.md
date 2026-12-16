# A cost of committing to a single physical trajectory

15 December 2026. Working note for the [two unknown directions](readout_rank.md) and [multiple paths](readout_paths.md). A distribution-preserving reconstruction has a known squared-error cost. The point here is that **fitting the held commands** imposes a distribution constraint on **unseen switches**, even without an explicit constraint on forecasts.

## Transfer of the output law

Let starts follow a probability measure $\pi$ on physical states. All true command maps, for all durations, preserve $\pi$. A single unknown system is drawn from a set of possibilities consistent with the training information. They share a sensor $g$ of finite second moment. Condition throughout on the available information and assume the fresh start is independent of the system, with known distribution $\pi$. Assume also that commands and durations are fixed or drawn independently of starts and the system. We first fix the requested sequence. Write $Y$ for the final reading and $m$ for its conditional mean given the start. Define
$$
 R_*=\mathbb E|Y-m|^2,\qquad S=\int|g|^2d\pi,\qquad
 \lambda=g_\#\pi,\qquad \nu=\operatorname{Law}(m).
$$

Consider any model whose predictions have the form **one** state trajectory with a shared learned sensor. Each of its command transitions preserves the very same base measure $\pi$. The model can use different laws of motion and a different reading function $\hat g$. Its output distribution, on *every* sequence including those using only one command, is $\hat\lambda=\hat g_\#\pi$. Write $\delta^2$ for population mean squared prediction error on the held-command design using fresh starts and noise-free readings. The common starts couple $\lambda$ and $\hat\lambda$, so $W_2(\lambda,\hat\lambda)\le\delta$ in quadratic Wasserstein distance. The triangle inequality and conditional mean decomposition now give
$$
 \boxed{\displaystyle
 \mathbb E|Y-\hat Y|^2
 \ \ge\ R_*+\big[W_2(\lambda,\nu)-\delta\big]_+^2
 \ \ge\ R_*+\big[\sqrt S-\sqrt{S-R_*}-\delta\big]_+^2 .
 }                                                               \tag{1}
$$
For the last step use the reverse triangle inequality in $L^2$ under any coupling and $\mathbb E|m|^2=S-R_*$. The same proof works for a distribution of requested sequences by conditioning on the sequence and averaging the right side. Independent model randomization compatible with the same output law cannot improve the lower bound.

This is the squared-error and output-law inequality in the [Wasserstein distortion–perception tradeoff of Freirich, Michaeli and Meir, Theorem 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/d77e68596c15c53c2a33ad143739902d-Paper.pdf#page=5), with an implied tolerance supplied by preservation and held-command error. Their general achievability result need not hold in a constrained recurrent model. No universal restriction on deterministic predictors follows. In particular a deterministic average of two trajectories can violate the single-trajectory output law while correctly computing $m$.

## An exact frontier with smooth motions

Take a uniform start $(x,y,z)$ on the unit sphere and read $z$. A is a rotation about the third axis with unknown sign of its speed, equally likely in either direction. B rotates about the second axis at a known speed. Held A and held B give identical training labels across signs, at every duration. All transitions preserve area. Request A through angle $\pm\theta$ followed by B through a quarter turn taking the first coordinate to the third. For $0\le\theta\le\pi/2$ the possible readings are $x\cos\theta\pm y\sin\theta$. Hence
$$
 S=1/3,\quad m=x\cos\theta,\quad R_*=\sin^2\theta/3.
$$
Use the identity for A, the true B and sensor $c z$ where $c=\max(\cos\theta,1-\sqrt3\,\delta)$, for any allowed upper bound $\delta$ on the held RMSE. Its actual held RMSE is $(1-c)/\sqrt 3\le\delta$. Its switched MSE is $R_*+(c-\cos\theta)^2/3$, attaining the outer bound in (1) at every tolerance. Thus an exact fit to every held query can force a factor of two over Bayes risk at $\theta=\pi/2$. The example permits choosing a different compatible speed, including zero, for the learned area-preserving model. Requiring the single predictor to use a point in the prior support could raise the error further.

## Implications for the blind torus

Use fresh uniform starts on the torus, the analytic [Blind](readout_pilot.md) sensor of unit amplitude and a known magnitude with two possible signs. In A then B with equal durations $t$, the two readings have phases of the form
$$
 2\pi x+\phi(y,t)\pm D(y,t),\qquad
 D(y,t)=2\pi q\,t\,\operatorname{sinc}(u t)
              \sin(2\pi v t)\sin(2\pi y+\alpha(t)).
$$
Here $q$ is the B shear amplitude, $u$ its second-coordinate speed, $v$ the hidden speed magnitude, and phase offsets absorb signs. Normalized sinc is used. The posterior mean therefore has amplitude $\cos D$ at a given $y,t$. Integrating out $x$ gives $S=1/2$ and conditional sign risk $\frac12\sin^2 D$. For a second, **stronger** restriction that the forecast is a first harmonic of the form $\cos(2\pi x+\hat\phi(y,t))$ with unit amplitude, the least possible excess at $y,t$ is exactly $\frac12(1-|\cos D|)^2$. This follows by projecting the conditional complex coefficient to the unit circle and can be attained by a measurable phase, with a half-turn when $\cos D$ is negative. The optimal phase need not come from a single learned velocity.

In B then A the final visible coordinate is unaffected by the sign, so its ambiguity cost is zero. Average the two orders with equal weight. At fixed $t$ put $z=2\pi q\,t\,\operatorname{sinc}(ut)\sin(2\pi v t)$. The combined floor is
$$
 \frac{1-J_0(2z)}8,
$$
using the angular average definition of $J_0$. This formula is for a continuous start distribution, fixed nuisance parameters, exact arithmetic and unresolved sign. For the 256 paired records, their empirical mean and squared half-difference give the exact sample decomposition. A wider speed prior increases the information missing from training.

The exact physical shear cell preserves area. Each triangular update is a translation on one coordinate combined with a shear and a translation on the other. Its shared sensor uses both coordinates. The broader bound (1) applies in real arithmetic. A neural update in learned coordinates, a controller depending on previously visited states that are absent from the physical state, or a sensor depending on the command history can avoid its assumptions. Neither an empirical ID threshold on 256 cases nor a numerical phase interpolation forces the output law to be exact.
