# Neural maps on shorter intervals

15 December 2026 UTC. This development study returns to the [architecture harness](harness.md). The [flow theorem](flow_transfer.md) relates accuracy at long training intervals, internal consistency, and accuracy at unobserved times. It applies to state maps, with qualifications about coverage and smoothness. The [label calculation](flow_statistics.md) concerns a model with a known phase and a linear fit. Here the phase itself must be inferred. We want to distinguish learning a composable map from having the right information to select one.

## Fully observed systems

Use unwrapped coordinates on the covering plane of the two-dimensional unit torus. The start $(x,y)$ is uniform on the unit square. Each prediction concerns a fresh start. The equations respect integer translations of state, so the displacement is well-defined on the torus. Write $a,b,c$ for periodic real functions. Transform coordinates by three additive shears
$$
 y_1=y+a(x),\qquad u=x+b(y_1),\qquad v=y_1+c(u).
$$
Invert by undoing these additions in reverse order. In the transformed coordinates let $\theta=2\pi k v$ and evolve
$$
 \dot u=1+\alpha+\beta\cos\theta+\gamma\sin\theta,\qquad
 \dot v=-r\sin\theta/(2\pi k).
$$
The first coordinate has a state-dependent speed. The second contracts toward one of $k$ attracting circles for $r>0$. Zero rate gives constant $v$. The transformed solution is exact. Put $z=rt$, $w=\sin(\theta/2)$, $d=\cos(\theta/2)$,
$$
 \Delta=\operatorname{atan2}((e^{-z}-1)wd,\ d^2+e^{-z}w^2).
$$
The change in $v$ is $\Delta/(\pi k)$. For $r\ne0$, integrals of cosine and sine over the interval are
$$
 C=t+\log(d^2+e^{-2z}w^2)/r,\qquad S=-2\Delta/r.
$$
This follows from $\tan(\theta_t/2)=e^{-z}\tan(\theta/2)$ with the appropriate branch. The change in $u$ is $t(1+\alpha)+\beta C+\gamma S$. At zero use the continuous limits, including the derivative for learning. Evaluate the logarithm via log1p of $(e^{-2z}-1)w^2$ and the small angle via expm1. Use a Taylor expansion through order two in $z$ only when $|z|<10^{-4}$.

Use independent uniform phases for harmonics 1 through 4 in each shear. With random multiplier in $[.85,1.15]$ independently at each frequency, the base amplitudes for $a,b,c$ respectively are $(.030,.009,.003,0)$, $(.070,.016,.004,0)$ and $(.042,.024,.003,0)$. Draw a new system with each seed. Use the same functions across training designs. The following four families share starts and random draws within seed.

* **Plus and Minus.** Zero rate, unit speed, $k=1$. Negate the second wave of $c$ in Minus. At the unit and half-integer durations these two distinct worlds have exactly the same labels. To ensure equality, form $c(u)-c(u+t)$ using periodic differences and evaluate invisible terms as exact zeros. These are nontrivial nonlinear maps even at the half step because the first wave and the other shears remain active.
* **Moving.** $k=1$, $\alpha$ uniform on $[-.08,.08]$, $\beta,\gamma$ each uniform on $[-.15,.15]$, $r$ uniform on $[.5,1.35]$. This removes the half-step equivalence. It has the same latent equation class as the most structured fit.
* **Two.** Keep those dynamics with $k=2$ and include an additional amplitude .011 in wave four of $c$. This is a change in the number of attracting circles. All fitted models that specify a number use $k=1$. This system tests a wrong dynamical assumption.

Sample the 12 phases, 12 shear multipliers and then four parameters in the order $\alpha,\beta,\gamma,r$ with NumPy default_rng([44101,seed]). Use default_rng([44107,seed,split index]) with splits train, ID, short, tiny, gap, long, fixed in that order. Draw per-token uniforms for $x,y$, duration selection, two consistency times and a selector in a single array, last dimension six. Use 8 independent transitions in a row. There is no physical dependence among tokens in these training rows. This isolates learning the transition. Models carrying memory across independent starts can incur a disadvantage. The structured models are pointwise and later rollouts feed their own states back. Measure ability to chain maps separately.

## Timing and labels

Use equal numbers of measurements at one and longer durations up to bank rounding, shuffling by the duration selection uniform. For Half, use 1.5 in the second group. For Quarter use 1.25. For Pair use equal counts at 1.25 and 1.0625. For Spread use the higher half of the ordered uniforms rescaled to $(1,2)$ by stratified jitter, with each jitter sourced independently of the order. Draw the jitter as a separate uniform array after the six inputs. Keep selections independent of position. Compare schedules with identical numbers of training positions.

Hold out Short with duration uniform on $(0,1)$, Tiny at $1/128$, Gap uniform on $(1,2)$, and Long uniform on $(2,3)$. The primary endpoint is Short. The same query goes to every design and arm. Generate labels in binary64 using the binary32-rounded start and time as given to the models, and round the final displacement once. Subtract the known unit horizontal motion. Thus a zero prediction is the constant unit velocity reference. The supervised target is 10 times the centered displacement, so physical RMSE is the reported scaled displacement error divided by ten. ID passes if RMSE is below half of the error of the constant reference on the training distribution. Save physical RMSE directly in the summary. Rows have two further output channels for an optional training-only composition penalty. The label in those channels is always zero. In evaluation every arm outputs exact zeros there. This keeps the common training loop, token loss and trace shape unchanged. Scoring and ID qualification use only the two physical channels. Generic per-row errors saved by the harness across all four channels use the scaled convention and include the two zeros.

## Models

* Four causal Transformers with the shared trunk and final SwiGLU, GRU, liquid relaxation or CfC sublayer. Use the four ordinary periodic state features and two clock features $(\cos 2\pi t,\sin 2\pi t)$, plus elapsed time. The adapted model receives the same duration scale in its time-aware block. Also compare a two-hidden-layer point MLP without attention or memory, on the same inputs. Multiply its raw outputs and the Transformer outputs by duration to enforce identity at zero.
* A second point MLP with the very same initialization and an added composition loss. Sample $u=t$ with probability one half, otherwise uniformly in $(0,1)$. Independently choose $w$ uniformly on $(0,3-u)$. Penalize the squared displacement error of $F_{w+u}(x)-F_w(F_u(x))$, with unit weight after applying the same factor ten as for position. This uses only model evaluations on states and times. The two extra times are supplied to every wrapper but never enter the main prediction. The penalty costs three further model calls. A composition penalty alone cannot select the true clock if two exact flows agree through training.
* A Markov neural vector field, taking the same four periodic state features in a two-layer point network. Add its predicted perturbation to unit horizontal velocity and integrate by four explicit midpoint steps. All parameters are shared across stages.
* Exact models using $V_c H_b V_a$ as above with free sine and cosine coefficients through harmonic four. Compare one shear with fixed unit translation, all three with fixed translation, three with learned constant speed and rate, three with state-dependent speed and learned rate, and the same with a learned speed but rate fixed at zero. Use no observed system coefficients. Initialize with zero displacement and zero perturbations to speed and rate. On the fixed translation model the middle shear cannot be learned until the last shear has an effect. For the general flow use the integrated equations above.

## Preflight and pilot

Start from excluded seed 43991 and inspect Half on Plus and Minus, Spread on Moving and Two. Use 512 common AdamW updates with batch size 32 and width 32 for the Transformer. Keep equal training examples across all arms. Log all data, gradients, losses, costs, predictions and checkpoints through the harness. Include direct checks of the vector field, inverse maps, composition, derivatives at zero rate, the paired ambiguity without rounding artifacts and exclusion of auxiliary times from the primary prediction. Check the short-reference identity of the two ambiguous systems. The pilot may adjust parameterization or conditioning. Use one low-priority CPU worker for up to 25 minutes, all GPUs hidden, and up to 2 GiB private storage. Fix new seeds, comparisons, additional robustness controls and null cases before any replication.

The neural field and direct network use two hidden layers of 64 units with SiLU, and the shared Transformer receives its model time scaled by the existing .24 convention. The field's predicted perturbation is divided by ten in physical units. Initialize every free shear coefficient at zero and divide it by its harmonic number. Optimize the speed offset and two modulation coefficients directly. Learn the signed rate with $r=1.6\tanh(4b)$ from $b=0$. For $rt>.5$ compute the log of the positive sum directly to avoid precision loss near the repelling circle. Use stable sine differences when subtracting the fitted shear values, reducing whole turns first. In the two periodic families, enforce the identity on every integer duration. Clip the continuous durations one binary32 spacing inside their open intervals if rounding would hit a boundary. In Spread use the extra jitter array for the second group alone. The measurement and generator use a common system seed for training and held-out sets with distinct draw streams.
