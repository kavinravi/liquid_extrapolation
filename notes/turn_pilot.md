# A hidden turn and an unseen interval

15 December 2026 UTC. Development on seed 46991 only. Can a sequence model learn to predict an unmeasured substep after **one adjacent exchange of training commands** or a change to the observed durations? Which changes of rate and frequency require state feedback? The [predictive response argument](predictive_transfer.md) provides one motivation. This experiment separately tests exact ambiguities. Its four-command records do not in general contain all the continuations required by that theorem.

## One reading after each command

Take a point $(x,y,z)$ uniform on the unit sphere. The only motion sensor returns $x$. A calibration command before the record cycles the coordinates, so three consecutive scalar readings in time order give $(z,y,x)$. Supply this history on the first token and zeros in those channels afterwards. This deliberately easy calibration makes the initial state recoverable. No later measured reading enters a prediction. Each token also contains a command bit and a positive duration. Return $x$ after each command. Use equally weighted per-token squared error for training and physical RMSE for testing.

* A leaves $x$ invariant. Multiply $y+iz$ by $\exp\{[-(d+ex)^2+i\sigma(a+cx)]t\}$.
* B leaves $z$ invariant. Multiply $x+iy$ by $\exp\{i(b+2\pi k)t\}$.

Each is an exact flow for a held command. In general they do not commute. Draw independent $a,b,|c|,d,|e|$ uniformly on $[.76,1.05],[.65,.88],[.39,.56],[.47,.55],[.32,.42]$, respectively, followed by independent random signs on $c,e$ using NumPy default_rng([47011,seed]). Use three laws. **Rigid** sets $c=d=e=0$. **Twist** sets $d=e=0$. **Decay** sets $c=0$. Rigid is linear. Twist preserves area but stores a speed that changes with the preceding rotation. In Decay the transverse vector satisfies a linear ODE within a command, with a positive rate determined by the current hidden coordinate. Its zero-rate slice would be $x=-d/e$ outside the unit ball. It contracts, so the uniform-sphere density condition of the full-state theorem need not hold.

For every law use all four worlds with direction $\sigma=\pm1$ and turn count $k=0,1$, named p0, m0, p1 and m1. This pair stays fixed during training and throughout each forecast. The learner receives neither. Reduce only the extra turn by an integer number of cycles before evaluating complex exponentials, so $k=0,1$ are indistinguishable at integer times. The generator uses binary32-rounded inputs in binary64 equations, casting the output once.

## Four training designs

Every row contains two A and two B commands.

* **Hidden** issues B, B, A, A. No future observation after either A is sensitive to its direction.
* **Shown** issues B, A, B, A. Exchange the middle two commands, carrying their durations with them. The third output now depends on the first A.
* **Grid** takes durations $1,2,3$ in proportions $1/4,1/2,1/4$.
* **Stagger** takes $1,1.5,2.5,3$ in proportions $1/6,1/3,1/3,1/6$.

Both schedules have endpoints 1 and 3, mean 2 and variance .5. Each column is independently shuffled with these exact counts when the number of examples is divisible by twelve. Use a separate system and case stream. For each split in the order below take NumPy default_rng([47017,seed,index]) with zero-based index. Normalize independent triplets of standard normals to get the histories. Draw time selectors per command in Hidden order. For the discrete schedules apply the inverse CDF to the empirical rank midpoints. For random order use a new set of uniforms to shuffle each block of four. No input normalization from labels.

1. Train on the given design.
2. ID is a new bank under that same design.
3. **Short** is the primary test. Use Shown order, independent uniform durations in $[1/8,7/8]$.
4. Order is the ID bank rearranged to Shown. For Shown it is already ID.
5. Clock is the Short bank in the training order. For Shown it is already Short.
6. Gap uses Shown and independent uniform durations in $[1,3]$.
7. Random uses a random order and short durations.
8. Repeat uses eight consecutive Shown blocks with the training schedule.
9. Chain uses eight randomly permuted blocks with short durations.
10. Fine takes the four Short commands and splits each into eight equal commands. Score all readings and the four aligned endpoints. Also report the change in the predictions themselves.

The linked Order, Clock and Fine splits reuse their indicated streams. These and all paired worlds are dependent. Hidden on Grid leaves four observationally equivalent worlds, Shown on Grid or Hidden on Stagger leaves two, Shown on Stagger separates all four. Verify the identities on the recorded training and ID labels and the resulting fits. For identical training data the squared error pooled over equally weighted possible worlds is the sum of the conditional variance of the targets and the squared error relative to their mean. Measure both, even when there are other sources of uncertainty beyond the two bits.

## Models

Use width 36 and the same two-block causal Transformer with ALiBi throughout the sequence comparisons. Encode the three calibration readings, one-hot command, sine and cosine of $2\pi t$ and elapsed time. Use the existing .24 convention for the time channel entering the common wrapper. Compare SwiGLU, GRU, affine exponential relaxation, liquid feedback relaxation, CfC, the gated delta rule and the exact planar spiral. Also include a standalone 90-dimensional GRU. These models have about 27,000 parameters each.

Four more arms replace the final sublayer by groups of three state variables. A common nonlinear projection of the token emits, per group, a center $m$, a normalized axis $n$, and four scalars $r,w,r',w'$. Use a fixed first axis when the proposed vector has norm below $10^{-7}$. For $s=n^\top(h-m)$ and $u=h-m-sn$, define $\rho=\operatorname{softplus}(r+r's)$ and $\omega=w+w's$. The update is
$$
 h'=m+sn+e^{-\rho t}\left[\cos(\omega t)u+\sin(\omega t)n\times u\right].
$$
The projected coordinate $s$ is invariant during this command. This is an exact nonlinear flow under **fixed sublayer features**. It need not compose exactly if resampling changes attention or token contents. In Static substitute $-n^\top m$ for $s$ in both coefficients. In Rate or Phase keep the actual projection in only that coefficient. Axis keeps both. All four use the same trainable parameter count. This leaves the geometric transformation unchanged while varying the information passed to each rate. The static map is affine in the previous state. All four use the same recurrent implementation for this test.

Eight small models assume the actual axes and the exact form of the command equations. Share $a,b,d$, two global mixing probabilities, and optionally $c,e$. Linear sets both $c,e$ to zero. Phase learns $c$, Rate learns $e$, Both learns both. Initial evaluates the two feedback terms at the original calibration $x$. Low and High assume one fixed winding each. Unless the winding is fixed, use probabilities $p,q$ of positive sign and the high winding. Use independent weights, hold the choices constant through the record and average the four possible predictions, with exact subtraction of equal terms before weighting. Local instead averages the two rotation maps **within each transition**. In ambiguous cases this can change the predicted observables even under correct probabilities. These are highly informed controls. They use a four-component prior and have a different cost and hypothesis class from the Transformer.

Start all raw parameters in these small models at zero. For the five coefficients use offsets $(.9,.76,0,.24,0)$ in the order $a,b,c,d,e$, with multiplier two. For the two probabilities use $(1+\sin(4u))/2$. No cross-world validation outcomes enter training. Verify gradients vanish for the unobservable bits. Plan to add an independent training-only regression control before drawing conclusions about optimization or precision.

## Budget

Use 384 AdamW updates with 24 warmup steps and batch size 32. This gives 12,288 histories and 49,152 supervised tokens per fit. Use 192 histories per evaluation condition. Keep the original in-distribution gate of less than half the RMSE of zero. Score every fit. Save predictions and full traces and verify exact same-device replay. Check the simulator by adaptive integration, the two design moments and equivalences, the splitting identity, gradients, causality, the mixture convention and arithmetic on the ideal model. Cross 48 systems with 20 arms on the one development seed. One low-priority CPU thread for up to 45 minutes plus 15 for verification, 3 GiB private data, no GPUs. The 960 fits include deliberate duplicates. Fix any changed configurations and a separate comparison family before testing fresh draws.

## Related work

Three-dimensional rotation and latent oscillation are established mechanisms. [Shikder et al.](https://arxiv.org/pdf/2611.17162) analyze linear memory using group representations, including noncommuting transitions. [Jia](https://arxiv.org/pdf/2610.00329) studies the reach of contracting rotation heads. [Rajpal et al.](https://arxiv.org/pdf/2612.08128) test tracking rotations in video models. [He](https://arxiv.org/pdf/2610.29039) treats learnable invariants and frequency maps of explicitly integrable flows. All four links are to preprints. The earlier [oscillator tests](phase.md) already used state feedback to set frequency. Our question is about which experiments on a scalar channel can identify both a rate and a direction of unseen motion, and whether training then learns them. No priority claim about a rotation gate is intended.
