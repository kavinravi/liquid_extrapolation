# Scalar supervision on measured rotations

15 December 2026 UTC. Pilot with optimization seed 47991. Use the [BROAD protocol and attribution](broad_design.md), trial 01 for training, trial 02 for evaluation. Respect the separate held-out trials. At 13:40 UTC a 90-degree artificial rotation, an artificially varying axis, the gradient at zero, validity masks, subgroup count, repeated and fine renderings, pairing, causality and training-only shuffling passed tests. No motion predictions against optical labels on the real files were used to select these models.

## Common information and supervision

Use 384 updates, including 24 warmup steps, on batches of 32 windows. That gives 12,288 scalar labels with repetition and 196,608 input tokens. Shuffle the 130 distinct training windows in each pass by successive calls to NumPy default_rng([48019,seed]).permutation. Drop only the excess of the last pass. All arms have identical order. The primary endpoint is RMSE on Short on 504 windows. Score 126 Standard, Coarse, Repeat and Fine windows each and 31 Longer windows. Use all valid trial 02 windows for each condition. Keep every score whether or not the ID criterion of less than half the error of zero is met. Include the other physical references in a separate calculation.

In each row use three components of the starting direction (zeros after the first token), three angular rates in radians per second, the last-token selector and duration in seconds. Multiply outputs by the selector after generating all states. Supply a zero target except at the endpoint. Generic harness token and label counts include all masked positions. The 16 slots per training record give one nonzero loss term, so a recorded average training MSE must be multiplied by 16 to get the MSE per label. For evaluation restrict to the endpoint directly, including the per-case score.

## Twenty models

Use the [scalar pilot](turn_pilot.md) set of 12 larger architectures with the seven actual features. Divide angular rates by four and use the duration relative to .056 seconds, multiplying by .24 at the interface to the shared Transformer. Retain width 36 for the Transformer and width 90 for the standalone GRU. Each receives the identical calibrated input direction as the smaller arms. Only the physical controls are given the correct state representation and update convention.

For the other eight, initialize the state at that direction. For angular velocity $\omega$ and duration $h$ let $r=-h(W\omega+b)$. The rigid update rotates the state by rotation vector $r$. Use the exact Rodrigues formula with normalized sinc factors. Keep the value and derivative defined at zero. Use $W=I+.03V$ and $b=.03u$ with $V,u$ initialized to zero, unless otherwise specified.

* **Blind** instead starts with $W=2V$, $b=2u$. It must discover the sign, frame, offset and scale under the assumed rotation structure.
* **Rigid** uses the identity initialization. **Linear** takes only the first-order approximation $v+r\times v$ to this update. It is designed as a numerical control and can grow.
* **Phase**, **Rate** and **Both** change the rotation angle, the transverse contraction or both based on the projection $s=n^\top v$ onto $n=r/\|r\|$. Multiply the angle by $1+a s+b' s^2$ and/or multiply the transverse component by $\exp(-\|r\|(d+es)^2)$. Initialize $a,b',e=0$ and $d=.01$. Use the identity at $r=0$. These changes preserve $s$ for constant nonzero input and allow exact composition over equal readings. The measurements do not suggest actual state-dependent rigid-body kinematics. These arms test whether extra flexibility improves generalization.
* **Fixed** and **Learned** replace $r_i$ for each rotation after the first by $r_i+\gamma\,r_i\times r_{i-1}$ with raw adjacent increments in the cross product. Use $\gamma=1/12$ or a learned scalar initialized to zero. No future block is used. This is a classical kind of correction for changing rotation axes. See work on [sampling rate and integration order in measured motion](https://doi.org/10.3390/s18092775) and [coning corrections](https://doi.org/10.3390/s21248457).

To check the coefficient, let $\dot v=a(t)\times v$ with $a(t)=A+(t-h/2)B$. The second term of the Magnus expansion has vector $\frac12\int_0^h\int_0^t a(t)\times a(s)\,ds\,dt=-h^3 A\times B/12$. For the preceding and current averages of this same affine law, $r_i\times r_{i-1}=(hA)\times(hA-h^2B)$. Real motion need not vary linearly from one block to the next. Consecutive repetitions carry no new within-block information. Inspect the measurement and correction effects separately.

## Budget

Twenty fits and every preflight check, up to 15 minutes for training, report and replay on a low-priority single-thread CPU worker, 1 GiB private storage. All GPUs hidden. Keep training traces, all predictions, data, weights, timing and error diagnostics. Check every prediction by reloading weights. Reserve any later comparisons on other trials for a separate protocol.
