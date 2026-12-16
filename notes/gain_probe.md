# Four commands separate a sensor average from a difference

16 December 2026 UTC · [Integer verification](../scripts/gain_probe.py) · [Numerical checks](../tests/test_gain_probe.py) · [Certificate](../results/sweeps/gain_probe.json) · [Why gain matters](hold_filters.md)

A sensor with unit gain eventually reports the command itself. Half the difference between two such sensors eventually reports zero. The wrong choice can destroy the benefit of [enforcing the limiting response](settle_pilot.md). How long must an instrument observe the device to tell the two cases apart?

**Four commands suffice, and three cannot guarantee the answer.** The instrument can see one noisy reading after every command. Each command has absolute value at most one and duration at most .325. Start from rest. The impossibility holds even if the commands, durations and binary modes depend on earlier readings. The successful four-command experiment needs only its final reading. It works for a continuum of unknown rates.

This is a separate mathematical problem motivated by a simulation. It uses bounded errors of .005 in the reported signal. The neural calibration experiments use Gaussian noise of standard deviation .005, which can exceed this bound. Neither the minimax result nor the program below is a claim about all four simulators, measured devices or neural network superiority.

## Device class and test

Each elementary device is either one stage $\dot z=a_m(u-z)$ reporting $z$, or a cascade with $\dot y=b(z-y)$ reporting $y$. Both mode-specific speeds are anywhere in $[.4,6]$, independently. The second speed is in $[1,3.6]$. A positive channel is any fixed convex combination of these devices. The observed channel is either positive or half the difference of two positive channels. Components can have different rates. Their weights and equations are fixed for the experiment.

Hold the mode constant. Apply **1, 1, −.69, .365**, each for .325. Call the channel positive if the final reading exceeds **.09**, differential otherwise. The final noiseless value of every positive channel is between .10 and .26. For a difference it is between −.08 and .08. Thus even the worst permitted noise leaves a gap. The entire sequence takes 1.3 time units.

An application to extrapolation is to predict the reading after a restart followed by a long command of +1. At duration 20, predict 1 or 0 according to the test. The slowest positive response is greater than .9994408, so the worst absolute error in the noiseless target is less than **.00056**. With only three short commands, worst-case error must exceed **.4996**. Even at duration 2.4, eight short pieces, the respective three-command lower bound is **.1185**. We do not claim to approximate the transient at 2.4 just by predicting the limiting level.

## Why four work

The step response $F$ of a direct device is $1-e^{-at}$. For a cascade it is
$$
1-\frac{b e^{-at}-a e^{-bt}}{b-a},
$$
using $1-(1+at)e^{-at}$ at equality. The latter response equals the probability that the sum of independent exponential waiting times of rates $a,b$ is at most $t$. Coupling each waiting time by the same unit exponential divided by its rate shows monotonicity in each rate. By adding the three changes of command, the final response with $d=.325$ is
$$
F(4d)-1.69 F(2d)+1.055 F(d).
$$

On each rectangle use the lower corner for the positive terms and the upper corner for the subtracted term to bound the expression below. Reverse the choices to bound it above. Subdivide until the interval fits inside $[.10,.26]$. The certificate needs 37 direct intervals and 3,925 cascade rectangles. Every subdivision has adjacent children covering their parent, including the boundary. Convex combinations preserve the bounds. This also proves the estimate at duration 20 by using the slowest rates separately. By comparison, a held +1 input throughout all four steps leaves overlap even in the noiseless terminal reading. Positive values extend down to .1908 and differential ones reach .4043.

## Why three fail

Use these fixed mixtures. Each device has the same rates in either mode.

| Channel | Weight | First speed | Second speed |
|---|---:|---:|---:|
| P | .92122 | .4 | 1 |
| P | .04732 | 3.49 | 3.6 |
| P | .03146 | 6 | 3.6 |
| Q | .97302 | 2.031 | 1.6 |
| Q | .02698 | 6 | direct |

Compare P with $(Q-P)/2$. Let $H=(3F_P-F_Q)/2$ be the difference of their unit step responses. At the end of any sequence of at most three holds the difference between the readings is at most
$$
\sum_{i=1}^n |H(t_i)-H(t_{i-1})|,\qquad t_0=0,\quad 0\le t_i-t_{i-1}\le .325 .
$$
The $t_i$ are cumulative durations measured backwards from the endpoint. The expression follows by convolution with the command levels, each of magnitude at most one. The same bound applies at every earlier endpoint. The certificate bounds the sum above by **.007654**, below twice the noise tolerance. At each reading the two systems can report their midpoint, with an error below .005 on each. By induction any adaptive controller then follows the same history on both systems. Fixing any internal randomness gives the same obstruction, and taking expectations preserves the half-gap lower bound on the worst expected absolute error. A forecast must miss one target by at least half the gap. At 20 the gap is larger than .9992274, and at 2.4 it is larger than .2370702.

### Covering every duration

On a grid of spacing $h=.325/128$ the verifier maximizes the sum by dynamic programming over all possible previous endpoints at most 128 ticks earlier. Each absolute difference uses the outer endpoints of the enclosures of $H$. The maximum at three holds is below .007364.

To cover real durations, round **every** cumulative time $t_i$ to $h\lfloor t_i/h + U\rfloor$ with one common $U$ uniform on $[0,1)$. The rounded times are ordered and their gaps are at most 128 ticks. The expected response at a rounded time equals the linear interpolant. Convexity of absolute value bounds the variation of this interpolant by the grid maximum. Each direct response has second derivative bounded in magnitude by 36. In the cascade $F''=b(a e^{-at}-F')$ and $0\le F'\le b$, giving the same bound. Hence $|H''|\le72$. The interpolation error is at most $72h^2/8$ per evaluation. The first time is exact, intermediate times occur twice and the last once. Adding five such errors at three holds gives the reported continuous-time certificate.

### Verification and discovery

A finite-grid linear program suggested the waveform and a search over partitions suggested the two mixtures. These are constructed examples. The proof uses the stated rational constants and does not rely on the optimizer. All bounds use integer arithmetic at scale $10^{12}$. For $e^{-x}$ use the alternating partial sums through degrees 15 and 16 at $x/128\le1$ with outward rounding, then square the nonnegative bounds seven times. Positive rational divisions round outwards. The [tests](../tests/test_gain_probe.py) also check high-precision exponentials and the original 180 discrete filters.

Rebuild with `CUDA_VISIBLE_DEVICES='' python -m scripts.gain_probe`. The output contains the scaled integers. Later work can separately test whether a learned forecast uses this information effectively.

## Prior work and the scope of the claim

Selecting a program to force two output sets apart is an established problem in active diagnosis. [Scott, Findeisen, Braatz and Raimondo, Automatica 2014](https://web.mit.edu/braatzgroup/input_design_for_guaranteed_fault_diagnosis_using_zonotopes.pdf) use zonotopes and mixed-integer optimization to separate linear fault scenarios despite bounded disturbances. [Raimondo et al., Automatica 2016](https://doi.org/10.1016/j.automatica.2016.07.033) combine constrained zonotopes with an observer that can revise inputs after seeing measurements. Whether adapting helps depends on the objective. For a worst-case energy criterion [Esna Ashari, Nikoukhah and Campbell, Automatica 2012](https://doi.org/10.1016/j.automatica.2012.02.020) give a setting in which linear feedback cannot lower the cost.

The result here specifies a particular family of continuous-time mixtures, a cap on the length of each hold, a threshold using one terminal sample and a matching impossibility argument for arbitrary earlier decisions. The two mixtures in the lower bound hide the correct *extrapolation* as well as the wiring label. The calculation does not establish a new general diagnosis method or priority for all four-input tests.
