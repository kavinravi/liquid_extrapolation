# Losing a sampling time can be harmless if the experiment can rotate

16 December 2026 UTC · [Delay model and deterministic theorem](sampling_times.md) · [One-bit benchmark](one_bit.md) · [Policy experiment](spin_protocol.md) · [Numerical checks](../tests/test_spin.py)

A recorder can read a single noisy projection of two unknown gains. The target is the sign of another projection. We can choose when to read once we know the question. Can we ask for a better answer than any bit written before the question?

There are two distinct requirements. With the calibration schedule already fixed, access to only two possible sampling times rules out a uniform guarantee. If we can repeat the experiment with a new **random physical rotation of the entire calibration path**, two times can suffice. Every question has to work in expectation over the random design. Even an unavailable timestamp among three need not destroy the improvement. This is a change in how calibration is performed. Rotating the numbers in software after recording the private sign would not accomplish it.

The program, request, direction of turn and unavailable timestamp are arbitrary but fixed independently of the random draw. The signed decision is either a fixed multiple of the measured sign or an independent fair coin. We make the measurement choice using public information only. Gains are independent standard normal coordinates and noise is independent centered Gaussian. The channels have the same unknown response law. Under **Fixed**, the operation law is independent of the design. Under **Varying**, it can depend on the random design. The calibration law can vary in either case. No one gets to see private readings, noise or gains when choosing a law. Loss is expected output forgone divided by the expected absolute contrast within each law, then averaged over designs. See the [group averaging perspective](https://proceedings.neurips.cc/paper/2020/file/f4573fc71c731d5c362f0d7860945b88-Paper.pdf#page=1) for broader context on symmetries in machine learning. Here only one physical trial takes place per decision. The analysis below concerns this particular decision problem.

## One calculation tests both requirements

Use the [same response model](sampling_times.md#device-and-uncertainty). Put $R=A/\sqrt{A^2+\sigma^2}$ with $A=.8$ and $\sigma=.005$. A possible contrast direction moves on an arc of half width $h=\tfrac12\operatorname{atan2}(b,1-b)$ about a known midpoint, where $b$ is the maximum probability of a delay above 1.25. The two requests have perpendicular midpoints. Changing the program orientation realizes any midpoint. Every point of each arc is possible.

Let $c$ be the signed correlation of the noisy scalar with the output contrast before thresholding, conditional on the public random draw. Assign zero for a coin. Conditional mistake probability and relative loss are respectively $\arccos(c)/\pi$ and $(1-c)/2$. Both the expected mistake probability and the expected loss are strictly better than the two passive limits if and only if
$$
\bar c=\mathbb E c > 1/\sqrt2.
$$
The loss establishes necessity. For sufficiency, the tangent to $\arccos$ at $x\ge 1/\sqrt2$, $x<1$, lies above the curve on **all** of $[-1,1]$. On the positive half this follows from concavity. On the negative half the difference between the tangent and the curve is concave, so check the other endpoint $-1$. There the tangent equals $\arccos x+(1+x)/\sqrt{1-x^2}$, increasing from $\pi/4+1+\sqrt2>\pi$. Averaging the tangent at $x=\bar c$ gives the mistake bound $\arccos(\bar c)/\pi$. This argument allows some individual draws to reverse the sign. It does not exchange the expectation and nonlinear function as an equality.

## Sharp worst-case loss for the design

Work on the circle of unoriented lines of length $\pi$. Use a continuous uniform random rotation before learning the program. Assign equal angular gaps to the available lines before any deletion, and use the command groups of [the construction](sampling_times.md#construction-and-converse). Each reading has length $A$ in its intended direction despite the calibration delay. With two intended lines use perpendicular directions. With three use angles 0, 60 and 120 degrees. Keep these latter directions when one timestamp becomes unavailable.

For a half gap $a$ put
$$
F(a)=\sin(a)\cos h,\qquad
V(a)=\sin\big(\min(\pi/2,a+h)\big)-\sin h .
$$
The largest guaranteed expected correlation, hence the smallest worst loss, is
$$
 C = \frac{2R}{\pi}\sum_i G(a_i), \qquad L^*=\frac{1-C}{2}.
$$
Use $G=F$ for Fixed and $G=V$ for Varying. These formulas concern conditional distributions of delay as above. For Varying we allow the choice of law to observe the public random design, including any random seed that affects the selected line and decoder. This order is important.

| Available choices | Half gaps | Fixed loss at .25 | Varying loss at .25 | Fixed loss at .50 | Varying loss at .50 |
|---|---|---:|---:|---:|---:|
| One | 90° | .1858 | .2327 | .2059 | .3035 |
| Two designed as a pair | 45°, 45° | .0557 | .0855 | .0841 | .1555 |
| Any two of three | 30°, 60° | **.0708** | **.1031** | **.0983** | .1755 |
| All three | 30°, 30°, 30° | .0287 | .0492 | .0589 | .1078 |

The passive loss limit is .14645. With a missing timestamp, any slow mass cap below .74599 is attainable under Fixed, up to rounding of the threshold. Under Varying that threshold is .41328. For exact comparisons use the formulas above. Thus raising the cap from .25 to .50 changes the answer under Varying. The limits are for sign decisions under the stated timing and distribution model. They do not guarantee good estimation of a continuous level.

**Why it is attainable.** Choose the nearest line to the arc midpoint and sign it toward the midpoint. Under Fixed, the signed angular offset is symmetric over the random rotation. Against a deviation $d$ inside the arc, the sine term cancels, and the remaining factor $\cos d$ is smallest at an endpoint. Integrating the cosine of distance over each half gap gives $F$. Under Varying, when the nearest line is at distance $t$, the worst correlation is $R\cos(t+h)$ for that orientation. Flip a coin whenever this becomes negative. Integrating the nonnegative part gives $V$. This prescription is independent of the private gains.

**Why it cannot be improved.** Hold the calibration law fixed. Each candidate time represents a line with norm at most $A$ by averaging bounded commands. A zero response can only make the result worse. Average over a uniform midpoint and, for Fixed, two equally likely arc endpoints selected independently of the experiment. The expected correlation cannot exceed the nearest-line value multiplied by $\cos h$. Some fixed midpoint and endpoint therefore do at least this badly. For Varying choose the worst direction within the arc after the public draw. No line farther from the midpoint can raise this best worst correlation. Even an uninformative coin is covered by the positive part. These bounds hold conditional on any calibration schedule, so apply also to random schedules. Both $F$ and $V$ are concave on $[0,\pi/2]$. Since half gaps sum to $\pi/2$, equal gaps maximize the bound for a fixed number of times.

**One unavailable time.** Suppose the three original consecutive half gaps are $a_i$. On omitting a uniformly selected timestamp the remaining half gaps are $a_i$ and $\pi/2-a_i$ for a uniformly selected $i$. Concavity bounds the average sum by $G(\pi/6)+G(\pi/3)$. A specific omission fixed before the random draw must do at least this poorly. Equally spaced lines meet the bound for every omission. With a design tailored to just two timestamps a different choice of directions is better. In both cases time selection still precedes the measurement.

## Turning a finite neural table into a continuous guarantee

The [experimental policy](spin_protocol.md) rotates by one of 360 integer degrees. It rounds the actual relative query to the nearest of the original fit's 360 table entries. For a fixed physical orientation, as we cycle the calibration rotation once around the circle, we visit every table entry exactly once. Rounding leaves the same residual $e$ on each visit, with $|e|\le u=\pi/360$. Work separately for each sense of turn, request and availability mask.

Let $z_j$ be the signed unit line chosen by entry $j$ relative to its own nominal contrast midpoint, as a complex number. Use zero for a coin. For an arc deviation $d$ the correlation is
$$
R\operatorname{Re}\{z_j\exp(-i(e+d))\}.
$$
To minimize over $|d|\le h$ at fixed $e$, check both endpoints and any antipode. Writing $v=z_j\exp(-ie)$ gives $-|v|$ if $-\operatorname{Re}v\ge |v|\cos h$, otherwise $\operatorname{Re}v\cos h-|\operatorname{Im}v|\sin h$. Under Fixed average the $z_j$ first, then minimize. Under Varying minimize first, then average. The order gives a testable risk inequality.

Only the two residual endpoints are needed to decide a pass. For **any** permitted collection of deviations the average correlation as a function of the residual is a sinusoid $f$. Its value inside the interval is
$$
 f(e)=\frac{\sin(u-e)}{\sin(2u)} f(-u) + \frac{\sin(u+e)}{\sin(2u)} f(u).
$$
The two weights are nonnegative and sum to $\cos e/\cos u\in[1,1/\cos u]$. Let $B$ be the worst at either endpoint over deviations and discrete choices of turn, request and mask. The actual infimum lies between $\max(-1,\min(B,B/\cos u))$ and $B$. All positive certificates are sharp, including endpoints approachable only as limits. For a negative endpoint value the gap in reported loss is at most $(1/\cos u-1)/2 < .000020$. These calculations concern the saved discrete choices and ideal angles. Numerical checks reproduce the physical command mixtures and rotations and use a correlation margin of $10^{-9}$ for reported passes.

[All tables](../results/sweeps/spin_choices.csv.xz) store one row per fit and alignment with four strings of 1,440 digits. Within a string, order by table angle, negative then positive turn, original then rotated question. The digit is $3i+2+d$ where $i$ is the zero-based timestamp and $d$ is the decoder sign or zero for a coin. [Export](../scripts/spin_export.py) checks the previous receipts on ML2. [Scoring](../scripts/spin_contrasts.py) only requires the compact records.
