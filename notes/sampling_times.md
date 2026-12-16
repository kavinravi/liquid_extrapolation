# How many sampling times does a one-bit recorder need?

16 December 2026 UTC · [Original sensing problem](sensing_transfer.md) · [Information limits](one_bit.md) · [Experimental design](sector_transfer.md) · [Checks](../tests/test_sector_transfer.py)

For a two-channel device with uncertain transport delay, **three available times suffice and two cannot suffice** for a specific guarantee. The policy already knows the question when it chooses the time. It reads a single noisy scalar, then transmits one bit. The training-free rule gives a standard against which we can test representations learned elsewhere. We can say exactly what constitutes a failure even on a device we have never seen.

## Guarantee

Choose the calibration commands and a list of allowed sampling times before learning which program will be requested. The public list and schedule are fixed. After learning the program and request, select one of those times deterministically, before seeing measurements or learning either delay distribution. The private gain and noise are random. Require the risk bound separately for **every** program orientation, each of its two requests and every pair of admissible delay distributions. The instrument may recalibrate at the start of a trial. The gain vector must be the same in calibration and operation.

The best worst-case guarantees for this design are

| Available times | Mistakes | Lost output as a fraction of the expected absolute contrast |
| ---: | ---: | ---: |
| 1 | 50% | .5000 |
| 2 | 30.12% | .2077 |
| 3 | **21.79%** | **.1126** |

By comparison, a recorder that must select its bit before the request faces limits of **25%** and **.14645**, averaged over two equally likely requests. This holds even if it knows the two noiseless answers, their magnitudes, the program and all dynamics. It follows from the [one-bit argument](one_bit.md). The timing guarantee in the table applies request by request and is stronger than an average guarantee. The 25% comparison does not require a restricted set of timestamps.

A fixed list with randomized selection still cannot cross 25% with two times. The exact numerical minimax values above are for deterministic selection with a fixed list. A randomized schedule assessed in expectation, control of the calibration path after learning the program, multiple measurements or a different objective such as estimating the output level are different problems.

## Device and uncertainty

Let $u$ be the two-channel input, held constant between commands, right continuous, initially zero, with $\|u\|\le A=.8$. At time $t$ the noiseless response of the pair of identical channels is

$$
h(t)=\int u(t-\tau)\,d\mu(\tau).
$$

The unknown delay distribution can be any probability measure on $(.75,1.50]$. Its support makes the convention at the two endpoints important. The observation is $r=w^\top h+\epsilon$ with $w\sim\mathcal N(0,I_2)$ and independent $\epsilon\sim\mathcal N(0,\sigma^2)$, $\sigma=.005$. Commands, requests and delay distributions are independent of $w$ and the noise.

After a reset to rest, consider a program $X$ with two perpendicular commands $v$ and $sJv$ of length $A$, then zero, each held .625. Here $J(a,b)=(-b,a)$ and $s\in\{-1,1\}$ is public. The task is to choose the higher latent reading at 1.875 between $X$ and $-X$, or between $JX$ and $-JX$. The operation distribution $\nu$ is the same for all four alternatives. It can vary independently of $\mu$ in the same support, with one additional constraint,

$$
0\le \lambda=\nu((1.25,1.50])\le b=.25.
$$

The response difference between $X$ and $-X$ is $q=2[\lambda v+(1-\lambda)sJv]$ because a delay of exactly 1.25 reaches the **second** command. The rotated difference is $Jq$. Every $\lambda$ is attainable with a mixture of point masses at 1 and 1.375. The unknown direction of $q$ travels on an arc from $sJv$ toward $v$ of length $\delta=\arctan(b/(1-b))$. Here $\delta$ is about 18.435 degrees. Every arc midpoint can be requested.

If the bit represents the sign of $r$, used with a public multiplier $d\in\{-1,1\}$, its signed correlation with the unthresholded answer before taking signs is

$$
c=\frac{d\,h^\top q}{\sqrt{\|h\|^2+\sigma^2}\|q\|}.
$$

The error probability is $\arccos(c)/\pi$ by rotational symmetry of a Gaussian, as in [Goemans and Williamson, Lemma 3.2](https://math.mit.edu/~goemans/PAPERS/maxcut-jacm.pdf#page=8). Expected output forgone as a fraction of $\mathbb E|w^\top q|$ is $(1-c)/2$ by [conditioning on the reading](sensing_transfer.md#why-there-is-a-25-limit). Both quantities decrease with $c$. Even a decoder that knew both distributions and saw the entire scalar could do no better than using the correct multiplier, achieving $|c|$.

## Construction and converse

Lines through the origin form a circle of length $\pi$. The observed sign supplies the orientation on a line. Put $R=A/\sqrt{A^2+\sigma^2}$. For $K=1,2,3$, the exact optimal worst-case correlation is

$$
C_K=R\cos\left(\min\left\{\frac{\pi}{2},\frac{\pi}{2K}+\frac{\delta}{2}\right\}\right).
$$

**Construction.** Give the device twelve commands, each held .25. For $K=3$ give three copies each of a vector of magnitude $A$ pointing at 0, 60 and 120 degrees in that order. Finish with three zero commands. Sample at one of times 1.50, 2.25 or 3.00. At the first time $t-\tau$ belongs to $[0,.75)$ for every possible delay. At the second it belongs to $[.75,1.50)$ and at the third to $[1.50,2.25)$. Each reading therefore has **exactly** the intended vector, even for a continuum of delays. For $K=2$ use directions 0 and 90 degrees and the first two times, padding with zeros. Select the line nearest the midpoint of the possible contrast arc and choose the sign toward that midpoint. The nearest available line is at most $\pi/(2K)$ away. Accounting for the unknown delay adds at most $\delta/2$. For one time a constant action gives correlation zero in the sense of its risks.

**Converse.** Fix any schedule and one calibration distribution. Each selectable time gives at most one line, because its signal is a scalar projection. A zero response carries no information. Every nonzero vector has length at most $A$ by averaging. The longest gap between lines has length at least $\pi/K$. Request a program whose contrast arc is centered in that gap. Its midpoint is at projective distance $x\ge\pi/(2K)$ from whichever line is selected. Moving from that midpoint away from the selected line through at most half the arc can reach distance $\min(\pi/2,x+\delta/2)$. Choose the operating mixture achieving that direction. It need not change the calibration and its choice requires no access to the gains or measurement noise. Even the best sign adapted to this mixture has correlation at most $C_K$. This proves the table. For two times and randomized index selection choose the midpoint direction itself. Each possible line then gives error at least 25%, also after averaging over selections.

For three times the construction beats both limits precisely when

$$
\delta<2\left(\arccos\frac{1}{\sqrt2 R}-\frac{\pi}{6}\right).
$$

With the stated amplitude and noise the crossover is $b\approx .36600447$. Above that value some program and operation law defeat every such deterministic three-time design. Less noise helps, but cannot repair arbitrary uncertainty about which command will arrive. This prediction applies to a specific family of delay mixtures and gain distributions. It has no implication about performance on an uncharacterized instrument.

## A check for other schedules

For a fixed timestamp, request and sign $d$, suppose the possible calibration vectors form the convex hull of $h_i$ and the possible contrasts form the convex hull of $q_j$. Suppose the contrast hull excludes zero and every vertex pair is allowed. For any $c_0>0$ the guarantee $c\ge c_0$ holds over the entire product if and only if

$$
 d\, h_i^\top q_j \ge c_0\,\|(h_i,\sigma)\|\,\|q_j\|\qquad\text{for every }i,j.
$$

Necessity follows by picking each pair. For sufficiency, multiply the inequalities by the product of the two convex weights and sum. The left gives the actual dot product. By the triangle inequality each averaged norm on the right is at least the norm of the average. The noise coordinate stays $\sigma$ under the convex combination. This check is sufficient even with linked uncertainty. It can be conservative then, because some vertex pairs may be impossible. If a selected sign can be wrong by more than a right angle, testing the vertices alone need not give the **size** of the worst error. The [transfer experiment](sector_transfer.md) also checks the antipodal direction inside the arc.
