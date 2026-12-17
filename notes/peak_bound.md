# How many input-only memory channels does a peak require?

17 December 2026 UTC · [Verifier](../scripts/peak_bound.py) · [Checks](../tests/test_peak_bound.py) · [Long pulses](../results/sweeps/peak_bound.csv) · [Finite tests](../results/sweeps/peak_finite.csv)

A short excursion sets a level. Can the model preserve exactly that level when smaller excursions recur? This isolates a distinction between two ways to set a time constant. A gate may know the current command, recognize a peak from the last few inputs, and even close completely. If it cannot consult the stored value, it has to decide in advance which levels should overwrite which coordinates.

**Result.** With $d$ independent input-only relaxation channels the infimum worst-case absolute error for a unit-range peak, uniformly over all finite sequences, is exactly $1/[2(d+1)]$. This allows arbitrary continuous decoding of the final states. One adaptive channel can make the error uniformly as small as desired. There is a finite version with either a specified readout sensitivity or an error at final readout. It applies to a class of local Transformer grafts specified below. This is a representation result with chosen weights, independent of any training outcome.

## Model and task

Start $y=0$. For $x\in[-1,1]$, the ideal command projects $y$ onto the interval $[x,x+1]$,

$$
y\leftarrow\min(\max(y,x),x+1).
$$

The state stays in $[0,1]$. At zero it holds, at positive $x$ it takes the larger of $y$ and $x$, and at negative $x$ it takes the smaller of $y$ and $x+1$. This is a shifted play operator. Restricting to nonnegative commands gives the peak. The lower bounds use only this restriction. The upper bounds handle the full reversing task.

Each independent channel starts in $[0,1]$ and uses

$$
z_i\leftarrow(1-p_i)z_i+p_i v_i,\qquad 0\le p_i,v_i\le1.
$$

The coefficients are arbitrary functions of the current input, including duration. They can be discontinuous. They can also depend on a fixed number $K$ of recent input tokens, with the same rule at every position. They cannot inspect any stored channel, the absolute position or the future. The final estimate is a fixed continuous function of the resulting vector and the last $K+1$ inputs. In particular the decoder cannot use an unbounded gain increasing with sequence length. A channel with fixed bounded range can be rescaled to this convention. The theorems count the channels across **all** persistent paths.

Take an event $E(x)$ to be the input $x$ followed by at least $K+1$ zeros. Prepend the same zeros before the first event. All durations are fixed and identical. This gives every event the same incoming local context. Composing the individual updates over that event gives another coordinatewise relaxation, since the product of all retentions is the new retention and the remaining weights sum to one minus that product. The event's coefficients depend only on $x$. The true state still takes the commanded projection. This reduction allows finite convolutions, differencing and local attention before the gate.

## The long-pulse bound

Take $n$ levels $x_j=j/(n-1)$ for $0\le j<n$. Form one word per level,

$$
0^{n-1-j}\ j\ (j-1)\ \ldots\ 1\ 0 .
$$

The descent includes each index from $j$ down to zero once, including when $j=0$. Each symbol stands for $R$ repetitions of its event. The $n$ words have equal length and identical terminal local input. Their correct answers are $x_j$.

Fix the network and let $R$ tend to infinity. Each event now either retains an incoming coordinate ($p_i=0$) or writes its own value ($p_i>0$). Let $W_j$ be the set of coordinates written by event $j$. Compare adjacent words for peaks $j-1$ and $j$. The suffix writes every coordinate in $\bigcup_{k<j}W_k$. It also erases any effect from the differing count of leading zeros. Thus a change in limiting memory is possible only when $W_j$ contains a coordinate outside the earlier union. Each coordinate can appear for the first time only once.

There are at most $d$ changes across the sorted test, even if the decoder is nonlinear. Continuity is needed to pass from convergence of the states to convergence of their predictions. For $n=d+2$ some adjacent pair must agree in the limit. Their correct answers differ by $1/(d+1)$. The supremum error over finite words is therefore at least half this number. If every channel writes on zero, **all** limiting predictions coincide.

There is also a sharp root mean square comparison for any $n$. A constant prediction on a consecutive block of $s$ levels minimizes squared error at its mean. The unnormalized sum there is $s(s^2-1)/[12(n-1)^2]$. By convexity divide the $n$ indices as evenly as possible among $k=\min(n,d+1)$ blocks. Write $n=kq+r$, $0\le r<k$, and $F(s)=s^3-s$. The best limiting **mean squared** error is

$$
\frac{(k-r)F(q)+rF(q+1)}{12n(n-1)^2}.
$$

To attain it, assign a threshold to every internal block boundary. Write one above that boundary and retain below it. The resulting prefix of ones identifies exactly the block of the maximum. A linear decoder with an intercept can return its mean. These references permit an arbitrary hand-designed encoder and decoder.

## Matching upper bound for arbitrary histories

Take thresholds $t_i=i/(d+1)$, $1\le i\le d$. For any interval $[a,b]=[x,x+1]$ set the channel to one if $a>t_i$, set it to zero if $b<t_i$, and otherwise retain. Initially set all channels to zero. Inductively every threshold strictly below the true value has a one and every threshold strictly above it has a zero. Either choice at equality is safe. Return $(1/2+\sum_i z_i)/(d+1)$. The maximum absolute error is at most $1/[2(d+1)]$.

The same infimum holds with continuous input-only rates and a minimum duration $T>0$. Use the differential equation

$$
\dot z_i=\kappa[a-t_i]_+(1-z_i)-\kappa[t_i-b]_+z_i.
$$

The two rates are never positive simultaneously. Fix $\eta>0$. If the final value lies above $t_i+\eta$, the last upward crossing required $a>t_i+\eta$ for at least $T$. No subsequent input could pull the state below that margin without another crossing. Thus $z_i\ge1-\exp(-\kappa T\eta)$. The symmetric bound applies below $t_i-\eta$, including the case with no prior excursion. Sandwich the decoded value between the two threshold counts for $y\pm\eta$, allowing $\exp(-\kappa T\eta)$ additional error. This gives total error at most

$$
\frac1{2(d+1)}+\eta+\exp(-\kappa T\eta).
$$

Choose $\eta$ arbitrarily small, then choose $\kappa$ sufficiently large. So allowing exact zero rates helps considerably over strictly positive bounded relaxation, yet a finite bank still has a resolution limit.

## One state-dependent rate

Use [the Adaptive law](stick_pilot.md) on $h=y/2$, initialized at zero, with center $c=x/2+1/4$, slope 2 and offset $-1/2$. This is a legal scalar instance of the dynamics. It uses a specified encoder of the input. The inverse time constant $[2|c-h|-1/2]_+$ depends on the stored value. The full stationary interval, in $y$ units, is $[x,x+1]$. There is no other memory.

While outside this interval, the distance $u$ to its nearer boundary solves $\dot u=-u(1/2+u)$. Consequently

$$
u(t)=\frac{u(0)e^{-t/2}}{1+2u(0)(1-e^{-t/2})}.
$$

The trajectory never overshoots. When already inside, it stays fixed. The difference from the ideal projection after **any number** of commands of duration at least $T$ is at most $e^{-T/2}$. To see why the error cannot accumulate, take the incoming estimate below the next interval. If the ideal incoming state is also below it, both aim at the same boundary and the new error is bounded by the displayed formula with $u(0)\le1$. If the ideal input lies above the lower endpoint, the estimate increases and the ideal value cannot increase, preserving their order. The previous error cannot grow. Use the symmetric argument above the interval, and nonexpansiveness of projection when the estimate starts inside. Induct from zero. The same argument works for repeated unit pulses with neutral gaps, because $x=0$ leaves the entire allowed range fixed. At a fixed minimum duration multiply slope and offset by the same factor to speed up settling without changing the interval.

For 64 independent channels on 130 equally spaced levels, the limiting RMS lower bound is $1/258$ or about .003876. The specified liquid channel reaches .0000813 RMS with 16 unit pulses per level in the [numerical check](../results/sweeps/peak_bound.csv). These figures compare a limit and a finite example. They do **not** rule out a better input-only model at 16 pulses. The next construction gives a finite guarantee.

## Finite indistinguishability with bounded sensitivity

Take $m=d+1$, levels $x_j=j/m$, and a number $\delta\in(0,1)$. Let $R$ be the smallest positive integer with $(1-\delta)^R\le\delta$. Test $m$ pairs, one for each $j=1,\ldots,m$.

* The initial event is $E(x_j)$ on one sequence and $E(x_{j-1})$ on the other.
* The suffix is identical within the pair. Give each lower event $E(x_{j-1}),\ldots,E(x_0)$ in descending order, $R$ times apiece. Pad the rest of the suffix with $R(m-j)$ more zero events.

Both correct answers are the initial peaks. Every word uses $1+mR$ events. The first event here is **one** copy, unlike the previous grid. An event can itself contain a pulse train. Its net write probability incorporates all the constituent transitions.

For every coordinate, mark the first level (in increasing order starting at zero) at which its net $p_i$ exceeds $\delta$, if any. At least one positive level $j$ is unmarked since there are only $d$ coordinates. In that pair every coordinate obeys one of two restrictions.

1. If no earlier level was marked for this coordinate, both initial probabilities are at most $\delta$. From the common initial value $z$, both outcomes lie in $[(1-\delta)z,(1-\delta)z+\delta]$. Later common events cannot increase their distance.
2. Otherwise a lower level wrote with probability above $\delta$. That level occurs $R$ times in the common suffix. The final difference in this coordinate is at most $(1-\delta)^R$ even if the initial difference was one.

So there is a pair within $\delta$ in the maximum norm **simultaneously in all coordinates**. This implies two separate performance bounds.

* If the readout has Lipschitz constant at most $L$ for this norm, some absolute error is at least $(1/m-L\delta)/2$. A terminal side path changing predictions by at most $\gamma$ for fixed state subtracts at most $\gamma/2$ from this bound.
* Allow a perturbation of at most $\delta/2$ per channel **once at final readout**. An adversary can present the midpoint to both sequences, forcing error at least $1/(2m)$ even for an arbitrary decoder. In the liquid example perturb the normalized state $y=2h$ by the same amount. Reading this one number directly costs at most $e^{-T/2}+\delta/2$ including dynamical error.

With $d=8,\ \delta=1/32$, $R=110$. The 991-event words force worst-case error at least .02430 for $L=2$ or .05555 with final readout uncertainty of 1/64. Using duration 16 or sixteen unit pulses in each event, the liquid bounds are respectively .000336 and .015961. For $d=64$ and $\delta=1/256$ the test takes 92,106 events. It forces at least .003786 with $L=2$ or .007692 with readout uncertainty. The single-channel bounds are .000336 and .002289. The [finite results](../results/sweeps/peak_finite.csv) use integer comparisons for $R$ and bound $e^{-8}$ by the reciprocal of the first 41 Taylor terms for $e^8$.

This finite result needs a sensitivity or precision assumption. For example, on nonnegative inputs with at most $N$ tokens, take a single channel initialized at zero, target one and per-token retention $\exp(-e^{\beta(x-1)}/N)$. Decode

$$
1+\log\!\left(-N\log(1-z)\right)/\beta .
$$

For any nonempty sequence this is $\beta^{-1}\log\sum_i e^{\beta x_i}$, between the maximum and that maximum plus $\log(N)/\beta$. It admits a continuous extension from the reachable compact interval to $[0,1]$ by clamping the readout argument. Taking $\beta$ large fits any fixed finite maximum test to arbitrary accuracy in exact arithmetic. It can require extreme readout sensitivity.

## Scope and prior work

The result covers a Transformer with a local finite-window coefficient network, one diagonal relaxation bank, and a terminal decoder of its current states and recent inputs. It also covers several such banks in parallel, with $d$ their **total** number of coordinates. For the limiting result alone, the readout may include additional context converging to the same value across the test words, if the joint decoder is continuous. For example, with the raw keys and strictly positive exposure of [interval attention](interval_attention.md), an increasingly long final zero event suppresses the earlier attention mass. Do not use the finite bound for unrestricted attention or for unbounded readout sensitivities.

The argument does not cover a second relaxation whose rates read the first recurrence, coupled matrix dynamics, arbitrary GRUs, or a global maximum in attention. Hard clipping computes the ideal map with one scalar too. A state-dependent target could implement the same vector field with a different clock. This separates state-dependent motion from independent input-only relaxation. It does not establish a unique mechanism across all recurrent models.

There is a classical relationship between [play and Preisach models](https://www.mdpi.com/1996-1944/16/6/2422), including discretization with memory elements. See also the [fast-slow formulation of generalized play](https://epubs.siam.org/doi/10.1137/17M1110584). Reservoir universality results have different hypotheses, for example [fading memory](https://www.jmlr.org/papers/v25/23-1075.html). A true peak can remain undiminished after arbitrarily many neutral steps. Here the write-pattern proof allows exact retention and an arbitrary nonlinear decoder. We claim no priority for the underlying operators or for memory via thresholds.
