# A single calibration record at one cadence suffices

14 December 2026 UTC. We can remove both the external reset **during calibration** and the known gain in the [three-regime result](graded_pulses.md). We pay a constant factor in the number of commands. Simply waiting for the actuator to settle between probes would lose a logarithm. The key is to return approximately to rest and then **measure the error in the return**. The next experiment can move with that offset.

## Experiment and result

Use the [one-volume pipe](volume.md), with $\dot z=g(u-z)$ and speed $1+cz$. Fix $0<a<L$, $B>0$, $0<c_-\le c_+<1$, and $h>0$. Assume $g(0)=0$, $a\le g'\le L$ and $g'$ is $B$-Lipschitz on $[-2,2]$. This domain covers switches between any two permitted calibration drives. The gain $c\in[c_-,c_+]$ is unknown.

* Start with an empty pipe and $z=0$. Issue at most $N$ commands of length $h$ on **one uninterrupted trajectory**. Each command holds a drive $|u|\le1$ and supplies tracer one. Receive only the interval mean of outgoing tracer flux with arbitrary error of magnitude at most $\epsilon$. Choose each drive using earlier readings and possibly private randomness. No state measurements are available.
* Freeze the predictor before receiving test commands. Prediction starts in a fresh pipe at rest, with $|u|\le1/2$, signed tracer of magnitude at most one, durations at least $\tau$ and arbitrary horizon. No test observations are supplied. Use either the maximum absolute error over tokens and tracer signs, or the root of expected token mean squared error for independent fair tracer signs. Average loss over calibration randomness, then take the supremum over plants, schedules, lengths and permitted calibration errors.

Let $\rho=\max(N^{-1},\epsilon^{1/3})$. For $\rho$ sufficiently small and $0<\tau\le1$, both minimax losses have order
$$
 \boxed{\displaystyle \min\{1,\rho^2/\tau,\rho^3/\tau^2\}.}
$$
Constants can depend on the fixed parameters only. Even a learner with known gain, optional resets to the initial conditions, arbitrary signed calibration tracers of magnitude at most one and variable command durations bounded below by a fixed positive number obeys the lower bound. Each held drive and tracer pair counts as a command, including any unobserved ones. This restriction matters.

## Constructive upper bound

Use $F(r)=h^{-1}\int_0^h\phi_t(r)\,dt$ and $q(r)=r-\phi_h(r)$, where $\dot\phi=-g(\phi)$ starts at $r$. A command beginning in state $z$ and holding $u$ has
$$
 \bar z = u-F(u-z),\qquad z^+=z+q(u-z).
$$
Both maps $F,q$ vanish at zero and have uniformly Lipschitz derivatives with strictly positive lower bounds [as shown here](two_pulse.md). In particular $q'\ge p=1-e^{-ah}$. All states stay in $[-1,1]$. Write $E=\rho^3$, $D=\sqrt E$ and $K=\lceil \log(1/E)/(ah)\rceil$.

### Recover gain and a local observer

Prefill with $\lceil1/h\rceil$ zero drives. From then on the true flux mean is $1+c\bar z$. Hold drive one for $K+1$ commands. On the last one $|1-\bar z|\le E$ by contraction. Subtract one from this reading and clip to $[c_-,c_+]$ to get $\hat c=c+O(E)$. Hence converting subsequent readings by $(Y-1)/\hat c$ gives all actuator means to $O(E)$, uniformly even under systematic errors.

Holding zero for $K$ commands brings any state within $E$ of zero. After such a wash, use one drive $D$. Subtract its observed mean state from $D$ and divide by $D$. This estimates
$$
 A=F'(0)=\frac{1-e^{-s}}s,\qquad s=hg'(0)
$$
to $O(D)$ by Taylor's theorem and $E/D=D$. Project to the attainable range and invert this formula on $[ah,Lh]$. Its derivative is strictly negative and bounded away from zero on this compact interval. The resulting $\hat b$ estimates $b=e^{-s}=\phi_h'(0)$ to $O(D)$.

Now whenever $|z|\le C D$, one zero command gives $\bar z=A z+O(D^2)$ and $z^+=b z+O(D^2)$. The **end** state estimate $(\hat b/\hat A)(Y-1)/\hat c$ thus has error $O(E)$. Only an approximate return is needed to use it.

### Learn an approximate steering rule

Use a uniform grid on $[-1,1]$ with $\lceil D^{-1/2}\rceil$ panels per side. Before each pair $(r,0)$ wash for $K$ commands. The first mean gives $F(r)=r-\bar z_1+O(E)$, and the second gives $F(-q(r))=-\bar z_2+O(E)$. Here and below reported means include conversion errors.

First interpolate $F$ linearly. Estimate each $q(r)$ by negating the inverse interpolation at $-\bar z_2$ and interpolate those estimates linearly too. Use the [anchored minimum slope projection](two_pulse.md#a-second-order-estimator-from-noisy-averages) before each interpolation, with slopes $(1-e^{-Lh})/(Lh)$ and $p$, respectively, and extend inverses constantly outside their ranges. Projection preserves nodal error bounds, interpolation adds $O(D)$ by the Lipschitz derivative bounds and inversion multiplies errors by at most a fixed constant. Denote the resulting $O(D)$-accurate tables by $F_0,q_0$. This stage costs $O(\rho^{-3/4}\log(1/\rho))=o(N)$ commands.

### Get an accurate origin at constant cost per probe

From any state issue $K_0$ zero commands, with $K_0$ fixed so $e^{-ahK_0}\le p/8$. The final state $z$ satisfies $|z|\le p/8$. From the **last** mean, put
$$
 r_0=F_0^{-1}(-\bar z),\qquad \tilde z=q_0(r_0)-r_0.
$$
The true initial residual of that command is in $[-1,1]$, so $\tilde z=z+O(D)$. Put $s_0=q_0^{-1}(-\tilde z)$ and issue the single drive $\tilde z+s_0$. For small enough $\rho$ the inverse is interior, $|s_0|\le1/2$ and the drive is admissible by the slope and anchor of $q_0$. The new state obeys
$$
 z+q(s_0+\tilde z-z)=z-\tilde z+O(D)=O(D).
$$
Apply one zero command with the local observer. The upcoming state $z_0$ satisfies $|z_0|=O(D)$ and we know $\hat z_0=z_0+O(E)$. Each use starts with a uniform bound from any history, so these errors do not accumulate.

### Translate the measurement pair

Take $M=\lfloor1/[16(K_0+4)\rho]\rfloor$ and the $4M+1$ graded nodes from the [interpolation proof](graded_pulses.md#interpolate-the-two-curves). At each interior node $r$, use the preceding return and issue the drives
$$
 (r+\hat z_0,\ \hat z_0).
$$
Every interior node is at least $1/(2M)$ from either endpoint. This dominates $O(D)$ for small $\rho$, so the commands stay in range. At the two endpoints instead wash for $K$ commands and use $\hat z_0=0$. The first residual is $r+O(E)$ and the second is $-q(r)+O(E)$. In both cases
$$
 r+\hat z_0-\bar z_1=F(r)+O(E),\qquad
 \hat z_0-\bar z_2=F(-q(r))+O(E).
$$
The total cost is at most $(4M+1)(K_0+4)+o(N)\le N$ for large enough $N$ and small enough $\rho$.

We have reproduced the input to the graded estimator with $M\asymp\rho^{-1}$ and $O(\rho^3)$ nodal error. That proof gives state error $O(\min(\rho^2,\rho^3/\tau))$ for the entire test. The gain error adds $O(E)$ to speed error, absorbed since $\tau\le1$. The [transport inequality](two_pulse.md#why-the-accuracy-bound-does-not-grow-with-elapsed-time) and bounded flux give the claim.

## Lower bound even with richer calibration

Fix any admissible gain and use the linear field and localized reciprocal-field perturbation in the [graded lower bound](graded_pulses.md#calibration-cannot-see-a-narrow-band), extending the linear background over $[-2,2]$. During calibration let $h_*>0$ be a constant lower bound on command length.

**Finite budget.** Mark both residual endpoints of every baseline command. There are at most $2N$ marks. At least half of $4N$ disjoint candidate bands of width comparable to $1/N$ are untouched. On each untouched band both moments vanish over every full crossing. Thus the terminal state and the **whole volume increment** of each command agree. The tracer input is constant per command. In cumulative volume coordinates the input boundaries and output boundaries shifted back by one unit all agree. Every mean flux consequently agrees, including a partially observed front or a mixed tracer window. The same holds after a reset. Induction applies to adaptive choices, with private randomness fixed.

**Finite precision.** For any held command starting in a common state, the perturbed field differs by $O(\ell^2)$ for at most $O(\ell)$ time, since the band of width $\ell$ is bounded away from zero. Comparison with the linear field gives $O(\ell^3)$ discrepancy throughout the command. Inherited state error contracts by at least the factor $e^{-ah_*}$ over every complete command. Summing the geometric series gives $O(\ell^3)$ speed discrepancy uniformly along any calibration trajectory. Apply the transport inequality with speeds in $[1-c_+,1+c_+]$ and minimum duration $h_*$. Even arbitrary bounded tracer commands give mean differences at most $C\ell^3$. Taking $\ell=k\epsilon^{1/3}$ with small fixed $k$ permits exact baseline answers throughout.

Use the larger band scale. The [alternating test and randomized argument](graded_pulses.md#a-drive-that-detects-partial-as-well-as-full-crossings) now apply unchanged. Both plants face the same prediction inputs for each band, and the required test horizon is at most eight. This proves the lower bound.

The calibration is active. It uses a known translation law, known bounds, a controllable tracer, and a new empty start at prediction. Passive logs, free changes of input between measurements, continuous observations and adaptation to known test commands are different problems. The proof concerns information and exact arithmetic. It gives no training guarantee for an attention model or a learned recurrent cell.


## A shorter return on average

The experiment below uses a simpler variant of the return step. Instead of steering toward zero, **hold at the estimated state**. The room left by the next amplitude determines how far to return first.

At each interior node $r$ let $d=1-|r|$. Issue $K_r=\lceil\log(2/d)/(ah)\rceil$ zeros. Compute $\tilde z$ from the last zero mean by the same coarse inversion. Now $|z|\le d/2$ and $\tilde z-z=O(D)$. Hold $\tilde z$ for one command. Its initial residual is $O(D)$, hence
$$
 \hat z_0=\tilde z+(\hat b/\hat A)(\bar z-\tilde z)
$$
is accurate to $O(E)$. Both $\tilde z$ and $\hat z_0$ lie within $[-d,d]$ for small $\rho$ since $d\ge1/(2M)$. Use the translated pair as before. At the two endpoints keep the long wash.

The sum of $K_r$ is $O(M)$ even though the individual values are unbounded. On each half, counting nodes from the outer endpoint, the $j$th interior distance is at least $j/(2M)$ because $x^{3/2}\le x$ on $[0,1]$, including the arithmetic midpoints. The sum of $\log(2M/j)$ for $1\le j\le2M$ is at most $2M$ by integral comparison. This proves the same rate with $M$ a sufficiently small fixed multiple of $1/\rho$. All counts may be fixed before calibration. Only the drives of the local observer and the translated pairs need to be chosen from earlier readings.
