# One changed duration, then a logarithmic number of ordinary commands

15 December 2026 UTC. Start with [the hidden coefficient](return_timing.md). At nominal timing **all** training lengths carry zero information about $\lambda$. Here just one return can be shortened by a small amount. What is the value of extra perfectly timed letters?

There are two different ways to read the effect. One accumulates motion in the auxiliary coordinate and looks inside the final return. The other converts a much smaller effect into an angular displacement and amplifies it by ordinary compositions. Its sensitivity grows at the golden ratio per letter. It can erase the entire advantage of measuring inside the return.

## Statement

Use $\lambda\in[0,1]$, fixed integer $d\ge1$, known dynamics apart from $\lambda$, and at most $L$ letters after choosing the two initial angles. One return per trajectory may use any duration in $[\arccos\varepsilon,\pi/2]$. All others have duration $\pi/2$. The measurement is the noisy real part of $zv$ with independent $N(0,\sigma^2)$ noise. Each observation starts from a reset. Allow adaptive commands and observation times based on earlier observations. In the end design, observe at a letter boundary. In the other design allow an interior time of a return as well. The last design gains no further information by scheduling another command after the measurement.

Let $\phi=(1+\sqrt5)/2$, $s=\varepsilon^{2d+1}$ and define the two scales
$$
 B_E=s\phi^L,\qquad B_I=s\phi^L+L\varepsilon^{2d}.
$$
Fix any $C_0>0$ and consider $2\le L\le C_0\log(1/\varepsilon)$ for small $\varepsilon>0$. All constants may depend on $C_0,d$.

* In the respective designs the **maximum absolute derivative** of the noiseless position in $\lambda$ has order $B_E$ or $B_I$, uniformly in the true coefficient. This is a local statement even if the derivative grows beyond one.
* For $B_E$ at most a sufficiently small fixed constant, the **minimax MSE** for estimating $\lambda$ with $N$ measurements has order $\min(1,\sigma^2/(NB^2))$, using the corresponding $B$. This also holds for predicting the noiseless endpoint at the fixed two-letter extrapolation target in the earlier note.
* For distinguishing 0 from 1 with at most 10% maximum error, throughout the range of lengths, the required number of independent observations has order $\max(1,\sigma^2/\min(1,B^2))$. If $B_E$ is large, use a shorter word. No assertion of global inversion of a many-turn phase from a single observation.

The interior measurement has a sample advantage of order $(1+L/(\varepsilon\phi^L))^2$ in the unsaturated regime when the required sample counts exceed one. The designs catch up around $L=\log_\phi(1/\varepsilon)+\log_\phi\log(1/\varepsilon)+O(1)$. A single altered interval permits **constant** separation of the two laws by $(2d+1)\log_\phi(1/\varepsilon)+O(1)$ letters. These conclusions require arbitrarily precise preparation angles and perfectly timed later commands. Their physical precision cost can be high.

## Proof

### Controlling the transverse motion

Before the one altered return, motion and measurements are independent of $\lambda$. Reindex so the shortened return starts the word and exchange the names of $z,v$ so this letter is 0. Absorb preceding perfect swaps in the preparation angles. At the end of this letter, with $e$ the cosine of its return time,
$$
 z=\sqrt{1-e^2}\exp(i(\theta+\psi)),\quad v=\exp(i\psi),\quad
 w=e\exp(i\theta),\qquad 0\le e\le\varepsilon.
$$
At all remaining boundaries, uniformly in the two angles, with $P_a=|a|^2$,
$$
 |w|\le 2\varepsilon,\quad
 P_z=1-e^2+O(L\varepsilon^3),\quad P_v=1+O(L\varepsilon^3),\quad
 \big|\,|w|-e\,\big|=O(L\varepsilon^2).
$$
Indeed, while $|P_z-1|,|P_v-1|\le 2\varepsilon^2$ and $|w|\le2\varepsilon$, at every subsequent full return $C=O(\varepsilon^2)$ and $S=1+O(\varepsilon^4)$ in the formula
$$
 x'=S\xi x-Cw,\qquad w'=S\bar\xi w+Cx,\qquad \xi=y/|y|.
$$
The change in $P_x$ is $O(\varepsilon^3)$ and in $|w|$ is $O(\varepsilon^2)$. Summing closes the bounds since $L\varepsilon\to0$.

### Derivatives

Use a dot here for the derivative in $\lambda$. At boundary $j$ write $f_j$ for the two phase derivatives of $(z,v)$, $F_j=\|f_j\|_2$ and $D_j=|\dot P_z|+|\dot P_v|+\varepsilon|\dot w|$. Both vanish at $j=1$. The update has the form
$$
 f_j=A_{b_j} f_{j-1}+\mathbf e_{b_j} h_j,
$$
where the matrices are the [two shears](shears.md) and $\mathbf e_b$ selects the changing angle. With unsubscripted quantities from the preceding boundary,
$$
 D_j\le(1+K\varepsilon)D+K\varepsilon^2 F+Ks,\qquad
 |h_j|\le K(s+\varepsilon D+\varepsilon^3 F).
$$
To check these bounds, $|\dot C|\le K(D+\varepsilon^{2d})$ and $|\dot S|\le K\varepsilon^2(D+\varepsilon^{2d})$. Differentiate the squared modulus of $x'$ including the cross term. In that term $\dot C$ multiplies $w$, $C$ multiplies $\dot w$ and changing a phase costs $O(\varepsilon^3 F)$. The unchanged leading term is $P_x$. In $\varepsilon\dot w'$ the leading multiplier has norm at most one, and differentiation of $\bar\xi$ costs $O(\varepsilon^2 F)$. For the phase, differentiate
$\arg(1-Cw/(S\xi x))$. Both $S$ and $|x|$ are bounded below. This gives the second bound, including the explicit $s$ term from $\dot C$.

Each shear has Euclidean operator norm $\phi$. Let $M=\max_{j\le L}F_j/(s\phi^j)$. Iterating the first bound and summing the geometric series gives $D_j\le K's(j+\varepsilon^2 M\phi^j)$. Substitution in the phase estimate and summation with weights $\phi^{-j}$ give $M\le K''(1+\varepsilon^3 L M)$. Thus
$$
 F_j\le K s\phi^j,\qquad D_j\le K s(j+\varepsilon^2\phi^j).
$$
These bounds imply the endpoint upper bound. For an interior measurement $C,S$ and their derivatives in their angle are bounded by one. Differentiating the observation costs at most $K(F+D/\varepsilon+\varepsilon^{2d})$, proving the other upper bound.

### Ensuring that later corrections cannot cancel the angular signal

Use $e=\varepsilon$, the alternating word starting with 0, and $\psi=\pi/4$. At step 2, $w/(\xi x)=\varepsilon\exp(-2i\psi)$. The leading contribution in $h_j$ from the explicit change of the angle is
$$
 \frac\pi2 |y|(P_y-1)^d\,\mathrm{Im}\frac{w}{\xi x}.
$$
Indeed differentiating the cotangent $C/S$ introduces a factor $1/S^2=1+O(\varepsilon^4)$, and the denominator of the log derivative is $1+O(\varepsilon^3)$. All other terms cost at most $K(\varepsilon D+\varepsilon^3 F)$, evaluated at $j-1$. Their sum and the two factor errors, weighted by $\phi^{-j}$, are $o(s)$ by the derivative bounds.

Consequently the leading term at step 2 is $-(-1)^d(\pi/2)s(1+o(1))$, independently of $\theta,\lambda$. At later even steps its magnitude is at most $(\pi/2)s(1+o(1))$ and at odd steps it is $o(s)$ by the bounds on $P_v$. All these error bounds are uniform. In the final sum of angles the coefficient of $h_j$ is the Fibonacci number $F^{\rm fib}_{L-j+2}$ with $F^{\rm fib}_1=F^{\rm fib}_2=1$. This follows by adding the other coordinate at each alternating step. The sum of the coefficients at even $j\ge4$ is at most $F^{\rm fib}_{L-1}$ by the Fibonacci recurrence, and at most $2F^{\rm fib}_L/3$ when $L\ge3$. For $L=2$ it is zero. The terms neglected in the weighted sum are $o(s\phi^L)$. Hence the derivative of the final angle has a constant sign and magnitude between two positive multiples of $s\phi^L$.

The derivative of the product magnitude is at most $K s(L+\varepsilon^2\phi^L)$. It does not interfere with measurement at quadrature. For any reference coefficient one can set the final phase sum to $\pi/2$ modulo a turn by varying $\theta$. At zero perturbation its degree in $\theta$ is a positive integer, and the entire homotopy through perturbation sizes has nonzero product at the final boundary. Thus this circle map is onto. For $s\phi^L$ small enough, fixing quadrature at $\lambda=0$ keeps the phase close enough to quadrature for **all** coefficients. The ratio $L/\phi^L$ is bounded, so the radial contribution times the cosine can be made less than half the angular contribution. This gives the uniform monotone observation required for inversion.

### Measuring the auxiliary motion with one scalar

Take instead $\theta=\psi=0$ and the same alternating word, observing halfway through the last return. All components are real and $z,v$ stay positive. The phase derivatives vanish. Thus $D_j\le Kjs$ and $|\dot x|\le K Ls$ at the preceding boundaries. In a full return
$$
 \dot w'=\dot w-\tfrac\pi2(-1)^d\varepsilon^{2d}\mathbf1_{\{j\ {\rm even}\}}
             +o(\varepsilon^{2d}).
$$
The error is uniform. The derivative through $P_y$ is $O(Ls)$, the powers are as above, and terms from $S-1,\dot S$ and $C\dot x$ are smaller. At the final partial return $t=\pi/4$ the term $-C\dot w$ contributes with magnitude asymptotic to $\cos(t)(\pi/2)\lfloor(L-1)/2\rfloor\varepsilon^{2d}$. Differentiating the last sine adds, with the same sign, $t\cos(t)\varepsilon^{2d}$ when $L$ is even. Other terms have order $o(L\varepsilon^{2d})$. This includes $L=2$, where the second contribution alone suffices. The observation derivative has order $L\varepsilon^{2d}$, with one sign throughout the coefficient interval.

### Statistical conclusion

Use the larger available construction. Averaging, clipping to its range and inverting gives the squared error upper bound. The uniform derivative bounds and the Gaussian chain rule give the matching two-point lower bound as in the [fixed-length proof](return_timing.md). At large $B_E$ use the largest shorter length still satisfying the small-constant condition. The resulting gap stays bounded below by a positive constant since successive scales differ by a factor of $\phi$. The signal is bounded by one for every design by conservation of energy, so the necessary number of labels also has the stated order for binary testing. This completes the proof.
