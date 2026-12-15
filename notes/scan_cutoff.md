# A Gaussian transition in the number of parallel passes

15 December 2026 UTC. The [pulse study](interference_passes.md) compares feedback with an iteration of linear scans. The iteration always recovers one more run per pass, but it can also become accurate much earlier. Here is an explicit limiting error curve for this particular algorithm. There is also a two-pass construction that takes a different approach to the same prediction problem.

## A fixed physical system and an increasing horizon

Use the [bounded exchange flow](shears.md) with return generator multiplied by
$$
 G(P)=1+\lambda(P-1),\qquad 0\le\lambda\le1,\quad P=|y|^2.
$$
Start $z=1,v=\exp(i\pi/4),w=0$. Issue $n$ alternating letters starting with zero. Set $T=\pi/2$. Shorten **only the first** return to $\arccos e$, keeping all others at $T$. Write $\phi=(1+\sqrt5)/2$. Take
$$
 n=6m+1,\qquad e=e_n=(b\phi^{-n})^{1/3},\qquad 0<b\le1 \text{ fixed}.
$$
All commands and the state stay bounded. The initial angles are fixed independently of $n$. The observable is the real part of $zv$ after the last command.

For comparison, start the [linear scan iteration](interference_passes.md) with the nominal angles and the command-based power estimates. After the first command the estimates of the two squared magnitudes are $1-e^2,1$ forever. At pass $p\ge1$, supply the held coordinate $f$ just before each letter from pass $p-1$, taking $P=|f|^2$. In the new pass apply to the current $(x,w)$ the matrix
$$
 \begin{pmatrix}S f/|f|&-C\\ C&S\bar f/|f|\end{pmatrix},\qquad
 (C,S)=(\cos,\sin)(t |f|G(|f|^2)),
$$
with the unchanged third coordinate carried along. Use the continuous matrix at $f=0$. Its entries are known before the scan starts. The first letter is exact in every pass. Read the actual final $z,v$ from the new pass. Denote this prediction by $Y_n^{(p)}$, and the original nonlinear response using its own current spectator by $Y_n^*$.

**Result.** Write
$$
 D=\frac{b\,T(\lambda+1/2)}{\sqrt5(1-\phi^{-6})},
 \qquad
 \mu=\frac1{\sqrt5},\qquad \nu^2=\frac4{5\sqrt5}.
$$
For positive integers $p_n$ such that $(p_n-\mu n)/(\nu\sqrt n)\to a$, including $a=\pm\infty$,
$$
 \boxed{\qquad Y_n^*\longrightarrow -\sin D,\qquad
 Y_n^{(p_n)}\longrightarrow -\sin(D\Phi(a)).\qquad}
$$
Here $\Phi$ is the standard normal CDF. In particular every fixed pass count converges to zero at these lengths. The nonlinear response stays a positive distance from zero. Any limiting pass fraction below $1/\sqrt5$ has the same failure, and any larger fraction is sufficient. The intermediate regime has width proportional to $\sqrt n$. For the indicated range of $b,\lambda$, $0<D<\pi/2$, so convergence to the correct response requires the standardized pass count to tend to $+\infty$.

This is a statement about the **choice of scan**, not a depth lower bound for all algorithms. Two affine scans with a phase correction suffice for vanishing error, as shown below. The comparison counts scans across tokens. It says nothing by itself about elapsed time, memory bandwidth or fixed-precision implementations.

## Proof

### 1. Control of the off-diagonal terms

Uniformly over every pass and the full trajectory, after the first step and through the $n$ letters,
$$
 |w|\le 2e,\quad
 |z|^2=1-e^2+O(ne^3),\quad |v|^2=1+O(ne^3).
$$
Indeed assume through time $j-1$ that $|w|\le2e$ and both power deficits are at most $2e^2$ in absolute value. Include pass zero in the power bounds. At a nominal return $C=O(e^2)$ and $S=1+O(e^4)$. A step changes the selected power by $O(e^3)$ and the auxiliary modulus by $O(e^2)$. Induct on **time**, simultaneously for all scan layers. Summation closes the argument because $ne\to0$. The same estimates apply to the true recurrence.

Lift each angle continuously by recording its nominal shear plus a small correction on each letter. At a later letter $j$ in pass $p$ the newly selected angle is the old one plus the previous pass's incoming spectator angle, plus
$$
 h_j^{(p)}=\arg\left(1-\frac{Cw}{S(f/|f|)x}\right),\qquad
 |h_j^{(p)}|\le K e^3.
$$
Use the principal angle of the expression near one. Here $x,w$ are from the current pass immediately before the update. The full recurrence has the same formula with its own spectator. For any $p\ge j$ the two injections $h_j^{(p)}$ and $h_j^*$ are identical, by the [run induction](interference_passes.md). The first letter needs no injection.

### 2. Computing the first injections

Let $\Theta_i$ denote the sum of the **nominal** two angles just after letter $i$, with $\Theta_0=\pi/4$. With Fibonacci numbers $F_0=0,F_1=1$, here $\Theta_i=F_{i+2}\pi/4$. At any fixed $j\ge2$ as $n$ grows, $w_{j-1}/e$ on the true path approaches $\exp(-i(\Theta_{j-1}-\Theta_1))$. Initially $w_1=e$. The subsequent leading multiplier in the auxiliary coordinate is the conjugate spectator phase, whose argument is minus the change of the nominal phase sum.

At even $j$ the held coordinate is $z$ so $C/e^2\to T(\lambda+1/2)$. At odd $j$ it is $v$ so $C/e^2\to0$. Therefore for even $j$,
$$
 e^{-3}h_j^*\longrightarrow
 -T(\lambda+1/2)\sin\big((1-F_{j+1})\pi/2\big).
$$
This equals $T(\lambda+1/2)$ when $j\equiv2\pmod6$ and zero otherwise, by the Fibonacci recurrence modulo four. For odd $j$ the limit is zero. Also $F_{n+2}\equiv2\pmod8$ whenever $n\equiv1\pmod6$, so the nominal endpoint is at quadrature. These congruences follow by iterating the pair of adjacent residues for 6 and 12 steps respectively.

### 3. How many previous passes does a phase contribution use?

Let $d_j^{(p)}$ be the change from the nominal phase of the coordinate updated at letter $j$, just after that update. Alternation makes the last update of that same coordinate be $j-2$. The spectator was updated at $j-1$. Hence exactly
$$
 d_j^{(p)}=d_{j-2}^{(p)}+d_{j-1}^{(p-1)}+h_j^{(p)},\qquad
 d_j^{(0)}=d_0^{(p)}=d_1^{(p)}=0.
$$
For the true path the two preceding terms both come from that path. The final angular perturbation is the sum at $n$ and $n-1$.

Let $P_{-1}=0,P_0=1,P_\ell=P_{\ell-2}+zP_{\ell-1}$ for $\ell\ge1$, and $R_\ell=P_\ell+P_{\ell-1}$. Powers of $z$ count single-step edges, the edges costing one previous pass. Set $c_{\ell,q}=[z^q]R_\ell(z)$. Expanding the recurrence gives
$$
 d_n^{(p)}+d_{n-1}^{(p)}
 =\sum_{j=2}^n\sum_{q=0}^{p-1} c_{n-j,q}\, h_j^{(p-q)}.
$$
All weights are nonnegative. For the full path the coefficient of $h_j^*$ is $R_{n-j}(1)=F_{n-j+2}$. The sum of weights of all terms with $j>J$, times the bound $Ke^3$, is $O(b\phi^{-J})$, uniformly in $n,p$. Thus we may first consider any fixed finite list of injections.

### 4. The limiting path distribution

For fixed $\ell$, normalize the coefficients of $R_\ell$ by their sum. Let $Q_\ell$ have these probabilities. The recurrence has roots
$$
 r_\pm(z)=\tfrac12(z\pm\sqrt{z^2+4}),\qquad
 P_\ell(z)=\frac{r_+(z)^{\ell+1}-r_-(z)^{\ell+1}}{r_+(z)-r_-(z)}.
$$
Near $t=0$, $\log R_\ell(\exp t)=\ell\log r_+(\exp t)+g(t)+O(c^\ell)$ for a smooth function $g$ and a constant $c<1$, uniformly on a fixed neighborhood. The first two derivatives of $\log r_+(\exp t)=\operatorname{arsinh}(\exp(t)/2)$ at 0 are $\mu$ and $\nu^2$ above. Substitution of $t/(\nu\sqrt\ell)$ and Taylor expansion show directly that the moment generating function of $(Q_\ell-\mu\ell)/(\nu\sqrt\ell)$ converges to $\exp(t^2/2)$. Thus the standardized count converges to the standard normal distribution.

For fixed $j$, the fraction of the coefficients at $q<p_n$ tends to $\Phi(a)$. Moreover any interval of at most $j$ adjacent indices has probability tending to zero. This follows from tightness and continuity of the limit by rescaling. It includes the indices where $1\le p_n-q<j$, the only terms retained in which the injection can differ from the true one. Their total contribution vanishes by the uniform $Ke^3$ bound. We obtain the full limiting phase by summing
$$
 \frac{b}{\sqrt5}\sum_{j=2}^{\infty}\phi^{2-j}
 \lim_{n\to\infty}\frac{h_j^*}{e^3}=D .
$$
The same sum for the iterative approximation is multiplied by $\Phi(a)$. The product modulus tends to one in both cases. Applying the quadrature sensor proves the result.

## An escape using two affine scans

This construction does not need the alternating word or special starting angles. Let the first bit be zero, use arbitrary subsequent bits, angles $\theta,\psi$ and any $n=O(\log(1/e))$ with one shortened first return. Compute all nominal angle pairs by an ordinary two-coordinate scan of shears. Use the nominal sum $\Theta_{j-1}$ to assign the following additive correction to the selected angle on each letter $j\ge2$,
$$
 \widehat h_j=-T(\lambda+1/2)e^3\mathbf1_{\{b_j=1\}}
 \sin(2(\theta+\psi-\Theta_{j-1})).
$$
The condition selects a held $z$. The second affine scan uses the same shears with these additive corrections. Equivalently, scan the angle residual from zero and add it at readout. Use the cosine of the corrected sum.

Uniformly in the angles and word, the absolute endpoint error is
$$
 O(e^2+e^4\phi^n).
$$
To see it, the bounds from the first part give an angle difference from nominal at most $K e^3\phi^j$ by the operator norm of the shear. The auxiliary complex coordinate at $j-1$ differs from $e\exp(i(\theta+\Theta_1-\Theta_{j-1}))$ by $O(j e^2+e^4\phi^j)$. Sum the $O(e^2)$ forcing and bound the phase errors in its rotations by their geometric series times $e$. Also $C=T(\lambda+1/2)e^2\mathbf1_{\{b_j=1\}}+O(j e^3)$. Substitution in the injection formula gives
$$
 |h_j^*-\widehat h_j|\ \le\ K (j e^4+e^6\phi^j).
$$
Propagate these differences by the shears. The sum is $O((e^4+n e^6)\phi^n)$, and ignoring the amplitude costs $O(e^2)$. In particular this approximation is uniformly accurate at the horizon of the theorem, despite the order-one error of the ordinary iterative method with a fixed number of passes.

This construction uses explicit phase structure, the gain or a fitted value of it, a periodic nonlinearity and sufficiently accurate arithmetic. Generic input-dependent affine scans equipped only with a linear readout have [a different limitation](shears.md). The two-pass construction is an upper bound, not an optimality claim about all representations.

## Finite lengths

There is also a finite prediction of the whole transition curve. Replace each $h_j^{(p)}$ in the path expansion by $T(\lambda+1/2)e^3\mathbf1_{j\equiv2\pmod6}$. This replacement has **uniform** error in terminal angle $O(e^4\phi^n)$ for the experiment above, over all $p$. Indeed, the largest phase deviation across all passes obeys the scalar majorant $b_j\le b_{j-2}+b_{j-1}+Ke^3$ and hence is $O(e^3\phi^j)$. The bounds on $w$ and the injection error in the two-scan argument then hold uniformly, including when the spectator comes from the initial guess. Multiply the resulting bounds by the full nonnegative path weights and sum. In particular the finite prediction for pass $p$ is
$$
 \widehat d_n(p)=T(\lambda+1/2)e^3
 \sum_{\substack{2\le j\le n\\j\equiv 2\bmod 6}}
 \sum_{q=0}^{p-1} [z^q]R_{n-j}(z).
$$
The inner sum for unrestricted $p$ is $F_{n-j+2}$. For a direct check, $[z^q]P_\ell$ counts paths with $q$ unit steps and $(\ell-q)/2$ double steps, hence is $\binom{(\ell+q)/2}{q}$ when the counts are nonnegative integers and zero otherwise. The Gaussian approximation additionally incurs a finite-length distribution error. These two sources of discrepancy can be evaluated separately.
