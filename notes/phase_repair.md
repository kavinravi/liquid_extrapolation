# A sharp forecast horizon for phase correction between parallel scans

15 December 2026 UTC. This result concerns a **particular parallel algorithm** for the [mixed rotation system](phase_correct.md). Its layers have constant width. The forecast horizon is sharp even for a single fixed law. There is no lower bound here for arbitrary neural networks, and the depth count abstracts from arithmetic cost.

## Algorithm

Write $x$ for whichever of $z,v$ is active and $y$ for the other. A command has duration $t_j\in[0,\pi/2]$ and specifies which coordinate is active. Let $e_j=\cos t_j$, with $0\le e_j\le e$. Start with $z,v$ of modulus one and $w=0$. The true update fixes $y$ and maps $(x,w)$ to
$$
   ( S u x-Cw,\quad Cx+S\bar u w ),
\quad
 u=f/|f|,\quad C+iS=\exp\big(i t_j |f| G_j\big).
$$
Here $f=y$ before the update in the true model and
$$
 G_j=1+\beta_{H,j}(|f|^2-1)+\beta_{Q,j}(Q_y-1)+\beta_{L,j} l_j.
$$
The $Q$ triple starts at $(1,1,0)$. Mix the active and auxiliary powers with off-diagonal probability $e_j^2$ after every update. Use $l_j=-e_{j-1}^2$ at switches and zero otherwise. The coefficients can depend on the commands and must be uniformly bounded. The sensor is $\operatorname{Re}(zv)$ after the last command.

Initialize as in [the direction iteration](interference_passes.md), using the nominal shears on the initial angles and the square roots of the corresponding $Q$ values for magnitudes. In each round do the following.

1. Supply the spectator $f$ at each position from the **preceding** round. Compute a fresh raw trajectory $(\tilde z,\tilde v,\tilde w)$ from the true reset by one linear scan of three-dimensional complex unitary matrices using the displayed transition. The previous round provides only coefficients.
2. Start $(d_z,d_v)$ at zero. With incoming values throughout the right side, perform one affine scan
   $$
   d'_x=d_x+d_y+\arg\tilde y-\arg f,\qquad d'_y=d_y .
   $$
   Use the new trajectory $(\tilde z e^{id_z},\tilde v e^{id_v},\tilde w)$ at every position before the next round and for the readout. No derivative of a transition is needed.

Set the angle of zero to zero. The choice does not matter in the small-perturbation proof. Only angles modulo $2\pi$ matter in the algorithm. Real affine coordinates or multiplication of phases on the circle both work in exact arithmetic. The initial scan has real width five. One round adds a unitary scan and a two-dimensional affine scan. Both preserve the total physical squared norm of two, the latter by changing only phases. The [ordinary iteration](scan_cutoff.md) omits step 2.

To see the correction, denote the raw incoming active angle by $\tilde\theta_x$ and the supplied angle by $\psi$. Relative to $\tilde\theta_x+\psi$, the angular change due to the small off-diagonal term is
$$
 h=\arg\big(S|\tilde x|-C\tilde w\exp[-i(\tilde\theta_x+\psi)]\big).
$$
The corrected active phase is exactly the **sum of the two corrected incoming phases** plus this raw injection. The shear acts on that injection in every subsequent step of the same round. The unknown phase evolution of the entire history need not travel through one round per switch. Also, after $r$ rounds, every prefix with fewer than $r$ switches is exact for arbitrary durations. The previous round has the correct spectator for the next run, the raw motion there is exact and the correction is zero. This follows by induction on runs as in the ordinary iteration.

## Result

Fix $r\ge1$ and write $\phi=(1+\sqrt5)/2$. Over length-$n$ commands, initial phases and return cosines in $[0,e]$, the largest absolute endpoint error after $r$ rounds satisfies, for all sufficiently large $n$,
$$
 \boxed{\qquad R_r(n,e)\ \asymp_r\ \min\{1,e^{r+2}\phi^n\} . \qquad}
$$
The upper constant can depend on the common bound for the supplied coefficients. For the lower bound it suffices to set **the same triple $(1/2,0,0)$ at every position** and shorten only the first two commands, by the same amount. In the regime $e^{r+2}\phi^n\to\infty$, the supremum tends to the maximum possible value of two.

Thus at $n=c\log_\phi(1/e)+O(1)$, convergence in the worst case holds precisely when $c<r+2$. Even on the more restricted [one-pulse test](scan_cutoff.md), the ordinary direction iteration needs a growing number of passes at $c=3$. On that test the initial powers are more accurate and one corrected round suffices. The result here permits a different input at every position and includes the harder two-pulse histories.

## Uniform upper bound

It is enough to treat $n\le (r+2)\log_\phi(1/e)+O(1)$, since both outputs are bounded in $[-1,1]$. Work with any fixed logarithmic horizon. At every position $j$ through all the rounds, including the true evolution,
$$
 |w|\le K j e,\qquad ||x|^2-1|\le K j^2 e^2,\qquad |C|\le2e,\qquad S=1+O(e^2).
$$
Indeed each command power in the initial guess changes by at most $e^2$. Given the incoming power bounds, the cosine estimate follows from the Lipschitz dependence near unit modulus and $n^2 e=o(1)$. Unitarity gives the auxiliary bound by summing $|C x|$, then the power bound by summing the change of $|w|^2$ with opposite sign on the active component. This closes an induction in position, uniformly over the rounds, since phase correction leaves powers unchanged. The true and nominal phases differ by at most $Ke^2\phi^j$, because $|h|\le K j e^2$ and the shear has operator norm $\phi$. Use real lifts of the angles given by the updates for estimates. Differences on the circle are bounded by differences of these lifts, even when the bounds are large.

For compactness, say an error at position $j$ has order $B_k$ when it is bounded in magnitude by
$$
 K(1+j)^D (e^k+e^{k+1}\phi^j)
$$
for finite $K,D$ that can depend on the round. Finite sums up to position $j$ preserve this order with a possibly larger $D$. A shear recurrence from zero with injections of order $B_k$ produces error at most $K'e^k\phi^j$. Indeed the polynomial times $\phi^{-j}$ is summable, and $e(1+n)^{D+1}$ remains bounded. This last argument avoids a logarithmic loss at the transition.

We prove inductively that after round $s$ the two squared modulus errors have order $B_{s+2}$, and the two phase errors are at most $K_s e^{s+2}\phi^j$. The initialization satisfies the claim for $s=0$. Write $P,A$ for the magnitudes of incoming power and angle errors in round $s-1$, and $p,a,W$ for those of the current raw trajectory, with $W$ the absolute complex error in the auxiliary coordinate. Let $H$ denote the difference of angular injections at a step, relative to true motion. Use Euclidean norms or the maximum for the pair of powers. With all errors evaluated just before that step except where primed, the following inequalities hold.
$$
\begin{aligned}
 W' &\le W+K(P+ep+jeA+ea),\\
 p' &\le p+Kje(W'+W),\\
 |H| &\le K[eW+je(P+p)+je^2(A+a)],\\
 a' &\le a+A+|H|.
\end{aligned}
$$
The first inequality follows by subtracting the two auxiliary updates, using $|C-C_*|\le KP$, where stars denote truth, and $|\exp(iu)-\exp(iv)|\le |u-v|$. For the second, the active power change equals $|w|^2-|w'|^2$. For the third, divide the argument in $h$ by its positive factor $S|\tilde x|$, then use bounded derivatives of the argument near one. Finally the raw angle carries its own previous active angle with coefficient one and adds the supplied spectator angle. It does not shear the pair of raw errors within this step.

To spell out the bootstrap, take maxima through a prefix of length $j$, denoted by subscripts. Summation with polynomial factors $L(j)$ gives
$$
 W_j\le L(j)[P_j+e(p_j+A_j+a_j)],\quad
 p_j\le L(j)e W_j,\quad
 H_j\le L(j)[e(W_j+P_j+p_j)+e^2(A_j+a_j)],\quad
 a_j\le j(A_j+H_j).
$$
The polynomial can change at each use. Since $eL(n)\to0$, absorb the terms in $W_j,H_j$ on the right after substitution. This gives
$$
 W_j\le L(j)(P_j+e A_j),\qquad
 p_j+H_j\le L(j)(e P_j+e^2 A_j).
$$
By induction these orders are $B_{s+1}$ and $B_{s+2}$ respectively. Step 2 shears the corrected angle errors with injections $H$, so the stated induction follows. The bounded sensor is Lipschitz in the two angles and powers on this region. At $j=n$ a term of order $B_{r+2}$ is bounded by $K_r e^{r+2}\phi^n$. This proves the upper bound.

### The special first-pulse input

With only a shortened first return, the initial powers differ from the true powers by at most $K (1+j)^D e^3$. The first update has exact powers and thereafter $|C|\le K(1+j)^2e^2$. Each true injection is also at most $K(1+j)^3 e^3$ and the initial phase error is bounded by $K e^3\phi^j$. The same induction now starts one order higher.


## Matching lower bound with a fixed system

Use $(\beta_H,\beta_Q,\beta_L)=(1/2,0,0)$, so the rate is $(1+|f|^2)/2$. Write $g=\pi/2$ for the negative derivative of $C$ with respect to $|f|^2$ at unit magnitude and nominal time. Choose initial phases $\theta,\alpha$ for $z,v$. Activate $z$ twice with return cosine $d\le e$, then take $m=n-2$ nominal returns alternating $v,z,v,z,\ldots$. In the following expansions, $m=O_r(\log(1/d))$.

The first two commands are executed exactly by every positive round. Immediately after them
$$
 z=e^{i\theta}[(1-d^2)e^{2i\alpha}-d^2],\qquad
 v=e^{i\alpha},\qquad
 w=2d\sqrt{1-d^2}\cos\alpha\,e^{i\theta}.
$$
Write $a=2\cos\alpha$. The **initialization** uses power $1-2d^2(1-d^2)$ for $z$, whereas the true value is $1-a^2 d^2(1-d^2)$. Thus the leading initial power error on $z$ is $2d^2\cos(2\alpha)$.

Index the nominal tail by $j=1,\ldots,m$. Compute the nominal phases of the two coordinates starting the tail at $(\theta+2\alpha,\alpha)$. Let $\Theta_j$ be their sum **before** step $j$. The leading angle of $w$ starts at $\theta$ and subtracts each nominal spectator angle, whereas the sum $\Theta$ adds those same angles. Put
$$
 B_j=\theta+\Theta_1-2\Theta_j .
$$
In particular at $\theta=0$, with $F_0=0,F_1=1$, one has $B_j=(3-2F_{j+3})\alpha$.

### Leading coefficients

The following real recursion depends on the angles, but not on $d$. Let $P_0(j)=(2\cos(2\alpha),0)$ for every $j\ge0$, and $P_s(0)=(0,0)$ for $s\ge1$. Use the tail's active and spectator indices $x,y$ at $j$.
$$
 \begin{aligned}
 P_{s,x}(j)&=P_{s,x}(j-1)+2ga\cos(B_j)P_{s-1,y}(j-1),\\
 P_{s,y}(j)&=P_{s,y}(j-1),\\
 H_s(j)&=ga\sin(B_j)P_{s-1,y}(j-1).
 \end{aligned}
$$
For fixed $s$, $P_s$ grows at most as $(1+j)^s$, uniformly in the angles.

The squared modulus error of round $s$ at tail position $j$ is
$$
 d^{s+2} P_s(j)+O_s((1+j)^D d^{s+3}\phi^j).
$$
For $s\ge1$ the difference of injections at $j$ has this same expansion with $H_s(j)$ in place of $P_s(j)$. Here and below errors are prediction minus true motion.

To check these expansions, first note that on the nominal tail every cosine in every round is $O((1+j)^2d^2)$. Each true power therefore changes by $O((1+j)^3d^3)$ per step. This verifies the base case for $P_0$. At every tail step the true auxiliary times the conjugate nominal phase sum is $ad\,e^{iB_j}$ up to $O((1+j)^D d^2\phi^j)$. Indeed the initial formula is exact up to $O(d^3)$, the additive terms from subsequent cosines cost polynomial times $d^2$, and replacing the true angles by nominal ones costs at most polynomial times $d^3\phi^j$.

Now use the previous round's power expansion to obtain
$$
 C-C_*=-g\,d^{s+1}P_{s-1,y}(j-1)+O_s((1+j)^D d^{s+2}\phi^j).
$$
The derivative differs from $-g$ by at most polynomial times $d^2$. The leading changes in active power increment and injection are the real and imaginary parts, respectively, of
$$
  -(C-C_*)\,ad\,e^{iB_j},
$$
with a factor two for the power. More explicitly, keep just the term linear in the cosine when subtracting the exact increments
$$
 C^2(|w|^2-|x|^2)-2CS|x|\operatorname{Re}(w e^{-i(\arg x+\psi)}),
 \qquad
 \arg\left(1-\frac{C w e^{-i(\arg x+\psi)}}{S|x|}\right).
$$
In the subtraction, changing $w$ costs $O_s((1+j)^D d^{s+3}\phi^j)$ since its raw error has order $B_{s+1}$ and both cosines are of order $d^2$ times a polynomial. Changing angles contributes an extra factor of $d$ from $w$ against angular error at most polynomial times $d^{s+1}\phi^j$. The squared cosine difference is bounded by polynomial times $d^2|C-C_*|$. All remaining terms obey the same remainder bound by bounded derivatives near the unit state. This proves the recurrence by summing the power increments. The potentially very large phase deviations at late positions are covered by the weighted remainder.

### Amplification and non-cancellation

A unit injection at position $j$ gets multiplier $F_{m-j+2}$ in the final phase sum of the alternating tail. Thus the difference in final phase sums in round $r$ is
$$
 d^{r+2}\phi^m\,[L_r(\theta,\alpha)+o(1)],\qquad
 L_r(\theta,\alpha)=\frac{\phi^2}{\sqrt5}
 \sum_{j\ge1}\phi^{-j}H_r(j) .
$$
The little-oh holds uniformly in the initial angles as $m\to\infty$, since the expansion remainder after division is bounded by a polynomial in $m$ times $d$ and the Fibonacci weights converge with a summable polynomial majorant. This also proves continuity of $L_r$.

For every fixed $r$, $L_r(0,\alpha)$ is strictly negative for some small **fixed** $\alpha>0$. To see this let $J$ be the last index at which $(2F_{J+3}-3)\alpha\le\pi/4$. Through $J$, every cosine in the recursion is bounded below by $1/\sqrt2$ and all sines are negative, with magnitude at least $c\alpha\phi^j$. For $r=1$ the initial spectator power is positive on odd steps. At order one the initially zero entry gets increments on odd steps while the other stays zero. More precisely, at every order $s$ the nonzero entry lies on $z$ for even $s$ and $v$ for odd $s$. This entry grows at least as $c_s j^s$ and is read on every other step. Consequently the magnitude of the negative contribution is at least $c'_r\alpha J^r$. In contrast the tail is bounded by $K_r J^{r-1}\phi^{-J}=O_r(\alpha J^{r-1})$. Take $\alpha$ small enough that $J$ is large. Only this non-cancellation argument uses small $\alpha$.

### From a phase difference to a sensor error

Fix such an $\alpha$ and let $L=L_r(0,\alpha)$. Use
$$
 d=\min\{e,\ (\pi/(2|L|\phi^m))^{1/(r+2)}\}.
$$
Ignore the trivial case $e=0$. Choose $\theta$ so the true terminal phase sum equals $\pi/2$ modulo $2\pi$. We can do so with $|\theta|\le K(d^2+\phi^{-m})$. In fact the nominal phase sum is affine in $\theta$ with slope $F_{m+2}$. The true unwrapped sum is continuous and uniformly within $K' d^2\phi^m$ of it. Varying $\theta$ over the indicated interval for sufficiently large $K$ therefore brackets a suitable multiple by the intermediate value theorem. No monotonicity of the nonlinear dynamics is needed.

Now $L_r(\theta,\alpha)\to L$ and the sensor amplitude tends to one. Taking the sine of the phase error gives absolute error bounded below by a positive constant times $\min(1,e^{r+2}\phi^n)$. This is uniform even when the latter expression approaches zero, because the true sensor is exactly at quadrature. If $e^{r+2}\phi^n\to\infty$, instead choose $d$ for phase separation $\pi$ and tune the true angle to zero modulo $2\pi$. The resulting error tends to two.
