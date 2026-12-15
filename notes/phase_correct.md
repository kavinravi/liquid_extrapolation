# Two affine scans for many shortened returns

15 December 2026 UTC. The [depth calculation](scan_cutoff.md) has a special input. Its two-scan alternative uses one timing change. Here is an extension to **every** return time changing independently and arbitrary switch patterns. It uses the same three coefficient vectors as the [learned controllers](interference_pilot.md) and does not assume that the correct coefficient vector is known. The approximation target is whatever the nonlinear controller with the supplied coefficients would do.

## Claim and limits

For $n$ letters put $e_j=\cos T_j\in[0,\varepsilon]$, where $T_j\in[0,\pi/2]$ is the commanded return duration. Use arbitrary initial angles and a uniformly bounded sequence of triples $(\beta_{H,j},\beta_{Q,j},\beta_{L,j})$. Supply these from commands, including through any frozen neural network. They may not depend on the evolving physical state. The multiplier in the physical model is
$$
 G=1+\beta_H p_y+\beta_Q q_y+\beta_L l,\qquad
 p_x=|x|^2-1,\quad q_y=Q_y-1,\quad l=R_y-1
$$
using [the power scan and duration memory](exchange_identification.md). Use the sensor $\operatorname{Re}(zv)$ at each return endpoint. Let $\phi=(1+\sqrt5)/2$.

For every fixed $C_0$, uniformly for $n\le C_0\log(1/\varepsilon)$, a block diagonal scan of width 5, a linear scan of width 16 and a bounded readout suffice for absolute error
$$
 \boxed{\quad O((n+1)^6\varepsilon^4\phi^n).\quad}
$$
The power of $n$ is a convenient bound. In particular the approximation converges uniformly at $n\le(4-\eta)\log_\phi(1/\varepsilon)$ for each fixed $\eta>0$. This includes the previous order-one phase change at $3\log_\phi(1/\varepsilon)$. Repeated small perturbations can produce much larger angle shifts on this same scale.

The result allows angle-dependent trigonometric features between scans, arbitrary accurate arithmetic, and a fixed known rotation structure. It does not assert a bound for an unrestricted horizon, large duration changes or interior measurements. The two scans concern only the motion **after** obtaining the coefficients. If generating them already requires a sequential neural layer, that layer still costs time.

## Construction

The first scan computes both nominal phases by the two integer shears and the three deviations of the power scan from one. Start the deviations at $(0,0,-1)$ and mix the selected and auxiliary coordinates with off-diagonal weights $e_j^2$. Denote the sum of the two nominal phases immediately **before** an update by $\Theta$, and let $B=\exp(2i\Theta)$. The previous duration and bit give $l$ directly. In the equations below, the active coordinate is $x$, the spectator $y$, and $e=e_j$, $T=\pi/2$.

Use two complex variables $U,V$, two real power deviations $P_z,P_v$ and two angular shifts $D_z,D_v$, initially zero. They approximate the auxiliary coordinate multiplied by the exponential of the nominal phase sum, the power deviations and the changes in phase. All right-hand sides use incoming values. Leave the spectator's power and shift unchanged.
$$
\begin{aligned}
 c&=-T[(\tfrac12+\beta_H)P_y+\beta_Q q_y+\beta_L l],\\
 U'&=U+eB,\qquad V'=V+cB,\\
 P_x'&=P_x-e^2-2e\operatorname{Re}(\bar B U),\\
 D_x'&=D_x+D_y-\operatorname{Im}(\bar B[e(U+V)+cU]).
\end{aligned}
$$
After each command multiply the cosine of the updated nominal sum plus $D_z'+D_v'$ by $\max(0,1-|U'+V'|^2/2)$. This amplitude factor always lies in $[0,1]$.

Why is this a linear scan? The only nonlinearity in the displayed state update is the product $P_y U$. Write $U=u+iv$ and append the seven coordinates
$$
 u^2,\ uv,\ v^2,\ P_z u,\ P_z v,\ P_v u,\ P_v v.
$$
The first two components of $U$ update by translations. Each $P$ updates by adding an affine expression in $u,v$. Consequently the seven updated products are affine in the listed variables and the old coordinates. Eight initial real coordinates, seven additional ones and a constant give 16. All entries of each matrix are available from the first scan and the supplied coefficients. [The PyTorch code](../phasecorrect/__init__.py) forms the two sets of matrices explicitly and uses a balanced tree of adjacent products with a reverse expansion to supply all prefixes. This establishes the scan property without promising that dense matrix products are inexpensive.

## Error argument

Use a positive constant $K$ which may vary between inequalities but is independent of the word, initial angles and bounded coefficient sequence. Let $\Delta$ be the two true angle shifts from the nominal trajectory, and let $W=w\exp(i\Theta)$ at the same incoming time. At a given step the exact motion has
$$
 C=\cos(T_j\sqrt{1+p_y}\,G),\quad S=\sin(T_j\sqrt{1+p_y}\,G),\qquad
 x'=S(y/|y|)x-Cw,\quad w'=S(\bar y/|y|)w+Cx.
$$
Uniformly through step $j$, one has $|w|\le K j\varepsilon$, $|p|\le K j^2\varepsilon^2$, $|q_y|\le K j\varepsilon^2$ and $|l|\le\varepsilon^2$. For example the command-only powers remain in $[0,1]$ with changes at most $\varepsilon^2$ per step. Given the indicated bounds through the preceding letter, $|C|\le2\varepsilon$ for small enough $\varepsilon$ since $n^2\varepsilon\to0$. The change in $|w|$ is bounded by $K\varepsilon$, and the power change by $Kj\varepsilon^2$ from the cross term. Choose the modulus constant first, then the power constant, to close this induction.

The angle shifts evolve by the shears with an additional term
$$
 h=\arg\left(1-\frac{C W \bar B\exp[-i(\Delta_x+\Delta_y)]}{S\sqrt{1+p_x}}\right).
$$
The magnitude of each injection is at most $K j\varepsilon^2$. Each shear has Euclidean operator norm $\phi$, so $|\Delta|\le K\varepsilon^2\phi^j$. Use this even when the bound exceeds one, via $|\exp(iu)-1|\le|u|$.

To make the expansion uniform through the entire word, keep the factor $\phi^j$ only where a phase matters. The exact rotated auxiliary and selected power obey
$$
\begin{aligned}
 W'&=S e^{-i\Delta_y} W+C\sqrt{1+p_x} B e^{i\Delta_x},\\
 p_x'&=p_x+C^2(|W|^2-1-p_x)
 -2CS\sqrt{1+p_x}\operatorname{Re}\!\left(\bar B e^{-i(\Delta_x+\Delta_y)}W\right).
\end{aligned}
$$
We have $S=1+O(\varepsilon^2)$ and $C=e+O(j^2\varepsilon^2)$. The construction directly gives $|U|\le j\varepsilon$, $|P|\le K j^2\varepsilon^2$ and $|V|\le K j^3\varepsilon^2$.

1. Subtract the update for $U$ from that for $W$. The per-step discrepancy beyond the carried difference is at most $K(j^2\varepsilon^2+j\varepsilon^3\phi^j)$. Summing gives $|W-U|\le K(j^3\varepsilon^2+j\varepsilon^3\phi^j)$.
2. The power update then differs from its approximation, beyond the carried difference, by at most $K(j^3\varepsilon^3+j\varepsilon^4\phi^j)$. Indeed the cross term uses a factor $C$, so replacing $W$ by $U$ costs an additional factor of order $\varepsilon$. Summing yields $|p-P|\le K(j^4\varepsilon^3+j\varepsilon^4\phi^j)$.
3. Expanding $C$ at $p_y=q_y=l=0$ gives $C=e+c+O(j^4\varepsilon^3+j\varepsilon^4\phi^j)$. Replacing the linear coefficient $T_j\sin T_j$ by $T$ costs $O(j^2\varepsilon^3)$. Applying the first argument again, now subtracting both $U'$ and $V'$, gives $|W-U-V|\le K(j^5\varepsilon^3+j\varepsilon^3\phi^j)$.
4. In $h$, replacing the argument by its linear term costs $O(j^2\varepsilon^4)$. Dropping the phase factor costs at most $Kj\varepsilon^4\phi^j$. Dropping the denominator costs $O(j^3\varepsilon^4)$. To approximate $CW$, use $e(U+V)+cU$, with error at most $K(j^5\varepsilon^4+j^3\varepsilon^4\phi^j)$ by the preceding bounds. Multiplying each error by $\phi^{n-j}$ and summing gives angular error at most $K(n+1)^5\varepsilon^4\phi^n$.
5. Conservation gives $p_z+p_v=-|W|^2$, hence $|zv|=1-|W|^2/2+O(j^4\varepsilon^4)$. Substituting $U+V$ costs at most $K(j^6\varepsilon^4+j^2\varepsilon^4\phi^j)$. Clipping cannot increase this error since the true modulus belongs to $[0,1]$.

The unit Lipschitz bound for cosine completes the proof. The exact power of the timing variation at fixed length is testable with arbitrary switching and variable learned coefficients. A fitted coefficient error is a separate source of forecast error. The construction does not reduce that error by assumption.
