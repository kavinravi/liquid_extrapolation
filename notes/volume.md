# When a learned clock selects the wrong part of memory

14 December 2026 UTC. Mathematical development. The [fixed-delay pair](delay.md) shows why a history can be necessary. Now a **different input** controls which part of that history will reach the output. We can evaluate all possible tracer inputs on one pressure schedule exactly. The example is synthetic and motivated by plug flow.

## A clock for a moving signal

A command consists of a normalized drive $u_i\in[-1,1]$, a signed tracer concentration $x_i\in[-1,1]$ and a duration $t_i>0$. The initial tracer in a pipe of unit volume is zero. Each command supplies material with constant concentration. The fluid advances at positive speed $v$. Let $C_i$ be cumulative volume at the end of interval $i$, starting at $C_0=0$. Under ideal plug flow, the material leaving during interval $i$ entered between volume coordinates $C_{i-1}-1$ and $C_i-1$. Observe **tracer mass per unit time**, averaged over the current interval. Then
$$
 y_i = (K_C x)_i,\qquad
 (K_C)_{ij} = \frac{|[C_{i-1}-1,C_i-1]\cap[C_{j-1},C_j]|}{t_i}.
$$
This matrix is causal with nonnegative entries. Its row sum is at most $(C_i-C_{i-1})/t_i$. The output is allowed to depend on the current input. A command longer than the entire transport time can reach its own output. A shift of *one unit of elapsed time* would select the wrong interval whenever the travel time differs from one.

For an estimated clock $\hat C$ based only on the drive and durations, put $E=K_{\hat C}-K_C$. Conditional on these clocks, for $n$ intervals,
$$
 \frac1n\mathbb E\|E x\|_2^2 = \frac{\|E\|_F^2}{n},
 \qquad
 \max_{\|x\|_\infty\le1}\|E x\|_\infty = \max_i\sum_j|E_{ij}|.
$$
The expectation uses independent fair signs and follows from $\mathbb E[x x^\top]=I$. The uniform maximum follows by taking signs of a maximizing row. This checks the **entire binary cube** on each selected drive schedule. Neither identity applies to a general network that uses the tracer to decide which history to retrieve. Both are real-arithmetic statements about the clock inferred by the model. Numerical implementation error needs its own check.

**Resolution.** Suppose the true speed is one, each interval lasts $1/q$, and $q\ge2$ is an integer. Take a position sufficiently far from the start that both windows are full. A constant speed estimate $1+\epsilon>0$ shifts the delayed index by $s=q\epsilon/(1+\epsilon)$. The output is $1+\epsilon$ times the linear blend of the two inputs surrounding index $i-q+s$. With independent fair signs, the exact mean squared error on this row is
$$
 \begin{cases}
 \epsilon^2[(q-\operatorname{sign}\epsilon)^2+q^2], & |s|\le1,\\
 1+(1+\epsilon)^2[(1-\{s\})^2+\{s\}^2], & |s|\ge1 .
 \end{cases}
$$
At the boundary the expressions agree. For $\epsilon=0$ the error is zero. For example a positive one percent bias yields RMS error near 0.05 at $q=4$ and 0.90 at $q=64$. Once the two windows share no sign, error need not decrease with more samples. For vanishing error at increasing $q$, speed error must be $o(1/q)$ on this example.

In contrast, let $A_i=\sum_{j\le i}t_j y_j$ denote the total delivered mass. Since
$$
 A_i=x_1(C_i-1)_+ +\sum_{j<i}(x_{j+1}-x_j)(C_i-C_j-1)_+,
$$
uniform clock error at most $\delta$ implies total mass error at most $\delta(|x_1|+2\sum_{j<i}|x_{j+1}-x_j|)$. Refining a fixed signal and increasing the bandwidth of that signal test different properties.

## Dynamics

Consider a hidden actuator $z$, initially zero, with $v=1+c z$ for $0<c<1$. During a held drive, write $e=z-u$ and solve
$$
 \dot e=-\lambda e(1+\beta |e|^p).
$$
The linear law uses $\beta=0$. The nonlinear laws use $\beta>0$ with $p=1$ or $p=2$. All are strict contractions in the actuator, with speed in $[1-c,1+c]$. This is a state-dependent relaxation rate in a scalar model. The cumulative volume itself retains a translation.

Set $A=\exp(-\lambda t)$, $e_0=z_{\rm in}-u$ and write $I$ for the integral of $e$ over an interval. Separation of variables gives
$$
\begin{array}{c|cc}
& e_{\rm out}&I\\ \hline
\beta=0 & A e_0 & (1-A)e_0/\lambda\\
p=1 & A e_0/(1+B) & \mathrm{sign}(e_0)\log(1+B)/(\lambda\beta),\quad B=\beta |e_0|(1-A)\\
p=2 & A e_0/\sqrt{1+\beta e_0^2(1-A^2)}
&[\arctan(\sqrt\beta e_0)-\arctan(\sqrt\beta e_{\rm out})]/(\lambda\sqrt\beta)
\end{array}
$$
Update $z=u+e_{\rm out}$ and advance volume by $t(1+cu)+c I$. These exact steps compose under held commands. Replacing the integrated speed by its end value changes the update even if the predicted actuator is exact.

## An order test for clocks that use only the current command

Use $\lambda=2,c=3/5,\beta=3$ for the nonlinear cases. With zero drive write tracer one for a quarter unit. Switch to zero tracer and drive $+1$ then $-1$ for $3/8$ each. On the second path reverse these two drives. Keep tracer zero for a final drive-zero query of length $1/64$. The two histories have exactly the same multiset of tokens before that query. For any positive volume increments determined by the current command alone, both histories have identical cumulative volume at the start and end of the query. Their only nonzero tracer support, the first command, also occupies the same interval in predicted volume. Hence **every** such clock with this transport readout must give identical final predictions. This includes arbitrarily large pointwise networks. Under the actual dynamics, the first history delivers tracer, the second delivers zero. The larger absolute error must be at least half the difference. This is a restricted clock comparison. A direct sequence model can use the order.

## An obstruction for fixed-dimensional affine clocks

Even nonlinear features of the **current** command cannot make every clock linear in its previous state. Suppose all memory needed for predicting volume increments is $h\in\mathbb R^d$ and the predicted increment for each held command is affine in $h$, with arbitrary coefficients depending on that command and duration. This covers a finite input-conditioned affine scan with linear rate readout. It also covers nonlinear state updates with the same affine restriction on the final readout. Assume positive increments and the fixed transport observation above.

Hold tracer at one throughout. First apply zero drive for two units. The first output is $1/2$. Any sufficiently accurate clock must already have passed the front at that endpoint. In particular this holds if all errors are below $1/2$. Next apply variable drive $u$ for one unit, then zero drive for a variable duration $t$. On the last interval the observed flux is the true mean speed. The predicted flux must be the predicted increment divided by $t$. As a function of the prefix and $t$, this has separated rank at most $d+1$. Subtracting the prediction for the sign-reversed prefix removes the constant term.

For the cubic law let $w$ be the actuator just before this final step. Varying $u$ near zero varies $w$ over an interval around zero since the derivative at zero is $1-\exp(-\lambda)$. Half the antisymmetric flux difference is
$$
 D(w,t) = \frac c t \int_0^t \frac{w e^{-\lambda s}}
 {\sqrt{1+\beta w^2(1-e^{-2\lambda s})}}\,ds .
$$
It has infinite separated rank. If the functions of $w$ spanned a finite-dimensional space on a compact interval, the derivatives with respect to $t$ of $tD$ would lie in the same space by closedness and uniform differentiability. But for distinct positive $t_j$ those derivatives are independent. Their Taylor coefficients in $w$ at degrees $1,3,\ldots,2k-1$ form a Vandermonde system in the $k$ distinct values $1-e^{-2\lambda t_j}$ times nonzero row and column scales. This proves impossibility of exact realization for every finite $d$. The same argument works for the absolute-value law on positive $w$ by expanding a geometric series. The linear law has a single exponential and no such obstruction.

A finite error witness follows by evaluating the half differences at several drives and durations. If the exact matrix $D$ has $m$ rows and $n$ columns, the worst absolute error on the probes is at least $\min(1/2,\sigma_{d+1}(D)/\sqrt{mn})$. Indeed the predicted difference matrix has rank at most $d$ and the Frobenius norm bounds its difference from the true matrix by $\sqrt{mn}$ times the worst error. A singular value below numerical precision gives little evidence for a practical gap. A nonlinear output, an attention path to the earlier inputs or a variable-dimensional memory changes the assumptions.

## Relation to existing work

Variable transport time follows from a standard plug-flow model. See [Clerget, Petit and Biegler](https://cas.minesparis.psl.eu/~petit/papers/focapo17/main.pdf) on input-dependent hydraulic delays and [Wurm, Bachler and Woittennek](https://arxiv.org/abs/1910.04573) on variable pipe flow. Learning time- and state-dependent delays has precedents, including [Monsel et al.](https://arxiv.org/abs/2306.14545). The motivating question here is whether elapsed time, an affine clock or a hidden nonlinear clock is needed inside the *same* causal memory readout, and what can be certified on new tracer sequences at a higher command rate. No priority claim.
