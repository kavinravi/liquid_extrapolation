# What distinguishes feedback from a clock?

15 December 2026 UTC. The [two-letter experiments](exchange_pilot.md) expose a problem with testing feedback. If a command changes the amplitude in a predictable way, an input-only controller can produce exactly the same rate as feedback on all training inputs. Longer trajectories reveal which mechanism survived. Can one **select the mechanism from measurements**, even when each duration change is small?

For a controlled class of repeated commands the answer admits a precise calculation. Three different length scales appear. Coherent amplitude changes add before squaring, a linear controller adds powers, and one-step memory never accumulates. Three short calibration designs suffice. A long sequence can give constant information about one coefficient while yielding arbitrarily little about another.

## Model

Take the [bounded exchange](return_timing.md) with zero offsets. Keep the physical pair and sensor fixed. Unknown parameters affect only a scalar multiplier of the return generator,
$$
 G=1-\beta_H(1-|y|^2)-\beta_Q(1-Q_y)-\beta_L(1-R_y),\qquad
 \beta\in[-1,1]^3 .
$$
All terms are evaluated at entry to the return. The generator still has the factor $y$ in every model. Thus the question concerns *additional* state dependence of the speed, rather than the difference between a fully linear and a fully nonlinear physical model.

* $H$ uses the current held coordinate $y$ of the evolving complex state.
* $Q$ uses the [power calculation](exchange_pilot.md), initialized to $(1,1,0)$. For each letter, $Q_x,Q_w$ mix with diagonal $\sin^2 t$ and off-diagonal $\cos^2 t$ at return time $t$, while $Q_y$ stays fixed. This is a linear scan of the commands.
* $L$ uses $R_y=\sin^2 t_{\rm previous}$ just after a switch, otherwise one.

A training history consists of $n$ identical letters 0 followed by one letter 1, $1\le n\le k$. Allow arbitrary initial angles and each scheduled return $t\in[\arccos\varepsilon,\pi/2]$. Give one scalar label $\operatorname{Re}(zv)$ plus independent Gaussian noise with standard deviation $\sigma>0$ per reset. Measure at the end of the last letter or, if permitted, at any point in its return. Labels on earlier zero letters are independent of the parameters. Use $N\ge3$ resets and allow free adaptation between resets. This **one-switch** class matters. The result need not apply to more general strings, which can also amplify angular effects.

The first $n$ letters always have $G=1$. At $k=1$ every final multiplier depends only on $\beta_H+\beta_Q+\beta_L$. This is also true for the other initial bit, and a repeated pair has no dependence on the coefficients. Thus every permitted two-letter predictor sees the exact same labels at any measurement times for the three pure laws with the same gain. Gradients agree at every parameter value if the gain is output by a common network. No amount of two-letter training separates the three continuations without a prior. With three letters, one can already separate them.

## Three sample scales

For $k\ge2$ and small $\varepsilon>0$, define
$$
 u=\min(1,k\varepsilon),\qquad
 a_H=u^2,\quad a_Q=\min(1,k\varepsilon^2),\quad a_L=\varepsilon^2.
$$
Let $b=u$ with endpoints only and $b=1$ if an interior measurement is permitted. The minimax mean squared error for parameter $i\in\{H,Q,L\}$, with all three unknown, has order
$$
 \boxed{\displaystyle
 \min\!\left(1,\frac{\sigma^2}{N b^2 a_i^2}\right).}
$$
The constants are uniform in $k,N,\varepsilon,\sigma$ for sufficiently small $\varepsilon$. A single design attains all three orders. A propagation error or a noisy clock costs something extra. Exact commanded durations, phases and an exact three-term family are assumptions of the result.

For interior sensing, the orders of the required labels at fixed noise and sufficiently small fixed target error are as follows.

| Maximum run length | State $H$ | Power scan $Q$ | Local $L$ |
| --- | ---: | ---: | ---: |
| $2\le k\le1/\varepsilon$ | $(k\varepsilon)^{-4}$ | $(k\varepsilon^2)^{-2}$ | $\varepsilon^{-4}$ |
| $1/\varepsilon\le k\le1/\varepsilon^2$ | constant | $(k\varepsilon^2)^{-2}$ | $\varepsilon^{-4}$ |
| $k\ge1/\varepsilon^2$ | constant | constant | $\varepsilon^{-4}$ |

With endpoint measurements multiply the first row by $(k\varepsilon)^{-2}$. The statement counts labels, so the longest designs can be expensive in commands.

## Proof against arbitrary adaptive designs in this class

During the repeated zeros the held $v$ is unit and $|z|^2+|w|^2=1$. Each command increases $|w|$ by at most $\varepsilon$, by the exact full-transfer update. Thus $1-|z|^2\le u^2$. If $e_i=\cos t_i$,
$$
 1-Q_z=\frac{1-\prod_i (1-2e_i^2)}2\le\min(1/2,k\varepsilon^2),
 \qquad 1-R_z=e_n^2.
$$
The derivative of the final generator multiplier in the three parameters is therefore bounded in magnitude by $a_i$. The position derivative with respect to the multiplier is bounded by a constant on this range by the rotation formula. For endpoints it is bounded by a constant times $u$. Indeed $|w|\le u$, the return angle is within $O(\varepsilon+u^2)$ of $\pi/2$, and its derivative is bounded. The cosine factor in the derivative of the sine is $O(u)$ and the other term multiplies $w$. This proof for small $u$ suffices since for larger $u$ the factor is bounded below by a positive constant.

Vary one parameter by $h$ while keeping the others zero. Even under adaptive control the relative entropy of the two transcripts is at most $C N h^2 b^2 a_i^2/\sigma^2$ by the conditional Gaussian formula. A sufficiently small multiple of $h=\min(1,\sigma/(\sqrt N b a_i))$ gives the lower bound by the two-point argument.

## Achieving all three orders

There is a stronger construction for $k\ge4$. All three queries have **the same length, starting angles, last bit, physical state entering that last bit and final measurement time**. Only the order and number of shortened returns differ. Just two duration settings suffice.

Write $t_i=\pi/2-\delta_i$ and $d=\arcsin\varepsilon$. Use starting angles $\theta=-\pi/4$ and $\psi=\pi/2$, so $v=i$ during the zeros. Each zero acts on the column $(z,w)$ by
$$
 M(\delta)=
 \begin{pmatrix}i\cos\delta&-\sin\delta\\
                  \sin\delta&-i\cos\delta\end{pmatrix}.
$$
Use pairs of zeros with changes $D=(d,0)$, $E=(d,d)$ and $O=(0,0)$. Their chronological products are
$$
 M(0)M(d)=-\begin{pmatrix}\cos d&i\sin d\\i\sin d&\cos d\end{pmatrix},
 \qquad M(d)^2=M(0)^2=-I .
$$
Thus $E$ costs two changes of duration yet has **exactly** the same action on the physical coordinates as $O$. It does change the power calculation.

For a sufficiently small constant $c>0$ take
$$
 \ell=\lfloor k/2\rfloor,\qquad
 n=\min(\lfloor\ell/2\rfloor,\lfloor c/d\rfloor),\qquad
 m=\min(\ell-n,\lfloor c^2/\varepsilon^2\rfloor).
$$
Use these three strings of pairs in time order, each followed by one bit 1 with nominal return,
$$
 O^{\ell-n}D^n,\quad O^{\ell-n-m}E^m D^n,\quad
 O^{\ell-n-m}D^n E^m .
$$
All end the zero letters with $(z,w)=(-1)^\ell e^{i\theta}(\cos(nd), i\sin(nd))$. Define $a=nd$, $r=\cos a$, $h=\sin a$, and $q_p=(1-(1-2\varepsilon^2)^p)/2$. Since $i e^{2i\theta}=1$, at final time $t=\pi/2$ or $\pi/4$ the three responses are
$$
 H_t(G)=r[\sin(trG)-h\cos(trG)],\qquad
 \begin{pmatrix}1-G_1\\1-G_2\\1-G_3\end{pmatrix}=
 \begin{pmatrix}
 h^2&q_n&0\\
 h^2&q_{n+2m}&0\\
 h^2&q_{n+2m}&\varepsilon^2
 \end{pmatrix}\beta .
$$
The first difference of multipliers isolates $\beta_Q$, the second $\beta_L$. Substitution recovers $\beta_H$. In particular when the gain depends only on the physical state the three signals are identical, even with an unknown nonlinear function of that state.

Here $a\asymp u$ and $a\le c$, while $q_{n+2m}=O(a^2)$. For the latter, if $n=\lfloor\ell/2\rfloor$, then $m\le n+1$ and use $q_p\le p\varepsilon^2$. Otherwise $a\ge c/2$ for small enough $\varepsilon$, and use the cap on $m$. The constants in this $O(a^2)$ estimate can be chosen independently of $c$. The derivative $tr^2[\cos(trG)+h\sin(trG)]$ is positive and comparable to $b$ throughout the allowed multiplier range since $rG=1+O(a^2)$. At the endpoint the bracket is $a+O(a^2)$ and at the midpoint it stays bounded below by a positive constant.

The first column has size comparable to $a_H$. Also
$$
 q_{n+2m}-q_n
 =\tfrac12(1-2\varepsilon^2)^n[1-(1-2\varepsilon^2)^{2m}]
 \asymp m\varepsilon^2\asymp a_Q .
$$
Indeed $n\varepsilon^2=O(c\varepsilon)$, $m\varepsilon^2\le c^2$ and $\ell-n\ge\ell/2$. Thus after dividing each column by its scale $a_i$ the matrix has bounded entries and determinant bounded away from zero. The constants in these comparisons may depend on the chosen fixed $c$.

For $k=2$ or 3 use both initial angles zero. Use one shortened zero, a shortened followed by a nominal zero, and two shortened zeros. Each is followed by bit 1. A zero rotates $(z,w)$ in the real plane by its change $\delta_i$. The same observation formula holds with $a=d,d,2d$ respectively. After division by $\varepsilon^2$ the three rows approach $(1,1,1),(1,1,0),(4,2,1)$, giving a nonsingular matrix. These shorter designs use different history lengths.

Allocate at least $\lfloor N/3\rfloor$ labels to each row. Average, project the scalar measurements onto the possible signal intervals and invert the three monotone functions. The MSE for each multiplier is $O(\sigma^2/(Nb^2))$. Solve the three equations $1-G=D\beta$ and clip each coefficient to $[-1,1]$. The column bounds yield the claimed simultaneous upper bounds.

## Selecting a single mechanism

Suppose exactly one coefficient is nonzero with magnitude at least a fixed positive constant. To identify its location with maximum error probability at most .1, the minimax number of labels has order
$$
 \max\{1,\sigma^2/(b^2 a_Q^2)\}.
$$
To prove sufficiency estimate the first two coefficients to fixed small error and choose local if both are small. Their scales satisfy $a_H\ge a_Q$. Necessity follows by comparing power to local with the same fixed gain. Their multiplier gap is at most $2a_Q$ on every permitted record. This is cheaper than accurately estimating all three coefficients. There is no need to measure the local effect to classify it by exclusion.
