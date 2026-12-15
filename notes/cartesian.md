# Parallel updates in different coordinates on the same trajectory

15 December 2026 UTC. A follow-up to the [matched scan comparison](repair_fitted.md). Normalizing a Newton update to preserve energy was a strong baseline. Does this suffice to restore uniform accuracy at the same lengths as a phase calculation?

Here is a **reduced problem** on a pair of unit circles. It is reached exactly after three finite commands of the same [mixed motion](phase_repair.md). We give every solver the exact state at that cut and the equations on this invariant set. Equivalent physical dynamics can have different Newton iterations depending on coordinates and how the map is defined off the invariant set. The Cartesian results below use complex multiplication off the circle. They do not assert a lower bound on all Newton implementations. A six-dimensional physical Jacobian and projection to a common sphere, as in the [fitted study](repair_fitted.md), give different iterations.

## Creating a phase error without any amplitude error

Let $0<e<1/2$, $s=\sqrt{1-e^2}$ and $\alpha=\arccos(1/(2s))$. Start at $(z,v,w)=(\exp(i\theta),\exp(i\alpha),0)$. Use the same coefficient triple $(1/2,0,0)$ as in the sharp lower bound. Shorten the first three commands equally, with return cosine $e$, and select $z$ throughout. The update of $(z,w)$ is
$$
 M=\begin{pmatrix}s\exp(i\alpha)&-e\\e&s\exp(-i\alpha)\end{pmatrix}.
$$
Its determinant is one and its trace is one. Thus $M^2-M+I=0$ and $M^3=-I$. The state is now $(-\exp(i\theta),\exp(i\alpha),0)$. All three magnitudes are exactly back at their starting values. Replacing these commands by nominal returns would instead give $z=\exp(i(\theta+3\alpha))$. The angular offset is
$$
 \delta=\pi-3\alpha=\tfrac{\sqrt3}{2}e^2+O(e^4)>0.
$$

Take $m$ nominal commands alternating $v,z,v,z,\ldots$. On the invariant torus $|z|=|v|=1$, $w=0$, they just multiply the active coordinate by the spectator. Divide through by the nominal trajectory, which can be computed in one scan. The resulting unit complex ratios satisfy
$$
 Y_{-1}=1,\qquad Y_0=1+u=\exp(i\delta),\qquad
 Y_j=Y_{j-1}Y_{j-2}=(1+u)^{N_j},\quad N_j=F_{j+1}.
$$
The sensor is the real part of $Y_mY_{m-1}$ times the nominal complex phase factor **inside** the real part. Its nominal phase depends on $\theta$ with integer slope $F_{m+2}$. Consequently the maximum absolute sensor error over $\theta$ is exactly the complex product error, for any algorithm on the ratios alone.

## Three solvers and the result

Start with the correct $Y_{-1},Y_0$ and the nominal guess $P_j^{(0)}=1$ for $j\ge1$. In every round keep the two given boundary values fixed.

* In angles, the entire tail is an affine scan of the Fibonacci recurrence. Equivalently propagate the phase residuals of any previous guess, exactly in one correction. This can use modular arithmetic.
* In Cartesian coordinates perform the full Newton linearization of complex multiplication. With $p=P^{(r-1)}$, the new raw solution $q$ is an affine scan
  $$
  q_j=p_{j-1}q_{j-2}+p_{j-2}q_{j-1}-p_{j-1}p_{j-2}.
  $$
  Set $P^{(r)}=q$. One complex multiply is just a real linear operation when one argument is fixed.
* For projected Newton solve this same affine problem and then set $P^{(r)}_j=q_j/|q_j|$ before the next round, including at readout. This is componentwise normalization to the exact invariant set. In the stated regime every denominator is nonzero.

Let $t=\delta\phi^m$, $\phi=(1+\sqrt5)/2$, and $R_r$ be the maximum sensor error over $\theta$. Uniformly for $0<t\le1/64$, $r\ge1$ and $m\ge2r+1$, we obtain
$$
\boxed{
\begin{aligned}
 \log(1/R_r^\text{Cartesian})&=2^r\left[\log(1/t)+\tfrac{3}{2}r\log\phi+O(1)\right],\\
 \log(1/R_r^\text{projected})&=3^r\left[\log(1/t)+\tfrac{4}{3}r\log\phi+O(1)\right].
\end{aligned}}
$$
Constants in $O(1)$ are absolute. In particular, as $m$ grows with $t$ held at a small positive constant, **no fixed number of these Newton updates has vanishing worst-case error**. Projection changes the small-error power from quadratic per round to cubic per round. This can already make a few rounds excellent at any practical tolerance. For fixed $t$ in this range the negative log error grows on the scale $r\,2^r$ and $r\,3^r$, respectively, until exactness of a finite prefix intervenes. If $m\le 2r$, both iterations are exact, as also follows from the products of previous errors in the proof. These statements concern exact arithmetic.

## Unprojected Cartesian recurrence

Use coefficientwise comparisons of polynomials in $u$. Let $E_j^{(r)}=Y_j-P_j^{(r)}$. Subtraction gives
$$
 E_j^{(r)}=p_{j-1}E_{j-2}^{(r)}+p_{j-2}E_{j-1}^{(r)}
            +E_{j-1}^{(r-1)}E_{j-2}^{(r-1)}.
$$
The coefficients of $P_j^{(r)}$ and $E_j^{(r)}$ are nonnegative. For the former, $P^{(1)}-P^{(0)}$ is obtained by propagating the nonnegative defects of the initial guess. For later rounds the defect of the previous solution equals the product of the last two propagated increments at the preceding positions, again nonnegative. Induct first in round and then in position. The error identity proves the other claim. In particular $p_j\preceq (1+u)^{N_j}$.

Put $D=2^r$. The error vanishes through degree $D-1$ and its degree-$D$ coefficient $A_{j,r}$ has recursion
$$
 A_{j,r}=A_{j-1,r}+A_{j-2,r}+A_{j-1,r-1}A_{j-2,r-1}.
$$
Here $A_{j,0}=N_j$ for $j\ge1$ and all boundary coefficients are zero. At a position with $N_j<D$ the error vanishes identically. Otherwise
$$
 A_{j,r}\ \preceq\ E_j^{(r)}/u^D\ \preceq\ A_{j,r}(1+u)^{N_j-D}.
$$
For $r=0$ use the sum of the geometric series for $((1+u)^{N_j}-1)/u$. The error identity and the bound on $p$ propagate the comparison. Apply the same comparison to the product error $Y_{m-1}E_m^{(r)}+P_m^{(r)}E_{m-1}^{(r)}$ with coefficient $A_{m,r}+A_{m-1,r}$ and total exponent $N_m+N_{m-1}$. At the actual complex $u$ the relative remainder beyond its leading term has modulus at most $\exp(2t)-1<1/2$.

To bound $A$, start with $\phi^j/2\le N_j\le\phi^j$ for $j\ge1$. Given upper bounds $A_{j,r-1}\le b\phi^{dj}$, $d=2^{r-1}$, summing the Fibonacci propagator yields
$$
 A_{j,r}\le b^2\phi^{-3d}\phi^{2dj}\sum_{k\ge0}\phi^{-(2d-1)k}
 \le 3 b^2\phi^{-3d}\phi^{2dj}.
$$
For a lower bound $A_{j,r-1}\ge a\phi^{dj}$ at $j\ge 2(r-1)+1$, use only the last forcing product. This gives the same formula with $a^2$ instead of $3b^2$ for $j\ge2r+1$. Iterating and using $2\delta/\pi\le |u|\le\delta$ proves the first result, since $\sum_{k=1}^r 2^{r-k}3\cdot 2^{k-1}=3r2^{r-1}$.

## Componentwise projection

Use relative phases $p_j/Y_j=e^{-i a_j}$ and relative raw error $E_j=q_j/Y_j-1$. At round zero $a_j=N_j\delta$ for $j\ge1$ and zero on the boundary. The new raw error is
$$
\begin{aligned}
 E_j={}&e^{-ia_{j-1}}E_{j-2}+e^{-ia_{j-2}}E_{j-1}\\
       &+4\sin(a_{j-1}/2)\sin(a_{j-2}/2)
         \exp[-i(a_{j-1}+a_{j-2})/2].
\end{aligned}
$$
The new phase error is $-\arg(1+E_j)$. At small nonnegative $a$ the forcing term has positive real part of second order and **negative imaginary part of third order**. Terms arriving from earlier positions stay in the same quadrant.

Here are bounds uniform in round and position. Put $t_j=\delta\phi^j$. Suppose $0\le a_j\le b\,t_j^d$ for all $j$, $d=3^{r-1}$. The base constant is $b=1$. In the expansion of $E_j$ along paths each term has argument between zero and $-2\sum_{\ell<j}a_\ell$ with boundary indices included. An earlier angle can be used at most twice since an edge leaving position $k$ uses index $k-1$ or $k-2$, and the final forcing uses the two preceding indices with half weights. The maximum absolute argument and sum of term magnitudes are therefore at most
$$
 6b\phi^{-d}t_j^d,\qquad
 3b^2\phi^{-3d}t_j^{2d}.
$$
The first estimate uses the geometric series. The second uses the same Fibonacci summation as before. As long as $b t_j^d\le1/64$, all terms have positive real part or vanish and the new angular error is in
$$
 [0,\ 18b^3\phi^{-4d}t_j^{3d}].
$$
Use this new upper constant in the induction. The smallness condition is preserved because $18(1/64)^3<1/64$.

For the lower bound suppose $a_j\ge a\,t_j^d$ when $j\ge2(r-1)+1$, starting with $a=1/2$. At $j\ge 2r+1$, the last forcing term alone has negative imaginary part of magnitude at least a fixed constant times $a_{j-1}^2 a_{j-2}$ by the sine bound on this interval. There is no cancellation. Since $|E_j|<1/2$, the new angular error is at least $c a^3\phi^{-4d}t_j^{3d}$ with an absolute $c>0$.

The angular errors of the last two positions add, and the chord is comparable to the angle. Iterating these two bounds gives the second result because $\sum_{k=1}^r 3^{r-k}4\cdot 3^{k-1}=4r3^{r-1}$. Both Newton error recurrences give two more exact positions per iteration starting from the exact boundary pair.

## Interpretation

This separates three questions often combined in a single rollout score. The physical state can have exactly the right energy while still carrying the wrong phase. Imposing even the separate exact magnitudes changes how fast an algorithm can repair the phase. Finally the group coordinate itself makes the tail exactly linear. For the original problem with unknown future durations or with additional transverse motion, the reduced rotation no longer suffices. The [phase repair calculation](phase_repair.md) gives one alternative on the unreduced system. The finite comparisons use **different Jacobians and a different projection** and must be interpreted accordingly.


## Numerical prediction before the check

The constants at small $t$ can also be predicted for fixed $r$ as $m$ increases. First take the leading Taylor coefficient at $t=0$ for that finite $m$, then let $m$ grow. For the error at a single position, in units $(\delta\phi^j)^{q^r}$, start with $c_0=\phi/\sqrt5$. For $d=q^{r-1}$ use
$$
 B=\frac{\phi^{-3d}c_{r-1}^2}{1-\phi^{-2d}-\phi^{-4d}} .
$$
For Cartesian take $q=2$ and $c_r=B$. For projected take $q=3$ and
$$
 c_r=\frac{(\phi^{-4d}+\phi^{-5d})(c_{r-1} B+c_{r-1}^3/2)}
                  {1-\phi^{-3d}-\phi^{-6d}}.
$$
The coefficient for the product is $c_r(1+\phi^{-q^r})$.

Indeed $B$ is the limiting scaled Cartesian coefficient or, for projection, the real coefficient of the raw relative error. In the projected calculation the leading negative imaginary part comes from multiplying the real error by the other coordinate's angle, plus the last forcing term's sine. The two different allocations of the exponents $d$ and $2d$ to positions $j-1,j-2$ give the factors $\phi^{-4d}$ and $\phi^{-5d}$. Taking the argument leaves this leading coefficient unchanged. In each case after scaling by the appropriate power of $\phi^j$, the linear propagation has positive coefficients summing to less than one and the inhomogeneous term has a limit by induction. This proves coefficient convergence. The order of these limits matters, especially when raising a fitted constant to a very high power.
