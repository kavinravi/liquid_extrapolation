# A single transfer result for uneven records

15 December 2026 UTC. This extends the [duration spectrum](duration_spectrum.md) in two ways. The terminal prediction can use arbitrary prescribed time increments and even have a random number of readings. The result also gives a shorter proof of the filter comparison there. All schedules are exogenous. A controller choosing the next time after reading an observation is outside this argument.

## No equally spaced observations required

Take positive steps $h_i$ with $\sum h_i\le T$. Condition on any given finite schedule and all side coordinates. At these coordinates let the two response sequences be $x_i,y_i$, with
$$
 |x_i|,|y_i|\le\min(m,M\sqrt{h_i}),\qquad m<1.
$$
The hidden sign starts fair, with adjacent correlations $\rho_i=\exp(-\kappa h_i)$ for a common known rate $0\le\kappa\le K$. Given the sign path, polarities are independent and have means $\theta_i x_i$ under the truth. The two exact posterior means $U_i,V_i$ start at zero and update by
$$
 U_i=\frac{\rho_iU_{i-1}+S_ix_i}{1+\rho_i U_{i-1}S_ix_i}
$$
and likewise for $V$ using $y$. Then conditionally, with constants depending only on $T,m,M,K$,
$$
 \boxed{\displaystyle \mathbb E_{\rm true}(U_N-V_N)^2\asymp
 \sum_i(x_i-y_i)^2.}\tag{1}
$$
The energy on the right can be concentrated at just one time, even the first measurement. This is a finite-sample comparison and requires no lower bound on the signal or switching rate.

**Proof.** Use independent fair polarities as the reference, denoted by subscript 0. The density relative to this law is
$$
 L=\mathbb E_{\theta}\prod_i(1+S_i\theta_i x_i).
$$
Jensen applied to the logarithm and the fair sign marginals gives $L\ge\prod_i\sqrt{1-x_i^2}\ge\exp[-M^2T/(2(1-m^2))]$. Applying Jensen to the square and then averaging over polarities gives $\mathbb E_0 L^2\le\prod_i(1+x_i^2)\le e^{M^2T}$.

For the upper bound put $Z_i=\operatorname{atanh} U_i$, $W_i=\operatorname{atanh} V_i$. In these coordinates the memory update $z\mapsto\operatorname{atanh}(\rho_i\tanh z)$ is 1-Lipschitz and vanishes at zero. Under the reference, the new evidence difference has an independent fair sign and magnitude $|\delta_i|=|\operatorname{atanh}x_i-\operatorname{atanh}y_i|$. Consequently $\mathbb E_0|Z_i-W_i|^2\le A_i$, $\mathbb E_0|Z_i-W_i|^4\le3A_i^2$ with $A_i=\sum_{a\le i}\delta_a^2$. Expand the powers and discard odd terms in the last sign to get the induction. Since tanh is 1-Lipschitz, Cauchy–Schwarz with $L$ gives the desired upper bound. We also have $\mathbb E_0 Z_i^2\le C_0=M^2T/(1-m^2)^2$ by comparing to zero.

For the lower bound stay in **posterior coordinates**. At each step abbreviate the old states by $U,V$ and drop the index on $x,y,\rho,h$. For the next fair sign $S$ the posterior difference equals
$$
 D(S)=\frac{A+SB}{c+Sd},\qquad
 \begin{aligned}
 A&=\rho(U-V)(1-xy),& B&=(x-y)(1-\rho^2 UV),\\
 c&=1+\rho^2 UVxy,& d&=\rho(Ux+Vy).
 \end{aligned}
$$
Write $D(S)=a+Sb$. Then $A=ca+db,\ B=da+cb$. The elementary inequality
$$
 A^2+\tfrac12 B^2\le(c^2+5d^2)(a^2+b^2)
$$
follows by bounding $3cdab$ by $(9d^2 a^2+c^2 b^2)/2$. The last factor $a^2+b^2$ is the conditional reference mean of the next squared error. Importantly $c^2+5d^2\le1+23M^2h$ and
$$
 \rho^2(1-xy)^2\ge\exp[-(2K+2M^2/(1-m^2))h].
$$
Set $C=2K+2M^2/(1-m^2)+23M^2$. Averaging over the past therefore gives
$$
 e_i\ge e^{-Ch_i}\left(e_{i-1}+\tfrac12(x_i-y_i)^2\mathbb E_0(1-\rho_i^2 U_{i-1}V_{i-1})^2\right),\quad e_i=\mathbb E_0(U_i-V_i)^2.
$$
The remaining expectation is bounded below by $(1-\tanh\sqrt{C_0})^2$ since $1-\rho_i^2UV\ge1-|U|$, and $\mathbb E_0|U|\le\tanh(\mathbb E_0|Z|)\le\tanh\sqrt{C_0}$ by concavity on the positive half-line. Thus iteration costs at most one fixed factor $e^{-CT}$ across the entire record. The density lower bound proves (1).

The same proof permits step-dependent common transition rates in $[0,K]$. If rates differ by at most $\Delta$, running the candidate with the true rates first gives an upper bound with another $O(\Delta^2)$ term. Indeed the derivative of the flow in log odds with respect to the rate has magnitude at most $h_i|\sinh W_{i-1}\cosh W_{i-1}|$. Propagate by the unit Lipschitz bound. Under the reference $\mathbb E_0\cosh(tW_i)\le\exp(t^2 C_0/2)$ by induction. Cauchy–Schwarz with $L$ bounds the second moment of the sum of these absolute changes under the truth by a constant times $\Delta^2 T^2$. We make no two-sided claim for different rates here.

## The relevant distribution weights elapsed time

Use the clocks $F,G$, relative periodic change $P=F\circ G^{-1}-{\rm id}$, short loss $E_\nu$ and denominator $D_j(\nu)$ of [the regular-grid calculation](duration_spectrum.md#model). Test steps have total one, $0<h_i\le h_0=1/16$, $z_i=\log_4(h_i/h_0)$. Include random schedules of any finite size independent of the signs, coordinates and polarities. Define a probability measure on the circle by
$$
 \Lambda=\mathbb E_{\rm schedule}\sum_i h_i\,\delta_{z_i\bmod 1},
 \qquad H_j(\Lambda)=\int\sin^2(\pi jt)\,d\Lambda(t).
$$
For this family $|m_z|\le .4$ and $|m_z|\le 3.2\sqrt h$ on these steps. Apply (1) and average over iid uniform coordinates. The spatial change of variables in the [spectral proof](duration_spectrum.md#proof-of-the-spectral-formula) gives
$$
 R_{\Lambda}\asymp\sum_{j\ge1}|P_j|^2 H_j(\Lambda),\qquad
 \sup_{E_\nu\le\epsilon}R_{\Lambda}\asymp
 \sup_{j\ge1}H_j(\Lambda)\min(j^{-2s},\epsilon/D_j(\nu)).
$$
The second formula uses the same derivative bounds and slack as [formula (4)](duration_spectrum.md#uniform-transfer-and-conditioning). In particular a small fraction of readings can dominate transfer if those steps cover most of the elapsed time. If every step is a whole power of four times $h_0$, this source of discrepancy is identically zero.

## A criterion for finite training schedules

Let $\nu$ have finitely many distinct atoms $z_1,\ldots,z_m$ with positive mass. Write $G_0$ for the subgroup generated by these translations on the circle. For $q\in G_0$ let $L(q)$ be the least Euclidean norm of an integer vector $v$ with $\sum v_i z_i=q\bmod1$. Take $L(q)=\infty$ off $G_0$. Then
$$
 \boxed{\displaystyle R_\Lambda\le C E_\nu\text{ for all admissible clocks}
 \quad\Longleftrightarrow\quad\int L(q)^2\,d\Lambda(q)<\infty.}\tag{2}
$$
If there are only finitely many possible test durations, it suffices to check membership for each duration of positive probability. For infinitely many, exact representability alone can fail.

**Proof.** Sufficiency follows by the addition inequality for sine and Cauchy–Schwarz with the fixed positive atom weights. Necessity follows from $H_j(\Lambda)\le C'D_j(\nu)$, which holds by testing one wave at a time. For clarity, the Cesàro argument of the [regular-grid proof](duration_spectrum.md#what-a-finite-set-can-certify) works in the averaged inequality. Weight by $\prod_i[(1+\cos(2\pi jz_i))/2]^N$ and normalize the Cesàro means by the mean weight. For each fixed $N$ the normalized weighted mean of $\cos(2\pi jq)$ is zero off $G_0$ and at most one on it. Passing the Cesàro limit inside the integral is valid by bounded convergence after normalizing by the finite-sum mean. The weighted denominator tends to zero as $N\to\infty$. Thus $\Lambda(G_0)=1$.

For the moment condition choose a rational basis $1,\alpha_1,\ldots,\alpha_r$ for the span of $1,z_1,\ldots,z_m$ and clear denominators by a common integer $B$. Then every $q\in G_0$ has the unique form
$$
 q=(a+u\cdot\alpha)/B\bmod1,\qquad a\in\{0,\ldots,B-1\},\quad u\in\mathbb Z^r.
$$
Not all pairs need be attainable. Write $u_i$ for the vectors of the training points. Taking $j=Bk$ in the inequality gives
$$
 \int \sin^2(\pi u(q)\cdot t)\,d\Lambda(q)
 \ \le\ C''\sum_i\sin^2(\pi u_i\cdot t)
$$
for $t=k\alpha\bmod1$. These points are dense on the $r$-torus. Indeed each nonconstant Fourier character has Cesàro mean zero by rational independence, hence trigonometric polynomials have their uniform mean. Approximation of a continuous function supported inside any open ball then shows that the ball is visited. By continuity and bounded convergence the inequality holds at every $t$. Put $t=\delta e_l$, divide by $\delta^2$ and use Fatou as $\delta\to0$. Every coordinate of $u(q)$ has finite second moment.

Finally the $u_i$ span $\mathbb R^r$ by the choice of basis. Choose $r$ independent columns. Write $u(q)$ in this basis and round coefficients to integers. The coefficients are $O(1+|u(q)|)$, leaving a bounded integral residual and one of finitely many possible $a$ residues. Each attainable leftover group element has some fixed representation in the original generators. Thus $L(q)\le C(1+|u(q)|)$, also valid for $r=0$ since the group is then finite. This proves (2).

For example train with the single interior generator $\alpha=\log_4 3$, irrational by unique prime factorization. Draw $k=1,2,\ldots$ with probability proportional to $k^{-2}$, then take $16\cdot 3^k$ equal steps. The resulting phases are $-k\alpha\bmod1$ and have representation length $k$. Every possible individual query has a linear transfer bound. The average query does not, since the second moment is infinite.
