# A block of switched dynamics can require linear space

Development result, 14 December 2026 UTC. For the [nonlinear switched oscillator](resonance.md), one real state pair suffices in serial. In contrast, consider replacing **any contiguous block** of commands by a continuous vector computed from that block alone. We need a vector that works with *every* possible earlier state and later continuation. This is what an exact fixed-size associative scan of the input commands would give. We prove an obstruction even to **uniform approximation** under this information restriction. It has no lower bound on average error, on GPU time, or on general parallel algorithms.

## What composes

For a matrix $M$ and positive semidefinite $P$ let
$$
T_{M,P}(h)=Mh/\sqrt{1+h^\top P h}.
$$
A pulse-free command in this oscillator has
$$
M=\sqrt D\begin{pmatrix}0&1/s\\-s&0\end{pmatrix},\qquad P=\eta\,\mathrm{diag}(s,1/s).
$$
Direct substitution shows that doing $(M,P)$ and then $(N,Q)$ gives $(NM,P+M^\top Q M)$. This associative law includes noncommuting matrices and state-dependent damping. A block with at most $k$ pulses can be represented by at most $k+1$ such pairs with the $k$ translations interleaved, for a specified pattern of pulse times. Storing the positions as well costs $O(k+1)$ entries. The pattern is discrete. Extracting the pattern from an amplitude by an equality test can itself be discontinuous.

For comparison, in the linear system $\eta=0$, arbitrary pulses cost only an affine matrix and a vector for the whole block. If the task always starts with one injection and has no more pulses, the nonlinear law also has a constant-size solution. **The two-sign challenge alone does not imply a lower bound on block width.** The distinction concerns forced sequences, including arbitrarily small additional pulses.

## Statement

Fix **any** one nonlinear system with parameters in the ranges of [the experiment](resonance.md). Take length $T=802m+3$ commands for any integer $m\ge1$. Start from rest. Inputs are real, with arbitrary modes, the usual fixed duration, and pulses in $[-0.6,0.6]$. One selected block of $2m$ commands starts at the second command. Its mode sequence is fixed in advance, and only the $m$ even positions **within the block** have variable pulses.

Suppose the prediction at the end depends on this block only through a map $S:[-0.6,0.6]^m\to\mathbb R^d$ continuous in the pulse amplitudes, with no access to the exterior when computing $S$. The predictor can use the entire exterior, length, location and true physical parameters. The decoder can be arbitrary. Then

> If $d<m$, there are two inputs with the same summary and the same exterior, whose final positions are opposite and each have magnitude greater than $1/3$.

Thus a predictor with uniform absolute error at most $1/3$ needs $d\ge m$ on this block, or $\Omega(T)$ coordinates. Padding at the start with zero pulses allows larger lengths when the block position may be chosen. The statement includes continuous associative reductions that must permit this split. The argument uses only a single cut around the block. For a model that reads the prefix first, the state entering the block can influence how the block is encoded, violating the premise. An attention path that passes information around the summary also violates it. All other information from the block must count toward $d$.

## Proof

### 1. Choose the switches to keep cumulative gains bounded

In the proof, a step is a pair of commands. At the start of a pair the velocity is zero. Apply mode $i$ with no pulse, then mode 0 with pulse $u_j$. Substitution leaves zero velocity and the scalar transition
$$
x_j=F_j(x_{j-1})+u_j,\qquad
F_j(x)=a_j x/\sqrt{1+b_j x^2},
\quad a_j=-D s_i/s_0,\quad b_j=\eta s_i(1+|a_j|).
$$
The two choices are $a_j=-G$ or $-D$. Set $P_0=1$, $P_j=a_jP_{j-1}$. Choose $-G$ if $|P_{j-1}|\le1$ and $-D$ otherwise. By induction $D\le |P_j|\le G$. This schedule is independent of the pulses.

Let $B_0=0$, $B_j=\sum_{i=1}^j b_i P_{i-1}^2$ and write $b_*=\eta s_1(1+G)$ for the largest pair coefficient. Every increment of $B$ lies between $c=\eta s_0(1+D)D^2$ and $C=b_* G^2$. Their ratio $\kappa=c/C=(D/G)^3(1+D)/(1+G)$ is at least $1/45$. Also $b_*<4.34$ and $b_1=b_*>1$.

Give the initial position the value $x$ by the first pulse of the whole sequence. For zero block pulses,
$$
x_j=P_j x/\sqrt{1+B_j x^2}.
$$
Define $H_x(u)=x_m$ as a function of all the block pulses. Differentiating the suffix after pulse $j$ gives
$$
\partial_j H_x(0)=\frac{P_m}{P_j}
      \left(\frac{1+B_jx^2}{1+B_m x^2}\right)^{3/2}.
$$
For intuition, multiply by the common denominator and expand around $x^2=0$. The first $m$ Taylor coefficients give a Vandermonde matrix on the distinct $B_j$, scaled by nonzero factors. The block can carry $m$ independent infinitesimal changes. For an approximation result we need a bound on their size.

### 2. Every pulse direction can be seen by some prefix

Let $\|v\|_2=1$, $z_j=B_j/B_m$, $w_j=v_j P_m/P_j$ and $t=B_m x^2$. The derivative in direction $v$ is
$$
\frac{g(t)}{(1+t)^{3/2}},\qquad g(t)=\sum_{j=1}^m w_j(1+z_jt)^{3/2}.
$$
We will find $t\in[0,1/256]$ with derivative magnitude at least $\lambda=2^{-54m}$. The constants are intentionally conservative. Only the exponential order is important.

The $z_j$ lie in $(0,1]$ with gaps $|z_j-z_k|\ge\kappa |j-k|/m$. We have $\max_j |w_j|\ge1/(3\sqrt m)$ and $\sum|w_j|\le3\sqrt m$. Choose $j$ attaining the maximum and use its cardinal polynomial
$$
L_j(z)=\prod_{k\ne j}\frac{z-z_k}{z_j-z_k}=\sum_{\ell=0}^{m-1}l_\ell z^\ell.
$$
The sum of its absolute coefficients is bounded by
$$
\frac{2^{m-1}(m/\kappa)^{m-1}}{(j-1)!(m-j)!}\le(8e/\kappa)^{m-1}.
$$
For $m>1$ use $\binom{m-1}{j-1}\le2^{m-1}$, $n!\ge(n/e)^n$ and $m/(m-1)\le2$. For $m=1$ the polynomial is 1. Since $w_j=\sum_\ell l_\ell \sum_i w_i z_i^\ell$, at least one moment of order $\ell<m$ has magnitude at least $(\kappa/(8e))^{m-1}/(3\sqrt m)$. The magnitudes of successive binomial coefficients of exponent $3/2$ have ratio at least $1/6$. Hence at least one Taylor coefficient of $g$ of degree below $m$ has magnitude at least $6000^{1-m}/(3\sqrt m)$.

Write $\tau=1/256$, $N=8m$. For the degree-$N$ Taylor truncation of $g(\tau s)$ one coefficient therefore has magnitude at least $2^{-21(m-1)}/(3\sqrt m)$. A polynomial of degree at most $N$ on $[0,1]$ has every coefficient bounded by $(4e)^N$ times its largest absolute value on the grid $i/N$, $0\le i\le N$. Indeed the sum of the coefficient norms of the cardinal polynomials is at most $2^N N^N\sum_{i=0}^N 1/(i!(N-i)!)\le(4e)^N$. At a grid point the truncation must reach at least $2^{21-53m}/(3\sqrt m)$. All binomial coefficients used here have magnitude below 2, so the omitted tail is bounded by $6\sqrt m\,2^{-64m}/255$, less than half that lower bound. Dividing by $(1+t)^{3/2}<2$ still leaves at least $\lambda$. The chosen prefix $x=\sqrt{t/B_m}$ satisfies $0\le x\le1/16$. Every unperturbed position at pair boundaries then has magnitude below 0.1.

### 3. A continuous summary has a collision

At any pulses, $|F'_j|\le|a_j|$. Products of these derivative bounds over *any* contiguous run in the chosen block are at most $G/D\le3$. Consequently, along $u=rv$, the magnitude of the first derivative of any position in the block with respect to $r$ is at most $3\sum |v_i|\le3\sqrt m$. Also $|F_j''|\le3G\sqrt{b_*}$. The chain rule transports each new second derivative source through a product bounded by 3. Summing at most $m$ terms gives
$$
|\partial_r^2 H_x(rv)|\le 3m(3G\sqrt{b_*})(3\sqrt m)^2 < 512 m^2.
$$

Take $r=\lambda/(512m^2)$. The [Borsuk–Ulam theorem, Theorem 1.1](https://www.maths.gla.ac.uk/~mpowell/BorskUlam.pdf#page=1) gives an antipodal pair $rv,-rv$ with the same summary if $d<m$, padding the range with zeros when needed. For $m=1,d=0$ this is immediate. Pick the *same* prefix $x$ for both using step 2 with this $v$. Taylor's theorem yields
$$
|H_x(rv)-H_x(-rv)|\ \ge\ 2r\lambda-512m^2 r^2=r\lambda .
$$
Both values have magnitude below 0.2 by the first derivative bound.

### 4. Give the colliding blocks a common continuation

Apply one more growing pair with $a=-G$ and $b=b_*$. Choose the same final pulse in that pair to subtract the average of its two unforced outputs. It has magnitude at most $0.2G\le0.3$. The magnitude of the derivative of this unforced map on $[-0.2,0.2]$ exceeds $1/2$. Positions after recentering are thus $\pm\delta$ with
$$
\delta\ge r\lambda/4=\frac{2^{-108m}}{2048m^2}\ge2^{-121m}.
$$

Finally append $L=400m$ growing pairs with no pulses. The common squared magnitude $Y^2$ obeys
$$
Y^{-2}=\delta^{-2}G^{-2L}+\frac{b_*}{G^2-1}(1-G^{-2L}) < 1+8.
$$
Here $(5/4)^{16}>2^5$, so $G^L>2^{125m}$, and $b_*<4.34$ while $G^2-1\ge9/16$. The signs are opposite. The prediction is the same, so one of the two absolute errors exceeds $1/3$. This uses one initial command, $2m$ commands inside the block, two for recentering and $800m$ in the final continuation. All pulses are in the allowed range. The nonlinear law bounds the true state independently of $m$. This proves the claim.

## Interpretation and limitations

The inputs in this proof depend on the summary and can require exponentially fine real precision. At large $m$ the particular amplitudes above can round to zero even in double precision. This is a statement about continuous maps and uniform extrapolation, with no implication that the same hard pairs occur with appreciable probability in the random training distribution. The collision step is existential. The computational checks test the identities and numerical conditioning, not the topological theorem. Discontinuous encoders, bounded alphabets, additional interactions between blocks, and methods allowed to query the block again require separate analysis.

There is no conflict with [Farsang et al., RiccatiSSM, 2026 preprint](https://arxiv.org/pdf/2609.35441#page=3). Their scalar quadratic dynamics have fractional-linear flows, for which translations themselves are fractional-linear, so matrix products still suffice. For the scalar analogue $x\mapsto a x/(1+bx)$ the exponent in our derivative calculation becomes 2. The moment argument then stops after degree two. The general connection of finite dynamical families with closed Lie algebras is classical, see [Cariñena, Grabowski and Marmo](https://arxiv.org/abs/math-ph/0610013). Topological restrictions on continuous pooling also appear for [permutation-invariant set functions](https://jmlr.org/papers/v23/21-0730.html). Our target here is a particular ordered, forced response with a known two-state serial solution. For discrete state tracking under finite precision see [Brandoit et al., 2026 preprint](https://arxiv.org/abs/2609.32447). These comparisons give context and do not establish priority.

## A short case with ordinary pulse sizes

The exponential constants in the general proof can obscure what happens for small blocks. Here is a separate bound for **every continuous scalar summary of two pulses**. A challenge of just **87 commands** suffices. The possible pulse vectors lie on the perimeter of $[-0.08,0.08]^2$. Only two possible initial positions are needed.

Use two growing pairs within the block. Write $F(x)=-G x/\sqrt{1+b_* x^2}$ and $H_x(u)=F(F(x)+u_1)+u_2$. Somewhere along this square $S(u)=S(-u)$, by the intermediate value theorem applied to their difference between antipodes. The exterior starts with a pulse $x=0$ or $x=0.4/\sqrt{G^2-0.16b_*}<0.44$, giving $F(x)=0$ or $-0.4$, respectively. For $u_1\ne0$, half the signed separation is
$$
D_x=u_2-G u_1 A_x,\quad
A_x=\frac{1}{2|u_1|}\int_{F(x)-|u_1|}^{F(x)+|u_1|}(1+b_* t^2)^{-3/2}\,dt .
$$

At zero prefix $A_x$ exceeds $0.959$, while for the other prefix it is below $0.865$, by $1<b_*<4.34$. If $|u_1|\ge0.04$ the larger $|D_x|$ is at least $1.25\cdot0.04\cdot0.09/2=0.00225$. Otherwise $|u_2|=0.08$ and $|D_x|\ge0.08-1.5\cdot0.04=0.02$, also valid at $u_1=0$.

We have $|H_x|\le1.5(0.4+0.08)+0.08=0.8$. Use the contracting pair of modes 0 then 0 to recenter. Its output before the pulse has magnitude at most $0.65\cdot0.8=0.52$. Its derivative has magnitude greater than $0.2$ on this whole interval, since $\eta s_0(1+D)<1.2$. As in step 4, the common recentering pulse leaves opposite positions with magnitude at least $0.00045$. Now use 40 growing pairs. Since $0.00045(5/4)^{40}>1$, each final magnitude is greater than $1/3$. This proof still concerns a continuous summary on a real box. An extremely sharp continuous map sampled only on a finite grid is a different problem.

A particularly simple summary to break stores both $H_0(u)$ and its derivative with respect to $x$ at zero. For $u=(a,-F(a))$ the two vectors $u$ and $-u$ both give zero response and identical initial slope at zero. Take $a=0.05$, which keeps the second pulse below 0.08. At the other initial position the responses differ. This example concerns a specific two-coordinate summary. The scalar obstruction above is uniform over all continuous encoders with one coordinate.
