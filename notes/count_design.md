# How many training lengths can resolve a clock error?

15 December 2026. Motivated by [the intervention on the fitted controller](planar_context.md). This is a population result for a model class. All clocks, command effects and the scalar sensor are unknown. The only observed state is the **initial** position. In this calculation the motions are translations. The planar experiments include nonlinear, noncommuting motions, which need a separate empirical test.

## The problem

A record starts at a uniform $x\in\mathbb T^s$. Token $(j,t)$ adds $b_j+t v_j$ to the current position, with $j$ one of $d$ commands. Read out an unknown real $g\in L^2(\mathbb T^s)$ at the end of the record. Let $n_j$ be the number of times command $j$ occurred and $T_j$ its total duration. The output is

$$
 f_{n,T}(x)=g\left(x+\sum_j(n_j b_j+T_j v_j)\right).
$$

The $b_j$ model a per-token displacement. Setting all of them to zero enforces invariance under subdividing a command without changing the total time. Even smooth corrections that vanish at time zero can agree exactly with a nonzero $b_j$ throughout the measured interval, by a smooth cutoff below its left end. A uniform smoothness bound would be an extra assumption.

Each training word $n_i$ has a positive population weight $p_i$, summing to one. Its common **per-token** duration $t$ varies uniformly in $[1,2]$. Changing the units covers the interval $[1/4,1/2]$. The full training experiment observes only the final scalar. Use the training distance

$$
 D^2(f,h)=\sum_i p_i \int_1^2 \| f_{n_i,t n_i}-h_{n_i,t n_i}\|_2^2\,dt.
$$

The norm integrates over initial positions. At test allow any sequence of one to $H$ tokens, with times in $[0,2]$ varying arbitrarily. Let $C$ be the smallest constant such that **every** pair of models satisfies
$\|f_{n,T}-h_{n,T}\|_2\le C D(f,h)$ at **every** such query. This is a perturbation guarantee on the observed functions. There is no assumption about an optimizer, and estimating these functions from finite samples is a further problem.

## Exact criterion for one query

Write $r_i=(1,n_i)$ and $r=(1,n)$. The training functions determine the query in this class if and only if

$$
 r\in\sum_i \mathbb Z\,r_i
 \quad\text{and}\quad
 T\in\sum_i\mathbb R\, n_i . \tag{1}
$$

In particular, learning all pure commands at length four can leave the two-and-two switch ambiguous. Add a quarter turn on every A. Four A's make a full turn. Two A's followed by two B's give half a turn. They reverse a cosine reading. A **different** ambiguity works even if every possible four-token word is labeled. Add $u$ on every token and replace $g(z)$ by $g(z-4u)$. There is zero error on all four-token queries and a displacement $(k-4)u$ on length $k$. A training set with lengths four and sixteen for every pure command still allows a quarter-turn ambiguity. Training lengths four and five for every pure command suffice. In particular, the lengths' spread and the real rank of a design alone do not settle (1).

**Proof.** Work harmonic by harmonic. Equal outputs force equality of the two coefficient magnitudes. For a nonzero pair the phase difference in turns has the form

$$
 \alpha+n\cdot u+T\cdot w\pmod 1 ,
$$

where $\alpha$ is the phase difference of the sensors and $u,w$ are the projections of the two parameter differences on this harmonic. Equality on almost every $t$ in the interval implies $n_i\cdot w=0$ and $\alpha+n_i\cdot u=0\bmod 1$ for each row. This proves sufficiency. If the real condition fails, choose a vector annihilating the training counts but with nonintegral dot product against $T$. If the integer condition fails, there is a character of $\mathbb Z^{d+1}$ vanishing on the rows and nontrivial on $r$. To see this, take integer Smith normal form. A free coordinate can use an arbitrarily small phase difference. On a diagonal cyclic factor of order $a$, take phase $1/a$ in that coordinate. In each case realize the character on a single cosine in one dimension with suitable translation and sensor phases. This proves necessity.

## Exact stability formula

Write $\|z\|_{\mathbb T}$ for distance to the nearest integer. For a fixed query the square of the best constant equals

$$
 \sup_{\alpha,u,w}
 \frac{\sin^2\!\pi(\alpha+n\cdot u+T\cdot w)}
 {\sum_i p_i\int_1^2\sin^2\!\pi(\alpha+n_i\cdot(u+t w))\,dt}. \tag{2}
$$

Omit $0/0$ and assign infinity to a positive numerator over zero. Here $\alpha,u$ range over turns and $w$ over real vectors. Formula (2) includes the value one.

For any Fourier coefficient pair of magnitudes $a,b$, the squared discrepancy is $(a-b)^2+4ab\sin^2(\pi\,\text{phase})$. This gives the upper bound by integration and Parseval. A single cosine pair of equal amplitudes attains each ratio. This proves sharpness, also for arbitrary state dimension. In the absence of rate differences, $w=0$, (2) is just a quotient of trigonometric polynomials. Linearizing near zero gives a valid lower bound, potentially arbitrarily optimistic about the whole parameter space.

Two elementary facts will be used below. First, $2\|z\|_{\mathbb T}\le|\sin\pi z|\le\pi\|z\|_{\mathbb T}$. Second,

$$
 \int_1^2\sin^2\!\pi(A+tB)\,dt
 =\tfrac12[1-\cos(2\pi(A+3B/2))\,\operatorname{sinc}(B)]
 \asymp \|A+3B/2\|_{\mathbb T}^2+\min(1,B^2),
 \tag{3}
$$

where $\operatorname{sinc}(B)=\sin(\pi B)/(\pi B)$. For $|B|\le1/2$ use the positive lower bound on sinc and its quadratic drop from one. Outside this interval its absolute value stays bounded below one. Equations (1) and (3) also show that for any fixed design the identified queries have finite constants. Express the centered phase by the integer coefficients for $r$. Use real coefficients on $n_i$ for $T-3n/2$ when the denominator is small. Otherwise the numerator is bounded by one.

## Optimal choice of training words

Let $2\le K\le H$ be integers. Limit each training word to at most $K$ positive-duration tokens and use at most $m$ distinct words. Allow arbitrary fixed positive weights on the chosen support. We optimize over the support and weights. The subscript $d$ allows constants depending only on the number of commands.

**Theorem.** If $m\le d$ then $C$ is infinite for every design. If $m\ge d+1$ then

$$
 \inf C\asymp_d \max\{H/K,\ H^{d/(m-1)}\}.\tag{4}
$$

If each training word must hold a single command throughout, then, writing $q=\lfloor m/d\rfloor$,

$$
 \inf_{\rm held} C\asymp_d
 \max\{H/K,\ H^{d/(m-1)},\ H^{1/q}\}.\tag{5}
$$

The conclusions hold even when the only **test** words of interest are pure commands of all lengths from one to $H$, with a single constant time per token. For the lower bounds it is enough to take $w=0$ in (2). The upper bounds cover all test words and durations.

For example, with two commands and five training words, the second term scales as $H^{1/2}$ in both designs. With two commands and **seven** training words, $H^{1/3}$ again gives the same exponent. With three commands and **eight** training words the exponents are $3/7$ for unrestricted words and $1/2$ for pure commands. In contrast, in the class with all $b_j=0$ fixed across all models, just $d$ pure words at length $K$ give the optimal order $H/K$. For $H$ proportional to $K$, the number of words needed for bounded amplification in (4) or (5) grows as $\log H$.

### Lower bounds

All rows $(1,k e_j)$ with $1\le k\le H$ span a real space of dimension $d+1$. Thus a missing dimension violates (1). For $m\ge d+1$ take $\alpha=0$ and every $u_j=1/(2H)$ in (2). A length $H$ gives numerator one and the training RMS is at most $\pi K/(2H)$. The same argument with $u=0$ and $w_j=1/(2H)$ at test time one gives the bound for the class without displacements.

For the second term consider the $H^d$ distinct vectors $z$ in the $1/H$ grid on $\mathbb T^d$. Map them into at most $m-1$ circles by

$$
 z\longmapsto ((n_i-n_1)\cdot z)_{i\ge 2}.
$$

Two images have coordinatewise distances at most $2H^{-d/(m-1)}$. Indeed, divide each coordinate into $\lceil H^{d/(m-1)}\rceil-1$ equal boxes. Use the nonzero difference $u$ and set $\alpha=-n_1\cdot u$. Every training sine is small. For a coordinate $u_j\ne0\bmod 1$, the mean squared numerator over the $H$ pure lengths of command $j$ is $1/2$. This proves the second lower bound with an absolute constant, including when some rows coincide.

For held words at most $q$ rows involve a least represented command $j$. Repeat this argument with the $H$ possible phases on that coordinate alone, $\alpha=0$ and at most $q$ circle coordinates $k u_j$. If the command is absent, (1) fails directly.

### Ingredients for the upper bounds

Use capital $\Delta$ for the square root of the denominator of (2). Put $a=\alpha$ and $z=u+3w/2$. By (3) the weighted RMS distance of $a+n_i\cdot z$ from zero on the circle is $O(\Delta)$. We can use this on any row of weight bounded below by a constant depending on $d$, and in RMS on any group of rows given a fixed total weight. Call rows of the first type anchors. Every construction below uses only $O_d(1)$ anchors and groups. Give them equal total masses and use uniform mass within a group. Merge repetitions by adding their weights. At small $\Delta$, each anchor gives $|n_i\cdot w|=O_d(\Delta)$.

Suppose the target bound is $R\ge 1$ in (4) or (5). We only need to treat $\Delta<c_d/R$ for a sufficiently small constant $c_d$. Write $P$ for a scale comparable up to $d$-dependent constants to $H/R$. In each construction we will show

$$
 \|a\|_{\mathbb T}\lesssim_d\Delta,\qquad
 \max_j(\|z_j\|_{\mathbb T}+|w_j|)\lesssim_d \Delta/P . \tag{6}
$$

This suffices since the test phase is $a+n\cdot z+(T-3n/2)\cdot w$. For bounded $H/R$ we can use the $d$ one-token words and the two-token word of the first command, which immediately give (6) with $P=1$. The same reasoning with $b_j=0$ and pure words at length $K$ controls $K w_j$ and $a$ directly by (3), proving the remaining assertion for that class.

We use an elementary probability estimate. Suppose $X_1,\dots,X_L$ are independent nonnegative random variables with $\Pr(X_i\le u)\le A u$ for every $u>0$. Then

$$
 \Pr\{L^{-1}\textstyle\sum X_i^2\le h^2\}
 \le (C A h)^L.
$$

Indeed integrating the distribution function gives
$\mathbb E\exp(-X_i^2/h^2)\le A h\sqrt\pi/2$.
Apply Markov's inequality to the product. This avoids losses depending on the number of rows. In particular for a prime $p$, uniform $k$ in $1,\dots,p-1$ and nonzero $\ell\bmod p$, the circle distance of $k\ell/p$ has the required bound with $A=4$.

### Unrestricted words

Let $L=m-d-1$. If $L=0$, the bounded-scale construction suffices. Otherwise use distinct primes $p_j\asymp_d P$ small enough that $1+\sum p_j\le K$. This is possible at large scales by successive applications of Bertrand's postulate in disjoint intervals, since $H/R\le K$. Use the $d+1$ anchors
$e_1,e_1+p_j e_j$. They give $|w_j|\lesssim_d\Delta/P$ and

$$
 z_j=\ell_j/p_j+O_d(\Delta/P)\pmod1,\qquad 0\le\ell_j<p_j.
$$

Take the remaining $L$ words with counts $e_1+k$, independently sampling $k_j$ uniformly from $1,\dots,p_j-1$ for each coordinate. Subtract the first anchor. If the training distance is small then the RMS of the $L$ circle distances of $\sum_j k_j\ell_j/p_j$ is $O_d(\Delta)$.

For fixed nonzero $\ell$ this random turn is uniform over fractions with denominator $D=\prod_{j:\ell_j\ne0}p_j$ and numerators coprime to $D$, by the Chinese remainder theorem. There is no zero, and at most $2hD$ such numerators within distance $h$ of zero. The proportion of coprime numerators is at least $2^{-d}$. The probability bound and a union over at most $O_d(P^d)$ possible vectors show that some design has RMS at least $c'_d P^{-d/L}$ simultaneously for every nonzero vector. Here and below the constants can be chosen independently of $L\ge1$. Since $P\lesssim_d H/R$ and $R^{L+d}\ge H^d$, this excludes all nonzero $\ell$ at $\Delta<c_d/R$. The first anchor now yields (6).

### Pure-command words

Let $m=dq+r$, $0\le r<d$. If $q=1$ then $R=H$. It suffices to handle $q\ge2$. Write $p$ for a prime comparable to $P$, small enough that $2p+1\le K$.

**At least one extra row, $r>0$.** Now $R=\max(H/K,H^{1/q})$. Use command one at lengths $1,1+p$ and $1+k_i$ for $q-1$ independent uniform nonzero residues $k_i\bmod p$. Each other command gets lengths $p$ and $k_i$ for $q-1$ such draws of its own. This uses $dq+1$ rows. Give the nonrandom lengths anchor weights. For command one subtract the length-one anchor from its other observations. The length difference $p$ forces $z_1=\ell_1/p+O_d(\Delta/p)$ modulo one. The $q-1$ random differences can be chosen so that every nonzero $\ell_1$ has RMS distance at least $c p^{-1/(q-1)}$ by the probability estimate and a union over $p-1$ residues. This is at least a constant times $1/R$. Thus $\ell_1=0$ and the length-one row gives $\|a\|_{\mathbb T}=O_d(\Delta)$. Each other command can now use the same argument without the subtraction. The long anchors give the rate bounds in (6).

**Even allocation, $r=0$.** In this case $R=\max(H/K,H^{d/(dq-1)})$. For $q\ge3$, use lengths $1,1+p$ on every command as anchors, followed by $q-2$ independent draws at lengths $1+k$ on each. As above $z_j=\ell_j/p+O_d(\Delta/p)$ and $|w_j|\lesssim_d\Delta/p$. Each length-one row gives $\|a+\ell_j/p\|_{\mathbb T}\lesssim_d\Delta$. Set
$h=c p^{-1/(q-1-1/d)}$ for a small $c=c(d)$. If $\Delta$ is sufficiently small compared to $h$, all residues lie within circle distance $h$ of each other and the per-command RMS of the random distances $\|k\ell_j/p\|_{\mathbb T}$ is at most $h$. We can choose the draws to rule this out for every nonzero vector.

* If exactly $b$ entries are nonzero with $0<b<d$, there are at most $\binom db(2ph)^b$ choices because each is close to zero. Their combined probability is bounded by $\binom db (2ph)^b(C h)^{b(q-2)}$.
* If all entries are nonzero there are at most $p(1+2ph)^{d-1}$ choices. Their combined probability is bounded by $p(1+2ph)^{d-1}(C h)^{d(q-2)}$.

The sum is less than one for small enough $c(d)$ using $p h^{q-1}\le c^{q-1}$, $p h^{d(q-2)}\le c^{d(q-2)}$ and $p^d h^{d(q-1)-1}=c^{d(q-1)-1}$. These inequalities include $d=1$. Since $h\gtrsim_d 1/R$, all residues must vanish, proving (6).

**Two rows per command, $r=0$, $q=2$.** For $d=1$ we already have the bounded-scale construction. For $d\ge2$ use lengths $1,1+p_j$ on every command with $p_1=p$ and $p_j$ independently uniform in $p+1,\dots,2p-1$ for $j>1$. The anchors again force $z_j=\ell_j/p_j+O_d(\Delta/p)$, and all of these fractions must be close to $-a$. We can make their maximum pairwise distance at least $h=c_d p^{-d/(d-1)}$ for every nonzero vector. Indeed, when $\ell_1=0$ it is at least $1/(2p)$. Otherwise being within $h$ of $\ell_1/p$ would require $\|\ell_1 p_j/p\|_{\mathbb T}\le2ph$ for each other command. The probability of such an event for any nonzero $\ell_1$ is at most $p(8ph)^{d-1}<1$ for small $c_d$. Now $h\gtrsim_d 1/R$ and we conclude as before. This completes the proof.

### Two implications

With training functions known to an adversarial joint RMS tolerance $\epsilon$, and sensors of $L^2$ norm at most one, the optimal worst-case prediction error for a **fixed** design is comparable to $\min(1,C\epsilon)$ for $\epsilon>0$. Output any feasible model or zero for the upper bound. For the lower bound take two unit-norm cosine models approaching (2), with their joint midpoint as observation. If necessary scale both down to training distance $2\epsilon$. In a near-optimal ratio the query difference could itself be small. To cover that case, multiply every phase difference, including both rates, by the same positive integer. Take the first multiple for which the query distance in turns reaches $1/4$, or use the original phase if already that large. This multiple is at most a constant divided by the original query sine. The training RMS grows by at most this factor since $|\sin(kx)|\le k|\sin x|$. Thus the resulting query separation is bounded below and the training distance is $O(1/C)$ **before** any amplitude scaling. Infinite exact aliases are handled identically. No stochastic sample rate is implied.

A training set with one pure length for every command is insufficient for this model even if the physical simulator has no per-token shift. The optimizer can exploit a larger hypothesis class. Conversely, enforcing zero per-token displacement is only justified if such displacements are genuinely absent. An adversarial true token kick would invalidate that restriction.

## Scope and connections

The character criterion uses the same source of ambiguity as in phase-based localization. In [Tucker and colleagues, *Alias-Free Arrays*](https://pmc.ncbi.nlm.nih.gov/articles/PMC9757818/), phase agreement imposes integer congruences involving the array geometry. A free phase shared by all measurements is removed here by subtracting one training row. In a finite abelian group, averages of squared sines over generators are precisely the character calculation behind spectral gaps of symmetric random walks. The [Alon–Roichman theorem](https://onlinelibrary.wiley.com/doi/10.1002/rsa.3240050203) already gives logarithmic-sized random generating sets for expansion. [Friedman, Murty and Tillich](https://who.paris.inria.fr/Jean-Pierre.Tillich/publications/Abelian.pdf#page=1) prove the fixed-degree obstruction with the corresponding power in the group order, and tightness on large primes. [Hermon and Olesker-Taylor](https://arxiv.org/pdf/2102.02801#page=1) treat growing numbers of generators in specified regimes. Neither the box argument nor the exponent on a finite unrestricted group should be presented as new.

The questions here include a continuous parameter space, a maximum length, a sensor shared across lengths, arbitrary durations at test and a design constraint that can forbid every mixed word. The proof couples a local rate bound to a discrete separation argument under those constraints. [Ahuja and Mansouri](https://arxiv.org/pdf/2402.04875#page=1) study length and compositional generalization in several sequence model classes with structural or supervision conditions. The function class here is narrower and the loss of identifiability can already occur within a single harmonic. These distinctions are context for the result, without a first-in-literature claim.
