# Placing one more group of labelled histories

15 December 2026 UTC. The [duration spectrum](duration_spectrum.md) describes transfer at arbitrary population errors. This note chooses just one more group of training durations for a family with two possible frequencies. It gives an exact local information criterion. It does not assume local information orders the errors of every trained estimator.

## The midpoint has a blind frequency

Let $u=|X|$, $X$ uniform on $[-1,1]$, $b=\log 2$, $\theta=2\pi\log u/b$, and $z=\log_4(h/h_0)$ in $[0,1]$. Let
$$
 F_{j,\eta}(\theta)=\theta+\eta_1\sin(j\theta)+\eta_2\cos(j\theta),\qquad j\|\eta\|_2<1.
$$
Transport by solving $F_{j,\eta}(\theta')=F_{j,\eta}(\theta)+2\pi z$. The conditional mean of the sign-corrected polarity $S\theta_{\rm sign}$ is
$$
 m_z(X)=.4\operatorname{sign}(X)\exp(b\theta'/(2\pi)).
$$
At input zero use response zero. The baseline at $\eta=0$ has $m_z=.4\,2^z X$. Whenever $jz$ is an integer, $\theta'=\theta+2\pi z$ exactly. Every coefficient value then gives the same observations as the baseline. At the two endpoints all frequencies are hidden. Adding the midpoint $z=1/2$ leaves every even frequency hidden.

## The criterion

Consider the local alternatives $\eta=t(\cos\phi,\sin\phi)$ at $t=0$, and average their one-label Fisher information over a uniform phase $\phi$. This is half the trace of the two-coefficient information matrix. It is a design criterion for local alternatives with a direction averaged in advance. Marginalizing a random phase in the data likelihood before taking derivatives would be a different operation. The common hidden sign path is observed during training. Conditional likelihood of the polarities depends on these signs only through $S\theta_{\rm sign}$, so information adds across positions even in one short history.

At zero coefficients, the response derivative vector is $m_z b/(2\pi)$ times the difference of the sine and cosine vectors at $\theta$ and $\theta+2\pi z$. The squared norm of that difference is $4\sin^2(\pi jz)$. Dividing by $1-m_z^2$ for the binary likelihood and taking half the trace gives the average information
$$
 2(b/(2\pi))^2\,I_j(z),\qquad I_j(z)=W(z)\sin^2(\pi jz),\qquad
 W(z)=\frac{\operatorname{atanh}(.4\,2^z)}{.4\,2^z}-1 .
$$
The weight uses the integral of $m_z^2/(1-m_z^2)$ over the uniform coordinate. Any distribution $\nu$ of the extra labels has score
$$
 \Gamma_K(\nu)=\min_{1\le j\le K}\int I_j(z)\,d\nu(z).
$$
The objective protects against which of $K$ frequencies is present, with the remaining sensor and detector known. Nuisance parameters can reduce effective information. This criterion differs from estimating a vector of all sine and cosine terms simultaneously. Related Fourier design questions are studied by [Dette, Melas and Shpilev, AISM 2007](https://www.ism.ac.jp/editsec/aism/pdf/059_4_0655.pdf).

## Optimum for the first two frequencies

For $K=2$ the unique optimal design, even among randomized mixtures of training spacings, puts **all additional labels at $z=2/3$**. That is $h=h_0 4^{2/3}$, or about .15749 for $h_0=1/16$. Its score is $3W(2/3)/4\simeq .135509$. At $1/3$ both squared sine factors are the same as at $2/3$ but the weaker observation reduces information. The new choice is exactly blind to the third frequency.

Here is a proof with explicit slack. Put $z_*=2/3$, $B=(\log W)'(z_*)$ and
$$
 \alpha=2/3+B/(2\pi\sqrt3),\qquad
 f(z)=\alpha I_1(z)+(1-\alpha)I_2(z).
$$
Since $W$ is strictly increasing we need only consider $1/2\le z<1$. Reflection increases the value of $f$ on the first half except where both terms vanish. The score of any design is at most $\int f\,d\nu$ for any $\alpha$ between zero and one. At $z_*$ both squared sines equal $3/4$ and the indicated choice gives $f'(z_*)=0$.

To see strict maximality set $L=\log4$, $t=.16\cdot4^z$. The integral representation of $W$ has positive integrand $w=t u^2/(1-tu^2)$ on $0<u\le1$. Therefore $(\log W)'$ is the $w$-weighted mean of $L/(1-tu^2)$, and $(\log W)''$ is the same weighted mean of $L^2 t u^2/(1-tu^2)^2$ plus the variance of $L/(1-tu^2)$. In particular
$$
 (\log W)''\le L^2\frac{t+t^2/4}{(1-t)^2}.
$$
Use the variance bound of a quarter of squared range. At $z_*$, $.40<t<.41$. The weighted mean of $u^2$ is at least $3/5$, its value under weights $u^2$ alone, since the extra factor is increasing. Jensen thus gives $L/.76\le B\le L/.59$. In particular $.834<\alpha<.884$.

Write
$$
 f=W\sin^2(\pi z)\,J,\qquad J=\alpha+4(1-\alpha)\cos^2(\pi z).
$$
Then $(\log \sin^2(\pi z))''=-2\pi^2/\sin^2(\pi z)$ and $(\log J)''\le -8\pi^2(1-\alpha)\cos(2\pi z)/J$. On $[1/2,2/3]$ these two contributions sum to less than $-3.9$ using $J\ge\alpha$, whereas $(\log W)''<2.6$. On $[2/3,1)$ use $\cos(2\pi z)\ge-1/2$ and $\sin^2(\pi z)\le3/4$. The sum is less than $-18$, whereas $(\log W)''<11.1$ since $t\le.64$. Thus $\log f$ is strictly concave on this half and $z_*$ is the unique maximizer. The point mass there attains the resulting upper bound for both frequencies.

## A normalization that works for any bandwidth

There is a separate simple benchmark if designs are compared **per unit of total detector weight**. Now divide $\Gamma_K$ by $\int W\,d\nu$, or equivalently absorb the normalized $W$ into the design probabilities and ignore it in $I_j$. The answer is then $(K+1)/(2K)$ for every $K$. To see this use the nonnegative square
$$
 \frac1{K+1}\left|\sum_{l=0}^K e^{2\pi i lz}\right|^2
 =1+2\sum_{j=1}^K (1-j/(K+1))\cos(2\pi jz).
$$
A weighted mean of the first $K$ cosine moments with weights summing to $K/2$ is at least $-1/K$, so at least one squared sine moment is at most $(1+1/K)/2$. Equal normalized masses on the nonzero multiples of $1/(K+1)$ attain equality by summing roots of unity. They give **zero** information for $j=K+1$. A continuous uniform design in the normalized measure yields a squared sine moment of $1/2$ at every frequency. These are two different resource constraints. Only the preceding two-frequency result optimizes the stated phase-average criterion at fixed label count.
