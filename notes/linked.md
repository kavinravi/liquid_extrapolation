# Repeated changes of center can read a word from one duration

15 December 2026 UTC. One free hold of the [spin oscillator](phase.md) is sensitive on the scale $1/T$. The loss of phase on long displacement histories raises another question. Can many changes of center create **exponential** sensitivity even if all durations are bounded and the entire true trajectory stays bounded?

Here is a constructive worst-case result on that same oscillator. It concerns a specially designed family of pulses. It does not assert that trajectories sampled in the random [displacement study](displacement_replication.md) have this behavior. The geometry is related to [linked twist maps](https://arxiv.org/abs/0805.4367) and [horseshoes in switched planar systems](https://arxiv.org/abs/2604.26447). We give a direct finite calculation including the visible coordinate, an input encoding and a precision bound. We need no general theorem about chaos.

## The command sequence

As in the earlier experiment, $\dot z=i\nu(|z-u|^2)(z-u)$, $\nu(P)=\pi/4+\pi P/2$, from $z=0$, with observation $x=\mathrm{Re}(z)$. Prepare by holding $u=1/2$ for one duration $s$. After that, alternate $u=0$ for 10 and $u=1/2$ for 10. Each hold can be ten unit steps. Read $x_i$ after preparation and after each pair of holds.

For **any** $n$-bit string there exists a duration $s$ such that its $i$-th zero yields $x_i\le .36$ and its $i$-th one yields $x_i\ge .54$ for $i=0,\ldots,n-1$. The entire trajectory stays within distance 1.12 of zero. The only variable in the commands is $s$. Moreover if the first $k$ bits agree, the input durations produced below differ by at most $10^{-k}$. These statements concern real arithmetic.

## A contraction to construct the inputs

At the start of pair $i$ let $p_i=|z|^2$ and $q_i=|z-1/2|^2$. At the intervening turn the two values are $(p_i,q_{i+1})$. Work on the lower half plane at all boundaries of the long holds. Write
$$
 x=p-q+1/4,\quad Y=\sqrt{p-x^2},\quad
 \alpha(p,q)=-\arccos(x/\sqrt p),\quad
 \beta(p,q)=-\arccos((x-1/2)/\sqrt q).
$$
Thus $z=x-iY$, and the two arguments are its angles around zero and $1/2$. Let $c_i=.30$ for bit zero and $.70$ for bit one. Set $q_0=.25$, $p_{n-1}=c_{n-1}$. Solve the following simultaneous equations for $0\le i<n-1$.
$$
\begin{split}
 p_i &= c_i+\frac{\alpha(p_i,q_{i+1})-\alpha(p_i,q_i)}{5\pi},\\
 q_{i+1} &= .30+\frac{\beta(p_{i+1},q_{i+1})-\beta(p_i,q_{i+1})}{5\pi}.
\end{split}
$$
Indeed $10\nu(c_i)$ is $4\pi$ or $6\pi$, and the angle increment above that number of turns is exactly $5\pi(p_i-c_i)$ on the first hold. The second hold uses the same identity with base .30. Hence the equations enforce the exact rotations, including their endpoint angles and both radii. Prepare with $s=\arccos(1-2p_0)/\nu(.25)$, so $x_0=p_0$ and the imaginary part is negative.

Use the box $|p_i-c_i|\le .03$, $|q_i-.30|\le .08$. On the entire larger rectangle $p\in[.27,.73]$, $q\in[.22,.38]$, we have $x>0$ and $Y^2\ge p-(p+.03)^2\ge .1524$, hence $Y>.39$. Differentiation gives
$$
 |\alpha_q|=|\beta_p|=1/Y<2.57,\qquad
 |\alpha_p|=\frac{p+q-.25}{2pY}<1.91,\qquad
 |\beta_q|=\frac{p+q-.25}{2qY}<4.09 .
$$
The corrections in the two equations are bounded by $.16(2.57)/(5\pi)<.03$ and $.46(2.57)/(5\pi)<.08$. Their maximum row sum of absolute derivatives is at most $2(4.09+2.57)/(5\pi)<.85$. Iteration therefore converges to a unique solution in the box, simultaneously over all positions of the word. The bounds on $x_i$ follow by substitution. During each hold the distance to its own center is constant, giving the claimed global bound of $1/2+\sqrt{.38}<1.12$ on the second hold and $\sqrt{.73}$ on the first.

## Distinguishability

Compare the solutions to two words of the same length, writing $P_i,Q_i$ for absolute differences of the two radii squared. Until their first differing bit the derivative estimates give
$$
 P_i\le .217(Q_i+Q_{i+1}),\qquad
 Q_{i+1}\le .342(P_i+P_{i+1}).
$$
The second inequality holds even across a bit change. Since $Q_0=0$ and $.217\cdot .342<1/13$, induction gives $P_{i+1}\ge 10P_i$ as long as bit $i$ agrees. Indeed for $i>0$ use $P_{i-1}\le P_i$ in $P_i\le .217\cdot .342(P_{i-1}+2P_i+P_{i+1})$. Thus $P_0\le .46\,10^{-k}$ after $k$ matching bits, and $|ds/dp_0|=1/(\nu(.25)\sqrt{p_0(1-p_0)})<2$. This proves the stated duration bound.

* With uniform random bits, pair words differing only in their last bit. For any $L$-Lipschitz final position predictor the terminal RMSE is at least $(.18-L\,10^{1-n})_+/2$ by the triangle inequality. This concerns a common suffix with an arbitrary number of observations predicted along it. There are no target observations provided as inputs.
* An encoder reading the duration once before the horizon is chosen needs at least $n$ bits to be uniformly accurate to less than .09 on every requested position. Two words sharing a code differ at some position. A simple code of $n$ bits suffices for the binary decisions, by storing the word itself. For fixed small absolute error on the real positions, $O(n)$ bits also suffice by uniformly rounding the initial duration. Both rotations are smooth with a bounded derivative on a fixed neighborhood of the bounded paths. Choose the rounding error smaller than the accuracy times the inverse of a common step bound raised to $2n$, and use induction.
* These are information limits on this family, even for an estimator with the correct equations. They say nothing by themselves about typical sensitivity on a different input distribution. Conversely, exact command selection supplies no guarantee of stable repeated composition.
