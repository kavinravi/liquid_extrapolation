# Finite check of the cubic contribution

15 December 2026 UTC. New diagnostic after the [post-test proof](one_change_rate.md). Under the Gaussian reference evaluate the exact expectation $\mathbb E_Q[ZW]$ used in that proof for small block sizes, without drawing new histories. This is a signed moment, not a squared error. Check both the power and its coefficient.

Let $z=H_3(w^\top X_i)$ in a single block. Set $A=\mathbb E_Q[M_i\otimes D_i]$, $B'=\mathbb E_Q[z(M_i\otimes D_i)]$. Each entry is an average over shifts $v,u$ of the exact path and the one-change mixture. For $A$ use $\exp(v^\top u)$ and for $B'$ multiply by $(w^\top(v+u))^3$. The top right block of the $m$-th power of the block matrix with diagonal $A$ and upper right $B'$ gives the sum over possible insertions. Left-multiply by the product of two fair rows and right-multiply by $\theta\otimes1-1\otimes\theta$, then divide by $\sqrt m$. This gives the exact target in real arithmetic. Check one block with four observations independently using direct quadrature on the original Gaussian variables.

The leading coefficient of $m^3\mathbb E_Q[ZW]$ predicted by the proof is
$$
 4c_B\int_0^1 [ (\pi_0\otimes\pi_0)e^{tL}]_{-,+}
 e^{-(\kappa+q)(1-t)}\,dt,\quad
 L=Q_\kappa\otimes I+I\otimes Q_\kappa+
 q\,\operatorname{diag}(\theta\otimes\theta).
$$
Here $Q_\kappa$ is the generator with off-diagonals $\kappa/2$ and diagonals $-\kappa/2$. For the coefficient take
$$
 c_B=\frac{\kappa^2}{4B^2}\sum_{0\le s<t<B}
 \left(\frac{-2\sqrt{q/B}(S_t-S_s)}{\|d\|}\right)^3 .
$$
Indeed the probability of a given pair of flips is $\kappa^2 h^2/(4B^2)+O(h^3)$ at fixed $B$, and the limiting direction is $d/\|d\|$. The expected product of two prefix masses follows the tensor transition $\mathbb E_Q[D_i\otimes D_i]=I+hL+O(h^2)$ since at like endpoints the Gaussian inner-product factor is $1\pm qh+O(h^2)$, with the sign from the product of the two initial signs. At unlike endpoints that factor multiplies a transition mass already $O(h)$. The suffix determinant has expectation $1-(\kappa+q)h+O(h^2)$. This gives the displayed integral by Riemann sums. The diagnostic evaluates the integral via a five-dimensional matrix exponential.

Use $B=4,5,8,10$, the same four $(\kappa,q)$ pairs and $m=16,32,\ldots,8192$ in powers of two. Check the ratios and keep the actual matrices, directions, masses and records. Record errors even for the shortest grids. One low-priority CPU thread with CUDA disabled. Allow 10 minutes and 256 MiB.
