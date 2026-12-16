# Predicting a shorter interval by subtracting two observed intervals

15 December 2026 UTC. New deployment control on [fixed models](orbit_replication.md). The [earlier affine test](transport.md) used integer combinations and known invertibility. Here the predictor may be a Transformer and need not have an inverse or satisfy any composition relation.

## Reversing an observed step

Consider a fully observed, invertible autonomous flow $G_t$ over a compact state space with reference distribution $\mu$. Suppose $F_h$ predicts durations $h\in[1,2]$. Suppose a map $B$ estimates the inverse of $G_1$ by predicting the start given a measured endpoint from the training bank. For an unseen duration $0<t<1$, evaluate
$$
 \widehat G_t=F_{1+t}\circ B .
$$
If $B=G_1^{-1}$ and $F_{1+t}=G_{1+t}$, this is exact. It only uses the learned forward model at a supervised duration, even if that model itself has poor behavior at short times. The reverse map can be a shared lookup rather than a trained neural model.

Assume $F_h$ is $L$-Lipschitz and $G_{-1}$ pushes $\mu$ to a measure bounded above by $M\mu$. Let $e_h^2=\mathbb E_{x\sim\mu}\|F_h(x)-G_h(x)\|^2$ and $b^2=\mathbb E_{z\sim (G_1)_\#\mu}\|B(z)-G_{-1}(z)\|^2$. Then
$$
 \int_0^1 \mathbb E_\mu\|\widehat G_t-G_t\|^2dt
 \le 2M\left(L^2 b^2+\int_1^2 e_h^2dh\right).
$$
Insert $F_{1+t}\circ G_{-1}$. The first difference is bounded pointwise by $L\|B-G_{-1}\|$. The change of variables $z=G_1(x)$ in the reverse risk gives $\mu\le M (G_1)_\#\mu$. Integrating the second difference at $G_{-1}(x)$ uses the same bound. These are population errors. A reverse nearest-neighbor interpolator has zero training error but its $b$ here need not vanish.

One can alternatively use $B\circ F_{1+t}$ if $B$ is Lipschitz and the relevant pushforward densities are controlled. For $[1,1+a]$ one can divide $t$ into $m=\lceil1/a\rceil$ equal steps. Compose the first rule $m$ times. Replacing one true step at a time bounds each error by the Lipschitz bound for the remaining learned steps and the true-prefix density bound. The integral of a one-step error over $t\in[0,1]$ is at most $m$ times the integral over $[0,a]$. Constants can grow rapidly with $m$. No such argument covers arbitrary shorter times with a single second duration. None of these procedures applies to a genuinely lossy observation that does not determine the state.

## Pilot

Reuse both pilots at excluded seed 43991. For each seed generate 512 new independent start positions, uniform on the torus, and one jittered uniform duration per stratum of $(0,1)$. Use NumPy default_rng([45401,seed]), drawing positions then jitters. The desired outputs are horizontal-unit-motion centered, binary64, in physical units. The learned policies all use their frozen first-position maps. Write $d_h(x)=F_h(x)-x-h(1,0)$ and $r(z)=B(z)-z+(1,0)$. Evaluate periodic functions at states reduced modulo one. Compare

* Direct $d_t(x)$ and unshifted $d_{1+t}(x)$.
* Subtraction $d_{1+t}(x)-d_1(x)$ at the original position.
* Reverse before, $r(x)+d_{1+t}(x+r(x))$. Also subtract the fitted displacement $d_1(x+r(x))$ in place of adding $r(x)$, so the resulting map is exactly the identity at zero.
* Reverse after, $d_{1+t}(x)+r(x+t(1,0)+d_{1+t}(x))$.
* A diagnostic using the true $r$ before the learned map, computed from the exact negative-time motion. Never enter this in model selection or describe it as feasible from the training bank.

Estimate $r$ once per training bank from **only the labeled unit-duration examples**. At each measured target position modulo one store the negative of the centered displacement. Use its nearest neighbor and a local affine fit to the 16 nearest neighbors with geodesic coordinate differences on the torus. Solve normal equations after adding $10^{-10}$ to the slope diagonal, leaving the intercept unpenalized. The primary reverse map is the local affine fit. Give the nearest-neighbor result for the reverse-before comparison. For an entirely nonparametric baseline, on Spread fit the same local affine rule to the forward displacement of the other half of the bank in two position coordinates and elapsed time. Use it at $1+t$ after estimating the reverse. The time coordinate has unit scale and does not wrap. This model uses a large fraction of the original data at prediction time. Report its storage and timing separately. Score pooled RMSE, velocity-scaled RMSE in the shortest eighth using the lower bound $1/128$ as a denominator floor, and conditional RMSE by duration eighth. Save every query, estimate, score, duration and source identifier. Measure calculation times including index construction.

Use at most 20 minutes and 1 GiB on one low-priority CPU thread with GPUs hidden. After the pilot freeze a follow-up protocol before scoring other systems. A reverse prediction on the three discrete designs is a stress test since $1+t$ itself is then typically a new duration. The guarantee applies on Spread at population level, subject to its assumptions.
