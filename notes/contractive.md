# Stable hidden transitions under switching

14 December 2026 UTC, development experiment. Compare an exactly integrated nonlinear state-dependent decay with an implicit midpoint model using the same field. Use a common Euclidean norm for all commands, including after switches. This removes an ambiguity of checking eigenvalues one mode at a time. Explicitly compare a model with no nonlinear damping and one without mixing across pairs. [Implementation](../contractive/__init__.py) and [checks](../tests/test_contractive.py).

## Transition

The encoder produces a center $c$, an orthogonal matrix $Q$ and pair-specific scalar coefficients. A single Householder reflection $Q=I-2vv^\top$ with $v=(1,p)/\|(1,p)\|$ mixes the state. The fixed-basis ablation takes $Q=I$. Split $Q(h-c)$ into planar pairs $z$. With context and coefficients held fixed during the command, each pair follows
$$
\dot z = \omega J z - a z - b(z-\Pi_R z), \qquad J(x,y)=(-y,x).
$$
Here $\Pi_R$ is projection onto the radius-$R$ disk. The last term increases damping when the current distance to equilibrium is above $R$. Its instantaneous rate contribution $b\max(0,1-R/\|z\|)$ is **state dependent**. The linear ablation takes $b=0$. The coefficient net is a two-layer SiLU MLP with hidden size rounded to target $6d^2$ weight entries at width $d$. The center uses tanh. Set $a=0.01+2\sigma(a_0-2)$, $\omega=2\sigma(w_0-1)$, $b=2\sigma(b_0-1)$ and $R=0.05+0.9\sigma(R_0)$. The raw coefficients are functions only of the encoded command. Map the displacements back by $Q^\top$ and add them to the previous state. The output of the shared trunk is a learned linear readout of this updated state.

## Two numerical choices

The exact angle advance is $\omega t$. Below threshold the radius decays exponentially at rate $a$. Above threshold it follows $\dot r=-(a+b)r+bR$ until it reaches $R$. The time above threshold is
$$
s=\min(t,\log(1+(a+b)(r_0-R)_+/(aR))/(a+b)).
$$
Propagate toward the outer equilibrium $bR/(a+b)$ for $s$ and then decay toward zero for $t-s$. The computation uses displacements and treats the zero radius continuously. This exact flow composes under subdivision of a held context.

For implicit midpoint, let $F$ denote the vector field above, $m=z_0+tF(m)/2$ and $z_1=2m-z_0$. Set $k=1+ta/2$, $j=t\omega/2$, $v=tb/2$. The inner solution has radius $r_0/\sqrt{k^2+j^2}$. Use it if it lies in the disk. Otherwise the unique outer radius $p>R$ solves
$$
r_0^2=((k+v)p-vR)^2+j^2p^2.
$$
Recover the angle by inverting the two-dimensional linear map at this radius. This method requires no iterative solver. Unlike the exact flow, one full midpoint step and two halves need not agree. During training use the chosen method at the original grid, then keep it at test time.

## What is guaranteed

The map $z-\Pi_R z$ is monotone. For example it is the gradient of $\tfrac12(\|z\|-R)_+^2$, a convex function. The skew part contributes zero to any quadratic difference. Hence for two states $x,y$, $\langle F(x)-F(y),x-y\rangle\le -a\|x-y\|^2$. Under the exact dynamics the distance shrinks by at least the factor $\exp(-at)$ in each pair. The implicit method also cannot expand distances. Subtract two steps and take a difference of squared norms to get
$$
\|\Delta z_1\|^2-\|\Delta z_0\|^2=2t\langle\Delta m,F(m)-F(\tilde m)\rangle\le0.
$$
Changing the orthogonal matrix or center between commands preserves these comparisons whenever both trajectories receive **the same sequence of contexts**. This bounds propagation of a hidden-state perturbation. It says nothing by itself about the fit, error in the driving signal, a perturbed attention history, or learning a physical system with several attracting states. Identities are mathematical and tested numerically. This is not a floating-point certificate.

### First experiment

Use the [original one-seed fixed-clock pilot](fractional.md) with exactly its training data, validation controls, optimizer and width. Include four exact choices from crossing nonlinear versus linear with changing versus fixed basis, the two mixed midpoint choices, an attention-free nonlinear mixed model and the earlier [nonlinear shear](clock_sweep.md) for comparison. Fit all 32 cases including failures. Compare ordinary, quadratic and cubic recurrent scores from the earlier pilot separately after verifying the input hashes. No uncertainty estimates or model selection on held-out measurements. A smooth linear stable system can still win against the nonlinear model. If the target amplifies small perturbations persistently or has several stable equilibria for fixed input, strong contraction can hinder transfer.

For context on existing stability ideas see [Lipschitz recurrent networks](https://www.stat.berkeley.edu/~mmahoney/pubs/lipschitz_rnns_iclr21.pdf), [Meunier et al. on convex potentials](https://proceedings.mlr.press/v162/meunier22a.html) and [Ryu and Yin, chapter 2 on reflected resolvents](https://large-scale-book.mathopt.com/LSCOMO.pdf#page=55). No claim that stable recurrent updates or the midpoint guarantee are new.
