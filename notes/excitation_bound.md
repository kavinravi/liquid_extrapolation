# Why the 52 labels suffice under ideal rounding

This is a uniform result about the exact [nonlinear switched oscillator](resonance.md) and the [three rounds of active measurements](excitation.md). It uses model structure, exact reset, exact actuation of the given binary32 pulses and **rounding only at measurement**. It concerns neither an unknown model class nor a physical sensor with a fixed absolute noise floor. All inequalities below hold over the full nonlinear coefficient box.

## Statement

Consider two systems producing the same recorded labels in all three rounds. Their three parameter values differ coordinatewise by less than $3\times10^{-18}$. In particular if each parameter is itself binary64, the systems are identical. The smallest spacing on any of these parameter intervals is at least $2^{-54}$. This statement is about the information in the data. We evaluate the specific interval reconstruction algorithm separately.

## Proof

Use $F_i(x)=-a_i x/\sqrt{1+b_i x^2}$ with $a_0=D$, $a_1=G$, $b_i=\eta s_i(1+a_i)$, so $a_i\in[0.5,1.5]$ and $0<b_i<4.34$. For each mode and $x=1/8,3/8$, let $\delta$ bound the absolute difference of the two *exact* single-pair responses, and take the smallest such common bound. Put $M$ equal to the largest absolute difference of $D,G,\eta,b_0,b_1$.

**Conditioning of the four single-pair responses.** At a fixed $x$, the derivative magnitude of $(x/y)^2$ in $y$ is $2x^2/|y|^3$. The response magnitude for either system is at least $0.5x/\sqrt{1+4.34 x^2}$. Both responses have the same sign. The derivative bound on their connecting segment is below 180 at both input values. Write $\ell_j=(x_j/F_i(x_j))^2$ using the smaller then larger input. Then
$$
p=1/a_i^2=(9\ell_1-\ell_2)/8,\qquad q=b_i/a_i^2=8(\ell_2-\ell_1).
$$
It follows that $|\Delta p|\le225\delta$ and $|\Delta q|\le2880\delta$. Since $p\ge4/9$, $a=p^{-1/2}$ changes by less than $450\delta$ when $\delta>0$, and
$$
|\Delta b|\le(9/4)(|\Delta q|+4.34|\Delta p|)\le9000\delta.
$$
For $\eta=b_1/((1+G)\sqrt{G/D})$ the partial derivative magnitudes in $b_1,G,D$ are each below 2 throughout the enclosing box. More precisely the derivative in $b_1$ is below $1/3$, and those in $G,D$ are below 2 since $4.34/((1+1.25)\sqrt{1.25/0.65})<1.4$. Thus $M\le12000\delta$, also when $\delta=0$.

**Precision from the repeat observations.** Identical labels imply identical adaptive inputs $-c$ and $-v$. The first response has magnitude at most $1.5(3/8)<1$. Its residual $r=F_i(x)-c$ therefore satisfies $|r|\le2^{-25}$. The next unrounded response $z=F_1(r)$ has $|z|<2^{-24}$. Subtracting its rounded observation $v$ leaves $|z-v|\le2^{-49}$. The final common observed label $w$ is the rounding of $z-v$ for each system. Consequently $|\Delta z|\le 2^{-72}$, allowing the larger spacing at a power-of-two boundary. These bounds include subnormals.

To recover the original residual, invert the growing map
$$
r=-z/\sqrt{G^2-b_1 z^2}.
$$
On this small interval the denominator exceeds 1.24. The magnitudes of its inverse-map derivatives are
$$
\frac{G^2}{(G^2-b_1 z^2)^{3/2}},\qquad
\frac{|z|G}{(G^2-b_1 z^2)^{3/2}},\qquad
\frac{|z|^3}{2(G^2-b_1 z^2)^{3/2}} .
$$
The first is below 1 by writing it as $(1-b_1 z^2/G^2)^{-3/2}/G$. The sum of the last two is below $10^{-7}$. The mean value bound with common $c$ therefore gives $\delta\le 2^{-72}+10^{-7} M$. Substitution yields
$$
M\le\frac{12000\, 2^{-72}}{1-12000\,10^{-7}}<3\times10^{-18}.
$$
The argument is uniform and needs no Bayesian prior or training seed. The extra labels in each trajectory are included in the 52-label budget even though only 12 final responses enter the calculation.

## Where the precision comes from

The [indistinguishable training pairs](rounding.md) and the bound above use different observations. The first design uses many random trajectories. The second design measures a residual twice after controlled resets. A binary floating-point measurement has increasingly fine absolute resolution near zero. The corresponding input corrections are small as well. The final label can depend on numerical errors **inside** the simulator that are much larger than its rounding cell. A numeric precision claim must specify the internal dynamics and the measurement process separately.

[M. Casini, A. Garulli and A. Vicino](https://skoge.folk.ntnu.no/prost/proceedings/cdc-2008/data/papers/0998.pdf) study optimal inputs for a scalar gain with quantized observations and extend their method to finite impulse response models. [Kester's converter tutorial](https://www.analog.com/media/en/training-seminars/tutorials/MT-024.pdf) gives an electronics example where later stages measure a residue. [Shi et al., 2026 preprint](https://arxiv.org/abs/2611.20836) study quantizer design using a Fisher information estimator for dynamical systems. Here the quantizer is fixed and the intervention is a sequence of repeated trajectories. These are related problems. We make no claim of priority for measuring residuals or for adaptive experiment design.
