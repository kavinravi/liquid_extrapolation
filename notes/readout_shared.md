# Sharing a short transition across starting positions

Development pilot, 15 December 2026. Use the same archived design, fitted reading surface, eight time weights, held-out comparisons, calibration and deployment as the [pointwise registration pilot](readout_maps.md). Seed 50991. Having seen the small local singular values there, ask if fitting a spatially shared displacement directly can give better switch estimates than local inversion followed by projection. The method gets no intermediate states, shear axes or accelerations.

On the $24\times24$ grid use real orthonormal Fourier features $P$ of bandwidth two on both axes. With $Q_h(x)=x+P(x)\Theta$ fit the 50 real displacement coefficients by minimizing
$$
  \sum_x\|A(Q_h(x))-A_h(x)\|^2 .
$$
Take six undamped Gauss–Newton steps from zero, dropping singular values at most .001 of the largest and projecting each proposal to a Frobenius ball of radius $3h$. This is an RMS constraint. Local registration used a pointwise constraint. Save every iterate and the singular values, ranks and residuals, including the terminal system. The rank loss in a single scalar equation at a single point need not imply a rank loss in a shared parameter, and a large computed rank need not imply good recovery. The remaining stages use the same right compositions and time interpolator as before.

Compare Shared at $h=1/32$ to five one-change controls. One and Two use one and two time weights. Shortfit takes one optimization step. Bigstep uses $h=1/8$ and 16 ticks. Wide uses bandwidth four for fitting and composing. Evaluate all ten worlds and verify equality between the two blind fits, replay and hashes. Budget one low-priority CPU thread for 10 minutes plus 10 for replay and 1 GiB. No GPU use.
