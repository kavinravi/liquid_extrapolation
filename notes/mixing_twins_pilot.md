# What happens when only the commands change?

16 December 2026 UTC. Diagnostic on the 36 frozen [pilot models](mixing_pilot.md) from system 59091. The original short-trajectory check for the Mild law can be passed by ignoring the commands. This test asks how much of the response the learner actually predicts. It introduces **new inputs**. Retain all original qualifications and failures.

## Two words from the same start

Generate 1,024 pairs independently of the earlier data for each amplitude. Within each pair keep the starting angles and terminal question fixed. Resample all commands independently in a second word. Both words have the original distribution. Share underlying random numbers between amplitudes. Evaluate at lengths 2, 4, 8, 16, 24 and 32. Also replace just **one** uniformly chosen command at lengths 4, 16 and 32 by the corresponding command in the second word. At 4, evaluate all sixteen ways to choose each of the four commands from the first or second list. Full word and one-command interventions stay on the test distribution.

Use fresh double-precision inputs and forecasts. Load all weights unchanged, including the fitted weights of any parent that failed a numerical check. Those failures remain disqualified in all formal comparisons. Each model consumes the question only in the final projection. Put the question at every prefix so forecasts can be extracted together. Verify the first 16 rows against cropping and leaving the question only at the terminal command. Check double-precision targets against extended precision at the ends of every evaluated family, requiring both maximum discrepancies below .00001. This is a separate test from replaying the original saved float32 predictions.

For a target $y$, response $p$ and second word denoted by a prime, report ordinary MSE and
$$
 D_y=\mathbb E[(y-y')^2]/2,\quad D_p=\mathbb E[(p-p')^2]/2,\quad C=\mathbb E[(y-y')(p-p')]/2,\quad
 R=1-\frac{D_y+D_p-2C}{D_y}.
$$
Estimate each expectation by a mean, then form the ratio within each system. The score $R$ is the fraction of the actual response explained in this squared-loss sense. A perfect response scores one, ignoring the changed commands scores zero and a badly wrong response can do worse. The primary diagnostic here is at four commands with the entire list replaced.

## Controls

Write $\phi_A(k)=8J_2(Ak)/(Ak)^2$ with value one at zero and $q=(1+\phi_A(1))/2$. Let $y_0=\sqrt2\cos(X_I+\gamma)$.

* **Start** predicts $q^t y_0$ at length $t$, the exact conditional mean given only the starting angles and question. Averaging one command multiplies the unit wave by $q$. The exact population MSE is $1-q^{2t}$. At four Mild commands its RMSE is .4124. It needs no knowledge of the phases. **Fixed ID** keeps the factor $q^4$ at every length.
* **Axes** uses $\phi_A(1)$ for every movement of the queried coordinate and one otherwise. **Radii** uses the zeroth Bessel function at the control norm on those movements. These are the corresponding conditional means when axis indicators and possibly radii are revealed.
* **Additive** knows the true phases. It sums the first-order effects of all commands plus Start, averaging out the other commands in each conditional expectation. It is a privileged test of interaction order. For the observed command at position $j$, the averaged suffix contributes $q^{t-j}$. If the queried angle moves, expand the response as a series in the initial held angle. Harmonic $b$ is multiplied by $[(\phi_A(1)+\phi_A(b))/2]^{j-1}$ for the prefix. Keep harmonics $-24,\ldots,24$. With amplitude at most three the omitted sum per command is below $10^{-19}$ by the factorial bound in the [width calculation](mixing_width.md). Verify the one-step rule directly and a two-step result using independent quadrature.

For the 16-way combinations, compute the ordinary Walsh coefficients in the four binary choices. For an interaction of order $j$ over independent commands, its expected contribution to order $k$ over the binary choices is $\binom jk2^{-j}$ times its squared norm. Each active factor splits equally into an average and a difference under independent replacement, while different interaction subsets are orthogonal in expectation. Invert this triangular transformation and report the estimates for prediction, truth, cross term and residual at orders zero to four. Individual estimates can be negative. Use this as a descriptive diagnostic.

## Budget

At timing draw 59685 the general sequence and physical model timings ranged from about .07 to 1.30 seconds each per amplitude. No significance tests on this pilot. Use one low-priority CPU thread up to 5 minutes including replay, .25 GiB private storage and no GPU. [Scoring](../scripts/mixing_response.py) · [Models and replay](../scripts/mixing_twins.py)
