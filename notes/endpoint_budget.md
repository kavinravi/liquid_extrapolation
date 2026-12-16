# Paying for validation out of the training budget

15 December 2026 UTC. Development at 47991 only. The [first selection experiment](endpoint_select_replication.md) kept the training budget fixed and gave the competing rules additional independent validation samples. In the smallest training setting, this meant 32 times as much data for validation as for fitting. Here every strategy has **the same total number of observed transitions**. Evaluate the cost of withholding data and whether a single refit recovers that cost. Compare against rolling a candidate forward to observed times, and check how errors behave when a simple answer is nearly exact.

## Data and laws

Use half-sizes $n=1024,8192,65536$. Each system has $2n$ independent random starts, times uniform on $[1,2]$ and standardized independent normal errors. Use default_rng([47989,seed,log2 n]) for these three arrays. As in the [original noisy experiment](endpoint_noisy.md), share the same arrays across fields and two noise levels $.01,.05$ within each size. Keep the same 256 uniform query sites and use three binary fractions of the time unit $1/128,1/8,1/2$. Use all 10 methods, including the deliberately poor Split and Zero. Keep all models' squared errors and the minimum. Use each adjusted monotone piecewise linear map with unwrapped displacement for both selection and scoring.

The original families Smooth, Small and Large use the half-size for their system law, held fixed across training budgets. Add the following systems using default_rng([47993,seed,case]) with zero-based cases. All phases below are uniform on the circle.

1. Ripple uses the same conjugacy as Smooth with harmonics $7,11,15$, amplitudes $.32,.13,.08$, three independent phases then speed uniform in $[.8,1.3]$.
2. Mixture uses a single harmonic with integer frequency uniform on 1 through 8, amplitude log-uniform on $[.005,.60]$, random phase and speed uniform on $[.08,.42]$. Draw in this order.
3. Equilibrium uses $\dot x=\lambda\sin(2\pi(x-a))/(2\pi)$ with random phase $a$ and $\lambda$ uniform on $[.35,1.35]$. Solve by multiplying $\tan(\pi(x-a))$ by $\exp(\lambda t)$ on each interval between stable points. This law has zero velocity at fixed points.

## Protocol

Fit the ten predictors on the first $n$ observations. For every horizon, compute the following three choices using the other $n$ observations, without evaluating any true query error.

* **Direct** uses the same one-dimensional pair comparisons and largest defeat distance as the [mean tournament](endpoint_tournament.md). Use the constant drift from the first half to center. Keep the full matrix.
* **Guard** uses the Direct choice only if it beats the constant drift on the summed directional criterion by more than 2.5 empirical standard errors. Otherwise choose the constant. This is a regularization heuristic for near-constant motion. The winner is selected on the same observations. The margin is not a calibrated confidence statement.
* **Roll** repeats the same candidate from every held-out start for $\lfloor T/t\rfloor$ steps, then takes the remaining fraction of one displacement. Minimize mean squared error against the actual noisy late displacements. Use exact interpolation on the 256-site piecewise linear proposal at every step. This competitor needs neither a Jacobian nor an on-grid duration. It assumes a fractional last step.

Record both the original chosen error and the error obtained by refitting that method to all $2n$ records. No further decision is made on the refit. Compare to fixed Drift, Shared, Narrow and ODE trained on all records, and to the earlier prior lookup applied at the half-size and corresponding original query indices 1, 3 and 5, then fitted on the full sample. The lookup uses results from previous simulations and is not a validation-free universal rule. Test matched-budget regimes in each field, with separate results on the three new laws. Inspect ties and small signals.

Use one single-thread low-priority CPU worker with all GPUs hidden for up to 20 minutes including a separate exact replay, at most 2 GiB private storage. Numba 0.65.0 is installed for exact sequential rollouts and is optional outside this data-generation script. Use no fast math or parallel compilation. Keep all measurements, predicted maps and label arrays, validation rollouts, directional margins against drift, decision statistics and scores. Compare the optimized validation calculation with explicit formulas and the equilibrium solution with independent numerical integration. Fail on nonfinite results and retain completed evidence.
