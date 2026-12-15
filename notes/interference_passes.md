# How many scans reproduce the learned feedback?

15 December 2026 UTC. In the [interference pilot](interference_pilot.md) full and masked neural controllers agreed throughout training under Blind. Under Cross the scan controllers that saw only the two command-based power variables had an in-distribution error about .55 times the correction due to the unknown coefficients. The state controllers reached about .03 on the same scale. A comparison between these fits can mix training quality with extrapolation. The following three changes isolate **continuation at identical calibration fit**.

Use the exact same trained coefficients $\beta_t\in\mathbb R^3$ per position from the frozen Transformer or constant model. These coefficients depend only on commands. Keep the same sensor, timing and state dimension. Change how the state or its power is supplied to the return at each position. All controllers retain the power scan $Q$ and last-duration variable $R$. The learned rates have the linear form
$$
 G_t(P)=1+\beta_{H,t}(P-1)+\beta_{Q,t}(Q_y-1)+\beta_{L,t}(R_y-1).
$$
The motion of the selected coordinate $a$ and auxiliary $w$, holding coordinate $y$ unchanged, is a unitary update for any supplied complex $f$ and real $P$,
$$
 U(f,P)=
 \begin{pmatrix}s f & -c \\ c & s\bar f\end{pmatrix},\qquad
 c=\cos(T G_t(P)|f|),\quad s=T G_t(P)\operatorname{sinc}(T G_t(P)|f|).
$$
Here $\operatorname{sinc}(u)=\sin(u)/u$ is unnormalized. The continuous value at zero is one. The underlying fixed transfer is already included. The measurement uses the corresponding partial return and the actual held coordinate of that pass. Full feedback takes $f=y, P=|y|^2$.

## Three matched alternatives

**Signed.** Accumulate $A_j=\delta_j-\mathbf1_{b_j=b_{j-1}}A_{j-1}$ starting from zero, with $\delta_j=\pi/2-T_j$. Use $P=1$ unless the bit switches, then $P=\cos^2 A_{j-1}$. This determines the additional multiplier by an affine scan using only commands. Keep $f=y$ in the motion. For any of our calibrations this is the exact power from [the signed-sum identity](interference.md), since the overall sign of $A$ disappears. It can be wrong at the first switch for arbitrary initial angles.

**Cache.** Start with $P_t^{(0)}=1$. At pass $j$ use $P_t^{(j-1)}$ and the current physical $f=y_t^{(j)}$ in the motion. Save the actual incoming held power $P_t^{(j)}=|y_t^{(j)}|^2$ for the next pass. Each pass has nonlinear motion even though its extra multiplier can be computed in advance. The second pass is a control for the extra feedback alone.

**Scan.** Estimate the incoming complex spectator by $f_t^{(0)}=\sqrt{Q_y}\exp(i\phi_y)$, where the two angles start at the commanded values and $\phi_x\leftarrow\phi_x+\phi_y$ at each completed letter. Both the power and angle calculations are linear scans of input-dependent matrices. At pass $j$, use $f=f_t^{(j-1)}$ and $P=|f|^2$ in the matrix above. Apply it to the selected and auxiliary coordinates of the new pass. Record $f_t^{(j)}$ as the actual incoming held coordinate of that pass. Once the previous pass is available, this is a **linear scan of three by three complex matrices**, one matrix per token, leaving the held component fixed. One can form all prefix products in parallel. The sensor still multiplies the two predicted coordinates. Our implementation uses sequential matrix action to measure accuracy and avoid changing the multiplication tree. The experiment measures approximation and gives no parallel timing result.

## Exactness by number of switches

Pass $j$ in both iterative constructions is exact through every prefix containing fewer than $j$ switches. This counts the matrix passes, with the initial command-only scans listed separately. It holds for arbitrary learned coefficients evaluated causally from the inputs, arbitrary initial angles and all return times in our experiment.

* Until the first switch the spectator stays at its commanded unit value. The initial guesses are correct. The first pass is exact on that run.
* Assume the previous pass is exact through run $j-1$. The spectator throughout run $j$ is an unchanged coordinate from the end of run $j-1$, so its recorded value and power are exact at every position in run $j$. This is true even if the other coordinates in the previous pass were already wrong there. The next pass therefore uses exact controls for runs one through $j$. Starting from the common reset, the response, state and partial measurements through run $j$ are all exact.

In particular on **every** one-switch sequence, both two-pass continuations give the exact measurement map, for every parameter setting. Gradients agree wherever computed in exact arithmetic. On nominal schedules the Scan initialization already gives the exact phase and unit power at every position. Additional error can grow with the switch count even though all three algorithms preserve the same state norm. This proof concerns these particular pass constructions. It does not give a lower bound for every parallel algorithm, nor imply that more passes must improve a fit to an unknown system.

## Numerical controls

Rescore on CPU in double precision using the stored trained coefficient vectors, including all ablations requested by the new [replication](interference_replication.md). Verify the incoming vectors against the saved arrays and require preservation of the norm, matching before the switch bound, and a maximum error of $2\times10^{-10}$ against the full response on the matched calibration splits. Compare every pass through the sequence length on the main and sixteen-letter tests. Record the discrepancy from the trained model separately from the prediction error against the true plant. A less faithful calculation can improve prediction by accident.
