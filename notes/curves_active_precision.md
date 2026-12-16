# Independent arithmetic on disputed grid forecasts

16 December 2026 UTC. [Pilot](curves_active.md) · [Replication rules](curves_active_replication.md) · [Check](../scripts/curves_active_precision.py)

The unrefined 256-node Circle model in the pilot differed by 2.45 on one 48-command question between double and extended arithmetic. Both numbers are possible scalar responses. Which, if either, is close to the response of the stored interpolant on the stored inputs?

Reconstruct every response with absolute discrepancy exceeding $10^{-5}$ and the largest discrepancy for **every** model, draw and question length. In a tie take the first row. Include the pilot. Work directly with the binary floating-point node coefficients and test words, converted exactly to decimals. Use a separate scalar program. At fractional position $r$ multiply the four consecutive grid values from the previous through the second next by
$$
 -r(1-r)^2,\quad 2-5r^2+3r^3,\quad r+4r^2-3r^3,\quad -r^2(1-r).
$$
These are twice the cardinal Hermite weights. The factor cancels in the velocity normalization. Dot with the control before dividing by the norm. Update the changing angle on a lift and repeat. Use decimal arithmetic with 65 and 105 significant digits and eight more working digits for $\pi$ and the terminal cosine. Require both answers to agree upon conversion to binary64. Report the two absolute deviations from the common result. Check with an independent implementation on short prefixes, including negative angles, knots and arbitrary pulses. Selection by discrepancy does not give an estimate of the full distribution of rounding errors.

Keep all original scores and the prespecified arithmetic exclusion at each horizon. This is an extra diagnosis, never a replacement for an unsuccessful comparison. Store all selected indices, values and errors alongside the parent digests.

Ten targeted tests passed. A timing run on the first 250 selected pilot values took .62 seconds. At least one extended value was also far from the new answer. Use one low-priority CPU worker up to five minutes on the pilot and four workers up to 30 minutes each on the replication, including replay. Allow 100 MiB for the compact tables. No GPU.
