# Precision check for a continuous unknown speed

15 December 2026. The [trajectory mixtures](readout_paths.md) differed by up to .081 in a chain forecast when changing the quadrature from 8 to 24 nodes per sign. Keep the two original values and check convergence on the same 24 Blind pairs, using their **estimated** parameters and the same prior. Evaluate orders 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64 and 96. Repeat all nine forecast conditions, use 96 as a numerical reference, report the difference from 64 and independently recompute order 48 by the ordinary two-dimensional transition. Save every path output and check original mixture predictions exactly.

Compare MSE to the mean of the two true readings, along with the sign-only floor. The continuum of speeds is assumed for prediction but each draw evaluates the two signs of one sampled magnitude. Report the largest absolute quadrature error and pooled RMS. This is a convergence study after seeing results. Agreement with a finer rule is evidence of accuracy, with no exactness certificate implied for the finest finite grid.

One low-priority CPU thread, 15 minutes and another 15 minutes for replay. Allow 2 GiB of storage. No GPU.
