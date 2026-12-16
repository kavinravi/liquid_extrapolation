# Checking the late misses

15 December 2026. [Ninety-six draws](motifs_validation.md) · [Update formula](motifs_gauss.md)

Exploratory follow-up to the frozen independent check. On individual exposed results, exactly two clean and three noisy fixed-average fits had training RMSE more than .03 above the noise standard deviation. These involved draws 57818, 57851 and 57884, all on the dense controls. One clean fit and one noisy fit also exceeded .1 on Probe. The first-pass curves made additional optimization on the *same* data a plausible remedy. The cases and criterion were chosen after seeing those errors.

For each of the three draws take both Dense controls and all three training orders on clean and noisy data (36 cases). Make two additional passes in the same order, resetting damping at each pass. Start from the **last** fitted parameter vector. Also perform a one-pass restart at a new random initialization shared within a draw. With noise, return the fixed proposal average from that pass. Use the last parameters for clean fits. Reproduce the overlap with the original stored forecasts exactly, preserve all scores and trajectories, and repeat the full diagnostic. The first estimates remain in the independent report. Do not use the best fit across methods as a test score. The question here is whether failures can persist after more optimization and how timing of convergence compares under a restart.

Allow a single low-priority CPU thread for up to 15 minutes and 1 GiB of private data for 108 new fits plus replay. No GPU.
