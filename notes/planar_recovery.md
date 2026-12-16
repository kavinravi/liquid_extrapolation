# Estimating a field when the flow changes family

15 December 2026. Auxiliary pilot on 54991 after reviewing the [18-model pilot](planar_pilot.md). Use exactly the 32,768 held-command readings in that experiment and its nine evaluation conditions. The next question is whether [estimation from integrated readings](readout_identification.md) can cope with motions beyond the two-mode shear family. This is a challenging case for the conditioning of the empirical equations. A good fit within the earlier class does not suffice.

## Data

Compare the original scalar measurements and a second bank with independent Gaussian perturbations of standard deviation .1 added to each final training measurement. Use NumPy default_rng([55371, seed]) and an array of the shape of the training responses, in configuration order across systems. Retain both versions. No test response is perturbed. Only the noiseless fits can be compared to the existing sequence models on the same training data. Use the same product-space regression with bandwidth six and degree 13 and spatial tests through four. Share the design and factorization across the distinct right hand sides. Only labels for that single system and perturbation enter any one estimate.

## Estimators

1. Discover and Project use the earlier two-mode shear restriction and three residual iterations. Keep all four stages. Project assumes coordinate axes in the direction of the principal motion. Discover chooses an axis separately for each command.
2. Map, Shared and Wide fit short displacements. These are the local inverse, the spatially shared solve at bandwidth two and the same solve at bandwidth four from the [shared map pilot](readout_shared.md). Keep the original defaults and the general 25-parameter reading.
3. Field, First and Field4 use the [original weak velocity procedure](readout_maps.md). These solve for every coefficient through two, one and two respectively. Field4 increases the map bandwidth used in executing the estimate. Keep the full table and wide reading.
4. Load the inferred two-band field of Field into four **unchanged** physical architectures, Field, Refined, Euler and Frozen. Adjust the offsets relative to the existing base. In the real basis use twice the real part and minus twice the imaginary part of the positive representative, rescaled to undo the module's frequency scaling. Use the actual float32 forward update to predict training endpoints. Calibrate the six sensor coefficients by least squares in float64 and copy them to the float32 model. The numerical solver and the reading function are therefore refitted as a unit in the sense that each solver gets its own best linear sensor. Run all original intervals, preserving tokenization.

Evaluate ID, Switch, lift consistency, all other splits and the same ID gate. Log calibration residuals, coefficients, forecasts, lifted positions, timing, evaluation labels or keys and source hashes. Independently replay the study and verify hashes. This is an exploratory comparison at matched measurements with different priors and costs. Use a low-priority single CPU thread for at most 15 minutes plus 15 for replay and 2 GiB of storage. No GPU use.
