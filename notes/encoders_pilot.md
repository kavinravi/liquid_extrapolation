# Learning the coordinates at reset

15 December 2026. [Known resets](motifs_pilot.md) · [Unknown feature theorem](switch_encoder.md) · [Data](../encoders/__init__.py) · [Architectures](../encoders/models.py) · [Configuration](../configs/encoders_pilot.json)

## Question

If a measured vector is a nonlinear code for a hidden physical start, can a general sequence model learn how it interacts with changed commands? How much does it help to supply the feature dictionary, specify the way it enters prediction, or enforce physical evolution? We compare model classes at a fixed training sample and step count. Parameter counts and compute can differ.

Use the six systems, three orders, times, pairing, masking, ID gate and evaluation protocol of [Matched orders](motifs_pilot.md). Only the starts change. Use draw 57991. The first token contains $x$ drawn uniformly from $[-1,1]^4$ instead of the state. All further starts are zero. The hidden initial coordinates are $U^\top h(x)$ where $U$ is an unknown $14\times4$ matrix with orthonormal columns drawn by Gaussian QR, shared within a draw. Stack the four $\sqrt 3 x_i$, four $\sqrt5(3x_i^2-1)/2$ and six $3x_ix_j$ for $i<j$ in $h$. These nonconstant polynomials are orthonormal on the cube. The starts have the same population second moment as the sphere experiment. Their norms vary. The raw vectors are float32. The simulator applies the map in double precision before rounding labels to float32. Keep hidden coordinates, physical coefficients and the true projection private from every learner.

Primary **Probe** changes the command sequence at ordinary starts. Add **Outer** at ID commands and **Joint** at Probe commands, replacing each raw coordinate by its sign times $1.1+0.4|x_i|$. Preserve time, command and sign pairing. Report errors in physical output units and the RMS of the targets. The polynomial law continues exactly outside the cube by design. An arbitrary smooth map could coincide on the training cube and differ outside it. Any conclusion about changed starts depends on that assumption.

## Architectures

Train the four direct Transformer controls with SwiGLU, recurrent GRU, Liquid or CfC as their second sublayer. For each of the first three compare these additional choices.

* **Lift** gives the same sequence model the full dictionary at the initial token.
* **Head** encodes the commands and times independently of the start and returns a 14-vector. Contract that output with the dictionary.
* **Orth** learns four orthogonal dictionary directions via QR. Supply the four resulting coordinates on the first token. Fix the diagonal signs to make the QR convention locally continuous at full rank.

Use the earlier **Full** physical recurrent model in learned coordinates in four more cases. **Linear** learns a bias-free linear map of the raw starts. **MLP** learns a 64-unit SiLU hidden layer. **Free** learns an unrestricted $14\times4$ dictionary projection. **Orthogonal** uses the QR projection. Free and Orthogonal can represent the simulator exactly. The parameters are fitted end to end. With unknown coordinates the physical basis is generally unidentifiable. Compare predictions in the observation space.

## Budget and checks

Use the unchanged harness. Each of 306 fits uses width 32 where applicable and 512 AdamW updates of 64 independent examples at nine tokens with a single observed scalar. Use 256 records per evaluation condition. Check all tasks and models first, log every attempt and replay all scores. Require equality of weights, non-timing training traces and predictions on blind pairs. Check duration matching, start matching and the exact decomposition against the midpoint bound. Report every case, with no tests of significance on this pilot. Draw 57985 was reserved for timing and software checks. Use four single-thread low-priority CPU workers up to 20 minutes each and up to 15 more minutes for reports and checks. Allow 2 GiB private storage. No GPU or original holdout.
