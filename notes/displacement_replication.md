# Forecasting after a previously unseen number of displacements

15 December 2026 UTC. On the single [anchor draw](displacement_pilot.md), 18 of 19 fits passed ID. The single affine rate with centered attention gave .03827 terminal RMSE after a third displacement and long hold, and .00092 with an ordinary hold. It reached .79748 after twelve displacements and a long hold. The corresponding projected, softmax, centered two-pass and centered rotation hybrid results at the third long hold were .02167, .41531, .80663 and .54210. The centered basis model gave .26258 there, compared with .49073 for ordinary softmax. Keep **all 19** arms and the anchor schedule. This is a prospective replication over fresh systems and draws. The generator and architecture were fixed before the pilot. The comparison family is fixed here before fitting on any of the following draws.

[Model and data setup](displacement_pilot.md) · [Configuration](../configs/displacement_replication.json) · [Task](../displacements/__init__.py) · [Damping model](../displacements/models.py)

## Systems

Draw 16 training seeds from 17201 through 17700 without replacement with NumPy default_rng(984037). Use the first set with exactly 12 task-seed pairs per device, three to five per system family on every device and excluding simulator-check seed 17268. This is draw 1,060. Use all four ML2 RTX PRO 6000 devices if available. Pair the same 98,304 training histories of length eight across all systems per seed, optimizer initializations within each model family, and 128 evaluation inputs per condition across every fit with case seed 984041. The labels change with the physical system. Save the actual coefficients. Use the independent dictionary RNG streams from the pilot. The association stays fixed and each new example draws fresh dictionary values.

With RNG seeded by [1540715, training seed] generate the following three systems per training draw. Each fit has its own training data, with one fixed physical law across training and evaluation. The three systems share $w$ uniform on [.79,1.02] and $g$ uniform on [1.12,1.62]. Set $P$ to squared radius about the current command. Only the input specifies the command, the model never sees the law or its coefficients.

* **Line** follows the circular rotation at $w+gP$.
* **Ripple** rotates at $w+gP/(1+bP)+a(\sin(kP+\phi)-\sin\phi)$ with independent uniform $b\in[.4,.85]$, $a\in[.055,.105]$, $k\in[3.3,5.7]$, $\phi\in[0,2\pi]$. The learned Gaussian basis can approximate the unknown function on a bounded interval.
* **Decay** uses the dissipative rotation from the pilot with $d$ uniform on [.032,.055]. Here damping decreases the radius within a hold. Include the error of predicting zero on each **terminal** condition. At very long times the zero prediction can be good.

Use the same 768 updates of 128 length-eight histories and loss positions, 912 new fits on 717,225,984 tokens in all. Allow 25 minutes per worker for training and four minutes per worker for replay, subject to the [total limits](sweep_protocol.md). Check SHA-256, free devices, one process per device, correctness at all lengths, ID, recorded data, every intervention and checkpoint replay. Retain every training trace. A conflict blocks that worker. Report any failure explicitly.

## Fixed tests

Use the same terminal error on the **third distinct query followed by a wait of 32 to 64** across all arms. For each of the three system families evaluate 22 directed comparisons. All except explicitly named projected, sharp or softmax arms use the centered read with strength .25.

* Single with feedback against softmax single, projected single and two-pass single (3).
* Basis with feedback against the same with projected, softmax or sharp read, its input and two-pass variants, and the single, token GRU and rotation hybrid with feedback (8).
* Damped against single, softmax damped, two-pass damped and basis (4).
* Rotation hybrid with feedback against its input and two-pass versions and token SwiGLU, GRU and liquid (5).
* Projected single against softmax single and projected basis against softmax basis (2).

A pair is one training seed and system draw. Results condition on the common evaluation inputs. Compute control minus candidate, a paired Student 95% interval on the mean difference, the exact two-sided sign randomization probability under symmetric paired differences, and Holm adjustment over the whole family of **66**. For decision purposes use probability one if any of 16 paired trials failed ID or required another attempt. A missing pair blocks a positive decision involving it. Keep every result visible. Require all 16 eligible, positive lower endpoint, adjusted probability below .05, mean benefit at least .01 and at least 10% of control RMSE, no reversal in mean at the milder wait from 8 to 16, and mean candidate terminal error below the zero predictor on the main test. All other contrasts and endpoints are descriptive.

Keep the same-prefix shift tests from the pilot, and measure subdivision disagreement. Read each learned coefficient matrix from the model's response to four basis dictionaries. In binary64 run the trained motion with the correct lookup, the true motion with the model's lookup, and the whole fitted model. Check the latter against the primary stored device output and report maximum discrepancies. Save the endpoint errors and raw signals. Score the third test separately when a history's largest entry radius exceeds its training maximum. This is a partial support check. Many rare states within the range can remain poorly sampled. No decision based on this diagnostic. Differences across the specialized two-coordinate models and Transformers include substantial differences in prior knowledge, number of parameters and compute.
