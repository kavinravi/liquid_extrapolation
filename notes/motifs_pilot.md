# Matched orders and hidden commands

15 December 2026. [Information criterion](switch_orders.md) · [Configuration](../configs/motifs_pilot.json) · [Generator](../motifs/__init__.py) · [Architectures](../motifs/models.py)

## Question

Can an architecture exploit the transition from impossible to possible prediction? Use three fixed orders with the same length, endpoints, letter counts and counts of **every ordered adjacent pair**. Also match all initial states, times by command and occurrence, fitting seeds and training budgets. There is one naturally different scalar observation per example under each order. Use exactly those observations and no training on other orders.

* **Two** is ABACBCBAC. It contains every reduced two-letter word, but misses CAB as a subsequence.
* **Three** is ABACBACBC. It includes every reduced triple, but misses CABA, CACA and CBCA.
* **Four** is ABCBACBAC. It includes every reduced four-letter word.

Use 32,768 paths per task with independent starts uniform on the sphere of radius two in four dimensions and independent durations uniform on $[.1,1.55]$. All inputs are rounded to float32 before simulation. Provide the four initial coordinates only in the first token, a one-hot command, a final mask used only to zero unscored outputs, and the duration. Use the row convention $x^\top\prod_i\exp(t_iA_{a_i})g$. Simulate in float64 and round the scalar label to float32. No intermediate observation or label. All six tasks share the same draw 56991 and input streams at fixed policy except where the probe length differs.

## Six systems

The first four systems have a common unknown orthogonal change of coordinates, sampled by Gaussian QR. The unknown sensor is the first basis vector in those coordinates. Write $J_{ij}$ for the skew rotation sending $e_i$ to $e_j$, and $r_1,\ldots,r_4$ for independent rates uniform on $[.65,1]$.

1. Plus and Minus use $A_B=r_1J_{12}$, $A_A=r_2J_{23}$, $A_C=\pm r_3J_{34}$. Without **CAB** the measured scalar cannot depend on the sign.
2. Lossless and Lossy use $A_A=r_1J_{12}+r_3J_{34}$, $A_B=r_2J_{23}$ and $A_C$ either zero or $-r_4 e_4e_4^\top$. Without **CABA** the measured scalar cannot depend on this damping.

Keep the two pairs exact by simulating the sensor column in the chain coordinates before changing basis. These systems are chosen to witness worst-case impossibility. Also include two general controls. In Rotation choose three new independent orthogonal bases, one per command, and two rotation planes per basis with respective speeds $r_a$ and a new speed in $[.2,.55]$. Use the sum of the four unit axes of the first command divided by two as sensor. In Decay also add independent scalar damping in $[.02,.08]$ to each generator. Neither control has a designed missing-order obstruction.

## Development tests

Use 256 records per condition. ID has new starts and times at the training order. Primary **Probe** uses CAB on Plus, Minus and Rotation and CABA on the other three, with all durations independently in $[1,1.55]$. Reverse reverses those tokens with their durations. Early and Long multiply the same probe times by .25 and 3. Swap uses the ID starts and times by command and occurrence, balanced over the other four matching orders ACBABACBC, ACBABCBAC, ACBACBABC and ACBCBABAC. These are absent from all three training sets. Held has two identical commands. Mixed randomly permutes three of each command over nine tokens, allowing the training order by chance. Chain concatenates three such random blocks. Fine divides every Mixed token in two using equal halves. Swap, Held, Mixed and Chain use the training time law. Keep all raw predictions. The ID gate requires RMSE strictly below half the zero predictor's.

For both hidden pairs require bitwise equality of training labels on the stated blind orders, the same initialized and fitted weights, matching training traces except host time and identical predictions on all shared inputs. For any common predictor the root mean of the two squared probe errors is at least half the RMS distance between probe targets. Report the bound and the excess MSE above its square. A covered order guarantees population information in the model class. It does not guarantee learning or rule out other signals on other systems.

## Architectures

No model is told the task name, other than a type check, or receives the physical basis, generator, rate or sensor values. All parameters start afresh for every task. The seven direct models are the original two-block Transformer with SwiGLU, GRU, Liquid, Affine relaxation, CfC or gated Delta in the second sublayer, and a standalone GRU with hidden size 80. Use the existing PathModel with duration in units of one in its normalized input, hence $0.24t$ at the physical input to CfC. For **Read** SwiGLU, Read GRU and Read Liquid remove the start from the Transformer. Have it output a vector $v$ solely from the commands and times and return $x^\top v$ with the original start. These ten models have 21,620 to 21,993 parameters.

Also fit five small linear recurrent models in observed coordinates. All learn an unrestricted sensor and a general skew matrix $K_a$ per command. Skew uses that generator directly. One and Full use $K_a-B_aB_a^\top$ with a single column and a lower triangular matrix, respectively. These three use the matrix exponential on every token. Fixed is Full with every duration replaced by .825. Midpoint replaces the exponential in Full with $(I-tA/2)^{-1}(I+tA/2)$. These have 22, 34 or 52 parameters. The effective skew entries, damping factors and sensor are three times their trained coordinates initialized at standard deviations .02, .04 and .04. The generator and sensor norm bounds in the statistical proof are not imposed in gradient training. The exact linear theory applies to predictions at bounded rates in exact arithmetic.

## Budget

270 fits. Use the unchanged harness, width 32, 512 AdamW updates of 64 examples, 294,912 loss slots with only the final 32,768 labels active. Check every task and model before running, record each attempt and replay all scores. No significance tests on this draw. Allow four low-priority CPU workers up to 20 minutes each and a further 15 minutes for reports and checks. Private storage up to 2 GiB. No GPU or prior holdout.
