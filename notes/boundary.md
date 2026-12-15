# How much future behavior do the training labels determine?

**A sharp result on one synthetic problem.** After the initial trials, we studied the 24,576 labels shared by the mixed and staged eight-state pilots (seed 2421). They impose 9,104 distinct constraints. Among deterministic machines with at most **11 reachable states**, every fit to these constraints gives the same color on **every finite word**. A specific 12-state machine satisfies every constraint yet disagrees on a word of length seven including its initial marker. Thus 11 is the largest state bound for which the observations suffice. This is a property of these particular noiseless observations. It requires no knowledge of the generator or of which command, if any, is an identity.

## Recheck it

From the repository root use standard Python. The [verifier](../scripts/conformance.py) imports only standard-library modules. It consumes [labeled training prefixes with counts](../results/sweeps/sparse_pilot/observations.json.xz) and compares its result to the [two explicit machines and enumeration counts](../results/sweeps/sparse_pilot/boundary.json).

    python -m scripts.conformance

Each input row is a start index, a string of commands, a single terminal color, and its multiplicity. The [exporter](../scripts/observation_export.py) independently audits the private training data, checks that both fits used the same multiset of labeled prefixes, and records both data hashes. No validation or test output is needed by the verifier. For the end-to-end check of the five corrected fits with the training-derived target, run the [linked tests](../tests/test_conformance.py).

    CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_conformance.py

## Machine model

An input begins with one marker from 0 to 7, selecting an unknown initial state. Every following command is in {0,1,2}. The transition and binary output functions are fixed. At each step the output is the color of the current state. The initial states may be arbitrary. Unreachable states have no effect. Transitions can be many-to-one. There may be no identity symbol, and each color can have any number of states.

Write $D(h)$ for the observed map from each labeled continuation $s$ of history $h$ to the color on $hs$. If two histories have a common continuation with different labels, they cannot reach the same deterministic state. In these data every pair of markers is separated this way. Thus eight distinct initial states are necessary. For each one-command extension of a marker, exactly one marker remains compatible. Reading the colors directly from the empty continuations and then checking every training constraint yields a fitting eight-state machine $B$.

## Why the enumeration covers all larger candidates

Order histories by command count, then marker index, then lexicographic command string. Name each reachable state by its first history in this order. Every prefix of a name is itself the first history of its state. Otherwise replacing that prefix by an earlier equivalent history and retaining the suffix would give an earlier name. The eight markers are therefore roots. Each extra name is the extension by a single command of an earlier name. Enumerating ordered lists of such extensions visits every possible canonical access forest. Duplicates would change the cost, never the answer.

Fix a forest with $k$ extra states. For each representative history $h$ and command $a$ the destination name must be no later than $ha$. If $ha$ is a name its destination is fixed. Otherwise consider every earlier representative that has no conflicting shared continuation with $ha$. For colors use the observed value at the representative, or both values if unlabeled. These finite sets contain every table of every fitting machine with this forest. All representatives are reachable by construction. Observations under a nonrepresentative history can impose additional constraints. The final rejection step checks them.

Project each representative $h$ to the state reached by $B$ on $h$. If its color matches and all outgoing edges preserve projection, every future word agrees by induction. Skip a whole forest only when **all** remaining choices have those properties. In unresolved forests enumerate every allowed combination of colors and destinations. For each combination violating projection, require an observed label that it gets wrong. A conflicting suffix at the offending edge provides such a label immediately. If needed the checker scans the training rows, caching previously useful counterexamples for speed. Reaching a projection violation with no refuting observation stops the checker.

| Reachable states | Access forests | Unresolved forests | Enumerated assignments | Projection violations | Excluded by an observed suffix at the edge | Excluded using other rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 0 | 0 | 0 | 0 | 0 |
| 9 | 24 | 0 | 0 | 0 | 0 | 0 |
| 10 | 348 | 7 | 73 | 30 | 30 | 0 |
| 11 | 3,968 | 363 | 53,385 | 35,999 | 32,654 | 3,345 |

## Why the guarantee ends at 11

Take the inferred eight-state machine. Route marker 0 to a copy of state 0, leaving later visits to the original state alone. Use four copies to count leading commands of type 0. On any other command these copies follow the original transition into the eight-state part. After the **fourth** consecutive zero they go to state 6. The original state 0 and state 6 have the same color. On two further commands of type 1 they reach states of different colors. The distinguishing input is therefore

    marker 0    commands 0 0 0 0 1 1

Breadth-first search checks this is a shortest discrepancy for the two explicit machines. The verifier checks every labeled prefix against both. There is no unrestricted guarantee from such finite data.

## Implications

The [real-arithmetic counterexamples and corrections](sharpening.md) and [integer correction](integer_execution.md) can be evaluated against this training-derived machine. Conditional on the data coming from the stated class with at most 11 reachable states, all five selected fitted soft recurrences have a proven clean failure and their certified corrections agree with that class on every word. The observed labels can identify a rule even when gradient descent or probabilistic execution fails. The proof does not say that the fitted continuous state itself has only 11 values. A deterministic lookup after recovery is simpler and also correct.

The logic builds on established finite-state conformance testing. Useful background is [Vaandrager on apartness and observation trees](https://sws.cs.ru.nl/publications/papers/fvaan/ConformanceTestingApartness.pdf) and [Vaandrager and Melse on fault domains](https://arxiv.org/pdf/2410.19405). Here the samples supply isolated terminal colors, multiple initial markers and no designed test suite. The verifier tests the actual observations after fitting. This is a concrete result on a benchmark, with no general algorithmic priority claim.

## Independent logic check

A second method uses [an optional Z3 script](../scripts/boundary_sat.py). The [3,496 constraints](../results/sweeps/sparse_pilot/challenge_indices.json) are a subset of the 9,104 unique labeled histories, selected by starting with all labels at up to seven commands and repeatedly adding counterexamples from longer training rows. This subset is sufficient for rejection. The [explicit 12-state witness](../results/sweeps/sparse_pilot/boundary.json) is still checked against **every** observation.

Represent each unknown transition by a Boolean one-hot choice of destination. The eight distinct markers name the first eight states, number any remaining reachable states by breadth-first discovery, and allow unused padding. For every observed suffix $s$, the bit at position $i$ of a vector $V(s)$ specifies the color after running $s$ from state $i$. The unknown decoder is $V(\epsilon)$. The equation for $V(as)$ selects the column masks of transition $a$ whose destination bits in $V(s)$ equal one, then takes their union. Each training label constrains one bit. No access forest or argument about names of unseen histories is used.

The short probe set $W=\{\epsilon,1,2,11\}$ separates all eight reference states. In this notation 11 means two consecutive commands of type 1. Require some reachable state whose whole signature on $W\cup\{aw:a\in\{0,1,2\},w\in W\}$ differs from that of every reference state. A behavioral alternative must have such a state. Otherwise the unique match on $W$ gives a projection that preserves the color and, by the prefixed probes, all transitions. The marker probes fix the projection at the start. This encoding has no satisfying assignment for 11 states. The 12-state solution also serves as a positive control. See the [solver record](../results/sweeps/sparse_pilot/challenge.log). Run with the locally available z3-solver 4.15.4 using the following command.

    CUDA_VISIBLE_DEVICES="" python -m scripts.boundary_sat

## Replication on twelve more training draws

Using the separate [development protocol](boundary_replication.md), we repeated this analysis on the eight-state data from [the identification study](identification.md). Each schedule gives one label per row, 24,576 rows per draw. The observations could be repeated. Uniform chooses the label position uniformly over 24 tokens. Mixed emphasizes shorter prefixes. These are additional samples of the same machine, with a negative control that replaces the identity by the inverse cycle and recomputes labels at identical positions.

| Schedule | Identity in data | Mean distinct labels | Guaranteed through 10, fails at 11 | Guaranteed through 11, fails at 12 |
| --- | --- | ---: | ---: | ---: |
| Uniform | Yes | 19,707.5 | 0 | 12 |
| Uniform | No | 19,707.5 | 0 | 12 |
| Mixed | Yes | 9,029.5 | 2 | 10 |
| Mixed | No | 9,029.5 | 6 | 6 |

All 48 lower and upper bounds matched. Each explicit competing machine has a discrepancy within five to seven tokens including the marker. The eleven-state threshold from the pilot does vary across samples. All inferences in this table allow arbitrary transitions, including noninvertible ones. The solver never assumes the identity operation.

**Late labels admit long failures.** In each of 12 tail-only draws, an eight-state model recovered under the identity assumption agrees with the data. Relax that assumption and allow a ninth state. Copy marker 0 with the opposite color, loop on the former identity symbol, then rejoin the original table on either other command. This fits every training constraint because none of the marked prefixes from marker 0 consisted only of identity commands. The two machines disagree immediately and after *any* number of waits. This remains true despite a mean 24,571.2 distinct labeled prefixes per sample. Counting examples alone misses this difference in coverage. We have no lower bound here on the number of states needed for an alternative without the identity assumption.

The [replication checker](../scripts/boundary_replication.py) rederives all 60 pairs of machines from [labeled observations](../results/sweeps/boundary/observations.json.xz), without a new training run. It verifies [the archived tables and counts](../results/sweeps/boundary/tables.json) and the file hashes, then checks every unique label and recomputes the shortest witnesses. See the [per-draw results](../results/sweeps/boundary/draws.csv).

    CUDA_VISIBLE_DEVICES="" python -m scripts.boundary_replication
