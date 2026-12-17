#set document(title: "One update per command", date: none)
#let ink = rgb("#182d35")
#let muted = rgb("#455c66")
#let green = rgb("#00665e")
#let pale = rgb("#e9f4f0")
#let rule = rgb("#b5c9cb")
#let sans = "DejaVu Sans"
#let label(body) = text(font: sans, size: 9pt, weight: "bold", tracking: .55pt, fill: green, body)
#let caption(body) = block(above: 4pt, below: 9pt)[
  #set par(leading: 3pt)
  #text(font: sans, size: 8.7pt, fill: muted, body)
]
#let note(body) = block(fill: pale, inset: (x: 12pt, y: 9pt), width: 100%)[
  #set par(leading: 4pt)
  #text(size: 11pt, body)
]
#let panel(kind, title) = [
  #label(upper(kind))
  #v(9pt)
  #heading(level: 1, title)
]
#let graph(src, desc) = block(width: 100%, above: 9pt, below: 2pt)[
  #image("../results/sweeps/" + src + ".png", width: 100%, alt: desc)
]
#set page(paper: "us-letter", margin: (top: 57pt, bottom: 51pt, x: 55pt),
  header: [
    #set text(font: sans, size: 9pt, fill: muted)
    Temporal extrapolation #h(1fr) Working paper  /  December 2026
    #v(4pt)
    #line(length: 100%, stroke: .6pt + rule)
  ],
  footer: [
    #line(length: 100%, stroke: .6pt + rule)
    #v(3pt)
    #set text(font: sans, size: 9pt, fill: muted)
    One update per command #h(1fr) #context counter(page).display("1 / 1", both: true)
  ])
#set text(font: "Libertinus Serif", size: 12pt, lang: "en", fill: ink)
#set par(leading: 5.3pt, spacing: 9pt)
#show heading.where(level: 1): it => block(above: 0pt, below: 12pt)[
  #text(size: 24pt, weight: "bold", tracking: -.3pt, it.body)
]
#show heading.where(level: 2): it => block(above: 12pt, below: 4pt)[
  #text(font: sans, size: 13pt, fill: green, weight: "bold", it.body)
]
#show link: it => text(fill: green, it)

#label[Controlled experiments  /  December 2026]
#v(18pt)
#text(size: 36pt,weight:"bold",tracking:-.5pt)[One update per command]
#v(4pt)
#text(size:19pt,fill:muted)[When a recurrent feedforward layer helps a Transformer extrapolate in time]
#v(16pt)
#note[*When is one update enough?* A sensor can keep changing after a command ends. We find a reproducible benefit from tracking this motion inside a Transformer when the model gets one update per command. The advantage shrinks when the model can observe the actuator itself.]

== Abstract
Many controlled systems respond to a known command only after an internal state changes. To test whether this delay creates a useful setting for recurrent feedforward layers, we vary which state the sensor reveals while keeping the command paths and physical laws fixed. Our main model updates recurrent state using an elapsed-time gate conditioned on both its input and its previous state. We hold self-attention and training examples fixed and compare 18 Transformer variants in 10 measurement designs. Each model trains separately for each simulated system. We distinguish one-step prediction, autonomous forecasting and choosing a command.

Across 32 new training draws per system, the feedback model reduced mean long-interval forecast error by *58%, 66% and 50%* for three hidden sensors. It beat ordinary SwiGLU on every draw before and after subtracting the ordinary-duration advantage. The drop in benefit on exposing the actuator passed both comparisons on each system. Fixed-clock recurrence lost to timed feedback. A time-aware GRU was competitive. On all three systems, splitting a long command into two familiar durations gave ordinary SwiGLU a lower mean error than a single feedback update.

Better forecasts did not reliably produce better command orders. On a simulated spring, after eight measurements, the feedback Transformer chose the wrong correction in 2.25% of cases versus 10.07% for SwiGLU. A fitted equation made no errors.

We then trained a shared encoder to fit a new device from twelve measurements. Two-stage updates in both blocks reduced excess error in choosing a command order by 53% against SwiGLU on three unfamiliar simulated laws. Attention with a clock and fixed filters showed similar capabilities. Testing new response shapes revealed that the advantage depends on the goal.

== Interpretation

Timed recurrence helped under a limited number of updates. The evidence for a specific need for nonlinear state feedback is weaker. In recorded systems, gains on one water level did not carry across sensors, temperatures and pressures.

#v(1fr)
#line(length:100%,stroke:.75pt+rule)
#caption[Working draft. The main comparisons are specified in the repository's dated protocols. The text identifies follow-up analyses that reuse fitted models or simulated data. The full archive includes unsuccessful tests and controls.]
#pagebreak()
#panel[Architecture][What changes inside the Transformer?]

Consider an actuator that moves when a command arrives. A second state follows the actuator, and a sensor reports only that second state. After the first reading, a forecaster has to propagate both the visible response and whatever information about the actuator the reading leaves out. The commands and their durations are known in advance.

== Two clocks in the same network

A position in the input sequence marks one command. A duration $Delta t$ tells us how long that command acts. In the main comparison all models receive the duration. We keep two causal attention blocks, four heads, ALiBi position biases, residual paths and the output head. The intervention replaces a feedforward sublayer inside one or both blocks. Even the ordinary Transformer can look back through attention.

Initialize a vector $h$ to zero at the start of each path. At each normalized token $x$, use the following coordinatewise update with $t = (Delta t) slash 0.25$. A network predicts a rate logit $r$ and a target logit $v$.
$ g = 1 - exp(-t dot "softplus"(r)), quad h^+ = h + g (tanh(v) - h). $
With *timed feedback*, the network takes both $x$ and the previous $h$ as inputs. A fixed-clock control sets $t = 1$ only inside the update. The *affine* control predicts both logits from $x$ alone. The update is exact for fixed coefficients over the command. When the logits depend on $h$, it freezes them at the start of each step. Subdividing a command can change the answer.

The *two-stage* variant first runs an affine recurrence to summarize the input. A second affine recurrence gets both the current input and this summary. Each stage permits a parallel prefix scan once its input sequence is available. The version called “both” puts this construction into each block. A GRU comparison installs a conventional gated recurrent unit in the same Transformer. A timed GRU raises its retention gate to the power $t$.

== A control with the same trainable tensors

The ordinary SwiGLU projection produces two vectors $a$ and $v$. Before its output projection it returns $sigma(a) a v$. Set $q = a v$ and replace that product with
$ h^+ = h + (1 - exp(-t dot "softplus"(a + tanh(h)))) (q - h). $
At the first nominal interval, $h=0$ and $t=1$, so the output and parameter derivatives agree with the original. Removing $tanh(h)$ preserves carry and removes feedback to the gate. This pair isolates a change in the computation while keeping the same weights at initialization.

In the switching experiment on the next page, adding feedback in this control reduced mean long-interval error from 0.0770 to 0.0649. It helped on all 24 draws, even after subtracting the ordinary gap. Both versions used 84,097 parameters. Against plain SwiGLU, the improvement after adjusting for ordinary error fell short of the decision threshold. The fuller replacement reached 0.0279 with 84,001 parameters.

#note[*Scope.* The main timed update is inspired by liquid networks. A separate published closed-form continuous-time cell (CfC) is included as a comparator. These cells implement different dynamics. The ordinary and recurrent networks all learn offline.]

#caption[Implementation in study/models.py, hybrids/cells.py, retime/ and grafts/. The same-weight intervention is described in notes/graft_tuning.md. The cited architectures and related work are listed at the end.]

#pagebreak()
#panel[Switching system  /  24 paired draws][How much is a second update worth?]

A hidden actuator relaxes toward a driver $u$ at a known mode-dependent rate, either $0.5$ or $4$. A sensor follows the actuator at rate $2$. Each Transformer trains on holds lasting 0.15 to 0.35 time units. When the test holds last 0.55 to 0.65, the model can either extrapolate in one update or split the time between a few familiar updates. No new measurements arrive between them.

#let original = csv("../results/sweeps/graft_means.csv", row-type: dictionary)
#let dec(x, k) = {
  let n = calc.round(float(x) * calc.pow(10, k))
  let places = str(calc.rem(n, calc.pow(10, k)))
  str(calc.quo(n, calc.pow(10, k))) + "." + "0" * (k - places.len()) + places
}
#let row(m, tag) = {
  let r = original.find(x => x.model == m)
  assert(int(r.qualified) == 24)
  (tag, str(int(float(r.params))), dec(r.train_s, 2), dec(r.id, 4), dec(r.dt2, 4))
}
#let tab(columns, tabular: true, ..args) = {
  set text(font: sans, size: 9pt)
  table(columns: columns, stroke: none, inset: (x: 6pt, y: 3.6pt),
    fill: (x, y) => if y == 0 { pale } else if calc.even(y) { rgb("#f4f7f6") },
    align: (x, y) => if x == 0 or not tabular { left } else { right },
    ..args
  )
}
#tab((1fr, auto, auto, auto, auto),
  table.header([*Transformer sublayer*], [*Weights*], [*Train, s*], [*Ordinary*], [*Longer*]),
  ..row("swiglu", [SwiGLU]), ..row("gru", [GRU]), ..row("power", [Timed GRU]),
  ..row("affine", [Timed affine]), ..row("liquid", [Timed feedback]),
  ..row("low_rank", [Low-rank feedback]), ..row("two_stage_both", [Two-stage in both blocks]),
)
#caption[Mean seconds for 1,536 training steps and mean rollout RMSE at one update per command. Each width-64 model had the same three learning rate options and four tuning draws. All chose .003 on ordinary validation. Seven of 24 variants shown. Their counted forward matrix work is 4.24 million FLOPs per 24-token example. This count omits elementwise operations and training.]

Feedback beat SwiGLU on all 24 new draws. The mean reduction in long-hold RMSE was 0.0527 with a paired 95% interval of 0.0461 to 0.0592. The reduction survived subtracting the ordinary gap. Against timed GRU the reduction was 0.0059, with 22 wins and adjusted $p = 0.028$. Full feedback did not separate from its low-rank variant.

#graph("graft_cost", "One feedback update has nearly the same mean error as two ordinary Transformer updates, with lower elapsed time. At two updates all seven models improve. A third makes each worse.")
#caption[Cached GPU inference on 128 paths, each with 24 commands. Each point averages 24 medians of seven synchronized repetitions. The highest discrepancy from full-prefix recomputation was below one millionth. The two-update analysis was added after seeing the one- and three-update results.]

*One feedback update took 8.08 ms.* Two ordinary updates took 13.83 ms with a mean error lower by just 0.00048. The interval for this difference spans −0.00101 to 0.00197. With two updates each, feedback and GRU reached 0.0073 and 0.0081. All 168 fits had worse error with a third update.

#pagebreak()
#panel[Experimental design  /  New physical systems][Where should the gain appear?]

If the clock matters because a response continues out of sight, the largest gains should occur when the model has to reconstruct an unobserved state. Exposing it, or reading that state directly, should make the gain smaller. We wrote down this prediction before testing four new types of simulated systems.

== Change the physics, then change the sensor

Each command $u$ is held constant. Except in Spring, the sensor follows the actuator as $dot(y)=b(z-y)$. Positive rates $a$ and $b$ are sampled afresh for each training draw and then held fixed. The same command path is evaluated from rest across observation schemes.
#tab((auto, 1fr, auto), tabular: false,
  table.header([*Law*], [*Evolution*], [*Distinctive feature*]),
  [Lag], [$dot(z) = a(u-z)$], [Two relaxing states],
  [Valve], [$dot(z) = a(1+0.8z)(u-z)$], [Rate varies with position],
  [Exchange], [$dot(z) = a(0.35+1.3m)(u-z)-dot(y) slash 2$], [Known mode $m$, coupled states],
  [Spring], [$dot(y) = a z$, $dot(z) = a(u-y-2b z)$], [Oscillation and overshoot],
)
#caption[Commands are uniform on $[-1,1]$. The mode is a fair bit. For the first three laws $a$ is uniform on $[1.3,3.2]$ and $b$ on $[1.1,2.9]$. For Spring the corresponding ranges are $[1.6,2.8]$ and $[0.25,0.55]$.]

In *Hidden*, observe and predict the sensor $y$ alone. In *Visible*, train to predict both $y$ and $z$, then score the same $y$. In *Direct*, available for Lag and Valve, remove the sensor and predict $z$ alone. Visible changes supervision. Direct changes the target, so we normalize forecast errors by the root mean square of the true signal when comparing that intervention. Both interventions have limits as tests of memory.

== Hold physical time or model work fixed

Train with true previous readings on 24 independent holds of length 0.175 to 0.325. Test autonomous forecasts on fresh paths with ordinary, mild (0.41 to 0.49) or longer (0.56 to 0.64) holds. Report the mean of per-draw root mean squared errors (RMSE). To isolate deterioration, also compare the increase from ordinary to long intervals on the same draw.

Keep each long hold and its endpoints fixed. Compare one model update with two equal halves or two unequal segments of 1/8 and 7/8 in random order. Both halves are familiar durations. Both unequal pieces lie outside the training range. Comparing the two splits keeps the number of updates constant.

#note[*Unit of evidence.* Each of 32 draws gives a new system, training set, initialization and evaluation bank. The 18 Transformer variants all see the same examples for that task and draw. Each learns that system separately. This test concerns transfer of an architectural preference. Transfer of learned weights needs a different experiment.]

== When does a comparison count?

Both models must clear ordinary accuracy checks on every draw. A difference requires a majority of all draws, a paired 95% mean interval on the same side of zero and a two-sided sign test passing Holm correction at 0.05 across 3,960 comparisons. For a single forecast task we also require a change of at least 0.001 and 10% of the worse mean. The intervals describe precision before adjustment. A missing decision does not establish equivalence.

#caption[Two width-48 blocks, AdamW, 768 updates, batch size 32 and peak learning rate .003. Each evaluation has 128 paths per draw. The four-draw pilot is excluded. See notes/plant_pilot.md and notes/schedule_confirmation.md.]

#pagebreak()
#panel[Forecasts  /  32 paired draws per law][The gain shrinks when the actuator is visible]

On each of Lag, Valve and Exchange, timed feedback beat SwiGLU on *all 32 draws* when only the sensor was measured. It also won all 32 comparisons of the increase from ordinary to long holds. Each adjusted sign probability was below 0.000002. The same six tests passed against both a GRU and feedback with the internal clock set to one.

#let schedule = csv("../results/sweeps/schedule_means.csv", row-type: dictionary)
#let scores(data, task, name, models, key) = {
  (name,) + models.map(m => {
    let r = data.find(x => x.task == "schedule_" + task and x.model == m)
    assert(int(r.passed) == 32 and int(r.n) == 32)
    dec(r.at(key), 4)
  })
}
#let systems = (("lag", "Lag"), ("valve", "Valve"), ("exchange", "Exchange"), ("spring", "Spring"))
#let variants = ("swiglu", "gru", "power", "affine", "liquid", "two_stage_both")
#tab((1fr, auto, auto, auto, auto, auto, auto),
  table.header([*Sensor*], [*SwiGLU*], [*GRU*], [*Timed GRU*], [*Affine*], [*Feedback*], [*Two-stage*]),
  ..systems.map(p => scores(schedule, p.first() + "_hidden", p.last(), variants, "longer")).flatten()
)
#caption[Mean long-hold RMSE when the actuator is hidden. The two-stage model replaces both feedforward sublayers. All 5,760 fits passed ordinary accuracy checks. The independent replay matched all 966,131,712 stored prediction values exactly.]

#graph("schedule_map", "The timed feedback advantage on Lag, Valve and Exchange vanishes when both states are visible. Two-stage also helps on the hidden oscillating system. Improvements in choosing an order are less reliable.")
#caption[The same draws under different measurement schemes. The right column scores the six possible orders. Filled symbols require both a long-interval result and a result after subtracting the ordinary gap. Statistical intervals are unadjusted.]

*Where the advantage ends.* With both states visible, SwiGLU had slightly lower mean error on all three. The drop in advantage from hidden to visible was 0.061, 0.088 and 0.040. Each drop passed both tests. A large SwiGLU error on one Valve draw increased the mean gain. Leaving out any one draw still gave a reduction of 55% to 67% on hidden Valve. All draws remain in the tests.

*What part of the graft matters?* Compared with timed GRU, feedback won 22, 21 and 19 draws. None of the three comparisons passed. Against the timed affine model only Exchange separated. The experiments support an explicit clock in a recurrence. They leave the need for liquid feedback open. If a second call is affordable, two equal SwiGLU steps yielded 0.0296, 0.0315 and 0.0352. Two feedback steps yielded 0.0100, 0.0102 and 0.0123.

#pagebreak()
#panel[Training time  /  2,560 additional fits][What if we train the baselines longer?]

We kept the 32 draws, initial training paths and test conditions. The feedback Transformer used 768 updates. We gave each baseline 2,688 updates, either repeating its histories or appending new ones. Every training hold is still short. The same forecast criterion passed on hidden Lag, Valve and Exchange for both baselines and both ways of extending training.

#let budgets = csv("../results/sweeps/budget_means.csv", row-type: dictionary)
#let budget_set = ("liquid", "swiglu_retrain_feedback", "swiglu_extend_feedback", "gru_retrain_feedback", "gru_extend_feedback")
#tab((1fr, auto, auto, auto, auto, auto),
  table.header([*Sensor*], [*Feedback*], [*SwiGLU repeat*], [*SwiGLU extra*], [*GRU repeat*], [*GRU extra*]),
  ..systems.map(p => scores(budgets, p.first() + "_hidden", p.last(), budget_set, "longer")).flatten()
)
#caption[Mean RMSE on long holds. In the first three rows feedback reduced error by 43.5%, 41.6% and 37.7% relative to the better GRU mean. The GRUs used 9–14% more training time on these tasks. SwiGLU was within 3% of the feedback time.]

#graph("budget_forecasts", "The first three hidden systems favor feedback over both baselines. Both direct measurements favor the baselines. Two-stage also improves spring forecasting when the actuator is hidden.")
#caption[Each pair shows two training sets. A colored pair requires a significant advantage on absolute error and on the increase from ordinary to long holds in both comparisons. The two-stage graft has a separate group of baselines trained for 1,920 updates. Five of the 80 task-specific baseline times missed the 15% tolerance.]

The smallest win count in the 24 qualifying feedback tests was 30 of 32. The largest adjusted sign probability was 0.000506. All 24 corresponding contrasts with a visible actuator passed. Direct measurements favored longer-trained baselines. Neither graft beat both longer-trained baselines on the joint order-selection test on any system.

#note[These are sensitivity checks on the original draws. They rule out a simple training-time explanation on the three hidden systems. They leave open why the timed GRU remains competitive.]

#caption[All 2,560 new fits passed ordinary accuracy checks. Exact replay of 429,391,872 forecasts. The 3,192 comparisons share a Holm correction. See notes/training_budget.md, budget_contrasts.csv and budget_timing.csv.]

#pagebreak()
#panel[Decisions  /  Six possible orders][Which command should come first?]

After eight commands, choose the order of three new levels. The model forecasts the final sensor value of all six orders, then takes the one closest to the target. It sees no future readings. In the primary test, try each attainable value once as the request. Divide the extra absolute error over the best choice by the span of the six true outcomes. A regret of 0.1 costs 10% of that span on average.

#let choices = ("swiglu", "liquid", "two_stage_both")
#let decision-head(a,b) = (
  [], table.cell(colspan: 3, align: center)[*#a*], table.cell(colspan: 3, align: center)[*#b*],
  [*Sensor*], [*SwiGLU*], [*Feedback*], [*Two-stage*], [*SwiGLU*], [*Feedback*], [*Two-stage*],
)
#tab((1fr, auto, auto, auto, auto, auto, auto),
  table.header(..decision-head[Mean regret ↓][Within tolerance ↑]),
  ..systems.map(p => {
    let task = p.first() + "_hidden"
    let cost = scores(schedule, task, p.last(), choices, "regret_longer")
    let hits = choices.map(m => {
      let r = schedule.find(x => x.task == "schedule_" + task and x.model == m)
      dec((1-float(r.outside_longer)) * 100, 1) + "%"
    })
    cost + hits
  }).flatten()
)
#caption[Long holds with hidden sensors. A hit means an error of at most 5% of the attainable span. Each draw contains 128 problems with six requests per problem.]

#note[*The primary decision prediction failed.* Timed feedback won on 22, 23 and 27 of 32 draws on Lag, Valve and Exchange. None passed correction. On Spring the increase in regret was large enough to establish harm.]

Two-stage reduced long-hold regret against SwiGLU on all three predicted systems. On Valve the reduction was 0.0692, with 31 wins. Subtracting its ordinary advantage left 0.0433 and 28 wins with adjusted $p=0.0539$. Neither Lag nor Exchange passed this second test either.

== Changing who makes the requests

The same six forecasts can answer any request. We integrated regret over two uniform distributions, one between the true extremes of each case and another on $[-0.3,0.3]$ for every case. The model never receives the true bounds. This follow-up reuses the fitted models and paths. It has its own 1,220 comparisons.

#let requests = csv("../results/sweeps/request_means.csv", row-type: dictionary)
#tab((1fr, auto, auto, auto, auto, auto, auto),
  table.header(..decision-head[Within the attainable span][Fixed requests]),
  ..systems.slice(0,2).map(p => {
    let task = p.first() + "_hidden"
    scores(requests, task, p.last(), choices, "within_longer") + scores(requests, task, "", choices, "fixed_longer").slice(1)
  }).flatten()
)
#caption[Long-hold regret. This charges only avoidable error even when the requested value is impossible.]

Two-stage passed both tests against SwiGLU on the fixed distribution. Within the span, it passed only on long holds. An exploratory split showed that about 67% of fixed requests fell beyond the attainable range and accounted for 73% of the reduction on each system. Choosing an extreme is often enough. On Valve, the fraction of incorrectly ranked pairs of orders fell from 16.2% to 6.2%.

== When equations are an option

A fitted second-order model with mode-dependent coefficients chose every order correctly on Lag, Exchange and Spring. On Valve it reached 0.0248 regret, and a quadratic regression on filtered commands achieved less than 0.0012. These systems reward knowledge of their physical structure. All methods have access to the same training histories.

#caption[Protocols in notes/scheduling.md, notes/requests.md and notes/second_order.md. Explore the first case from every draw in results/sweeps/requests.html. The viewer runs offline.]

#pagebreak()
#panel[Measured histories  /  Frozen weights][What does recurrent memory contribute?]

A spring can pass through the same position in either direction. Give each trained model eight measured readings. Offer two commands, 0.25 above and below the current reading after clipping the center to $[-0.75,0.75]$. Pick the one whose predicted endpoint is closer to the current position.

#graph("history_choice", "In the illustrated case of a spring with a reading of 0.297, raising the command works better if moving downward. Holding the same last command, the wrong choice rate is 10.07 percent for SwiGLU, 2.25 percent for feedback and zero for the fitted equation.")
#caption[The curves use the simulator. The last three commands are shown, with markers for observations. A dashed curve shows the result under the best action. Each of 32 draws contributes 128 pairs on the right.]

== A test with an exact bound

Change two commands while keeping the same current reading, modes, times and possible actions. If a pair with weights $w$ and $1-w$ needs opposite actions, a rule unable to tell the histories apart must be wrong with probability at least $min(w,1-w)$. Otherwise the bound is zero. Average over all pairs. For RMSE the bound is $B = sqrt(bb(E)[w(1-w)(Y_0-Y_1)^2])$, using the true outcomes for both histories and averaging over pairs and actions.

In the primary design the final command can differ. Feedback beat both the forecast and regret bounds on each of Lag, Valve and Exchange in all 32 draws. SwiGLU also beat the regret bound on all three. Sharing the last command makes the pairs more alike and the bound harder to beat. Feedback now cleared both only on Spring. Its reduction in wrong directions versus SwiGLU there was 7.82 percentage points (95% interval 5.66 to 9.99). Subtracting the ordinary advantage left 7.04 points. Both comparisons passed. Timed GRU was competitive.

== Give the model the other history's memory

Keep each attention history in place and swap the incoming recurrent states across the two histories only at prediction time. On Spring with the last command fixed, mean feedback RMSE divided by $B$ rose from 0.77 to 1.84. The model relied on that state. On Lag, Valve and Exchange, the gain over SwiGLU with varying last commands came largely from errors common to the two histories. Feedback did not improve the accuracy of their difference.

#caption[New histories on existing fits. See notes/history_transfer.md for matching weights, the state swap and 4,944 comparisons corrected together.]

#pagebreak()
#panel[Revisiting a gap  /  Frozen weights][Which part of the history helps?]

The correction result repeated on fresh, unpaired Spring histories. After eight ordinary commands, the feedback Transformer missed 2.47% of long corrections versus 9.72% for SwiGLU. Its reductions in mistakes and avoidable loss both passed before and after accounting for ordinary query performance. We could not establish that the advantage shrinks as previous waits become longer.

== Revisit the last wait before making a correction

Now let all eight previous commands last 0.56 to 0.64 time units each. The final one lasted twice as long as a familiar input. Present it in two equal halves. Use the model itself to predict the midpoint reading from the earlier commands and the first half. Retain the true measurement at the end. No additional observation is needed. Across 32 draws this cut wrong choices on the next long command from 8.06% to 3.61%. The test on the right below repeats this intervention on fresh histories.

#graph("splice_paths", "Each of 32 draws improved after the last wait was divided in two. On new histories error fell from 7.71% to 3.28%. Changing only the recurrent state reached 4.47%, changing only the query context 6.30%.")
#caption[The head sees $z+F(x,h,t)$ with $z$ the residual after attention, $x$ its normalized form, $t$ the duration and $h$ the incoming recurrent state. Exchange $h$ or $(z,x)$ between the original and revised histories of the same problem. Earlier attention can influence $h$.]

== What can explain the improvement?

Changing the incoming state alone cut errors by 3.25 points with the original context and 3.02 points with the revised context. Both passed. State alone beat context alone on avoidable loss but fell short on the error criterion (1.83 points, adjusted probability .218). We cannot conclude that one path dominates.

Simply applying the internal update twice with the same input reduced forecast RMSE from 0.162 to 0.110 but failed to improve the decision. Averaging the two available endpoint readings as a midpoint cut mistakes to 5.58%, at the cost of one extra token. A predicted midpoint was better still. Timed GRU also benefited, reaching 2.64%.

#note[*Which gap matters?* With the same long history and an ordinary final query, the predicted midpoint reduced feedback mistakes from 10.53% to 3.19%. The larger reduction here points to the representation of the preceding gap. It undermines an explanation specific to the length of the final command.]

#caption[Notes on sampling and thresholds in notes/pause_transfer.md and notes/splice_transfer.md. The two follow-ups have separate families of 20,700 and 3,780 tests. Intervals are unadjusted.]

#pagebreak()
#panel[Changing the target  /  Secondary analysis][Does the decision require a clock?]

For a spring, write the next position as $A y + B z + (1-A) u$. Across both tested durations, $B$ and $1-A$ are positive. With symmetric settings around the current position $y$ and target $y$, the right move depends only on the sign of velocity. After eight ordinary commands only 8 of 4,096 problems had different short and long answers. All eight involved clipping the settings.

== A test that forces a change of answer

Instead offer the fixed settings $-0.5$ and $0.5$ and draw a target uniformly from $[-1,1]$. Choose whichever setting gives the closer predicted outcome. At each deadline the higher command always produces the higher true reading. The optimal choice changes at the midpoint of those two outcomes. Let $c_0,c_1$ be the midpoints for each deadline, clipped to the target range.

#note[*The best fixed choice.* The fraction of targets requiring two different answers is $W = abs(c_1-c_0) slash 2$. Any policy committed to a single answer for both deadlines misses at least one question with probability at least $W$. Its mean error is at least $W slash 2$. Both bounds are attainable by consulting the true short answer twice.]

#graph("horizon_choices", "Four sensors crossed with three histories. Timed affine, two-stage and a fitted equation beat both error bounds in all twelve conditions. Timed feedback and timed GRU passed eleven. SwiGLU passed three, all after ordinary histories.")
#caption[Integrate over the target exactly. Each history condition reuses the same networks. The rightmost column scales the true short displacement by the ratio of durations. See notes/horizon.md for the 6,696 comparisons.]

After ordinary histories on Spring, feedback missed at least one decision in 1.72% of cases, SwiGLU in 3.52% and two-stage in 1.11%. All three beat both limits. The largest failures came when asking for a short prediction after eight long waits. On Lag, SwiGLU then reversed the order of the two command effects on 31.93% of questions. Giving it the correct order cut its paired mistakes from 34.60% to 4.16%, still above the 3.04% limit.

#pagebreak()
#panel[Prospective prediction  /  768 choices][Can we recognize a good use case?]

Fit a linear filter to 2,048 ordinary training paths. Its first coefficients estimate what a command contributes to the next reading ($h_0$) and the one after ($h_1$). Choose feedback when $h_0>0$, $h_1>1.25h_0$ and no negative coefficient exceeds a tenth of the peak in magnitude. Choose SwiGLU otherwise. We saved the choices before seeing the corresponding neural results.

#graph("response_selection", "Of 576 choices, the rule predicted 256 wins for feedback. It found 249, made seven false alarms and missed 192 wins. Two-stage had the lowest mean in five of six three-stage conditions.")
#caption[Win against SwiGLU requires 10% and .001 lower RMSE at long intervals and .001 lower growth from ordinary intervals. Each study has 32 paired training draws. All 4,608 new fits passed ordinary validation. See notes/response_rule.md for the 4,185 tests.]

*High precision, limited reach.* On the six original sensor conditions the rule found 96 of 108 wins with no false alarm. Its geometric mean long error of .0444 beat both fixed choices. On the new panel above, applying feedback throughout beat the rule on 30 of 32 draws, .0446 versus .0507. The proposed selection policy failed.

#note[*A stronger result comes from the intervention.* Reset the hidden actuator to the measured level at each switch. This retains the first response from equilibrium. Feedback's advantage over SwiGLU shrank by .057 on Lag and .079 on Valve. Subtracting the ordinary advantage first gave .048 and .071. All four tests passed. A partial reset gave no clear difference.]

The bottom six rows use a chain of three identical lags. A change in readout reversed the result for two-stage recurrence. It lost to SwiGLU on the first stage and won on the third. On the difference of the last two stages it also beat feedback, timed GRU and timed affine, both on long error and its increase from ordinary intervals.

#pagebreak()
#panel[Matched rankings  /  Frozen weights][What can be inferred from the past?]

Let $x$ follow the command, $y$ follow $x$, and $z$ follow $y$ at the same rate $k$. Compare two items on the same instrument. The items display identical readings after different histories. Ask which will read higher at a later deadline. Construct a second such pair with the same present reading, future command, times and both exact short readings. Only one pair switches order by the long deadline. A rule limited to those common facts must miss half the long questions.

With any of the three measurements $z$, $(x+z)/2$ and $y-z$, the difference between readings under the same command takes the form $exp(-k t)(a+b t+c t^2)$. Choose $a=0$ and solve for the other coefficients so that both pairs share the same initial slope sign and short difference but have different positive roots. Realize these states using eight commands within the training range.

#graph("deadlines_rank", "Third stage, average and difference measurements. On Average, feedback missed 2.05% of long choices. Timed GRU missed 28.94% and timed affine 28.17%. The primary test on Third failed for all neural methods.")
#caption[Each method must beat .5 on the short question and on four long measures, the balanced error, both subgroup errors and the probability of missing either pair. The family includes 8,880 comparisons. See notes/deadlines_transfer.md.]

*No neural method passed the primary test on the third stage.* On the average of the first and third stages only feedback passed among the neural methods. It beat timed GRU and timed affine on long error and the increase over short. Neither comparison with ordinary SwiGLU passed. Two short calls brought timed GRU to 1.4% mistakes. Fitted filters made none in a single call.

*A test at fixed physical state.* On fresh problems, shrinking the difference fivefold increased feedback errors on Average from 2.27% to 2.70%. Rewriting the past to give both items the same final command raised this to 41.64%, despite identical states and futures. All 32 draws worsened. A fitted filter missed 1.67%. See notes/detour_transfer.md.

After this change feedback missed 82.93% of stable pairs and 0.34% of reversals. Random edits that preserved the state without matching the final command also raised error, to 15.61%. We cannot isolate the last command from compensating changes earlier in the history.

#pagebreak()
#panel[Sign errors  /  Frozen weights][What can a history at rest change?]

After eight long waits, give the three-stage system one more command for an ordinary interval. Which produces a higher final reading, $+0.5$ or $-0.5$? The actual response always increases. Using true past readings, the ordinary Transformer predicted a reversed effect in 2,954 of 4,096 cases for the third stage. With ordinary waits throughout, the error was 0.78%. Feedback made three mistakes after long waits. The original test across three other sensors failed its threshold on the absolute error rate.

*Hold the device still.* We repeated this test on the same trained weights and new examples. Start at rest, keep the past commands and measurements exactly zero and change just their durations. Every hidden state of the physical system stays at zero. Repeated zero commands are rare in training.

#graph("rest_keys","After eight long zero commands the ordinary Transformer always reverses the sign. Giving both attention blocks the keys from shorter waits and keeping their values reduces errors to 8.69%.")
#caption[Each percentage covers 128 queries for each of 32 training draws. Each replacement uses only the eight past tokens. Recompute the final token in both blocks. The two extreme settings reproduce the original forecasts. See notes/rest_transfer.md for the 2,856 tests and notes/inversion.md for the earlier experiment.]

The mean physical effect was $+0.0404$. After long waits SwiGLU predicted $-0.0802$ and had the wrong sign in all 4,096 cases. Changing only the past from ordinary to long increased the error by 41.85 percentage points, paired 95% interval [33.50, 50.19]. Feedback made 12 mistakes, timed GRU 15 and two-stage 32.

#note[*Keys and values interact.* Replacing either set of past keys reduced errors, and replacing the second set as well reduced them further. All four comparisons passed. The resulting mean effect was $+0.0719$. Replacing both sets of values alone left all the sign errors. These artificial combinations test how the model uses history. A constant answer also solves this sign question.]

*What does a correct sign buy?* Return to the moving system and choose the closer of two settings for one target at two deadlines. Sorting the two forecasts by their known order cut SwiGLU's chance of a mistake at either deadline from 72.95% to 5.10%. Even that exceeds the 3.59% error of a perfect planner restricted to a single choice. Two-stage reached 2.21%.

#pagebreak()
#panel[Calibration  /  Four-draw pilot][Can attention do the work of a clock?]

An unfamiliar instrument supplies twelve measurements after known commands. The two settings of a switch can have opposite meanings on different instruments. We ask for predictions after a new series of commands from rest, without seeing another measurement. Fit one network per family. Test pairs with opposite switch meanings, the same commands and the same noise. Any prediction ignoring calibration has RMSE at least the root mean square of half the difference between the paired responses.

*Learn a basis for the response.* Apply a two-block Transformer to each path separately. The sixteen output channels give tables $A$ for calibration and $B$ for the query. Given measured readings $r$, predict $B A^top (A A^top + 0.016 I)^(-1)r$. We train through this ridge solution. For fixed commands it is linear in the measured values, so a mixture of readings gives the same mixture of forecasts.

#graph("calibration_time","Relative time improves on index distance. Command-dependent interval weights reduce attention-only RMSE to .0444. An exact two-stage sublayer reaches .03356 at nearly triple the latency.")
#caption[Same four training draws on each family for all designs. The upper section concerns attention alone. See notes/context_basis.md and notes/interval_attention.md. This pilot identified candidates for a separate shared-model experiment.]

*One token spans an interval.* For each head, multiply a command's duration by a learned positive rate from its setting and level, giving exposure $x_j$. If $a$ is the sum of subsequent exposures to the current query, add $log(e^(-a)(1-e^(-x_j)))$ to its attention logit. Give a rest token the tail mass. With equal keys and values on repeated commands, splitting one command leaves the total contribution unchanged at each original endpoint.

Changing only index distance to relative time let SwiGLU beat the blind error limit on 12 of 12 delayed fits, up from zero. The best attention-only design used interval weights and contextual keys. A two-stage update driven by the raw command, gated by the contextual token, improved on it in every delayed fit. An estimator given the physical laws was substantially more accurate.

#caption[The first factor in the interval weight is a product of forget gates as in #link("https://proceedings.iclr.cc/paper_files/paper/2025/file/add3d389197ad2267f660ad060ef61f4-Paper-Conference.pdf#page=3")[FoX, Eq. 11]. The second gives mass to the interval. See also #link("https://arxiv.org/pdf/2210.09461#page=3")[proportional attention, Eq. 1].]

#pagebreak()
#panel[Unseen mixtures  /  32 paired training draws][Forecasting the difference of two sensors]

Train one model per family on individual simulated instruments. Now the only reading is half the difference between two unfamiliar instruments driven by the same commands. Their rates, switch meanings and calibration noise are independent. After twelve readings the instruments restart. Each query command lasts .56 to .64 time units, beyond the .325 training maximum.

#graph("mixed_sensors","Two stages reach 22 to 24 percent of the RMS difference on three delayed sensors. The fixed filter bank reaches 31 to 35 percent. Knowing the true family and prior helps still more.")
#caption[The Ridge solver is shared by the learned encoders and filters. For fixed commands, all are linear in the readings. The two-stage Transformer uses a timed cascade in both feedforward positions. The other recurrent Transformers here change the last one. See notes/blend_forecasts.md.]

*The benefit depends on what the instrument reports.* On Exchange, Valve and Lag, two stages reduced differential error by 69–71% against ordinary SwiGLU, 25–30% against timed GRU and 24–32% against the 180 filters. Each comparison held in all 32 draws, with Holm $p<0.000011$ across 22,896 tests. The increase in normalized error from individual readings also fell. On the direct signal, affine had the smallest learned mean. A standalone liquid network also beat the filters on all three delayed signals. Prompting controls failed ordinary validation too often to support the proposed comparison.

*How far does this generalize?* Let $D_j$ be the matrix of mean error products for the filters minus the corresponding matrix for two stages on pair $j$. For unit weights $w$ the difference of squared errors is $w^top D_j w$. The minimum over common directions and the average of the separate minima can have opposite signs.

$ min_(norm(w)=1) w^top (1/n sum_j D_j) w = lambda_min (1/n sum_j D_j) >= 1/n sum_j lambda_min (D_j). $

Two stages beat the filters for every common mixture in every draw, on pooled squared error. The guarantee failed with separate weights per pair, as did the primary test against the calibration-blind bound. In a secondary calculation, allowing each pair to deviate up to 16° from equal subtraction preserved the lead over filters on every delayed panel at fixed gain. One Lag draw admits a loss at 16.63°. See notes/wiring.md and notes/wiring_tolerance.md.

#caption[Even with freely varying directions and gains between one and two, two stages beat SwiGLU and held pooled RMSE below half the RMS signal in every draw. These calculations use the linear extension of stored predictions. The reference given the true family and prior still had much lower error on the difference.]

#pagebreak()
#panel[Inference  /  Frozen Transformer weights][A longer clock without retraining]

Can a model trained only on steps from 0.175 to 0.325 use the same calibration when each command lasts 0.56 to 0.64? Use the ordinary Ridge Transformer from the preceding experiment. Keep its weights, calibration path and solver fixed. Evaluate 32 sets of weights per family on the same fresh bank of 512 matched pairs.

== Representing two copies in one position

Halve each long command’s duration in the input embedding. Also double the distance penalty in attention. This reproduces the end of the first block exactly in real arithmetic when each command would have had two equal copies. In the second block the two copies would have different contexts. Approximate both by the endpoint. We still have one token and one feedforward update per block per command.

#graph("frozen_clock", "On long commands the frozen Transformer moves below the error floor for ignoring calibration. With new rates the same adjustment helps but the mean remains above that floor.")
#caption[In each matched pair, only the calibration readings distinguish the two futures. The RMS half difference lower-bounds the error of any rule that ignores those readings. The last row uses separately trained recurrent grafts. See notes/folding.md.]

On the three delayed laws, the frozen change cut long-step error by *41%, 40% and 41%*. Each improvement held on 32 of 32 draws. On each law it beat changing either the input or the attention distances alone. Its error crossed below the limit for ignoring calibration. On Direct the original model was already below that limit.

== Where the approximation falls short

We also recovered both first-block states algebraically. Using both as keys and values made the last endpoints agree with actual repetition within one millionth. This more costly version had no qualifying advantage. On a deliberately unequal split of the same interval, the simpler change lost to the original on Exchange.

When base rates also changed, the frozen correction still lowered error. It no longer cleared the bound on the three delayed simulations. Training both feedforward layers with two stages cleared it on all three. The original weights were reused across tests. These results are conditional on the new panel of simulated devices.

#pagebreak()
#panel[After training  /  24 paired draws][Can a Transformer teach its own correction?]

Freeze the 48,496 parameters of a Transformer that learned from ordinary calibration data. Give it two copies of a command with half the duration each. Use its sixteen output features at each second endpoint to teach two small parallel branches inside the feedforward residuals. The student gets one token per command.

The 2,392 new feedback parameters start with a zero output projection. Train them on 12,288 sequences with random command durations from 0.35 to 0.48. No sensor outputs enter this phase. During ordinary holds of at most 0.325 the branch adds zero. The first long test, from 0.56 to 0.64, lies beyond the supervised and imitation ranges.

#graph("teaching", "At two short intervals the new branches and a clock change cross the calibration bound in all three delayed systems. At four a model trained with two stages still crosses it. At eight only the repeated two-stage baseline does so among these methods.")
#caption[Each law uses 256 new pairs of simulated devices. The same 24 training draws occur in all four laws. Each of the last two rows uses the two-stage model trained from the start. The last row spends multiple updates per command.]

== What the teacher could pass on

At two pieces, the feedback branch cut error by 41%, 37% and 38%. It crossed the bound in all 72 delayed comparisons, up from zero. Direct already cleared the bound in 23 of 24 trials. The GRU and linear corrections each matched feedback within 0.010 mean RMSE on each law. Changing the clock alone had lower mean error in all four.

On the delayed systems, adding feedback to the clock change cut disagreement with the repeated teacher by 68% at two pieces. Only nine of 72 forecasts improved in RMSE. At four pieces the feedback branch on the original clock still reduced error by 17–22% but missed every calibration bound.

#caption[See notes/retro_confirm.md for 12,452 paired tests and 32 simultaneous equivalence intervals. Only the later 24 draws enter these estimates. The profiles of the original networks on other examples were known.]

#pagebreak()
#panel[After training  /  24 paired draws][The input clock and the state clock]

The two-stage Transformer sees the interval twice. Duration is one of the input features. It also sets how far both recurrent layers advance. Which use breaks a forecast at eight times the ordinary duration?

For a hold of 2.24 to 2.56 time units, divide the duration in the embedding by eight. The input now lies between 0.28 and 0.32, inside the training range. Leave the full duration in the recurrent updates. Attention still treats each hold as one token. The 12 calibration readings, all original weights and the readout stay fixed.

#graph("long_clocks", "Shortening only the embedding cut mean delayed error from .237 to .084. Its four simultaneous differences from actual repetition fall inside the tolerance of .010.")
#caption[The comparisons use the same 256 simulated pairs per law as the adaptation tests. The first bar also changes attention to span eight positions. The four point estimates on the right compare mean error across draws. Negative values favor explicit repetition.]

== A change in accuracy and a change in capability

At eight pieces the original model beat the limit for ignoring calibration in zero of 72 delayed comparisons. With only the embedding changed it passed all 72. The same crossing occurred on Direct. At four pieces, the original already passed. At two, the edit hurt on 68 of 72 delayed comparisons. The useful intervention depends on length.

With both input and attention changed at eight pieces, two stages achieved 0.078 mean RMSE against 0.322 for the feedback replacement. All four edits of the two-stage model met the 0.010 tolerance against repetition on each law. The change to the embedding alone sufficed. This comparison concerns accuracy. The operations and inference time can differ.

#note[Untrained filters with a known limiting response and noise variance averaged 0.053. They beat the decay correction in every delayed comparison. The limiting response is extra information about the device.]

#caption[See notes/hold_confirm.md for 31,640 paired tests and 48 simultaneous intervals. The other three edits adjust attention, then optionally reweight the first-stage response or evaluate its intermediate states.]

#pagebreak()
#panel[Calibration  /  32 paired training draws][Can a forecaster pick a command order?]

Train a single model on four kinds of simulated device. It learns from 65,536 episodes of ordinary commands, with no action labels, rewards, goals or device names. After twelve noisy observations of a device, forecast six orders of three commands from rest. Choose the order with the final prediction closest to a goal. The goals range from −.25 to .25. All three commands last .56 to .64 each, above the training maximum of .325.

For each device, goal and order, subtract the error of the best order from the absolute distance to the goal. Divide by the span of attainable readings. Call this loss $L_(i j)$ for device $i$ and order $j$. Give a blind planner both tables of outcomes, while hiding which of a pair of devices faces it. Its best loss is $min_j (L_(0j)+L_(1j))/2$. The same argument applies to exceeding a tolerance if we threshold each loss before averaging.

#graph("order_transfer","The two-stage sublayers, timed attention on its own and 180 fixed filters pass the same tests on five individual laws. No method passed on Difference.")
#caption[Each of 32 draws has 64 pairs per law. Familiar delayed averages Exchange, Valve and Lag. The three unfamiliar laws are a cascade, transport delay and difference of two responses. We excluded Direct from both pools by design. The complete 36-method study used 65,592 paired tests with a single Holm correction.]

*Two stages in both feedforward layers.* Mean regret fell from .0838 for ordinary SwiGLU to .0194 on the familiar delayed laws. On the unfamiliar laws it fell from .1770 to .0838. In each group the two-stage model beat the blind optimum in 32 of 32 draws. On unfamiliar devices the mean reduction against SwiGLU was .0932 (95% interval .0878 to .0986), of which .0594 remained after subtracting the ordinary-duration gain. Decisions beyond .05 of a span from the best order fell from 52.0% to 33.6%. The blind minimum was 40.8%.

The graft also beat timed GRU and feedback. The 180 fixed responses reached .0789, with better forecast accuracy than two stages. A model given the four training laws and noise prior achieved .00089 on the familiar group but .1404 on the unfamiliar group.

#caption[An ordinary forward pass took 1.30 ms for two stages versus .64 ms for SwiGLU. Training and verification on the four ML2 GPUs took 3.71 GPU-hours in total for the 1,024 main fits. See notes/commission.md.]

#pagebreak()
#panel[Architecture controls  /  32 paired draws][Can the clock be in attention alone?]

A command that started long ago might just now reach a sensor. One way of encoding that delay is to give attention heads weights that depend on the age of each command. Does the network still need two stages of recurrent state?

We integrated a positive density over the age interval of each command, with a learned rate. The exponential density gives greater weight to the present. A gamma density of order two or three reaches a peak later. We also tried a learned mixture. In one implementation each command supplies its own keys and values. In the other, earlier commands can influence those representations. We tested both with ordinary SwiGLU and with two stages of recurrence in each of the two feedforward positions.

#graph("matched_attention","Comparing the two pilot choices, a single unfamiliar system accounts for the large gain by time-aware attention.")

== Four ways of using an exponential clock

#tab((1fr,auto,auto,auto,auto,auto),
  table.header([*Keys and values*],[*Sublayer*],[*Familiar*],[*Growth*],[*New*],[*Growth*]),
  [Local],[SwiGLU],[.02489],[.01086],[.09368],[.02215],
  [Local],[Two stages],[*.01339*],[*.00683*],[.09407],[.03068],
  [Contextual],[SwiGLU],[.01956],[.01067],[*.08100*],[.01885],
  [Contextual],[Two stages],[.01600],[.00951],[.08115],[*.01864*],
)
#caption[Mean normalized excess loss of the chosen program on three familiar delayed systems and three new systems. Growth subtracts loss on shorter commands. Lower is better. All four have 48,508 parameters. The full extension checks 60,508 hypotheses together on the original paired draws. See notes/delayed_attention.md.]

*The two pilot choices.* On familiar devices the local two-stage model beat contextual SwiGLU on all 32 draws, by .00617 on average (95% interval .00523 to .00710). The gap in growth fell short of .005. On new devices the contextual model won by .01307 (.01095 to .01519) and also won on growth. Nearly all this difference occurred on the unfamiliar three-stage cascade. Changing both the keys and the sublayer prevents attributing the result solely to recurrence.

*Change only the sublayers.* With contextual keys and values fixed, the two-stage graft improved forecast RMSE and its growth on familiar delayed devices. It missed both decision tests there and on the new devices. The local graft beat three local delayed attention alternatives on both decision measures on familiar systems. No graft beat all eight time-aware attention controls on both.

#note[*Compute matters.* The local two-stage model took 2.28 ms per forward and 18.24 seconds to fit, versus .78 ms and 7.41 seconds for contextual SwiGLU. Both used the same training schedule on ML2. Repeating two earlier controls gave identical scores. Every additional fit passed exact replay.]

#pagebreak()
#panel[Testing a boundary  /  New simulated devices][Which delays predict better choices?]

Five individual laws met the main action criteria. All five measured a delayed response. Direct missed the duration criterion, and no method passed the blind regret comparison on Difference. We used these results to design a second test with the same weights and fresh commands, parameters and noise. We asked whether onset shape, response time and polarity predicted the gain.

Each device reports half the sum or half the difference of two signals. We use step responses with exponential or rational tails or finite support. Each command contributes its amplitude times the change in the step response over its age interval. The hidden switch meaning determines how quickly age accumulates. For the Delayed condition replace age $x$ by $x^2$, scaled so the response always reaches one half at $x=1$. This makes the initial slope zero. Fast instead doubles the rate of the Immediate clock.

#graph("goal_dependence","A polarity reversal makes the calibrated model lose its edge over a blind oracle for hitting a goal, but increases its edge for reaching the maximum.")
#caption[Same six orders for both questions. A separate blind optimum for each question uses both outcome tables. Each point averages three response shapes within each of 32 draws. We tested interactions as paired differences of differences. See notes/arrival_transfer.md for all 18,168 tests.]

*The simple prediction failed.* On delayed averages the two-stage Transformer improved on ordinary SwiGLU on long regret and its change from Short. Its regret of .0581 was below the mean blind optimum of .0661, with just 24 wins in 32 draws. The adjusted sign test gave $p=1$. The improvement in growth did not differ decisively from Fast or Immediate. Even the direction of the comparison to the blind optimum depended on the shape.

*The decision matters.* Changing a delayed average to a difference reduced the advantage over the blind optimum by .0449 for hitting a goal. For maximizing the output the advantage increased by .0499. Both interactions passed. Raw regret increased for both goals. The calibrated model gained ground on the maximum question because the blind oracle lost more. The sign change also changes signal size and noise relative to the signal.

#pagebreak()
#panel[Measurement design  /  One sign][Which observation should we keep?]

Here each device has two independently driven inputs with the same dynamics. The instrument sums the responses using two unknown independent standard normal gains. Choose between a program and its negative to get the larger final reading. The program uses perpendicular drives, then zero. A second possible question rotates the drives by a quarter turn. The resulting two contrasts are orthogonal projections of the unknown gains. Conditional on the dynamics, their signs are independent fair bits.

#note[*An information limit.* Grant a recorder both true answers before revealing the question. It sends one bit. A decoder can return only two pairs of answers. At least two of the four equally likely true pairs must incur at least one error each. This gives two errors in eight, or 25%. With errors weighted by absolute output forgone the analogous normalized minimum is $(1-1/sqrt(2))/2$.]

Reveal the request *before* measurement. Pick one of twelve timestamps using only the public commands and request. For feature row $x_j$, requested contrast $v$ and ridge penalty $lambda$, maximize $(v^top x_j)^2 / (norm(x_j)^2+lambda)$. Use the sign of the measurement times the sign of $v^top x_j$. We supply this design rule. The encoder has never trained on measurement selection.

#graph("one_reading","Using the request to choose the observation crosses both limits on five systems. Fixed filters in series do better than the graft on familiar delayed systems.")
#caption[Mean risks integrated over Gaussian gains and observation noise. A bit selected in advance cannot cross either dashed line. The same thresholds hold for a preselected real linear measurement. See notes/one_bit.md and #link("https://arxiv.org/pdf/0810.2937#page=8")[Ambainis et al., Theorem 2] for the classical sign problem.]

On the familiar delayed group two stages made 14.03% errors. Choosing the time for the other request gave 37.41%, a uniform time 26.88% and using all readings 3.59%. The untrained version achieved 18.04%. The unfamiliar pool missed the joint criterion, with normalized loss 16.75%. A fixed cascade beat the graft on familiar delayed devices. Useful choice of measurement does not require learned recurrence.

#pagebreak()
#panel[Measurement design  /  Bounded uncertainty][How many possible times are enough?]

Can a fixed recorder guarantee an error below 25% on *every* program and request? Consider two channels with the same unknown mixture of transport delays in $(.75,1.50]$. The mixture can change after calibration. In operation the fraction $lambda$ above 1.25 is at most a quarter. Keep the two independent standard normal gains and add independent calibration noise of standard deviation .005.

After resetting, hold two perpendicular commands $v,u$ of norm .8 and then zero for .625 each. The response contrast against the opposite program at time 1.875 is proportional to $lambda v+(1-lambda)u$. Its direction ranges over an arc of length $delta = arctan(1/3)$. Each possible request is a rotation of this construction.

#note[*A sharp bound for one reading.* Fix a calibration schedule and $K$ permitted times before the request. Choose one time deterministically after learning the request. For $K=2,3$ the best attainable worst-case mistake probability is
$ 1/pi arccos(R cos(pi/(2K) + delta/2)), quad R=.8/sqrt(.8^2 + .005^2). $
This gives 30.12% for two times, *21.79% for three*. The same design minimizes worst normalized loss, achieving .1126 with three times.]

*Construction.* Hold vectors of magnitude .8 oriented at 0°, 60° and 120° in succession for .75 each, then zero. Read at 1.50, 2.25 or 3.00. Every possible calibration delay selects the intended vector. Choose the line closest to the middle of the requested arc and the sign toward it. The midpoint is at most 30° from that line. The unknown delay adds at most another 9.22°.

*Converse.* Fix one calibration law. Each measurement projects the gains onto one direction with magnitude at most .8. Among $K$ lines the largest gap is at least $pi/K$. Center the requested arc there. For each selected line some admissible operation law puts the target at least $pi/(2K)+delta/2$ away, up to a right angle. Gaussian sign error equals angle divided by $pi$, with independent noise adding a perpendicular coordinate. See notes/sampling_times.md and #link("https://math.mit.edu/~goemans/PAPERS/maxcut-jacm.pdf#page=8")[Goemans and Williamson, Lemma 3.2].

#graph("sampling_limit","The best worst-case error for three measurement times reaches the 25% limit when about 36.6% of the delay distribution may exceed 1.25.")

== How often did the trained rule guarantee both limits?

On 720 programs per draw the two-stage model covered 45.30% of programs, requiring both questions and all operating mixtures to pass. Giving it the minimum transport delay raised coverage to 47.38%. Ordinary SwiGLU with the same extra information reached 67.29%. Assuming just the second command mattered reached 88.59%. The geometric rule covered every program. Only the latter has the guarantee between tested orientations.

#pagebreak()
#panel[Measurement design  /  One unavailable time][Can random calibration preserve the gain?]
A fixed calibration with access to two sampling times fails on some program. Suppose we can repeat the calibration for each trial. Rotate the physical calibration commands through a random angle independent of the program, question and missing time. The question must now be answered for every program *in expectation over that angle*. We still select one time and see one sign. A fixed delay law is independent of the angle. A varying law can change with it. In either case average normalized loss after computing it separately for each delay law.

== A guarantee with fewer choices
Keep the three lines equally spaced. Let $a$ range over half the angular gaps between surviving lines, $pi/6$ and $pi/3$ after one omission. Let $h$ be half the uncertainty arc and $R$ the observation correlation for an aligned command. With continuous rotation the largest guaranteed mean correlation is
$ (2 R)/pi sum_a G(a), quad G(a)=cases(sin(a) cos(h) & "fixed", sin(min(pi/2 , a+h))-sin(h) & "varying".) $
Integrate distance to the nearest line over a uniform angle. Under varying delays allow a coin when even that line can mislead. Concavity bounds the average over orientations and omissions for any design. Equal spacing attains it. Mean correlation above $1/sqrt(2)$ also bounds mistakes by 25% via a tangent to the inverse cosine. See notes/spin.md for the proof.

#graph("rotating_schedule","Optimal loss when a timestamp is missing and empirical losses with or without the missing time. Analytic choices are much less affected than the trained models.")
#caption[Secondary use of existing predictions. For every orientation we checked all 360 rotations, both turns and both requests, including the full half-degree rounding interval.]

With fixed delays and at most one quarter slow mass, the two-stage model reached .1321 loss with all three times. This beat the .14645 limit on 32 of 32 draws. The reduction was 9.78%, below the 10% margin. With one time missing, loss rose to .3061. Removing the first time was worst on 31 draws. No trained model passed the missing-time criterion. The analytic midpoint policy reached .0719, close to the continuous optimum of .0708.

#pagebreak()
#panel[Reversals  /  32 paired draws][Choosing before the first reversal]

Two input channels compete. A fast one leads at time .30. A slower one may overtake it by .80. Which should we use at each deadline? After one differential pulse, read its noisy response at .20 and .40. The first reading is identical for opposite late answers. On a quarter of the devices transport delay makes both readings identical. Even a model given the rates cannot do better than chance on that quarter.

Every training example ends by .40, before any reversal is possible. The forecasters learn early levels and backward differences in simulation. At evaluation we compare querying .80 directly with continuing the predicted slope from .40. This projection was chosen using late outcomes on a separate design draw. No late outcome entered model training or selection.

#graph("early_decisions","Several nonlinear predictions beat the optimal straight line on the original population. On switching inputs, every method shown makes at least one mistake about half the time or more.")
#caption[Left and center show errors at .80. Right shows errors on either choice at .30 and .80. Neural rules enforce symmetry under exchanging the wires. Shift changes the rates and the crossover time. See notes/early_transfer.md and notes/early_affine.md for the 3,832 primary and 144 secondary tests.]

*The readout matters.* For a fixed command sequence the calibrated linear readout divides the plane of readings by a straight line, even if its learned features are complex. Giving a line a free bias and all the late test labels, we minimized empirical error exactly on 8,192 points per draw. Fixed-clock feedback with projection beat that minimum on all 32 draws by a mean of 1.65 percentage points (1.43 to 1.87). The 64-neighbor estimator had the smallest mean error.

*The harder criterion failed.* Timed feedback dropped from 33.19% direct errors to 25.10% with projection. Its gain over the line missed the one-point margin. It made at least one wrong choice on 5.39% of stable devices and 54.30% of those that switched. The primary hypothesis needed both under half. None of the twenty methods succeeded.

#pagebreak()
#panel[Reversals  /  Complementary readings][Two trials reveal a future change of winner]

Reset between two experiments. Drive the channels together, then in opposite directions. Take one noisy reading at .40 in each trial. For the late choice, each reading by itself leaves two opposite answers equally likely. In each matched quartet the correct signs alternate around a rectangle of possible inputs. A score $f(C)+g(D)$ has equal sums along both diagonals, so it must make at least 25% errors. This holds even with arbitrary functions chosen using the late answers.

#graph("joint_choices","A feedback layer without attention makes 15.68 percent errors. Attention alone also beats the additive limit. On shifted rates the learned forecasts make more errors than an informed observer would.")
#caption[Train on levels at .30, .375 and .40, then continue the latest predicted slope to .80. The plotted models impose sign symmetry by combining two calls. Left, the pointwise control cannot carry information between readings. Right, observing one case at a time, the informed observer knows the finite population and noise distribution. In the last row it must also infer the response law. See notes/joint.md and notes/joint_information.md.]

*The model can combine two clues before seeing a reversal.* Last-layer feedback beat the additive limit on all 32 draws, by 10.06 points on average (paired 95% interval 9.79 to 10.34). At least one deadline was missed on 28.30% of switching cases and 7.59% of stable cases. In all, 32 of 34 methods passed the four criteria with correction over 17,510 tests. Ordinary attention also succeeded and neighbors had the fewest late errors.

*The change in rates broke the projection.* No method passed all four criteria. Feedback made 40.63% errors at .80. Even projecting the true early levels gave 37.28% errors. An observer given the distribution could achieve 6.49–6.70% in expectation from just the two noisy readings. This diagnostic uses fresh noise on the same population. It shows why more accurate early forecasts alone may leave large late errors.

#pagebreak()
#panel[Reversals  /  Noiseless responses][A change of coordinates fixes the sign]

Write $A(t),B(t)$ for the two channel responses. Both can grow rapidly while one loses its advantage. Which quantity should a model learn? The normalized difference $R(t)=(A(t)-B(t))/(A(t)+B(t))$ has the same sign as the difference. When one positive gain multiplies both responses at a given time, it cancels from $R$. Even a gain that varies arbitrarily with time has no effect on the early ratios.

#graph("ratio_winner","The ordinary difference rises slightly from 0.30 to 0.40. Extending that trend misses the reversal. The difference divided by the sum falls and predicts the correct winner.")
#caption[An example chosen after the preceding test. Both lines use the same observations at .30 and .40. The two vertical scales differ. The result concerns the winner at .80. It does not guarantee the size of the lead.]

*Guarantee for a continuous range.* For the one-, two- and three-stage step responses with a common delay from 0 to .20, the sign of $5 R(.40)-4 R(.30)$ is correct with more than .02 margin. This covers slow rates .8 to 2, fast rates 2.8 to 5.4, and a crossing from .43 to .67 or equal gains with no crossing. Rates may vary independently. The result survives an error of up to $1/450$ in each ratio.

Let $q$ and $p$ be $A/B$ at .30 and .40 in the wiring with A initially ahead. After multiplying by a positive factor, the sign depends on $q - 1/p - 9(q/p - 1)$. For fixed delay all three ratios increase with the fast rate and decrease with the slow rate. Monotonicity bounds them at opposite corners of each rate rectangle. Exact rational interval calculations on 14,428 boxes give the strict margin. See notes/ratio_bound.md for the proof and the response shape that breaks it.

*This changes the learning target.* The earlier calibration gave just one pair of noisy readings at .40. It did not supply the common response at .30. A useful learner must estimate both ratios with the information available. Near a small denominator, even a good absolute forecast can give a poor ratio.

#pagebreak()
#panel[Recorded instruments  /  Fixed weights][Do these gains transfer to measurements?]

We took each of the 27 compatible Ridge encoders from each training draw. To forecast changes from an unknown starting point we ran the model continuously over the known commands, fit an intercept and coefficients on the last twelve readings, then differenced predictions against the end of calibration. Each channel was fit independently. The encoders received no updates on real data. Their clocks and comparisons were fixed in advance.

== Two water levels and one pump

On #link("https://doi.org/10.5281/zenodo.19856119")[Silva and Coelho’s measurements] we forecast changes in the next three levels, twenty seconds apart. We used all eleven eligible windows on one pump schedule repeated ten times. A pilot using four networks per forecast preceded the single-encoder comparison below.

#tab((1fr,auto,auto,auto,auto),
  table.header([*Encoder or reference*],[*Joint*],[*Level 1*],[*Level 2*],[*Split*]),
  [Ordinary SwiGLU],[.644],[.566],[1.382],[.661],
  [Two stages in both blocks],[.532],[.455],[1.236],[.516],
  [Time-aware attention alone],[.553],[.455],[1.389],[.553],
  [Time-aware attention and affine state],[.521],[.441],[1.238],[.521],
  [Time-aware attention and Warp],[.521],[.439],[1.247],[.521],
  [392 fixed responses],[.598],[.507],[1.420],[.598],
)
#caption[RMSE divided by the error from predicting no change. Split uses five updates per future setting. Warp integrates a state-dependent scalar rate. The affine comparison evaluates that rate at zero state. Both use these sublayers in both blocks. See notes/interval_attention.md and notes/tank_transfer.md.]

Two stages beat all seven numerical comparisons on joint error but missed the adjusted comparison with SwiGLU (27/32, $p=.288$). Four timed attention hybrids, including Warp, passed both. Level 1 accounted for 94.3% of squared persistence error. On Level 2 all 27 trained means lost to persistence.

== Several simultaneous controls

On #link("https://doi.org/10.5281/zenodo.22753301")[four temperatures] and #link("https://doi.org/10.17632/r92bsc5ksw.2")[two pressures], concatenate a copy of the encoder’s features for each input. Normalize each channel separately before pooling. Two stages lost to ordinary SwiGLU on all 32 draws for temperature (3.156 versus 2.420) and on the average of three pressure settings (1.104 versus .925). A static fit reached .742 for pressure. No trained method passed the full test.

On a #link("https://doi.org/10.5281/zenodo.23529910")[second tank apparatus] the two-stage model ranked pairs of logged responses with .98% errors. The last reading alone gave 1.04% and a smaller mean loss. Both readings and errors were affected by sensor outages. We kept all logged zeros. On 30 pairs free from outages, 17 trained models made no ranking errors. This subset can only be identified after observing the future.

#caption[The draws measure sensitivity to training on fixed recordings. They do not quantify uncertainty over new equipment. See notes/rig_transfer.md and notes/stair_transfer.md. No controller was deployed.]

#pagebreak()
#panel[External check  /  Recorded validation histories][When should a trailing run continue?]

A fast start followed by a plateau can occur in both a sensor response and a training curve. Can the same predictor help decide which run to continue? Keep the weights fitted in simulation. Feed the model the difference in validation accuracy at epoch 10, then the change in that gap from epoch 10 to 20. Convert percentage points to fractions and apply the original scaling. Predict which configuration would lead at epoch 40. Compare with simply retaining the current leader.

The #link("https://doi.org/10.6084/m9.figshare.11662422.v1")[LCBench records] contain the same 2,000 configurations on each of 35 datasets. Pair the configurations once at random and use both orientations. Focus on cases with the same leader at both observations, a shrinking margin and no more than two percentage points still separating the runs. We knew the size of that group and the simulation results when specifying the test. Each run originally followed a 50-epoch schedule. We do not change training or measure compute saved.

#graph("learning_choices","The simulation-trained model predicted a switch in almost every close race. Simply keeping the leader gave substantially lower errors and lower accuracy lost.")
#caption[Average over pairs within each dataset and weight each dataset equally. Charge half an error for a tie, multiplied by the absolute final gap for accuracy lost. Compare 47 methods in 6,510 tests. See notes/learning_transfer.md. Source data by Lucas Zimmer, #link("https://creativecommons.org/licenses/by/4.0/")[CC BY 4.0]. Pairings, choices and analyses are ours.]

*The reversal criterion was informative.* In 4,698 close races the projected fixed-clock model made 72.75% errors, versus 26.62% keeping the leader. The difference was 46.13 points (95% interval 45.62 to 46.63) across paired training draws. Keeping the leader won in all 32 draws and on 34 datasets. Pooling the cases, the model missed only 1.81% of 977 strict switches but 98.22% of 3,626 stable races. The other 95 were tied at 40.

No transferred predictor passed both tests against the leader. Training seeds quantify repeatability on fixed curves. This experiment does not test forecasting methods trained on real histories or simulators built specifically for that purpose, such as #link("https://arxiv.org/abs/2310.20447")[LC-PFN].

#pagebreak()
#panel[External check  /  Trained on actual curves][Which of ten runs should continue?]

Consider ten runs that have each finished 20 epochs. One can continue for 30 more. Every selection rule gets the same budget. Split the LCBench datasets into two folds and forecast each from the other. Keep the 1,000 configurations under test out of both training folds. Learn on four snapshots ending at epoch 4 or 8, with the last label at 10 or 20. Now take snapshots every five epochs through 20 and forecast 50. No subsequent measurements enter selection.

#graph("ranking_choices","Of 40 neural forecast rules, 24 reduced forecast errors on average. None beat the current leader in accuracy lost or frequency of choosing the wrong configuration.")
#caption[The current leader maximizes validation accuracy at epoch 20. Last two uses the mean at 15 and 20. For the scaled models the latest absolute change plus one point sets the scale of the forecast. The 1,280 fits and their exact replays cost 1.10 ML2 GPU-hours. No compute saving was measured. Protocol in notes/ranking.md, frozen before scoring either LCBench test. Both use the same archive.]

*The best mean decision came from the leader.* With 3,500 pools, scaled feedback missed 30.60% of winners, compared with 24.09% for the leader. The gap was 6.51 points (95% paired interval 6.15 to 6.86). The additional accuracy lost was 0.280 points (0.263 to 0.298). Both penalties held across all 32 draws and passed correction over 9,520 tests. Scaled SwiGLU beat feedback on both decisions too.

On 24 of 35 datasets, feedback improved forecast RMSE. In 19 of those 24 it made more mistakes *and* lost more accuracy. In all four cases where both decisions improved, SwiGLU also improved both. The results leave open methods trained directly to rank using late outcomes.

#pagebreak()
#panel[External check  /  Recorded battery voltages][When the pulse schedule changes]

Take twelve voltage readings a second apart from a new device. Given its nominal current schedule, forecast four voltage changes without observing any more outcomes. We train on 39 devices, validate on twelve and test on 24 in #link("https://doi.org/10.5281/zenodo.14597394")[Gasper et al.’s data]. Keep all 2,595 test recordings from the familiar schedules and all 2,512 from the unfamiliar ones.

*Two ways to use the history.* The direct Transformer predicts voltage changes. The second method infers six coefficients from the twelve readings. They weight the change in current, its integral and four exponential responses to current. These responses have time constants of 0.5, 2, 8 and 32 seconds. A multilayer perceptron (MLP) gets the same observations in a flat vector and predicts coefficients for the identical response rule.

#graph("pulse_encoders", "The ordinary Transformer estimating response coefficients had lower error than the MLP on all 24 held-out devices, with a larger gap for unfamiliar schedules.")
#caption[Mean within-device RMSE in millivolts over 24 training draws. Averages weight devices equally even when their recording counts differ. The percentage reductions on the right are calculated within each device after averaging draws. Nominal levels, durations, history and physical horizon can all change together.]

The Transformer’s advantage over the MLP on unfamiliar schedules was *23.01 mV* (paired 95% interval 21.69–24.33). Its increase in error was 20.23 mV smaller (18.85–21.62). Both comparisons passed correction across 4,662 tests. Dropping any device type left at least 11.71 mV of the first effect. A single module had reversed the ranking on validation. The MLP had 28,806 parameters, the Transformer 48,006.

== Does the liquid graft explain this result?

Ordinary SwiGLU worked well. Direct liquid reduced the mean from 53.98 to 53.02 mV. Two stages in both blocks reached 50.50. Neither cleared the required 10%. On familiar schedules, halving the number of calls at fixed endpoints produced no qualifying difference in degradation between any two methods. See notes/voltage_confirmation.md.

Refitting the coefficients by regularized least squares gave 57.58 mV on unfamiliar pulses. The Transformer beat this reference by 8.12 mV but had a larger increase from familiar pulses. These rankings concern forecasting error alone. The study tested neither a diagnosis nor a control decision.

#pagebreak()
#panel[External check  /  Recorded battery voltages][Moving a step by one position]

The previous comparison changed the schedule, input levels and timing together. The models differed in size. Training histories placed a current change only after the fourth or eighth reading. If separate weights for each position exploit this pattern, moving a step along the sequence should affect the flat MLP more.

== Change the readings and keep the forecast fixed

We used 1,293 further Static PsRP 1 traces from the same 24 devices and sessions. Starting with twelve readings one second apart, remove the second or penultimate reading. Insert a recorded sample at 2.5 or 8.5 seconds. Make both changes on the same side of the step or on opposite sides. The two conditions contain the same deletions and insertions overall. The command history, voltage at the start of the forecast, six response features and four future targets stay fixed.

#graph("moved_readings", "Moving a step by one position increases forecast errors in the two flat MLPs. Interpolation repairs most of the loss.")
#caption[Numbers on the left mark where the changed level first appears. A and B identify which reading we removed. All models on the right predict coefficients of the same response equation. See notes/regrid.md.]

== What survived the controls

With the step moved, the Transformer beat a size-matched MLP by *11.32 mV*. Its lead grew by *9.33 mV* (paired 95% interval 8.45–10.22). Both differences held for every training draw and every device averaged over draws. Both directions of movement and an MLP with twice the parameters gave the same decisions, with correction over 2,792 tests.

Linear interpolation back to the training grid cut the matched MLP’s error by *9.58 mV*. Its remaining deficit missed the threshold. This repair is easy here because each missing reading lies inside a constant hold. It cannot help with the previous unfamiliar schedules where the sampling was already regular.

The standalone GRU and a shared MLP pooling readings with their successive changes also tolerated these shifts. We found no specific liquid advantage. Other interactions between readings in the history could still contribute to the effect.

#pagebreak()
#panel[External check  /  Changes of measurement][Which voltage will change more?]

Train on individual devices as before, removing the absolute voltage. Pair held-out recordings within each type under matching nominal commands. Forecast changes in the difference from the difference history alone. Test both orders. The pairings are digital. Only the 1,297 Rapid pulse traces are new here.

*What the measurement preserves.* The Ridge model uses its Transformer to predict sixteen features of the current schedule. It fits their weights to the twelve readings by regularized least squares. Although the features can be nonlinear in commands, the forecast is linear in measurements. It must give the same answer as forecasting separately and subtracting. This identity says nothing about error on the individual devices.

#graph("difference_forecasts", "On Rapid the direct Transformer lost to persistence. Across three schedules liquid feedback had different success rates over device pairs and training draws.")
#caption[Left, direct and Ridge models share the liquid architecture. Two calls takes the odd part of the direct forecast. Right, both models use Ridge. Draws average the pairs. Pairs average the draws. A single device participates in two pairs. See notes/gap_confirmation.md.]

On Rapid the direct model’s errors in direction rose from 49.6% to 77.4% when forced to reverse sign on swapping the devices. Ridge with liquid feedback got 11.3% wrong and a simple numerical rule using the shape of the pulse got 8.2% wrong.

== Where the graft helped

On unfamiliar PsRP 2 schedules, liquid feedback lowered Ridge error from 68.77 to *60.17 mV* (paired 95% improvement interval 7.22–9.98) and mistakes from 21.24% to *17.99%* (2.44–4.06 percentage points). Both passed correction over 9,312 comparisons. Removing the three module pairs left a gain of 2.13 mV. Power GRU and affine grafts also passed. No neural model cleared both thresholds against the selected linear control on any schedule.

Accuracy depends on the measurement. We also evaluated every fixed signed combination of the 24 devices under independent selection of matching traces. On PsRP 2 the worst RMSE relative to predicting zero averaged 1.278 with Ridge and liquid feedback. Each fitted model had a losing combination. See notes/mixtures.md.

#pagebreak()
#panel[External check  /  Magnetic cores][A local fit helps in the same frequency band]

Given nine recent readings and a known path of magnetic flux density, predict the next 16 changes of field strength relative to the anchor. We developed models on one material in Princeton’s #link("https://huggingface.co/datasets/minjiechen/MagNet/blob/b07e355860adaa8ed7ac91c39a5179817836e9e9/releases/magnet-transient-training-ready/README.md")[MagNet transient data]. We then trained each method separately on four other materials at 25 and 70 °C and tested at 50 °C. In Dense, forecast steps last four times as long as in training. Fast changes the excitation frequencies and other waveform properties.

The path Transformer gives each interval its share of an exponential attention weight. Keys and values depend on local velocity and the anchor. A ridge regression estimates a correction from eight earlier errors on this path. We train with the correction in place.

#graph("flux_transfer","Left, calibrated path SwiGLU reduces error by 50.8% against ordinary SwiGLU on Dense. Right, adding calibration consistently helps more in Dense than in Fast.")
#caption[Each point summarizes 24 paired draws on 381 trajectories. We average log RMSE ratios with equal weight per material. The separate panel retains 296 trajectories in groups disconnected from training and development by an input similarity screen. We corrected 15,228 comparisons.]

#note[On Dense, calibrated path SwiGLU reduced RMSE by *50.8%* against the original Transformer, *29.5%* against a bank of physical operators and *23.7%* against boosted trees. All three comparisons passed on separate waveform groups as well.]

== Where the comparison changes

We predicted that calibration would help more on Fast. All four comparisons of the two training conditions passed in the opposite direction. The best average Dense forecast used *ordinary SwiGLU* in both blocks. It took 1.07 ms per example versus 0.51 ms for the original Transformer. Positive feedback added no verified advantage.

When the flux returned to its starting value, the calibrated model missed the direction of the change in field strength on 40% of returns, versus 34% for the operator bank. Balancing the directions reversed the ranking. Neither established superiority for that decision.

#caption[Four rules for choosing the recurrence from the past waveform also failed. See notes/flux_confirmation.md and notes/flux_history.md for predictions, development screens, controls and decision criteria.]

#pagebreak()
#panel[Information in independent tests][Calibrating a decision with other devices]

A simulator produces two readings at 0.40 in separate trials from rest. One measures the common response, the other the difference. Choose an input for 0.30 and again for 0.80. The differential sign gives the early choice up to noise. Half the devices reverse later. In matched examples either order can give exactly the same differential reading. A Transformer trained to predict early ratios made 21.80% late errors with new delays. With changed response rates that rose to 34.16%.

== A limit with an unknown gain

Now let an unknown gain multiply the common reading, including its noise. Even knowing the parameters, wiring and noise leaves a choice between two common levels. For equal signs and log-uniform gain from 1/16 to 16, their log magnitudes are uniforms on two intervals of equal length. Half their fractional overlap is the optimal error given this extra information. Averaging gives a lower bound for any rule using the target alone under that prior. It also bounds the worst case over gains.

#graph("peer_cost", "With 63 or 127 additional devices all upper limits were below 23 percent. The single-device lower bounds were above 26 percent.")
#caption[Each trial uses fresh independent peers. We average four matched targets within a trial. Error bars and upper limits use a common 99% confidence statement over all settings. See notes/peer_scale.md.]

== An extra measurement budget

Use the sign of the difference at the early deadline. Reverse the choice later if the common reading divided by the absolute difference is above the median of that ratio on the other devices. The multiplier cancels as long as every device in the batch shares it. None of the devices contributes any outcomes. The rule uses knowledge of the response family. This experiment isolates the value of additional information.

With 127 references the smallest gap after uncertainty was *4.11 percentage points* on the new delays. Each reference costs two extra measurements. All devices came from one population with balanced orders in expectation. Changing the reference population to 25% or 75% reversals broke the result. The evidence concerns a synthetic decision and a specified instrument model.

#pagebreak()
#panel[One calibration, two decision rules][Ranking the same model’s early predictions]

We returned to 512 frozen networks trained on early responses. Can their learned outputs support this reversal test? Each device supplies the common and differential reading at 0.40. Its 127 reference devices share the population and the unknown gain. Match each channel’s median absolute reading on the references to its training median. This removes the common multiplier. Apply the same transformation to targets and references. Every network processes one device at a time.

== Two uses of the reference devices

One rule extends the predicted trend of the ratio of differential to common response from 0.30 and 0.40 to 0.80. Another takes the sign of the predicted difference at 0.30, multiplies it by the predicted ratio at 0.40 and ranks this score against the references. A score below the median signals a reversal. We supplied both rules. Neither received any late observations.

#graph("peer_models", "Ranking avoided 8.52 mistakes per hundred when both rates and delays changed. The mean errors using ordinary attention and the measured ratio were also below 21 percent.")
#caption[Each of 32 training draws receives 256 fresh reference groups per population. Each group serves 32 matched target quartets. Pairing by training draw keeps these shared measurements together.]

== The choice of output mattered

With new rates and new delays, ranking reduced mean late error from 29.02% to 20.49% for the same liquid Transformer. It won on 32 of 32 draws. Ranking the predicted level in place of the ratio gave 50.94% errors. In each population, the chance of at least one wrong decision averaged below 28% on both switching and stable devices when ranking the ratio.

For success, we required improvements of at least two points with statistical support against all four thresholds. Late error had to beat 25%, the limit for adding separate scores for the two channels. Early error and the risk of either error on each type of device had to beat 50%.

Seven architectures with signed training targets passed every population, including an MLP. Models trained on magnitudes with the measured sign restored all missed at least one population. On new rates, directly comparing the observations beat the liquid Transformer by 2.35 points. This capability depends on the reference population and comparison rule. It offers no evidence that recurrence is essential. See notes/cohorts.md and the 5,635 paired tests in cohort_contrasts.csv.

#pagebreak()
#panel[Information in short commands  /  A sharp bound][Four commands reveal how a sensor is wired]

When a command stays at one, an average of sensor readings eventually reaches one. Half the difference between two averages reaches zero. Can we tell which instrument we have from a short experiment before forecasting its long response?

Each sensor follows one exponential filter or two in series. Its first rate lies between 0.4 and 6 and can depend on a binary mode. The second rate lies between 1 and 3.6. Mixture weights are fixed, nonnegative and sum to one in each average. Start at rest. Each command lasts at most 0.325 with magnitude at most one. Take one reading at each endpoint with absolute error at most 0.005.

#graph("gain_probe", "Under three commands two systems can give identical noisy readings. Four specified commands make the terminal reading of every average larger than that of every half difference, even with noise.")
#caption[The two instruments on the left can share the first three readings. The four commands on the right separate the whole family. This calculation assumes bounded errors. The earlier calibration experiments use Gaussian noise.]

== How many readings matter?

*With three commands*, we construct two mixtures for which the response of an average and of a half difference stays within 0.007654 at every allowed endpoint. Both can report the midpoint. Even an experimenter who chooses the next command, duration and mode in response to the readings can see exactly the same history.

*With four*, hold the mode fixed and use 1, 1, −0.69 and 0.365 for 0.325 each. Every average ends between 0.10 and 0.26 before noise. A half difference reaches at most 0.08. Use only the last reading, with threshold 0.09.

#note[Now restart at rest and hold 1 for 20 time units. With three probes, every forecast risks an absolute error above *0.4996*. After four, predicting the limiting level has worst error below *0.00056* on the noiseless target.]

#caption[See notes/gain_probe.md for the two mixtures, the continuous range proof, prior work in active diagnosis and the integer verification. The limit alone gives no guarantee for intermediate durations.]

#pagebreak()
#panel[Information in short commands  /  Calibration][Where a nonlinear decision is necessary]

Predict the level at time 2.4 after a fresh unit step from rest in a known mode. The slowest devices are still changing. The command constraints and bounded reading errors are the same as before. We ask for worst-case absolute error below 0.05, over all allowed devices and measurement errors.

== Four short holds are necessary and sufficient

With three holds, two devices can give the same noisy readings and disagree by more than 0.23706 at 2.4. Even *given positive wiring*, a second pair forces error above 0.05168. Both results allow the experimenter to act on earlier readings. A further pair forces error above 0.03013 with four holds.

Use the four commands on the preceding page in the query mode. Let $s$ be one if the last reading exceeds 0.09, and zero otherwise. Predict
$ 0.22782 s + 0.64250 y_2 + 0.40846 y_3 + 1.45541 y_4. $
At 37,092 rate combinations, the largest noiseless error is below 0.034474. A curvature bound covers rates in between. Adding the worst effects of measurement error gives at most *0.047952* over the entire family, including arbitrary half differences.

== Why an encoder alone cannot get there

Consider any four commands chosen in advance. Let $p,q$ be noiseless reading vectors from two particular averages, with $v=(q-p)/2$ from their half difference. We choose rates and mixture weights so that each entry of $p-0.31 q-0.69 v$ has magnitude below 0.00994 for every such program. Half this vector, called $e$, fits inside the allowed measurement errors.

All three instruments can therefore supply readings satisfying the following identity.
$ p-e = 0.31 (q+e) + 0.69 (v+e). $
An affine function of the readings preserves the identity. Their future targets violate it by more than 0.11718. If the largest error is $r$, the discrepancy cannot exceed $r+0.31r+0.69r=2r$. At least one of the forecasts must miss by more than 0.05859.

#note[In our ridge models the Transformer sees only the commands. It can make the coefficients arbitrarily complicated functions of the experiment. The forecast still multiplies those coefficients by the readings. The lower bound of *0.05859* holds regardless of model size or training time.]

== What happened with actual trained weights?

We shortened calibration from twelve readings to four and checked the resulting predictors for both modes. All 1,280 original fits missed the criterion. Even the best worst-case error exceeded 0.3334 with one update and 0.1340 with eight. A bank of 180 filters with a gain adjustment and noise penalty missed more narrowly with error above 0.05479.

These figures concern the hardest allowed instrument, a different question from average performance on the training population. The lower bound constrains how a forecast uses its readings. It leaves open models that feed the readings into attention or choose a new command after each measurement.

#caption[Bounds apply to the specified simulated family. Empirical readouts were rounded to five decimal places. See notes/transient_bound.md, notes/affine_obstruction.md and notes/four_forecasts.md for the mixtures, integer proofs and fixed evaluation protocol.]

#pagebreak()
#panel[Information in short commands  /  Extrapolation][Learning the entire response from short traces]

Can we learn both the experiment and the forecast without any long training trajectories? Take three clean unit-step readings from each of 150 individual reference sensors. The last reading comes at 0.975. The learner knows that each reference has one or two stages and settles at one. It receives neither rates nor a label for the number of stages.

#graph("probe_curve", "Clean measurements stop at 0.975. The fitted prediction on a new device meets the 0.05 error requirement throughout the interval from zero to 2.4.")
#caption[The new instrument can combine any allowed sensors, including rates between those used in training. Tightening the time grid near the end reduces the cost of bounding every time between knots.]

== What the learner does

The distance $g$ from the limiting level satisfies $g_(k+2)=a g_(k+1)-b g_k$. Its value starts at one. The next three values give two equations for $a$ and $b$. A single exponential needs only one ratio. We use these recurrences to continue the reference traces.

Choose four commands to separate averages from half differences. At 65 times, minimize the largest forecast error on the continued references plus the worst effect of measurement noise. Interpolate linearly between those times.

On a new device apply 1, 1, −0.694 and 0.365 for 0.325 each. Use the last reading to classify the wiring with a threshold of 0.08790. A separate integer check certifies the rounded coefficients with measurement errors of up to 0.005.

#note[After a restart, worst-case absolute error stays below *0.048725* for every time through 2.4. Superposition extends this guarantee to any number of holds in the same mode if the sum of absolute command changes, including the initial jump, is at most one.]

#caption[This benchmark uses a physical model and clean references. The certificate covers the fitted rule, without assuming that the fitting procedure tolerates noisy references. See notes/probe_curve.md for the recurrence, prior work on Prony’s method and tests on signed paths.]

#pagebreak()
#panel[Information in switching  /  A sharp count][When does a return to the first mode matter?]

Let a sensor average any number of filters. The first stage approaches the command at one of two speeds, selected by the operating mode. The second stage approaches the first at a fixed speed. All rates and mixture weights are unknown. Which mode patterns teach the others?

Give a unit step from rest. Write $R(101)$ for the final reading after three equally long intervals in modes 1, 0 and 1. The following identity holds for all such sensors.

$ R(101) = R(011) + R(100) - R(010). $

The reason is that switching two consecutive intervals leaves the first stage unchanged at the end of the pair. The difference in second stages depends on the state entering the pair. But once created, the difference decays at a rate independent of subsequent modes. The effect of a swap can therefore be measured with a particularly simple suffix.

== Exact reconstruction at a fixed horizon

On a grid with fixed spacing, train on every word with one contiguous run of ones, including words that start or end with that run. Include the all-zero word too. Record every prefix. The response to an arbitrary command sequence follows by superposing steps on suffixes.

#note[At 32 intervals, *529 noiseless traces* suffice for every one of the $2^32$ binary mode sequences. No smaller set of such traces suffices in the worst case. If the last rate also changes with the mode, the minimum is *5,489*.]

For a chain with $r$ stages let $s=2r$ if each rate can vary independently by mode, or $s=2r-1$ if only the last is shared. At horizon $n$ the count is $sum_(j=0)^(s-1) binom(n,j)$. Even if arbitrary durations are available, at least one calibration pattern must have $s-1$ mode changes in the worst case. All patterns with at most that many changes suffice.

== Computing one answer

For a 32-step sequence with 16 intervals in each mode, use a table of readings $q_(i,j)=R(0^i 1^j 0^(32-i-j))$ with $0<=i,j<=16$. Initialize the prediction with $q_(16,16)$. Let $i$ and $j$ count zeros and ones already processed. Each additional zero adds
$ q_(i,j)-q_(i+1,j). $
Each additional one adds zero. Then increment the corresponding count. This adds back the change caused by sorting each prefix into zeros followed by ones. To maximize the final reading, store the best sum reaching each pair of counts. The table has just *289 entries*.

== What sets the count

The homogeneous transitions on deficits are lower triangular. Expand the vanishing product of $r$ commutators to express a word in terms of simpler ones. For a shared last rate, one fewer commutator followed by the difference of the final two mode actions suffices. Counting the remaining patterns gives the upper bound. We prove independence of their measured responses by collecting exponentials according to the time spent in each spectral coordinate.

#caption[The commutator identity and unrestricted triangular count have algebraic precedents. See notes/return_basis.md for references, the lower bound with adaptive measurements, and simulations including repeated rates. Exact reconstruction can be sensitive to noise. The next example instead bounds the effect of measurement errors on a decision.]

#pagebreak()
#panel[Information in switching  /  A noisy decision][One return changes the choice]

Two instruments exchange the mode labels of their eight filters. Their readings coincide for every test with at most one mode change. We know both instruments, but the one we must control is an unknown mixture of them. The goal is to maximize its final reading after a unit step, spending 16 intervals in each mode. Each interval lasts 0.05. There are *601,080,390* possible schedules.

#graph("return_orders","The response gap starts at the second switch. A single test with two switches reduces minimax expected regret from 7.100 to 3.996 thousandths.")
#caption[Loss is the gap from the best schedule if we knew the mixture. The expectation is over a randomized choice of schedule, with the worst mixture and worst allowed errors.]

== A limit and an experiment that reaches it

From rest we can try three commands with magnitude at most one and duration at most 0.325. We observe each endpoint with error at most 0.005. Then reset and select the entire schedule.

Use modes 010 at full duration and level one. The last readings of the two reference instruments differ by 0.015912. No adaptive choice of three commands can make that gap larger. Two mixtures with weights about 0.186 and 0.814 can always give identical noisy reports. The average loss across these two sets a lower bound.

For the upper bound, convert the reading to an interval of possible weights. Near an even mix, vary the probability of choosing between two complementary schedules. Elsewhere a table with five rows per side suffices. A dynamic program on the counts of zeros and ones checks each decision against every schedule.

#note[One test with a return reduces the best worst-case expected loss by *43.7%* compared with any number of one-switch tests. This is an exact benchmark on a constructed sensor family. A learned controller would have to demonstrate its own guarantee.]

#caption[See notes/return_orders.md for the lower bound, policy and integer verification. The rounded implementation has worst expected loss below 0.003996.]

#pagebreak()
#panel[Liquid dynamics  /  Memory][How many clocks does it take to keep a peak?]

A level starts at zero. A signed command $x in [-1,1]$ projects the level onto $[x,x+1]$. A positive command raises the level if it exceeds the current setting. Each negative command can lower the setting. Zero holds it indefinitely. How much state does an independent bank of clocks need to recover that setting at the end?

== A sharp uniform bound

Let each of $d$ states lie in $[0,1]$ and each update be $z_i^+ = (1-p_i) z_i + p_i v_i$, where $p_i,v_i in [0,1]$ can be arbitrary functions of the input and a fixed local window. A gate can close completely. Allow any fixed continuous decoder of the states and recent inputs. Even so, the best worst-case absolute error over all finite sequences is
$ 1 slash (2(d+1)). $

*Why.* Test the $d+2$ levels $j slash (d+1)$. For each peak, present the corresponding level and every lower level in descending order. Prepend enough zeros to initialize the window and equalize lengths. Follow every event with enough zeros to clear the local window. Repeat each event many times. In the limit each coordinate either keeps its old value or is overwritten. A higher peak can change the final answer only if some coordinate writes for the first time at that level. Otherwise the common lower levels erase its effect. There are only $d$ first writes for $d+1$ adjacent pairs. At least one pair converges to the same prediction.

*Attainment.* Use one binary state at each interior threshold $i slash (d+1)$. Set it to one when the interval lies above the threshold, zero when below and otherwise keep its value. The count of ones identifies the level to within one bin. Return its midpoint. This works even with arbitrary reversals.

== A single clock with feedback

For a command held constant, let the stored state $h$ change at a rate that reads its distance from a target $c$. Write $[q]_+$ for the positive part.
$ dot(h) = [a abs(c-h)+b]_+ (c-h). $
Choose $c=x+1/2$, $a=1$, $b=-1/2$. Inside the commanded interval the state freezes. Outside, distance $u$ to its nearest edge satisfies $dot(u)=-u(1/2+u)$. Its solution is
$ u(t) = u(0) e^(-t/2) slash (1+2u(0)(1-e^(-t/2))). $
For every sequence with minimum duration $T$, the absolute error is at most $e^(-T/2)$. When the incoming state and truth both need to move towards the same edge the formula bounds the new gap. Otherwise their separation cannot grow. This argument holds after any number of reversals.

#note[*A finite version.* On 991 events, eight independent current-input clocks incur at least 0.05555 error if each final state can shift once by 1/64. The liquid construction stays below 0.01597 at duration 16. Instant clipping also solves the ideal task.]

#caption[Proof, readout assumptions and finite construction in notes/peak_bound.md. These are chosen weights. The lower bound excludes coupled recurrence, absolute position and unrestricted attention.]

#pagebreak()
#panel[Liquid dynamics  /  Transient motion][Does the rate need to change during a hold?]

The peak task alone cannot tell us. Instant clipping can preserve the correct level as long as we like. A model that also has to predict #emph[partial] movements faces a different test. Give a competitor every true position, allow it to choose any rate and asymptote, and ask how well it can fit those readings. This removes optimization and estimation error.

== A comparison with an optimal fixed response

For a scalar rate that changes with position, take the preceding equation with $b<0$. Normalize by the initial distance to the stopping point. At equally spaced observations the fraction of this distance traversed is
$ y_k = 1 - z^k slash (1+Q (1-z^k)), quad 0 < z < 1, quad Q > 0, $
where $z$ sets the time scale and $Q$ is the initial distance divided by the stopping radius. Expanding the denominator gives infinitely many positive exponential components.

Take $2d+2$ equally spaced readings starting at zero. Allow the competitor an intercept and $d$ exponential terms. We can even allow an arbitrary affine update on $d$ states, repeated with the same coefficients each step, and an affine readout. Form the matrix $H_(i j)=y_(i+j+1)-y_(i+j)$ for $0 <= i,j <= d$ and the vector $v_i=(-1)^i$. The smallest possible maximum absolute position error is exactly
$ E_d = 1 slash (2 v^top H^(-1) v). $

*Reason.* The matrix of the competitor’s increments has rank at most $d$. The liquid increments are moments of a positive measure on $(0,1)$. Their matrix is positive definite and its inverse alternates signs. The entrywise distance to singularity is $2E_d$. An error of size $E_d$ on successive positions can change an increment by at most $2E_d$. The bound is tight. A quadrature rule with one extra node at $-1$ gives alternating endpoint errors when that node is removed, leaving $d$ stable exponential terms.

#let floors = csv("../results/sweeps/rate_floor.csv", row-type: dictionary)
#tab((1fr, 1fr, 1fr),
  table.header([*Fixed states*],[*Positions tested*],[*Best worst error*]),
  ..(1, 2, 3).map(d => {
    let r = floors.find(u => u.channels == str(d) and u.curvature == "15" and u.ratio == "3/4")
    (str(d), r.points, dec(r.error, 7))
  }).flatten()
)
#caption[One changing rate generates the target at $Q=15$, $z=3/4$. Even though the rank separation holds for any fixed dimension, the numerical error falls rapidly. The tests use different numbers of readings.]

*When to observe.* For $Q=15$ and $z=15/16$, the optimal single fixed rate misses by 0.00779 with four observations at times 0, 1, 2 and 3. Move the last two observations to 4 and 64 and the error rises to 0.04969. The horizon grows while the number of readings stays fixed.

#note[These comparisons constrain the readout and the dynamics during a command. A nonlinear decoder of one clock can produce the entire example. A test of the trained mechanism needs to exclude that shortcut or measure it separately.]

#caption[See notes/rate_floor.md for the rational checks, the four-point optimum on irregular grids, Hartman and Hladík’s regularity radius formula and related work on approximation by exponentials.]

#pagebreak()
#panel[Liquid dynamics  /  A trained reversal][What should stay still after a reversal?]

An actuator can stop at several positions under the same command. We trained a Transformer on holds lasting 0.1 to 0.25 seconds. Two histories reached the same final setting from opposite sides. The score combines both terminal readings after a short hold with the same two readings after *128 seconds*. A good model has to predict partial motion and preserve the distinction once motion stops.

We replaced both feedforward layers by the state-dependent rate on the preceding pages. Each channel learns a center, slope and offset from the current token. The offset can create a region where the rate vanishes. The residual path and an output gate retain access to attention.

#graph("stick_motion", "On simulated drag, fixing the rate of a trained liquid Transformer increases error from .0335 to .0824. Reevaluating the rate 2,048 times in a different model recovers the original score.")

== Which state carries the difference?

Swapping the two blocks’ recurrent states just before the final hold reproduced the other history’s long prediction exactly in float32 on all 60 tested model–device combinations. On simulated drag the mean gap was 0.429. Swapping only the first block left 0.283 to the opposite reading. Swapping only the second left 0.152. Removing the stopping region raised the score to 0.158.

A separately trained version with four internal rate updates took 22.4 seconds to fit, close to 21.8 for the exact solution. It scored 0.0746. Subdividing the last hold gave 0.0328. With the same subdivision a timed GRU scored 0.139. This supports resolving the rate as the state changes.

== How far does the result travel?

On all four drag devices the exact update outperformed separately trained alternatives with a rate that was frozen, strictly positive or independent of the state. It beat three information limits together on three of four. It passed on none of the four devices with simple exponential settling. There, motion toward the nearest edge of a learned interval worked better.

#note[A 128-parameter bank using the same liquid rule and no attention scored 0.0213. On a control with slow drift, allowing the state to stop hurt. This is a lead about the rate law.]

#caption[Development experiment. Four devices on each of five simulated laws, 37 models and 740 fits. See notes/stick_pilot.md and notes/stick_intervene.md. All scores are terminal RMSE.]

#pagebreak()
#panel[Liquid dynamics  /  Representation][Can parallel clocks replace one changing rate?]

Consider four positions $a,b,c,d$ in increasing order at times $0,1,i,j$, where $1<i<j$. Negate decreasing responses. Allow the predictor to know all four true values and choose an intercept and as many decay rates as it wants. Each channel must contribute in the direction of motion.
$ f(t) = A - sum_k B_k exp(-lambda_k t), quad B_k >= 0, quad lambda_k > 0. $

== Three increments determine the answer

Let $u=b-a$, $v=c-b$ and $w=d-c$. Suppose $0 < (v+w)/(u+v) < (j-1)/i$. Take the unique solution $0<z<1$ to
$ (z-z^j)/(1-z^i) = (v+w)/(u+v). $
Define the signed errors
$ E = 1/2 ((u+v)(1-z)/(1-z^i) - u), quad R = 1/2 ((i-1)(v+w)/(j-1)-v). $

*One rate* has minimum maximum error $abs(E)$. With *any number of positive contributions* the infimum is $max(0,E,R)$. Thus whenever $E>0$, one rate already does as well as the entire family. At times 0, 1, 4 and 64, perturb $1-(7/8)^t$ by alternating errors $+0.005,-0.005,+0.005,-0.005$. Every positive bank misses by at least 0.005. Reverse the four signs and two channels can fit arbitrarily closely, while the single-rate error stays the same.

== Why the sign matters

For a single rate, dividing each increment by the first gives $(1,U,W)$ with
$ U=(z-z^i)/(1-z), quad W=(z^i-z^j)/(1-z). $
As $z$ increases, $W$ is a strictly convex function of $U$. A positive bank averages points on this curve. If $E>0$ the tangent at the equalizing rate separates the data from the whole convex region. Its normalized violation is exactly $E$. If $E<=0$ the only remaining obstruction is the upper chord, with normalized violation $R$. The line joining the origin to a suitable point of the curve gives a two-channel construction for any feasible ratios, allowing limits.

#note[The restriction concerns signs and the readout during a hold. A model can subtract channels, reevaluate a state-dependent rate or use a nonlinear decoder to escape the comparison.]

#caption[Full argument for all monotone quartets, 108 independent numerical checks and related work in notes/rate_cone.md. These are representation limits, independent of training.]

#pagebreak()
#panel[Interpretation and sources][What the evidence can support]

== Distinguishing related claims

The published abstract of Paul, Jeevanayagam and Mathew describes replacing feedforward layers in an autoregressive language model with CfC. This placement already has precedent. We study the conditions under which including time in a recurrent sublayer changes performance at unfamiliar durations. The strict test pairs conditions on a shared physical system and includes an explicit clock in ordinary gated recurrence. We have no evidence here about language modeling.

The family of liquid time-constant networks motivates letting the previous state affect the dynamics. The main delayed-sensor study holds the learned rate fixed within each step. The mechanical reversal study lets that rate change throughout a hold. Hasani and colleagues’ CfC is a separate baseline. Linear recurrent units and selective state space models can carry information over many steps without nonlinear state feedback. The affine and two-stage controls cover part of this range.

== Limits

All comparisons concern small models, specific training budgets and the tested distribution shifts. New seeds on an old task validate repeatability. New response laws and held-out instruments answer different questions. Paired intervals describe variation over the stated experimental unit. Neither additional examples per fit nor repeated measurements from a single instrument give independent training draws. A failed comparison can reflect an accuracy threshold, low power, small effects or inconsistent signs. The full tables identify each failure.

A longer duration per command changes how long the full sequence lasts. Splitting a command changes the input sequence and the number of evaluations. Making an internal state visible also changes supervision. The matched histories test what the models use at the point of correction. A one-step success does not certify stability of a controller or safety under repeated operation.

== Selected sources

#let source(url, name, topic) = block(above: 4pt,below: 4pt)[
  #set text(size: 10.8pt)
  #link(url)[#name] #h(4pt) #topic
]
#source("https://arxiv.org/abs/1706.03762")[Vaswani et al. (2017)][Attention Is All You Need.]
#source("https://aclanthology.org/D14-1179/")[Cho et al. (2014)][Gated recurrent unit in an encoder–decoder.]
#source("https://arxiv.org/abs/2002.05202")[Shazeer (2020)][Gated feedforward variants for Transformers.]
#source("https://arxiv.org/abs/2108.12409")[Press, Smith and Lewis (2022)][Attention with linear biases.]
#source("https://arxiv.org/abs/2006.04439")[Hasani et al. (2021)][Liquid time-constant networks.]
#source("https://doi.org/10.1038/s42256-022-00556-7")[Hasani et al. (2022)][Closed-form continuous-time neural networks.]
#source("https://proceedings.mlr.press/v202/orvieto23a.html")[Orvieto et al. (2023)][Linear recurrent units for long sequences.]
#source("https://arxiv.org/abs/2312.00752")[Gu and Dao (2024)][Mamba and selective state spaces.]
#source("https://doi.org/10.1177/18758967261494074")[Paul, Jeevanayagam and Mathew (2026)][CfC feedforward replacement. Abstract only.]

#v(1fr)
#caption[See notes/literature.md for the evidence available for each source. Results, task definitions and commands are indexed in notes/sweeps.md. The compact CSV files and dated protocols preserve the full panels. Training and verification costs are in results/telemetry/.]
