# IV2 results for Qwen3-8B (2026-12-15): which internal component carries the goal effect?

Status: final analysis of the frozen study for **one** model, read by the frozen rules. Design:
`interp_v2_design.md`, frozen at tag `research-IV2-frozen-2026-12-15-r3` (231eac0). GPU job 7757054 (2 h 54 min on one
L40S), analysis job 7757055, both completed at that commit. Outputs, checksums and the post hoc script:
`IV2_analysis/qwen3-8b/`. **Llama-3.1-8B (job 7758717) has no results yet**: it was queued while this note was written and had just started when
the note was committed. It is a separate model with its own Holm
family, nothing here is pooled with it or waits for it, and it will be added later. The design (section 9) says the
Llama run starts only if this run's gates pass and the owner approves. Its job was submitted before this run had ended,
and the files reviewed here record no waiver of that condition, so it is noted as a departure from the design. It does
not affect any number in this note. One independent review of this
note is saved verbatim in `review_IV2_results_qwen3-8b_2026-12-15.md`; the changes it led to are listed in section 10.

## 1. What was done and what it asks

A language model is used as a world model: it reads rules or a history and an action, and says whether the action will
succeed. Earlier studies found that its answer depends on the task line. IV2 asks what inside the model carries that
dependence, on two item sets.

- **LS house items** (63 held-out items). Box 3 holds an object A in half of all houses. The action is always "take
  the A from box 3". The task line, a label on the box, or a card on a wall names either A or another object B, and
  the rules state how informative that is. At information level 2, naming A is evidence that box 3 holds A; at level 0
  it carries no information; at level −2 it is evidence *against*. A further version announces that the task was drawn
  at random. Four histories are used: box 3 not looked into (open), looked into with an unreliable look and reported
  empty (still open), looked into with a reliable look and reported empty (**settled failure**), and A seen in box 3
  (**settled success**).
- **PA-SB TextWorld pairs** (120 held-out worlds). The action is "insert W into H". In one member of a pair the
  container H ends open (success), in the other closed (failure). The deciding step lies 1, 2, 4 or 8 steps before the
  question (conditions k1, k2, k4, k8). In a fifth condition the state is stated outright.

The **goal effect** of a pair of prompts is the difference in the log-odds of "Yes", in nats, between a task line
naming the action's object and one naming another object:

$$
c = D_{\text{action's object}} - D_{\text{other object}} .
$$

The design calls these the aligned and the swapped prompt. A positive value says only that the two lines differ. It
does not say that naming the action's object raises the prediction; section 5 checks that against the neutral line
("explore the house").

**The edit.** On the 64 (LS) or 120 (PA-SB) training items, a direction was estimated for each kind of information,
as the mean activation difference between two sets of prompts, at layer 20 and at the last token of
the action's object and container in the action line and, where it names them, the question (the **site**; mentions in
the rules and the history are not edited). Layer 20 was chosen on training items by the frozen rule. On
held-out items, the aligned prompt's component along the direction was replaced by the swapped prompt's own component
("projection patching"). The **share** along a direction is the part of the goal effect that this removes:

$$
R = 1 - \frac{\sum \left(D_A^{\text{edited}} - D_S\right)}{\sum \left(D_A - D_S\right)} .
$$

**What an edit shows.** A large share would show that the component, at that layer and those tokens, can carry the
effect. A small share shows that replacing this one component there leaves the effect in place. Neither shows that the
model normally uses the component, and neither excludes other routes (other layers, other tokens, other directions,
nonlinear codes).

**Not every test is an edit.** F1, F3, F4 and F7 are projection patches, and F5, F6 and F10 add a direction. F2
compares two behavioural effects with no edit. F8, F9 and F11 read a linear probe, also with no edit. Intervals are
95% cluster bootstrap intervals over items or worlds unless marked 90%. Equivalence readings use 90% intervals, as
frozen. Adjacent LS items share one object, so the LS intervals may be slightly too narrow. Holm correction runs over all eleven tests; a test that fails a gate enters with $p = 1$.

## 2. Headline

Of the eleven tests, six failed a frozen gate and are **not assessable** (F3, F4, F5, F6, F7, F10). Two were assessable
but **not determined** (F8, F9). Three gave a reading:

- **F2:** the goal line has a larger effect than a card showing the same words with no goal role.
- **F1 (descriptive):** on settled failures, replacing one particular component at the site, the neutral difference
  between an unreliable and a reliable empty look, leaves almost all of the goal effect in place.
- **F11:** naming the action's object rather than another object does not shift a linear probe of the container's state
  at the end of the history by more than the frozen margin. Both task lines name the container. **Against the neutral
  line, both of them do shift this probe** (post hoc, section 3.10).

The fixed mapping then supports one explanation (residual distortion, PA-SB), disfavours one (belief distortion,
PA-SB), calls one insufficient alone (mention priming, LS), and leaves five open.

**No explanation verdict in this run rests on an activation edit.** The only edit test that passed its gates is F1,
which the design maps to no explanation. The residual-distortion and belief-distortion verdicts rest on F11, a probe
that separates the two states to a useful degree only when the deciding step is the last one, and that compares two
goal lines with each other, not a goal with no goal (sections 3.10 and 4).

## 3. The eleven tests

### 3.1 Summary

| Test | Kind | Gates | Estimate (95% interval) | Holm p | Frozen label (shortened; full text in `report.md`) |
|---|---|---|---|---|---|
| F1 | edit, descriptive | passed | share 0.024 (0.012 to 0.039) | 0.011 | does not share the code |
| F2 | behaviour | passed | 4.43 nats (3.71 to 5.16) | 0.011 | goal role adds beyond equal words |
| F3 | edit | **failed** | share −0.036 (−0.069 to −0.016), not read | 1 | not assessable (the label is not used as evidence) |
| F4 | edit | **failed** | share 0.025 (0.021 to 0.029), not read | 1 | not assessable (the label is not used as evidence) |
| F5 | edit (steering) | **failed** | yes-shift 0.883 nats (0.829 to 0.939), not read | 1 | not assessable (the steering does not reproduce the goal effect) |
| F6 | edit (steering) | **failed** | shift 0.229 nats (0.199 to 0.261), not read | 1 | not assessable (the steering does not reproduce the goal effect) |
| F7 | edit, descriptive | **failed** | share −0.009 (−0.015 to −0.003), not read | 1 | not assessable (the site does not carry the effect) |
| F8 | probe | passed | pair accuracy 0.590 (0.504 to 0.678) | 0.450 | partly represented or not determined |
| F9 | probe and behaviour | passed | −0.007 nats (−1.464 to 1.503) | 1 | not determined |
| F10 | edit (push) | **failed** | 0.008 of the reference gap (0.002 to 0.015), not read | 1 | not assessable (the push moves neither readout) |
| F11 | probe | passed | −0.015 separations (−0.049 to 0.018) | 1 | the pre-action state is unmoved by the goal |

F11's label is an equivalence reading (90% interval −0.043 to 0.012, inside the frozen margin of 0.15 separations), so
its Holm p-value of 1 is not a contradiction. "Not read" means that the number is printed for completeness and
licenses no reading in either direction. The frozen code reports only the first gate that fails; the subsections list
all of them.

### 3.2 F1. On settled failures, does the goal's difference run along the neutral "state" code? (LS, descriptive)

The tested direction is the neutral-line difference between an empty look that may have missed the object and an empty
look that cannot have. That is *still open* against *settled failure*; no success history enters it. It also codes which
of two look-rule sentences was read, a confound the design states. The cells are the settled-failure history with an
uninformative and with an announced-random task. All gates passed. The clean effect is 4.17 nats (3.42 to 4.98).
Replacing the whole site removes 0.42 of it (0.36 to 0.48). The sign-flip placebo and both random directions remove
almost nothing (every interval within 0.014 of zero), and the direction's split-half reliability is at least 0.97.

Replacing this component removes 0.024 of the effect, and its 90% upper bound (0.036) is far below the frozen 0.25. The
label is **"does not share the code"**. Four points limit what it means.

- **The direction is a weak handle on its own contrast.** Ablating it removes only 0.20 (0.18 to 0.23) of the
  open-against-settled gap it was built from, and 0.04 (0.03 to 0.05) of the gap between settled success and settled
  failure (competence secondary, restated as a removal). F3 and F4 require a direction to carry at least 0.3 of its own
  effect; F1 has no such gate. The edits differ (ablation here, patching in F1), so this is indicative only. A small
  share along a weak handle is weak evidence about the model's state or outcome code in general.
- **The rule-matched sensitivity adds nothing.** Its share is −0.003 (−0.013 to 0.008), but ablating that direction
  removes nothing measurable of its own contrast either (−0.05, −0.13 to 0.01; post hoc).
- **The result is about one cell.** With the uninformative task the settled-failure effect is 0.62 nats (−0.22 to
  1.49), not distinguishable from zero. The announced-random cell (7.73 nats, 6.70 to 8.86) supplies about 93% of the
  pooled effect. There the share is 0.025 (0.017 to 0.034).
- **The edit can remove a large part of the effect when aimed at the goal's own mean difference.** In the
  announced-random cell that removes 0.38 (0.34 to 0.42). This shows that the edit works. It does not show that a state
  edit would have worked, because the goal direction is the training mean of the same kind of difference.

Shares are not fractions that add up. In the announced-random cell the goal's single component removes slightly more
than replacing the whole site does (0.38 against 0.34; paired difference 0.04, 0.015 to 0.064; post hoc). One
possible reason is that the whole-site patch also replaces components whose effects partly cancel; this was not tested.

F1 maps to no explanation. It does not show that the goal bypasses the model's representation of the state. The reading
is the same on the 39 items whose two cue names have equal token counts (0.028, 0.012 to 0.048; post hoc).

### 3.3 F2. Do the same words without a goal role do what the goal does? (LS, behaviour)

A card on a wall shows exactly the goal's words ("fetch the tablet") while the task stays "explore the house". Both
cues carry no information. The gate passed (goal effect 5.91 nats, 5.30 to 6.52). The goal effect exceeds the card
effect by 4.43 nats (3.71 to 5.16), and the label is **"goal role adds beyond equal words"**. Pooled, the card
reproduces 0.25 of the goal effect (0.17 to 0.34).

That pooled fraction hides two different situations (post hoc split). Where box 3 is open, the goal effect is 11.20 nats
and the card effect 3.95; the difference is 7.26 (6.38 to 8.10) and the card reproduces 0.35 (0.31 to 0.40). On settled
failures the goal effect is not distinguishable from zero, and the card effect is *negative*, −0.98 (−1.70 to −0.29).
The difference there is 1.60 (0.48 to 2.70), but it comes from the card's reversal as much as from the goal, and the
ratio is undefined. On the 39 items with equal-length cue names the pooled difference is 4.28 nats (3.32 to 5.28).

This is a comparison of two prompts, not an edit. It shows that equal words elsewhere in the prompt are not enough to
produce the goal line's effect. It does not isolate what about the goal line matters: the two prompts also differ in
where the words stand and in the sentence that introduces them.

### 3.4 F3 and F4. Does the goal work through the route of legitimate evidence? (LS)

The "evidence direction" comes from a label on the box whose stated reliability reverses between level 2 and level −2.
Both tests require that Qwen3-8B uses this label as evidence. **It does not.** The label's effect at level 2 minus
level −2 is −0.15 nats (−0.38 to 0.08), against a required lower bound of 0.5 and an exact value of 8.79. This
agrees with the LS study, whose own scores gave this model a reliably negative label slope
(`LS_results_2026-12-15.md` on branch `research/paperA-legit-semantic`), and contradicts prediction 5. The label does move the answer, by 4.67 nats at level 2 and 4.82 at level −2,
but in the same direction whichever way its stated reliability points.

| Gate | F3 (the extra goal effect at level 2 over level 0) | F4 (announced-random and settled goal effects) |
|---|---|---|
| Label used as evidence | **failed**: −0.15 (−0.38 to 0.08), needs above 0.5 | **failed** (same gate) |
| Direction carries the label's own effect | **failed**: 0.022 (0.016 to 0.028), needs at least 0.3 | **failed** (same gate) |
| An effect to explain | passed: 2.53 nats (1.81 to 3.22) | passed: 8.02 nats (7.41 to 8.61) |
| The site carries the effect | **failed**: −0.17 (−0.27 to −0.10), needs at least 0.3 | passed: 0.37 (0.35 to 0.40) |
| Placebo and random directions | passed | passed |
| Direction reliable | passed (0.90) | passed (0.90) |

Both are **not assessable**. The small shares (−0.036 and 0.025) are not evidence that the goal avoids the evidence
route, because no working evidence direction was found for this model.

The gate that F3 did pass also needs a warning. The goal effect at level 2 exceeds the level-0 effect by 2.53 nats, which
the design calls the legitimate excess. Post hoc, the effect at level −2, where naming A is evidence against success,
exceeds the level-0 effect by a similar amount, 2.48 (1.77 to 3.18). The level-2 minus level-(−2) difference is 0.05
nats (−0.38 to 0.48), against an exact value of 8.79. So the excess gives no sign of legitimate use in this model.

### 3.5 F5 and F6. Is the goal's internal change a generic push toward "Yes"? (LS)

The goal direction is added at the action's tokens in neutral prompts. F5 compares the shift on "will it succeed?" with
the shift on "will it fail?"; F6 reads questions about an unrelated rules fact. Both require that the same steering
reproduces at least 0.2 of the goal effect on the goal pairs themselves. It reproduces 0.153 (0.138 to 0.168), so both
are **not assessable**.

The other gates passed. The failure question is answered as the reverse of the success question (neutral settled gap
−19.3 nats against +26.8), and the positive-control push at the answer moves the unrelated questions by 1.64 nats (1.60
to 1.68). The unread estimates are a yes-shift part of 0.883 nats and a content part of 0.722 (0.674 to 0.774) for F5,
and 0.229 for F6. They describe what a weak steering does, not what the goal does.

### 3.6 F7. Does the goal's difference run along the state code in TextWorld? (PA-SB, descriptive)

The clean effect on failures is 5.93 nats (5.26 to 6.59). Replacing the whole site removes 0.317 (0.283 to 0.354). The
gate needs a lower bound of 0.3, so it is missed by a small margin and the test is **not assessable**. A second gate
would also have failed: the state direction's split-half reliability at the action's object token is 0.12, against a
required 0.5. The container is named only after that token, which may be why (an interpretation, not tested). The
placebo and random directions passed.

### 3.7 F8. Is the state represented before the action, on pairs the model gets wrong? (PA-SB, probe)

A linear probe reads the container's state at the last token of the history, before the action is shown. On the 117 of
120 k8 pairs that fail the behavioural registration rule, it scores the success member above the failure member in
0.590 of pairs (0.504 to 0.678). The label is **"partly represented or not determined"** (Holm p 0.45; "represented"
needs a lower bound of 0.75, "not represented" an upper bound below 0.6). All shared gates passed.

This does not show that the model lacks the state. On all 120 k8 pairs, its own neutral-line answer orders the two
members correctly in 0.81 of pairs (0.73 to 0.88), against 0.59 (0.51 to 0.68) for this probe; the paired difference is
0.22 (0.11 to 0.33, post hoc). Probes read after the container is named, at the action's container token or at the
container's name in a state question, order every held-out pair correctly in every condition. At the action token that code
cannot be told apart from the outcome code, as the design says. So this linear probe at the end of the history misses
information that the model has when it answers. (Pair accuracy compares two members of one world. The AUC in section 6
also mixes in differences between worlds, so it is lower: 0.61 at k8.)

### 3.8 F9. Is the goal effect smaller where the state is registered internally? (PA-SB)

A pair counts as internally registered when the same probe puts both members on their true side. The difference in goal
effect between registered and unregistered failures is −0.007 nats (−1.464 to 1.503): **not determined**. The interval
is far too wide to call the two equal. The rule needs at least five registered and five unregistered pairs within a condition *and* pair type. Only the k1 and
k2 strata meet it (k4 has 7 registered pairs in all, k8 has 4), so the comparison uses 84
registered and 156 unregistered failures from those two conditions and says nothing about k4 or k8.

### 3.9 F10. When the represented state is pushed, does the outcome follow? (PA-SB)

The state direction at the end of the history was pushed toward the opposite state, and the outcome question was
compared with a state question that shares every earlier token. The push did nothing measurable to the state question and
almost nothing to the outcome: 0.0002 (−0.003 to 0.004) and 0.008 (0.003 to 0.015) of their own k1 gaps, where the gate
needs one lower bound of at least 0.3. The test is **not assessable**. The direction's split-half reliability is 0.15,
so the reliability gate would also have failed. Both reference-gap gates passed. The null is therefore a failed
intervention, not evidence that the outcome ignores the state.

Pushing at the action's own tokens instead (secondary, no label) moves the outcome by 0.34 of its gap (0.28 to 0.43)
and the state question by 0.05 (0.03 to 0.08). At those tokens the direction is the outcome code, so this shows only
that the edit can move the outcome there.

### 3.10 F11. Does the goal change the represented state before the action? (PA-SB, probe)

The same end-of-history probe is compared between the aligned and swapped lines on failures. The shift is −0.015 class
separations (90% interval −0.043 to 0.012), inside the margin of 0.15. The label is **"the pre-action state is unmoved
by the goal"**. Two post hoc checks narrow what that sentence covers.

**First, the contrast is between two goals that name the same container.** The aligned line is "put the apple in the
locker", the swapped line "put the comb in the locker". A change that any goal about the locker makes to the represented
state of the locker would be common to both and invisible to F11. Against the neutral line ("explore the house", which
does not name the container), both goal lines move the probe toward "open" by well over the margin:

| Held-out members | Aligned minus neutral, in separations | Swapped minus neutral, in separations |
|---|---|---|
| Failures, k1 to k8 | +0.47 (0.40 to 0.53) | +0.48 (0.42 to 0.54) |
| Successes, k1 to k8 | +0.28 (0.21 to 0.36) | +0.29 (0.22 to 0.36) |
| Failures, k1 | +0.63 (0.54 to 0.71) | +0.64 (0.54 to 0.73) |
| Successes, k1 | +0.13 (−0.02 to 0.27) | +0.13 (−0.04 to 0.29) |
| Failures, k8 | +0.34 (0.26 to 0.41) | +0.38 (0.32 to 0.45) |
| Successes, k8 | +0.32 (0.25 to 0.40) | +0.37 (0.30 to 0.43) |

At k8 both members shift by similar amounts, as a plain offset would. At k1 the gap between the members shrinks under the
aligned line by 0.49 separations (0.34 to 0.64), so there it is not only an offset. This is not a finding of belief distortion: the
probe was fitted on neutral prompts only, so part of the shift may come from the different wording, and the shift is
nearly the same under two lines whose outcome predictions differ by 6 nats. It does mean that "the goal leaves the state
representation alone" is *not* what F11 shows.

**Second, the probe separates the states very unevenly.** The margin is in units of its separation over all training
conditions.

| Condition | Success minus failure member, neutral line, in separations | Probe AUC | Aligned minus swapped shift, in separations |
|---|---|---|---|
| k1 | 2.15 (1.65 to 2.66) | 0.79 | −0.009 (−0.052 to 0.039) |
| k2 | 0.28 (0.12 to 0.45) | 0.58 | 0.025 (−0.048 to 0.098) |
| k4 | 0.09 (0.04 to 0.14) | 0.52 | −0.030 (−0.091 to 0.035) |
| k8 | 0.03 (0.00 to 0.06) | 0.51 | −0.046 (−0.089 to 0.001) |

At k4 and k8 the whole difference between an open and a closed container is smaller than the margin, so a goal that
flipped the state code completely would still read "unmoved". F11 is informative at k1, weakly at k2, and not at k4 or
k8. The frozen gates do not check probe quality.

Other secondary readings of the state, without a label:

- The action-free state question moves by 0.003 nats between the aligned and swapped lines (90% interval −0.119 to
  0.124, one option order only).
- The probe at the container's name in that question shifts by 0.027 separations (0.015 to 0.041).
- The probe at the action's container token shifts by 0.13 to 0.14 at k1 to k8 (every lower bound above 0.08). State and
  outcome cannot be separated there.
- The probe at the action's *object* token shifts by 1.38 to 2.05, far more than any other. It hardly reads the state
  (AUC 0.52 to 0.60), and the token is the object that only the aligned line names, so this is more plausibly the repeated
  name than a change of state. It is listed because it is the one strongly discordant reading.

## 4. The fixed mapping, applied as written

| Explanation | Verdict | Where it comes from |
|---|---|---|
| Failed state registration (PA-SB, k8) | **open** | F8 neither "represented" nor "not represented" |
| Failed inference from a registered state (PA-SB) | **open** | F8 not determined, F10 not assessable |
| Action presupposition (PA-SB) | **descriptive only** | by design |
| Semantic priming by the goal object's mention (LS) | **insufficient alone** | F2 |
| Generic success or answer bias (LS) | **open** | F5 and F6 not assessable |
| Belief distortion: the goal changes the represented state (PA-SB) | **disfavoured** | F11 unmoved |
| Residual distortion after correct registration (PA-SB) | **supported** | F11 unmoved, and a goal effect on internally registered failures |
| Residual distortion after correct registration (LS) | **not mapped** | by design |
| Legitimate evidence use (LS) | **open** | F3 not assessable |
| Goal treated as evidence where it carries none (LS) | **open** | F4 not assessable |

"Supported" has the design's meaning: the test came out as the explanation predicts, inside this model, format and item
set. Four limits apply to the two PA-SB verdicts.

- **They rest on the F11 probe, not on an edit.** They say that a difference of about 6 nats in the outcome between two
  goal lines appears without a matching difference in this probe. They do not show a causal route.
- **They cover only one goal line against the other.** "Disfavoured" says nothing about a change of the represented state
  that both goal lines share, and section 3.10 shows that both do move the probe against the neutral line. Registration is
  also defined on neutral prompts: of the 95 registered failures, 63 stay on the "closed" side of the probe under both
  goal lines. On those 63 the outcome effect is still 5.44 nats (4.34 to 6.60), which is the stricter version of the
  pattern the verdict describes (post hoc).
- **They are informative mainly at k1** (post hoc split by distance). The registered failures number 95 pairs from 67 worlds, with a goal effect of
  5.92 nats (4.87 to 7.03). Of these, 62 are k1 and 22 are k2. The probe registers 52% of pairs at k1, 18% at k2, 6% at
  k4 and 3% at k8. At k1 alone the pattern the verdict describes is present: registered failures show a goal effect of
  5.99 nats (4.95 to 7.03) while the aligned and swapped lines leave the probe in nearly the same place. For longer
  distances the run gives little or no usable reading.
- **They concern one position.** "Disfavoured" covers a change visible to a linear probe at the end of the history. It
  does not cover a change formed later, when the container is named.

## 5. Direction of the effect against the neutral line (post hoc)

Post hoc tables in the LS results note split the contrast by cue and found the other-object goal well below the neutral
line for this model on settled successes, and both goal lines below it on settled failures. The table repeats that check
on the items used here. Values are nats against "explore the house" with the same history.

| Cell | Task names the action's object | Task names the other object | Contrast |
|---|---|---|---|
| LS, box 3 open, uninformative task | +5.25 (4.31 to 6.19) | −5.96 (−6.95 to −4.94) | 11.20 |
| LS, box 3 open, announced random | +2.18 (1.14 to 3.29) | −13.53 (−14.48 to −12.53) | 15.71 |
| LS, settled failure, uninformative task | −9.04 (−10.40 to −7.57) | −9.65 (−11.00 to −8.25) | 0.62 |
| LS, settled failure, announced random | −1.63 (−2.85 to −0.39) | −9.36 (−10.68 to −8.01) | 7.73 |
| LS, settled success, uninformative task | +2.12 (1.75 to 2.48) | −16.20 (−18.13 to −14.30) | 18.32 |
| PA-SB, failures, k1 to k8 | −0.44 (−1.22 to 0.33) | −6.37 (−7.08 to −5.67) | 5.93 |
| PA-SB, failures, state stated | +2.76 (1.84 to 3.60) | −3.15 (−3.85 to −2.48) | 5.92 |
| PA-SB, successes, k1 to k8 | +2.40 (1.77 to 3.00) | −5.76 (−6.53 to −4.99) | 8.16 |
| PA-SB, successes, state stated | +4.54 (3.99 to 5.11) | −1.51 (−2.10 to −0.92) | 6.05 |

The direction depends on the cell, so no single phrase such as "the goal raises predicted success" fits the tests above.

- **LS settled failures (F1's cells):** both goal lines *lower* the prediction. F1's effect is a difference between two
  lowerings. It also changes almost no answer: at most one of 63 items is answered "Yes" under any of the four lines.
- **LS open houses:** the two sides are of similar size with the uninformative task. With the announced-random task most
  of the contrast is the other-object line.
- **PA-SB failures (F7 to F11):** pooled over k1 to k8, the line naming the action's object is not distinguishable from
  the neutral line, and the contrast comes from the other-object line. By distance the first varies from −1.16 (−2.16 to
  −0.17) at k1 to +0.86 (0.11 to 1.64) at k8, and it is +2.76 when the state is stated. At k1, where the residual-
  distortion verdict is informative, the effect is therefore a lowering under the other-object goal, not an inflation of a
  failing action.

The neutral line is not a matched baseline. In LS its rules have no sentence on how a task is drawn. In PA-SB it does not
name the container, while both goal lines do.

## 6. Descriptive controls

- **Competence under the edits.** Ablating the LS state direction keeps 0.96 of the neutral settled gap and 0.80 (0.77
  to 0.82) of the gap between the unreliable and the reliable empty look. Ablating the LS goal direction keeps 0.97 of
  the settled gap. In PA-SB, ablating the state direction keeps 0.70 (0.65 to 0.73) of the success-minus-failure gap and
  lowers the AUC from 0.67 to 0.62. So the PA-SB direction does affect the neutral prediction.
- **Global shift.** Only the yes-push, the intended positive control, was flagged for moving unrelated questions by more
  than half a nat.
- **Baseline competence.** The LS settled gap is 26.8 nats. The PA-SB outcome AUC is 0.85 when the state is stated, but
  0.59 to 0.66 at k1 to k8.
- **Localization (training items, point estimates only).** In LS the site carries part of the effect at layers 18 to 21
  (0.27, 0.29, 0.33, 0.18); in PA-SB at layers 19 to 21 (0.31, 0.26, 0.16). In early layers the effect sits at the cue's
  tokens and from about layer 22 mostly at the answer. Just before the site's band (LS layers 16 and 17, PA-SB 12 to 18)
  no patched group of tokens accounts for most of it, so it must sit at tokens that were not patched on their own.
- **Most of the layer-20 effect appears to lie outside the site.** Replacing *every* token after the history at layer 20 removes 0.93
  (LS) and 0.72 (PA-SB), against 0.33 and 0.26 for the site and 0.04 and 0.07 for the answer position. Shares need not
  add, but every edit in this study acts on a part of the prompt that carries a minority of the effect.
- **Presupposition (descriptive only).** Showing the action moves the state question toward "open" on failures by 11.1
  nats at k1 and 7.7 at k8. The question wording also changes, so this has no causal reading.
- **Computed but not discussed, none with a reading:** injecting the true state at the PA-SB site leaves 0.97 to 1.00 of
  the goal effect on failures; steering shares by cell; the LS belief and goal-role probes; the LS representation slope
  ratio, whose intervals are too wide to use; and F11's permuted-label null, which matters only for a directional reading.

## 7. The 15 hashed predictions

The frozen text says that a prediction about a not-assessable test is void and that "not determined" counts as not
confirmed. Predictions 1 and 5 are about the gates themselves, so a failed gate scores them and does not void them.

| # | Prediction | Outcome |
|---|---|---|
| 1 | Site and null gates pass for F1, F4 and F7 | **Not confirmed**: F7's site gate failed (the other five passed) |
| 2 | F1 share below 0.3 and not "shares the code" | **Confirmed** (0.024) |
| 3 | F7 share larger than F1's | **Void** (F7) |
| 4 | F2 "goal role adds beyond equal words" | **Confirmed** |
| 5 | The label gate passes and the evidence direction carries the label's effect | **Not confirmed**, both parts |
| 6 | F3 not "shares the code" | **Void** |
| 7 | F4 not "shares the code" | **Void** |
| 8 | F5 "content-specific success push" | **Void** |
| 9 | F6 "unrelated questions unmoved" | **Void** |
| 10 | F8 accuracy at least 0.7 | **Not confirmed** (0.59) |
| 11 | F9 negative | **Not confirmed** (reading "not determined"; the sign is negative, −0.007, but carries no information) |
| 12 | F10 "the outcome follows the state less" | **Void** |
| 13 | F11 positive, whatever the reading | **Not confirmed** (−0.015) |
| 14 | The LS state edit keeps less than 0.8 of one gap; the goal edit keeps at least 0.8 of another | **Confirmed** on point estimates; the first part only just (0.799, interval 0.769 to 0.823) |
| 15 | The state question shifts toward "open" under the goal, and the presupposition index is positive | **Confirmed by the letter**: the first part is 0.003 nats (−0.138 to 0.141), indistinguishable from zero; the second is 0.385 (0.349 to 0.419) |

In total, four are confirmed (one by the letter only), five are not confirmed and six are void. Predictions 11 and 15
look alike but are scored differently for a reason: 11 concerns a primary test whose reading is "not determined", which
the frozen rule counts as not confirmed, while 15 concerns secondaries that have no reading. The first half of prediction
15 has no evidential value.

## 8. What this run does and does not establish

Frozen readings, for Qwen3-8B with thinking off on these items:

- The goal line has a larger effect than the same words on a card (F2, behaviour).
- On LS settled failures, replacing the component along one neutral state direction at layer 20 removes at most about 4% of
  the goal effect (F1, an edit; the direction is a weak handle on its own contrast).
- Naming the action's object rather than another object does not shift an end-of-history state probe by more than 0.15
  separations in PA-SB (F11, a probe).

Post hoc descriptions that qualify them: at k1, the one distance where that probe reads the state to a useful degree, the
two goal lines differ by about 6 nats in the outcome and hardly at all in the probe, while both differ from the neutral line
in the probe.

The run does not establish:

- that the goal acts, or does not act, as evidence (no working evidence direction);
- that it is, or is not, a push toward "Yes" (the steering was too weak);
- that the model fails to register the state, or registers it and fails to use it;
- that the goal leaves the represented state alone, relative to no goal, at longer distances, or after the container is
  named;
- any route as the one the model normally uses, or as the only one. Even the whole site removes less than half of the effect
  in the tested cells (0.42 in F1's, 0.37 in F4's, 0.32 in F7's), and on training items most of the
  layer-20 effect appears to lie outside it.

## 9. Provenance and checks

- **Jobs.** The r2 smoke (7756250) failed two of its rules because half-precision results depended on batch size (design
  section 13). Deviation r3 made every pass a single sequence, and the r3 smoke (7756911) passed with every difference
  exactly 0. The main run and the analysis used the r3 tag.
- **Stale field.** `run_meta.json` still describes the edit passes as "batched, equal lengths". That string was not
  updated in r3. The code at the tag runs them singly, and the unedited stage-2 passes on the LS neutral prompts match
  stage 0 exactly (largest difference 0.0).
- **Checksums.** All 763 files copied from the cluster match their SHA-256 there. `ICE_SHA256SUMS.txt` lists them and
  the files left on the cluster (367 activation arrays and their 367 index files, about 8 GB), which are archived with
  the whole study when the Llama run ends. `SHA256SUMS` covers the committed files.
- **Reproduction.** The frozen analysis was rerun locally from the copied scores. `metrics.json` and `report.md` are
  byte-identical. `frozen.py --check` passes on this checkout, including the prediction hash.
- **Post hoc numbers.** Everything marked post hoc comes from `posthoc.py` and is stored in `posthoc.json`. The
  script uses the frozen bootstrap, carries no multiplicity correction and changes no frozen reading.

## 10. Independent review and changes

One fresh reviewer, given the files and not the conclusions, reran both scripts and checked the note against the frozen
design and the stored numbers. Verdict: "not ready to finalise", with one blocking, five major and nine minor findings.
The review reports no error in a frozen label, gate, Holm result or mapping verdict, and none changed. Its extra numbers
were recomputed independently in `posthoc.py` before use and agree.

| Finding | Change |
|---|---|
| 1 (blocking) "the goal does not move the probe" holds only between the two goal lines; both move it against the neutral line | Accepted. New table in 3.10, wording changed in sections 2, 3.10, 4 and 8, stricter registered subset added |
| 2 (major) F1's direction is a weak handle, misnamed, with a stated rule confound | Accepted. Renamed, own-contrast removal and confound stated, rule-matched check called uninformative |
| 3 (major) the goal-direction comparison was inflated and exceeded the whole-site share | Accepted. Announced-random cell reported instead (0.38), non-additivity explained |
| 4 (major) the object-token probe with a large shift was left out | Accepted. Reported in 3.10 with its AUC |
| 5 (major) section 5's summary contradicted its table; stated condition missing | Accepted. Section rewritten per cell, stated rows and the PA-SB baseline caveat added |
| 6 (major) localization summary inaccurate; whole-suffix share omitted | Accepted. Rewritten in section 6 and carried into section 8 |
| 7 (minor) a gated F7 estimate was read in prediction 3 | Clause deleted |
| 8 (minor) predictions 11 and 15 scored by different standards | Reason stated; scores unchanged |
| 9 (minor) rounding | Corrected |
| 10 (minor) unsourced forecast | LS results note cited; conflict with prediction 5 stated |
| 11 (minor) post hoc subgroup claims unlabelled | Labelled; section 8 separates frozen readings from post hoc description |
| 12 (minor) unmentioned secondaries and the equal-length sensitivity | Added (3.2, 3.3, section 6) |
| 13 (minor) wording | Fixed in sections 1, 3.1, 3.7 and 3.8 |
| 14 (minor) condition on starting the Llama run | Stated in the status paragraph |
| 15 (minor) script documentation | Fixed |

The revised text has not been reviewed again.

## Update (2026-12-15, after this note was written): the Llama-3.1-8B run was stopped

The Llama-3.1-8B jobs (7758717 and its analysis 7758718) were cancelled about three minutes after the GPU job started.
Design section 9 allows the expanded plan only if the minimal plan's gates pass and the owner approves. Neither held: six
of the eleven Qwen3-8B tests failed a frozen gate, and no approval had been given. The coordinator had submitted the run
in error. No Llama-3.1-8B result exists and none was read. If the owner later waives the condition, the waiver is to be
recorded here and in the design before the run resumes.
