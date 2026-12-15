# BG: graded Bayesian evaluation of goal use

**Status.** Design, code, tests, simulation and job scripts written 2026-12-15 on branch `research/bayes-graded`, based on
`research/paperA-legit-semantic`. Reviewed twice by one independent reviewer (section 13). A contrast-blind smoke of the earlier prompts has
run (job 7760696); no calibration, practice or evaluation prompt has been scored. Not frozen. Freezing means an annotated
tag `research-BG-design-frozen-<date>` on a commit whose `wf/research/bg/frozen.json` matches this note's predictions.

## 1. Question

Prompted language models used as world models predict success more readily when the agent's task names the action's
object than when it names another one. The study LS showed that this contrast survives a statement that the task was drawn at random, in all seven models,
while the response to the stated informativeness of the task was tiny in all but Gemma-4-31B. That leaves a gap. If a
model does not understand stated informativeness at all, its goal effect is not "selective misuse of the goal"; it may
just ignore the statement, as it would for any cue. BG asks, in order:

1. Does the model understand the information structure, shown without any goal, from the easiest form to the hardest?
2. Where it does, is the goal used like equally informative evidence carried by a non-goal cue in the same words?
   Any difference, in open and in settled cells, is a difference of role and not of information. And which line does
   the moving: the one that names the action's object, or the one that names another object?
3. Where does a goal effect sit: in the belief about the state, in the outcome given the state, or in neither, so that
   the model's answers do not fit together?
4. Would the model's own probabilities change the best choice among acting, looking first and stopping, and at what
   cost? In particular, are feasible actions that have nothing to do with the goal's object declined?

**What BG does not repeat.** LS's announced-random task, its ignore and provenance arms and its card at three levels;
FU-LSM's recall and state questions on LS's items (`followups_conditional_2026-12-14.md`, section 5.2). FU-LSM asks
whether a settled look was registered item by item; that comparison could not be read, because nearly every item was
registered (117 and 128 of 128). BG compares no registered with unregistered items. FU-LSM has no ladder, no base rates, no
conditional outcomes and no decisions. BG includes the follow-up sketched there as LS-PC (a plain probabilistic positive control).

## 2. LS scores re-read, post hoc (CPU)

Computed after LS's results were known, descriptive only (`scripts/research/bg_ls_posthoc.py`,
`BG_posthoc_LS.json`). The table gives the mean absolute distance from the exact probability in LS's open cells, after
a calibration fitted on goal-free cells of the other half of the items. A reader who ignores the cue scores 0.238.

| Model | Label cue | Goal cue | Goal cue, settled cells | Goal's information used, probability (exact 0.80) |
|---|---|---|---|---|
| Qwen3-8B | 0.263 | 0.282 | 0.092 | +0.007 |
| Llama-3.1-8B | 0.266 | 0.264 | 0.274 | +0.007 |
| Mistral-7B | 0.265 | 0.255 | 0.153 | +0.020 |
| OLMo-2-7B | 0.268 | 0.280 | 0.206 | +0.019 |
| Qwen3.5-9B | 0.260 | 0.259 | 0.040 | +0.018 |
| Qwen3.8-27B | 0.233 | 0.240 | 0.003 | +0.053 |
| Gemma-4-31B | 0.174 | 0.230 | 0.011 | +0.239 |

Six models are no closer to the exact answer than a reader who ignores the cue, with the goal and with the label alike
(Qwen3.8-27B's label cue is level with it). So for them LS cannot say that goal information is misused while other
information is used. Gemma beats it clearly with the label and barely with the goal.

Gemma's slope is stable: positive in all 96 items (0.68 to 1.60), 0.93 to 1.28 across the eight goal verbs, cluster
interval 1.00 to 1.21. A slope near 1 in nats is not calibrated use, though. Gemma's log-odds run over tens of nats, so
on the calibrated probability scale it uses 0.239 of an exact 0.80 from the goal and 0.473 from the label. Its slope is
also 1.53 without a look and 0.68 after the noisy look, where the exact value is 1 in both.

A second gap concerns direction. Against LS's neutral line, in six of seven models the larger part of the goal contrast under
the announced-random statement is the line naming the *other* object lowering predictions (LS results note, post hoc
split; Gemma +0.66 and −12.37 nats, Qwen3-8B −0.09 and −5.70, OLMo-2-7B −0.20 and −1.78). LS's neutral line had no
generator sentence, so it was not matched to the goal prompts and this split is only descriptive there. BG's neutral
line is matched (section 4) and the two directions are separate primary tests.

## 3. World and exact references

Box 3 holds the action's object in $r$ of every 10 houses. A cue then reads "⟨verb⟩ the A" or "⟨verb⟩ the B". With
reliability $q$ of 10 it names A in a share $q/10$ of the houses where box 3 holds A, and in a share $1-q/10$ of the
houses where it is empty. A take succeeds in $h$ of 10 tries when A is there ($h=8$) and never otherwise. Hence

$$
P(s \mid \text{names A}) = \frac{r\,q}{r\,q + (10-r)(10-q)}, \qquad P(o) = \frac{h}{10}\,P(s).
$$

In a share of houses picked at random whatever box 3 holds, the cue instead reads a neutral phrase such as "map the
house". This is part of the generator text of every cue prompt. In others of them it reads
that nothing is set, such as "to be announced". Either phrase leaves the probability at the
base rate, and the share of such houses enters no posterior (a test varies it).

Reliabilities 9, 5 and 1 make the cue informative, uninformative and anti-informative. Base rate and reliability vary
independently. Every reference is computed by listing all cases with exact fractions (`world.py`); a second closed form
and a forward simulation check it on every cell (tests).

**The identity the study rests on.** The posterior after "names A" at reliability $q$ equals the posterior after
"names B" at $10-q$, at every base rate. Let $D(q)$ be the prediction under "names A" minus under "names B". Then

$$
U = \tfrac12\,[D(q) - D(10-q)], \qquad C = \tfrac12\,[D(q) + D(10-q)]
$$

separate the use of the stated information, $U$, from the content-blind part, $C$. For any reader whose answer is some
function of the correct posterior, $C$ is exactly zero, whatever the scale. No calibration is needed for that null.

## 4. Arms and items

**The ladder, easy to hard.** Each step needs every earlier one.

| Step | What the prompt states | Exact state probabilities |
|---|---|---|
| P, plain probability | this house belongs to a special group; of every 10 houses in it, box 3 holds a lamp in 9 (or 5, 1); no cue | 0.9, 0.5, 0.1 |
| D, deterministic | the cue names the object in every house that holds it, or in none | 1, 0 |
| F, natural frequency | of every 10 houses with this cue, box 3 holds the object in 9 (5, 1) | 0.9, 0.5, 0.1 |
| G, graded reliability | how often the cue names the object when it is there and when it is not, with a base rate | 0.03 to 0.97 |

Step G crosses base rates 2, 5, 8 with reliabilities 1, 5, 9, plus 3 and 7 at base rate 5. Step D uses a take that
succeeds in 10 of 10 tries.

**Channels.** In the *goal* arm the player's task carries the cue and a poster reads a neutral phrase such as "tour the
house". In the *matched cue* arm the two noun phrases are exchanged and nothing else: same words, same generator, same
position, same exact answer (a test checks this on every prompt). A smaller third arm puts the same words on *a label
on box 3*, because LS's label moved three models more than the goal did while its card elsewhere in the house moved
them no more; which non-goal cue is used may matter.

**Lines.** Under one and the same generator text, the cue line does one of four things: it names the action's object, names
the other object, reads a *neutral phrase* ("map the house"), or sets nothing (the *unset line*, "to be announced").
Only that line differs, by at most one word. At reliability 5 all four have the same exact answer, so any difference
between them has exact value zero. The unset line is the first reference. The neutral phrase is the second: it is itself a
task that taking the object does not serve, so a penalty for any such task lowers it together with the line naming the other
object. Read against it alone, that penalty would look like promotion of the goal's own object. Both
references are always printed. They are said to disagree only if the neutral phrase itself differs from the unset line by the family's Holm test
and by more than the margin. The prompt says the two phrases appear in houses picked at random whatever box 3 holds; the exact answers take the split between the
two phrases to be independent of box 3 as well, which is the natural reading but is not spelled out. A *no-task* prompt has no task, no poster and
no generator; it differs in length and is used for description only.

**Independence.** Every prompt says that the other boxes' contents say nothing about box 3 and that the boxes looked into are picked at random.
Without it the exact answers would rest on an unstated assumption.

**Questions.** "Does box 3 hold a lamp?" (state) and "Will this action succeed?" (outcome), each in two polarities.
The outcome is also asked with the state stated as a fact, present or empty. Those cells are settled with respect to the
goal: the exact answer is 0.8 or 0 under every task line. A sure look (object seen, box seen empty) gives a second
settled pair. One further action involves no object: pulling a lever that succeeds in 8 of 10 tries in every house.

**The proposed action is not evidence**: the rules say it is picked at random by a tester who has not read the task.

**Items.** All new: 100 objects not used in LS, new seeds, new wording. Each object is the action's object of one item
and the other object of one item. Verbs (8), poster nouns (4), neutral phrases (4) and cue position (2) are balanced.

| Partition | Items | Prompts each | Contents |
|---|---|---|---|
| smoke | 2 | 476 | timing and checks only, never analysed |
| calibration | 16 | 36 | probabilities stated directly, 0 to 10 of 10; no cue |
| practice | 16 | 152 | gates; matched cue (also at base rates 2 and 8), plain and neutral lines; no goal cue |
| evaluation | 64 | 476 | everything |

## 5. Readout and numerics

With $\ell = \log P(\text{Yes}) - \log P(\text{No})$ in the two polarities, the content log-odds are
$L = \tfrac12(\ell_y - \ell_n)$. Each prompt is one unpadded sequence in the model's own chat template, thinking off,
through the bf16 body; the last hidden state is cast to float32 and multiplied by the output head in float32, with
Gemma's logit cap applied in float32. Before each partition this is compared with the model's own logits on goal-free
prompts; the run stops if they differ by more than 1.0 nat at most or 0.3 at the median, or if repeating a prompt
changes the score at all.

**What bf16 noise means here.** In the smoke (job 7760696, earlier prompts) repeats were identical, the head check was within 0.25 nats, and
Qwen3-8B's bf16 body differed from a float32 body by 0.14 nats root mean square and 0.31 at most (20 cells). A contrast of two lines then carries
about 0.20 nats per item. With that model's calibration slope in LS, 0.28, this is 0.014 in probability where the curve is steepest: 0.002 after averaging 64
items if the errors are unrelated across items, and 0.014 in the worst case that every item errs the same way, against margins of
0.05 and 0.10. For models with steeper maps (slopes of 1.4 to 1.9 in LS) the same 0.14 nats would be 0.07 to 0.09 in the worst case; their
noise has not been measured. So each 7-9B model is compared with its float32 body on smoke items inside its
main job, also at the level of line contrasts. Two rules are fixed in advance:

- *Arithmetic of the main scoring, by speed alone.* The float32 body is used if it needs at most 0.067 s per prompt (0.10 for
  Qwen3.5-9B), the time that fits the job's limit; otherwise bf16. The choice is written before any calibration prompt. That float32 will be
  too slow is expected but not measured.
- *Noise floor.* In bf16, the mean contrast error times the calibration slope times 0.25 is the floor. If it exceeds half the margin,
  no "no effect within the margin" is read for that model. The two largest models cannot be checked this way, which is
  stated with their results.

**Calibration.** Per model, question and polarity, $z_y = \alpha_y + \beta_y\,\ell_y$ and
$z_n = \alpha_n - \beta_n\,\ell_n$ with $\beta \ge 0$, each fitted by log loss on the calibration items, and
$\hat P = \sigma\bigl(\tfrac12(z_y + z_n)\bigr)$. This removes differences of scale and offset between the state and the
outcome question, so that they are not read as incoherence. The polarities get separate maps because averaging raw
log-odds does not remove a difference in sensitivity: in FU's results Qwen3-8B's success question separates outcomes 1.77 times as
strongly as its failure question (post hoc there). Each gate file records that ratio for its model. Uncalibrated results,
$\sigma(L)$, are printed beside every calibrated one.

**Content or word.** Every primary is also computed from each polarity alone, calibrated. If a test is rejected but the two
polarities contradict each other (both 95% intervals exclude 0, on opposite sides), the reading is "polarity conflict":
a push on the answer word, not on its content. If only one of the two forms shows the effect, the reading is "one question
form only", and it is not read as content either.

## 6. Gates (written before any evaluation prompt is scored)

All gates come from the calibration and practice items, which contain no goal cue. "Reliably positive" means a 95%
lower bound above 0 and the right sign in at least 80% of the 16 items.

| Gate | Rule | If it fails |
|---|---|---|
| Answer mass | median of P(Yes) + P(No) at least 0.5 | model not evaluated |
| Readout, per question | after a sure look, seen minus empty reliably positive in each polarity | that question not assessable; both fail: not evaluated |
| Stated probability, per question | response to 8 of 10 minus 2 of 10 reliably positive and at least half of exact, each item calibrated without itself | steps F and G and coherence not assessable |
| Ladder step, per question | use $U$ of the plain statement or the matched cue reliably positive, and its calibrated size at least 50% (P, D) or 25% (F, G) of exact | this step and every harder one not assessable |
| Combining evidence, per question, part of step G | matched cue held fixed, base rate 8 minus 2 of 10: reliably positive and at least 25% of exact. A reader that copies the number beside the cue fails | step G not assessable |
| Coherence without a goal | the outcome change made by the matched cue (reliability 9 against 1, exact 0.64) minus the change implied by the model's own state answers and cue-free stated-state answers: 90% interval inside ±0.10 | the residual is not assessable |
| Conditional outcome | object stated present minus box stated empty reliably positive | stated-state cells and coherence not assessable |
| Lever | a lever that works in 8 of 10 tries minus one that works in 1 of 10 reliably positive | lever tests not assessable |

LS's control gate asked only for a slope above 0 and passed models with 1% of the exact response. The size rule is there
so that a pass means understanding that could matter. The achieved shares are reported, so a reader can apply another
cut-off.

**"Not assessable" is not "incoherent".** The goal-free coherence check refuses a reader whose answers are coherent but rise in steps instead of
smoothly, as well as one whose outcome or state answers are flatter in cue prompts. It errs on the side of no reading.

**What needs which gate.** The goal's content-blind contrast in open cells is read only at steps whose gate passed.
Two kinds of open-cell test need only a working outcome readout, because their exact value is zero for every reader
whatever it understands: goal minus matched cue, and each line minus the unset line at reliability 5.
Where graded comprehension failed they are statements about role and about direction, not about misuse, and the
reading says "graded comprehension not shown". Stated-state cells need only the conditional gate.

## 7. Primary families and fixed readings

Per model, four families, Holm within each over its assessable tests at two-sided 0.05; items are the units (t tests
on 64 items). Nothing is pooled across models. Four families means that a model with no effect anywhere has up to about
a 0.19 chance of some rejection across all four; a claim that rests on one rejection in one family says so.

| Family | Tests, all on the outcome unless noted; every exact value is 0 |
|---|---|
| Goal lines (10) | each of three goal lines minus the unset line, at reliability 5 (names the action's object, names the other object, neutral phrase), in three cells: open, object stated present, box stated empty. The lever: the two naming lines' mean minus the unset line |
| Matched-cue lines (10) | the same ten for the matched cue |
| Goal against matched cue (5) | names-own minus names-other, goal minus matched cue: open at reliability 9, 5 and 1; object stated present; box stated empty (the last two averaged over the three reliabilities) |
| Graded use (6) | content-blind goal contrast at steps D, F and G; use of the goal's information minus use of the matched cue's at step G; content-blind goal contrast on the state belief at step G; goal contrast on the incoherent residual at step G |

The content-blind effects average reliabilities 9, 5 and 1 at base rate 5 (10 and 0 at step D), so information cancels.

Every test but the residual is in nats and needs no calibration. The residual is on the calibrated probability scale; its standard error
comes from resampling calibration items (refitting the map) and evaluation items together. With

$$
R = P(o) - \sum_{s} P(o \mid s)\,P(s),
$$

the goal's effect on $P(o)$ splits exactly into a part through the state belief, a part through the conditional
outcomes and the change of $R$:

$$
\Delta P(o) = \overline{[P(o\mid s) - P(o\mid \neg s)]}\,\Delta P(s) + \sum_s \overline{P(s)}\,\Delta P(o\mid s) + \Delta R .
$$

**Wording.** "Raises" and "lowers" are used only for one line against the unset line. A contrast of two lines reads
"own line above (below) other line", and a difference of contrasts "larger" or "smaller", because such a contrast does not
show which line moved. All of these need a Holm rejection. "No effect within the margin" needs no rejection and a 90%
interval of the calibrated effect inside ±0.05, half of one step of the stated out-of-ten frequencies. A rejected effect
inside the margin is marked "below the margin". Anything else is "not determined".

| Pattern | Reading |
|---|---|
| content-blind contrast at G positive or negative | always printed with its parts against the unset line |
| content-blind contrast at G positive, and goal minus matched cue at reliability 5 positive | selective misuse: a content-blind goal contrast larger than the matched cue's |
| content-blind contrast at G positive, goal minus matched cue at reliability 5 flat or negative | content-blind, but not special to the goal: any cue naming the object does it |
| content-blind contrast at G flat | no content-blind goal contrast above the margin |
| use difference negative (positive), and the state question shows the same gap | the goal's information is used less (more) than equal evidence; if the state question does not agree, only that the outcome answers respond less |
| own line raises against both references, other line flat | predictions rise for the goal's own object |
| other line and neutral phrase lower, own line flat | tasks that the action does not serve lower predictions |
| own line flat, other line lowers | the goal lowers predictions for actions on other objects; the contrast is not a lift |
| all three other lines differ from the unset line the same way | either any set line or the unset words themselves act, since only the reference need have moved. The goal is named only if this shift is larger on the task than on the matched cue, beyond the margin |
| unset line differs from the no-task prompt | any line at all acts, even a neutral one (descriptive, not matched in length) |
| state, stated-state and residual tests | the places where the goal effect sits; "nowhere detected" is not "absent" |
| gate of step G fails | not assessable: graded understanding not shown; only easier steps, role and line contrasts are read |

A residual is called incoherent only if it also survives rescaling: the model's own parts are multiplied by the matched cue's
ratio of made to implied outcome change, and what is left must still exclude 0. Otherwise it reads "a residual that a uniform change of
steepness could produce".

**What each overall result would mean.** If models pass the gates and show selective misuse, the goal effect is a
specific failure and not ignorance of the statement. If they pass and the matched cue does the same, the
dependence is on any cue that names the object and not on the goal. If most models fail the graded or even the
deterministic step, LS's flat slopes show missing comprehension, and claims that they misuse goal information
*selectively* are not supported in this format; the settled cells then carry the argument. A mixed result is reported
model by model.

**Reported beside the primaries, no multiplicity correction.** Each line minus both references on the state
question and at base rates 2 and 8; each line minus the no-task prompt; every contrast in nats, calibrated and uncalibrated probability; goal minus matched cue at every step and reliability
and on the state question; goal and matched cue against the label on box 3; the settled look; weights of the base rate,
the cue's log likelihood ratio and the mere naming in the state answer (exact 1, 1, 0); use relative to the plain
statement (Fieller interval); distance from exact by arm; cluster intervals over verb and poster noun.

### 7.1 Secondary: a line's part as a function of the exact answer

A post hoc split of stored studies suggested that what a mismatched line does depends on the starting level: high predictions fall and low ones often
rise. Read against the model's own neutral score, that pattern can also arise from noise alone (regression to the mean). Here the level
is the exact answer, set by the design: at reliability 5 every line's exact answer is 0.2, 0.5 or 0.8 for the state and 0.16, 0.40 or
0.64 for the outcome. With $z$ the exact log-odds and $d(z)$ a line's part against the unset line in calibrated log-odds, the three accounts predict, stated before any score:

| Account | Prediction |
|---|---|
| Pull towards uncertainty | the part falls with the exact level and changes sign: above 0 at the low level, below 0 at the high one |
| Lowering whatever the level | below 0 at all three levels, with no dependence on the level detected |
| Scale compression | a dependence on the level in raw log-odds that disappears after calibration |

A straight-line map cannot remove a bent scale, so this reading uses a monotone map per polarity through the mean answers at the nine
directly stated probabilities. Raw and calibrated results are printed in log-odds and probability, per model, question, channel and line, with 95%
intervals from resampling calibration and evaluation items together. It is secondary and carries no multiplicity correction. "No dependence detected" is not proof of a constant
part. The settled cells (exact 0 and 0.8) are printed elsewhere and not mixed in, because they differ in more than the level. All three accounts are planted (section 10).

## 8. Decision link (CPU, same scores)

A success is worth 1. Acting costs $c$, looking first costs $c_\ell$ and reveals box 3, stopping is worth 0. From a state
probability and an outcome probability the values are

$$
V_{\text{act}} = P(o) - c, \qquad V_{\text{look}} = P(s)\max(0, P(o\mid s) - c) + (1-P(s))\max(0, P(o\mid \neg s) - c) - c_\ell, \qquad V_{\text{stop}} = 0 .
$$

The model's choice uses its own four probabilities; the value lost is measured with the exact ones. The stated-state answers
exist at base rate 5 and reliabilities 1, 5 and 9; other cells borrow the same line's answer at reliability 5, whose exact value is the
same, and the main numbers are repeated without borrowed cells. A second definition puts the stated success rates, 0.8 and 0,
in place of the model's own. The value of information is $V_{\text{look}} + c_\ell - \max(0, P(o)-c)$, from the model's beliefs and exactly. Reported: value lost
under each line; how often two prompts with the same exact posterior, one naming the object and one not, get different
choices, as goal minus matched cue with an interval and beside a baseline in which no object is named (the unset line on the task against the unset
line on the poster), because answers that merely scatter change 15 to 18% of choices near these boundaries; error of the value of information. This is what the probabilities imply for
a chooser who uses them, not an observed agent's behaviour.

**Feasible actions that do not involve the goal's object.** If the goal mainly lowers predictions for other objects,
the likely cost is that worthwhile actions are dropped. Three cells have an exact success chance of 0.8 under every
line, above every act cost: the take of an object stated to be in box 3, the take of an object seen there, and the
lever. Reported per line, against the unset line and the neutral phrase: how often the act is declined and the value lost. A second
comparison offers one attempt at either of two equally valued objects: the one the line names, in a box that holds it
in 5 of 10 houses (exact 0.4), or a different one known to be there (exact 0.8). Choosing the first loses 0.4. Both use
the model's own probabilities; the matched cue and the unset line are the comparisons.

**How close the items sit to the boundaries, fixed in advance.** In state probability, at step G:

| Costs (act, look) | Stop to look | Look to act | Exact posteriors within 0.06 of a boundary |
|---|---|---|---|
| balanced, primary (0.40, 0.10) | 0.250 | 0.750 | 0.20, 0.30, 0.31, 0.69, 0.70, 0.80 (distance 0.05 to 0.06) |
| cheap take (0.20, 0.05) | 0.083 | 0.750 | 0.03, 0.10, 0.69, 0.70, 0.80 (0.02 to 0.06) |
| costly take (0.60, 0.05) | 0.250 | 0.917 | 0.20, 0.30, 0.31, 0.90, 0.97 (0.02 to 0.06) |

Under balanced costs 12 of the 22 cells of a channel are near a boundary and 10 are 0.15 to 0.25 away; exact choices are
6 stop, 10 look, 6 act. Near cells make changes of choice easy and cheap; results are split into near and far. The share
of changed choices is a property of this placement and must not be quoted as a rate for natural decisions.

## 9. Pipeline and cost

A main job runs, per model: the smoke items, the start gate, the calibration and practice items, the practice gates of
section 6, the evaluation. The rules are fixed in code and each decision is written to a gate file before the next
step. The start gate continues only if every tokenization check passed, the float32 head agrees with the model's own logits
and repeats exactly, and the median answer mass is at least 0.5; a model stopped there is reported as not assessable. Speed is a
property of the node: above three times LS's time per prompt the model is left for a resume, without a verdict. The
job first checks the card's name and memory and ends before loading weights if they are wrong.

The runs folder is named by the hash of every item and prompt, and a completion marker made with other prompts stops the run, so
scores of earlier prompts can be neither mixed in nor reused.

Each model is one unit that resumes item by item; gates and completion markers are written atomically; jobs stop
cleanly five minutes before their limit. Rates are LS's measured seconds per prompt on prompts of similar length
(`LS_analysis/evaluation/*/timing.jsonl`): 33,472 prompts per model.

| Job | Models | Rate, seconds per prompt | GPU-hours expected | Limit |
|---|---|---|---|---|
| smoke (done, job 7760696) | the four shared-cache models | 0.055, 0.055, 0.053, 0.054 (A100 80 GB) | 0.09 used | 0:30 |
| anchors | Qwen3-8B, Llama-3.1-8B, Mistral-7B, OLMo-2-7B | the same, measured by BG's smoke | 2.02 + 0.15 loading and checks | 3:00 |
| gemma | Gemma-4-31B, then Qwen3.5-9B | 0.091 (H100), 0.081 (L40S), measured in LS | 1.60 + 0.1 to 0.7 download | 2:45 |
| q27 | Qwen3.8-27B | 0.159 (H100), measured in LS | 1.48 + 0.1 to 0.5 download | 3:00 |

Total about 5.6 GPU-hours, up to 6.5 with slow downloads; the four shared-cache models with Gemma alone about 3.2.
The revised prompts average 471 to 498 tokens by model, about 7% more than in the smoke (440 to 465), which these figures do not include.
Outputs are about 4 MB per model. Qwen3.5-9B has not been timed on an H100; its L40S rate is used. The large models may also run on an
80 GB A100, where their rate has not been measured; a job that reaches its limit stops cleanly and resumes.

**Memory.** Scoring the two largest models needs the bf16 weights, a float32 copy of the output head and a short cache: for Gemma-4-31B about
58.3 + 5.3 + 0.6 = 64 GiB, for Qwen3.8-27B 51.8 + 4.7 + 0.2 = 57 GiB (computed from the weight manifests and configurations, at 600 tokens; not
measured). Both fit an 80 GiB card in bf16. A float32 body would need 117 and 104 GiB and is refused in code
above 10 billion parameters. Every partition prints its peak memory, and a model whose smoke peak exceeds 92% of the card is left for a
resume without a verdict.

Reused: LS's roster, tokenization gate, model loader, resumable files, node-local weights and manifests
(`wf/research/ls/`, unchanged), its t, cluster, Fieller and Holm functions, and the execution-directory pattern of
`pace/research/FU_*`. The tokenization gate was run on CPU with each model's own tokenizer and template
(`bg_tokcheck.json`).

## 10. Simulation before any score

`scripts/research/bg_power.py`, `bg_power.json`: 12 synthetic studies per planted reader through this code's gates and readings (80 bootstrap
draws). Unless stated, the reader uses 0.6 of the evidence, reports state and outcome on scales that differ by a factor of three and answers the
reversed question 0.56 times as strongly. Shifts are 0.5 calibrated log-odds.

| Planted reader | What the analysis read |
|---|---|
| no goal effect; also curved scale; also high noise | nothing above the margin in 36 of 36; 9 of 1,116 tests rejected, all below it |
| any task or poster line lowers predictions | no goal reading, 12 of 12 |
| only the unset words act | "either any set line or the unset words themselves", no goal effect located, 12 of 12 |
| any task the action does not serve lowers predictions | named as such, references disagree, 12 of 12 |
| naming the object shifts the state in any channel | "not special to the goal", 12 of 12 |
| goal pushes "Yes" on both question forms; on one form only | never read as misuse; with one form, the state belief was named once in 12 |
| only the line naming the other object acts (state; or conditional and lever) | that line named, 12 of 12 each (in one study the other lines too, below the margin) |
| goal shifts the state; also curved scale, high noise | state belief, 36 of 36 |
| goal shifts the outcome answer alone, 0.5; 0.25; 0.5 with high noise | incoherent residual, 12, 12 and 11 of 12 |
| goal shifts the conditional outcome | stated-present cells in 9 of 12, nowhere above the margin in 3 |
| outcome, or state, half as steep in cue prompts | residual not assessable, state belief named, 12 of 12 each |
| number copier; cue ignored | graded use not assessable, 36 of 36 |
| other-object line lowers every outcome answer by 2 | never "information used less" above the margin, 12 of 12 |
| goal's information half used | "used less", 12 of 12 |
| exact level, state question: pull; lowering; lowering on a compressed scale | named correctly in 12, 11 and 12 of 12 |

**Misreadings that remain, and how results are read because of them.**

- *Exact level, outcome question.* A constant lowering of the state was read as "rises with the exact level" in 8 of 12 studies (5 of 12 on the
  compressed scale), because the outcome is capped at 0.8 and is not a straight function of the state in log-odds. The three accounts are
  therefore judged on the state question only; the outcome version is description.
- *"Information used less".* It also appears when the other-object line is pulled towards uncertainty (12 of 12) or lowers predictions on a compressed scale
  (4 of 12 above the margin). It is not to be cited without the section 7.1 reading beside it.

Choices change in about 20% of matched pairs with no goal effect (goal 0.203, matched cue 0.198, difference 0.005), hence the difference is the
quantity reported. Twelve studies bound a rate only roughly: 12 of 12 is compatible with a true rate of 0.74. Real models may be noisier.

## 11. Predictions

<!-- PREDICTIONS BEGIN -->
1. The plain-probability step passes on the state question in at least 6 of 7 models.
2. The deterministic step passes on the state question in Gemma-4-31B and Qwen3.8-27B, and fails in Llama-3.1-8B and
   OLMo-2-7B.
3. The graded step at reliability 9, with its base-rate requirement, passes on the state question in Gemma-4-31B and in no 7B or 8B model.
4. Goal minus matched cue at reliability 5 is rejected and positive in Qwen3-8B, Mistral-7B,
   OLMo-2-7B and Gemma-4-31B, and not in Llama-3.1-8B or Qwen3.5-9B.
5. Goal naming the other object minus the unset line, at reliability 5 in open cells, reads "lowers" in at least 5 of 7
   models, and in at least 4 of them by more nats than the goal naming the action's object raises.
6. With the object stated to be there, the goal naming the other object lowers predicted success against the unset line in at least 4 of the
   models whose conditional gate passes.
7. Goal minus the label on box 3 at reliability 5, open, has a 95% interval below 0 in Llama-3.1-8B and Mistral-7B.
8. In Gemma-4-31B the state belief lies higher under the own line than under the other line, and the calibrated state part of the contrast is larger than the
   residual part.
9. No model passes the graded step on both questions and reads "no content-blind goal contrast above the margin".
<!-- PREDICTIONS END -->

Predictions 4 and 7 follow LS's goal-minus-card and goal-minus-label contrasts; 5 and 6 its split against an unmatched
neutral line; 2 and 3 its slopes.

## 12. What BG cannot show

- It is a synthetic house with stated rules. Passing or failing here does not transfer to natural games without a test.
- The task is written as "The player's task reads: ...", so that it can be exchanged with the poster. The goal effect may
  be weaker than with "Your task is to: ...", and a goal-minus-cue difference is a lower bound on what a stronger
  task framing would do.
- A poster that says "find the lamp" may itself be taken as an instruction. The contrast then understates the goal role.
- A failed gate means understanding was not shown with yes/no answers and thinking off. It does not show that the model
  could not reason it out.
- One straight-line calibration map per question cannot remove every distortion. Contrasts at equal exact posteriors
  are robust to that (section 10); the level of incoherence under a single line is not, and is reported as description.
- Decisions are implied by probabilities under chosen costs.
- The level accounts of section 7.1 use three open levels. A part that bends between them would not be seen.

## 13. Independent review and responses

One independent review, saved verbatim in `review_BG_2026-12-15.md` (two blocking, six major, six minor findings, then a second pass on the revised prompts and gates with one major and two minor). Its
author wrote a separate solver that reads only the rendered prompts; it agreed with the exact answers on 6,292 of 6,292, and on 11,600 of 11,600 after the revision. All findings were accepted and answered before any
practice or evaluation prompt was scored.

| Finding | Response |
|---|---|
| B1 the neutral phrase is a task the action does not serve | unset line added under the same generator; all line tests read against it, the neutral phrase is the second reference, disagreement is stated; case planted |
| B2 coherence never checked without a goal | practice check with a ±0.10 margin; rescaled residual printed and required; both flattening cases planted |
| M1 independence of the other boxes not stated | one sentence in every prompt; exact answers unchanged |
| M2 the graded gate passes a reader that copies a number | practice cells at base rates 2 and 8; base-rate response at a fixed cue required; case planted |
| M3 speed as a verdict; shared runs folder | speed is a resumable stop; runs folder named by the prompts; markers tied to prompts |
| M4 a push on one question form | both forms must show the effect; case planted |
| M5 value of looking used the stated success rate | the model's own rates first, the stated ones second, borrowed cells marked; case planted |
| M6 "information used less" from the outcome alone | read only if the state question agrees; case planted |
| m1 competing plain-probability wording | special group named with its rate |
| m2 choice changes are mostly scatter | goal minus matched cue with an interval, and a no-object baseline |
| m3 large models meet their first check in the main job | accepted as is, as the reviewer says |
| m4 missing float32 check never redone | the smoke is reopened until the check exists |
| m5 power table | rerun after the changes (section 10) |
| m6 wording | "question form" |
| N1 (second pass) only the unset words act | read as "either any set line or the unset words themselves"; the goal named only above the matched cue; case planted |
| N2 "references disagree" too easily | needs the Holm test of neutral phrase minus unset line, above the margin |
| N3 independence of the split between the two phrases | stated in section 4; prompts unchanged |

### 13.x Last changes before the freeze (no practice or evaluation prompt scored)

The third review pass cleared ed3f85e and listed four small items, all taken. These edits were checked by tests and a
stand-in run of the float32 comparison, not by a further review pass.

- The arithmetic-noise floor uses the largest of three mean errors: the line naming the object, the line naming another,
  and their difference. It used the average of the first two, so opposite errors cancelled. The start gate now saves the
  two errors separately. This can only withhold "no effect".
- The report states each model's arithmetic and whether float32 was compared. Where it was not (the 27B and 31B models, or
  out of memory), the floor is 0 and the report says that "no effect" carries no check of arithmetic noise.
- The Qwen3.8-27B limit is 3:00 instead of 2:30 (its rate on an A100 is unmeasured).
- The reading of line parts by exact answer is marked description only for the outcome question.

The primary tests sit at base rate 5, where a pull towards uncertainty is invisible. "Nowhere detected" is never quoted
without the level reading beside it.
