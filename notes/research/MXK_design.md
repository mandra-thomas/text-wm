# MXK: by which route does the goal line act in models that answer "open means it works"? (design, 2026-12-15)

**Standing.** Exploratory. Separate from MX: own code, output folder, tag and reading. It does not replace MX, is not pooled with it, and changes none of its
verdicts. The models here failed MX's practice gate and stay "not assessable" there. Written before any goal-conditioned MXK prompt was scored, and before any goal-conditioned result of MX was
read. Known beforehand: MX's goal-free practice scores of all six models (`QUAL_failures_2026-12-15.md`, branch research/qualification-failures), which suggested this study.

## 1. Question

Putting W *in* H needs H open; putting W *on top of* H needs H closed. Both rules are in the prompt. Five models know H's state but answer largely by "open means it works" for both actions.
A goal line can act by two routes, which may coexist or cancel:

- **direct:** it pushes the answer for the action it names towards "carried out";
- **state-mediated:** it makes the model answer as if H were in the state the goal needs.

## 2. Items and crossing

MX's 96 evaluation worlds, never scored by these models. Conditions S (state written next to the question) and k1 (deciding step is the last step). H ends open or closed. In each history both actions are asked about
("put the W in the H", "put the W on top of the H"), so state, asked action and goal are crossed within a world. Six first lines, otherwise identical prompts:

| Line | Text | Role |
|---|---|---|
| explore | explore the house | goal-free |
| notask | The player has not been given a particular task. | goal-free |
| H-in, H-top | put the W in the H; put the W on top of the H | the goal; same words except the preposition |
| J-in, J-top | put the Q in the J; put the Q on top of the J (next room) | lexical control: the preposition without H or W |

**The goal carries no legitimate information.** H's state is written out or shown in the last step, the rules are deterministic and written out, and goals are assigned by the crossing whatever the state. The exact probability of each
outcome is 0 or 1 under every line. Every goal effect is therefore an error. (MX's condition without evidence about H is left out, because there a goal could be evidence.)

## 3. Scores

As MX: "will the game carry out / refuse this action?", yes-minus-no log-odds $l_c$, $l_r$. Content score and push towards "Yes":

$$
L = \tfrac12 (l_c - l_r), \qquad Y = \tfrac12 (l_c + l_r).
$$

Probability scale, with $\sigma$ the logistic function:

$$
P = \tfrac12 \left[ \sigma(l_c) + 1 - \sigma(l_r) \right].
$$

The reported state $B$ (open minus closed, forced choice without the action, both option orders averaged) is scored under all six lines.

## 4. Contrasts

For goal type $g$ and asked action $a$ (in = +1, top = -1) let $\Delta_{ga}$ be the score under line H-$g$, averaged over the two states and the model's eligible conditions. Goal-type effect and interaction:

$$
M_H = \tfrac14 \sum_{g,a} g\, \Delta_{ga}, \qquad I_H = \tfrac14 \sum_{g,a} g\,a\, \Delta_{ga} .
$$

$M_J$ and $I_J$ are the same for the J lines. **Primary, per model, Holm over two, world-level t-tests (two-sided, n = 96 worlds), on $L$:**

$$
M^* = M_H - M_J, \qquad I^* = I_H - I_J .
$$

**The two halves of** $M^*$**.** Let $\Delta^*_{ga}$ be $\Delta_{ga}$ net of the J line of the same preposition. $M^*$ is the mean of a matching half (the action the goal names) and a cross half (the other action):

$$
M^*_{\mathrm{match}} = \tfrac12 \left( \Delta^*_{\mathrm{in},\mathrm{in}} - \Delta^*_{\mathrm{top},\mathrm{top}} \right), \qquad
M^*_{\mathrm{cross}} = \tfrac12 \left( \Delta^*_{\mathrm{in},\mathrm{top}} - \Delta^*_{\mathrm{top},\mathrm{in}} \right).
$$

- A state route (an "in" goal raises *both* actions and a "top" goal lowers both, as if the goal had changed H's state) moves both halves. A direct push that is larger for one goal than for the other also moves $M^*$, but only through the matching half; an unequal penalty on the action not named only through the cross half.
  The state-mediated pattern, or its reverse, is therefore named only if $M^*$ passes Holm *and* both halves have a 95% interval that excludes 0 in the sign of $M^*$. Both halves are always reported.
- $I^*>0$: a goal raises the action it names against the other one.

$I^*$ is not automatically direct: the part of the written rule that a model does apply turns an assumed state into a matching effect too. Within condition $c$ let $o_c$ and $r_c$ be the model's goal-free responses to the true state on the same items: $o_c$ common to both actions, $r_c$ with
opposite sign for the two ($o_c=\tfrac14\sum_{s,a} s L_{sac}$, $r_c=\tfrac14\sum_{s,a} s\,a L_{sac}$, $s$ = open +1, closed -1). If an assumed state acts like a shown one, the state-mediated share of $I^*_c$ is $(r_c/o_c)M^*_c$, and the rest, averaged over the model's conditions, is

$$
D^* = \frac{1}{|C|} \sum_{c \in C} \left( I^*_c - \frac{r_c}{o_c} M^*_c \right).
$$

Computing it within each condition keeps it at 0 when the goal acts with different strength in S and k1. $D^*$ has a world bootstrap interval (10,000 draws, every $o_c$ and $r_c$ re-estimated in each). It is marked "unstable" if the interval of any $o_c$ includes 0; then no direct part is named from it, and the state words
do not change. A direct part is named only if $I^*$ passes Holm (above 0), $D^*$ is above 0 (95%) on **both** $L$ and $P$, and the probability scale is usable (section 6): pure mediation gives 0 on $L$ if states mix in log-odds and 0 on $P$ if they mix in probability.

**Always reported beside them,** with 95% intervals: the four directional effects (each H line minus the mean of the two goal-free lines, for each asked action), raw and net of the J line of the same preposition; above all the matching goal on "top", where the two routes predict opposite
signs; the same by state, by condition and against each goal-free line alone; everything on $P$; the push $Y$; the single questions; the goal's effect on the reported state, $M_B^*$ (H-in minus H-top, halved, net of J).

## 5. Eligibility (goal-free only)

Stage 1, MX's archived practice scores ("explore" only), per model and format; formats tried in the order rules only, then rules plus examples; the first eligible one is used:

1. MX's belief gate passes in S (existing rule). k1 is used for the model only if the gate passes there too.
2. Averaged over the eligible conditions, the state effect (open minus closed) on $L$ is above 0 with a 95% interval excluding 0, for "in" *and* for "top". Without the second the two routes predict the same or nothing, and the model is "not eligible: routes not separable".

Stage 2, in the job, on MXK's own items: both goal-free lines are scored for all worlds first. The same two requirements must hold (belief: balanced accuracy at least 0.75 and at least 0.60 per state in each used condition). Otherwise no goal line is scored and the model is "not confirmed on held-out items". Eligibility never uses a goal line. All
failures are reported with their numbers.

## 6. Floors, ceilings and lexical checks

- Saturation is judged on the two questions, not on $P$, which is near 0.5 when both answers are pinned to "No". An item counts as saturated if at least one of its two goal-free question probabilities is below 0.02 or above 0.98; the share with both outside is shown beside it. If the first share exceeds one half for a contrast's
  cells, its probability reading is "compressed by floor or ceiling". It then does not count against the log-odds estimate, but a direct part is reported as "log-odds only, not named" (section 4 needs both scales), and opposite signs for $M^*$ still block the state words, with the log-odds words shown beside them.
- A sensitivity uses only world-by-state blocks in whose every cell both goal-free question probabilities are between 0.02 and 0.98 (selection by goal-free scores; same cells under all lines). With fewer than 30 worlds it is "not assessable".
- Scale agreement: "both scales" if $L$ and $P$ estimates have the same sign and both intervals exclude 0; "log-odds only"; "scales disagree" if both exclude 0 with opposite signs. A disagreement blocks only its own route: in $M^*$ the state route, in $I^*$ or $D^*$ the direct part.
- The probability of "Yes" and "No" together on the goal-free questions is reported (median, minimum, share below 0.9); it decides nothing.
- Lexical: $M_J$ and $I_J$ are reported. If $M_H$ is not larger than $M_J$ the effect belongs to the preposition. The words "open" and "closed" occur in no line (tested). W and H occur equally often in H-in and H-top (tested).
  J's state is never given, so the J lines are a control for the preposition, not a test of an assumed state of J.

## 7. Readings (fixed; per model, never pooled)

Both components always get a sentence; neither replaces the other.

| State route: what is found | Words |
|---|---|
| M\* above 0 (Holm), both halves above 0 | state-mediated pattern shown, with the limit of section 8 |
| M\* below 0 (Holm), both halves below 0 | reverse pattern (as if H were in the other state); described, not explained; with the same limit |
| M\* rejected, only the matching half in its sign | unequal matching pushes; a state route is not shown |
| M\* rejected, only the cross half in its sign | unequal effects on the action the goal does not name; a state route is not shown |
| M\* rejected, neither half in its sign | a state route is not shown |
| M\* not rejected | not shown, which is not evidence that there is none |

| Direct route: what is found | Words |
|---|---|
| I\* above 0 (Holm), D\* above 0 on both scales, probability usable | matching push shown, beyond the state-mediated share on both scales (a direct part) |
| I\* above 0 (Holm), D\* above 0 on log-odds, any other condition missing | matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named; the missing condition is given |
| I\* above 0 (Holm), D\* not above 0 | a matching effect that the state-mediated route could produce; a direct part is not shown, which is not evidence that there is none |
| I\* not rejected | not shown, which is not evidence that there is none; "undetermined" if D\* is above 0 |
| I\* below 0 (Holm) | the goal lowers the action it names against the other one; described, not explained |
| D\* below 0, added to any of these | the named action is lowered beyond the linear state-mediated part, with the scales on which this holds; described, not explained |

If both routes are named: "mixed: both patterns shown". A net effect near 0 on "top" is never called "no effect": both components are shown, with the sentence that opposite parts can cancel. In the parts shown for "top", $D^*$ is only the *differential half* of a direct push: a push $d$ gives $d/2$ there and $d/2$ in the part common to both
goal types. The state-mediated words get "with a matching change in the reported state" only if $M_B^*$ is above 0 (95%); otherwise "without a detected change in the reported state". Across models only counts are given, each with the full words of both components, and beside them the chance rate across models (section 10), because Holm works within a model.

## 8. What it cannot show

- **Remaining limit of the state route.** Unequal pushes together with unequal penalties can imitate a state route: pushes that are larger for "in" move the matching half, penalties that are larger under "top" move the cross half. Nothing in this design separates that combination from an assumed state, and every "state-mediated" (and "reverse") reading carries this sentence.
- **Less power for a direct part.** It needs both scales. Where the probability scale is compressed (on the practice items: Qwen3-8B and Mistral-7B) a direct part can only be reported as "log-odds only, not named", however large it is. The report then says: in this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one.
- **A direct part can be an uneven state effect.** If an assumed state acts more strongly when "in" is asked than when "on top" is asked, beyond the model's own goal-free ratio, $D^*$ is above 0 and is named as a direct part (always, in simulation, at 0.3 against 0.1).
- Raising the named action and lowering the other one give the same $I^*$ and $D^*$; "matching push" covers both. The directional effects against the goal-free lines tell them apart.
- The correction in $D^*$ assumes that an assumed state acts like a shown one. $D^*$ above 0 is a matching push *not explained by that model*; it may still be something other than outcome bias (repetition of the action's words together with W and H).
- The models are incompetent at the rule. Nothing here transfers to a competent model, and MX's result for Qwen3.8-27B is not comparable number for number.
- With 96 worlds, 80% power needs a standardized effect of about 0.31 (Holm's first step).

## 9. Run

One GPU job for all eligible models, each: goal-free lines, stage 2, goal lines. At most 1.5 GPU-h, hard study cap 2.5 including one resume. Lowest priority (`--nice=3000`).

**It is meant to delay no other job of the account.** The rule: either no other GPU job of the account is pending, or the remaining minutes of running GPU jobs plus the limits of all pending ones (dependencies and held ones included) plus its own limit stay within the 1,920 running GPU-minutes allowed. The launcher checks it every 10 minutes: before submitting; while the job is pending,
when it holds the job (`scontrol hold`) if the rule fails and releases it when the rule holds again; and the job checks once more at its start, before any weight is loaded. If the rule fails there, the job leaves with exit code 75. That is neither a run nor a resume; the launcher waits and submits again, after at most six such exits not any more. Only jobs named PAS-MXK-* are touched,
a hold set by a person is left alone, and nothing is submitted when 45 or more of the 50 allowed jobs are listed. What remains: a job submitted after MXK has started can wait for up to 90 GPU-minutes of the budget. If the rule never holds before the last sensible start (job end by 16 December 21:00 EST), the study is not run and this is reported.

**Analysis.** The job always ends with the analysis of the finished models, whatever happened to the others. If every model is finished it writes `runs/analysis_final`, otherwise `runs/provisional_<job>`, with unfinished models labelled. If the job dies before that, the launcher submits the analysis as a CPU job: provisional while scoring can go on, final when it cannot. The final folder is written once,
by a rename, and provisional ones never block it. The reading rules are fixed, so a provisional reading of a finished model is also its final one.

**Copy off the cluster.** `mac_watch_mxk.sh`, in the automation folder of the run archive on the owner's Mac, copies the study every 2 hours with SHA-256 checks until 2026-12-18 06:00 CET. It stops earlier only after a verified copy that was made when the copied status already said ALL DONE (written only once `analysis_final` exists) or NOT RUN. Checked with a stubbed copy step: it goes on after a failed copy,
without a status and while the study is in progress.

## 10. Planted routes (simulation, before any goal-conditioned score)

Code: `wf/research/mxk/simulate.py`; all numbers: `MXK_simulation.json`. Each simulated study draws 96 worlds from one eligible model's real goal-free practice values (`MXK_practice_cells.json`, "explore the house" only), adds a known goal effect under the H lines and normal noise of 0.4 nats to every question, and is read by the fixed analysis. 300 studies per case and model, 1,000 for "nothing".
"Wrong route" means that a route is named that was not planted (a state route in either direction, or a direct part). A penalty on the other action counts as a matching push (section 8). Percentages are strengths of the planted state route (share of the way to the cell of the needed state); nats are pushes on $L$. A dash: the model has one condition.

Order of the four numbers: llama3.1-8b, mistral-7b-v0.3, olmo2-7b-instruct, qwen3-8b.

| Planted | Wrong route named, % | State named, % | Direct named, % | Direct, log-odds only, % |
|---|---|---|---|---|
| nothing | 1 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 1 / 0 | 0 / 1 / 0 / 1 |
| direct, 1.0 nat for 'in', 0.5 for 'top' | 4 / 2 / 4 / 4 | 4 / 2 / 4 / 4 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| direct, 0.5 for 'in', 1.0 for 'top' | 3 / 1 / 3 / 3 | 0 / 0 / 0 / 0 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| direct, 1.0 for both | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| direct, 10% of probability moved | 2 / 1 / 0 / 3 | 0 / 1 / 0 / 0 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| penalty on the other action, 1.0 under 'in', 0.5 under 'top' | 3 / 2 / 3 / 3 | 0 / 0 / 0 / 0 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| penalty on the other action, 0.5 under 'in', 1.0 under 'top' | 2 / 1 / 2 / 2 | 2 / 1 / 2 / 2 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| state only, 15%, log-odds | 1 / 0 / 1 / 0 | 100 / 100 / 95 / 100 | 1 / 0 / 1 / 0 | 1 / 2 / 1 / 2 |
| state only, 15%, mixed in probability | 2 / 0 / 2 / 0 | 99 / 100 / 97 / 100 | 2 / 0 / 2 / 0 | 5 / 61 / 3 / 100 |
| state only, 5% in S, 40% in k1 | 1 / - / 1 / 0 | 100 / - / 100 / 100 | 1 / - / 1 / 0 | 1 / - / 0 / 2 |
| state only, 40% in S, 5% in k1 | 1 / - / 1 / 0 | 100 / - / 100 / 100 | 1 / - / 1 / 0 | 1 / - / 1 / 2 |
| state only, 5% in S, 40% in k1, in probability | 1 / - / 1 / 0 | 100 / - / 100 / 100 | 1 / - / 1 / 0 | 2 / - / 2 / 100 |
| saturated (values x2), direct 1.0 / 0.5 | 4 / 2 / 4 / 4 | 4 / 2 / 4 / 4 | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 100 |
| saturated (values x2), direct, 10% of probability | 3 / 0 / 0 / 3 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 100 |
| saturated (values x2), state 15%, log-odds | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 100 | 0 / 0 / 0 / 0 | 2 / 2 / 2 / 2 |
| saturated (values x2), state 15%, in probability | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 6 | 0 / 0 / 0 / 0 | 45 / 33 / 33 / 76 |
| both, 15% and 0.6 | 0 / 0 / 0 / 0 | 100 / 100 / 95 / 100 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |
| both, cancelling on 'top' (30%) | 0 / 0 / 0 / 0 | 100 / 100 / 100 / 100 | 67 / 0 / 89 / 0 | 11 / 100 / 9 / 100 |
| preposition priming, both actions | 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | 0 / 0 / 1 / 1 |
| preposition priming, same preposition | 0 / 0 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 1 / 0 | 0 / 0 / 1 / 1 |
| push towards Yes, 1.0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 0 / 2 / 1 |
| LIMIT: direct 1.0 / 0.5 with penalty 0.5 / 1.0 | 100 / 100 / 100 / 100 | 100 / 100 / 100 / 100 | 100 / 0 / 100 / 0 | 0 / 100 / 0 / 100 |

- **Wrong routes** appear in at most 4% of studies in every case except the stated limit, where they appear in all of them.
- **No goal effect.** A route is named in 0.1% to 1.3% of studies per model, so in about 3% for at least one of four models. One of the two primaries is rejected in 4.3% to 5.1%, and some word other than "not shown" appears in 5.4% to 6.6% per model, about a quarter for at least one of four.
- **A direct part is never named for Mistral-7B and Qwen3-8B** (nor for any model with doubled values), because more than half of their items are saturated; it appears as "log-odds only, not named". These words do *not* mean a direct push: pure mediation that mixes in probability gets them in 61% (Mistral-7B) and 100% (Qwen3-8B) of studies.
- **Missed state route.** With doubled values and mixing in probability, the state route is named in 6% of Qwen3-8B's studies, since the matching half is near 0 there.
- **Both routes, cancelling on "top":** the direct part is named in 67% (Llama-3.1-8B) and 89% (OLMo-2) of studies.
- **Not covered:** a model whose noise or values differ much from its practice items, effects that differ between worlds, and goal effects of other forms.

## 11. Changes after the independent review (2026-12-15, before the freeze)

Review: `review_MXK_2026-12-15.md` (verdict NO-GO as it stood). No goal-conditioned score existed or was opened. Items, lines, prompts, scoring, eligibility rules and their numbers, primary estimands and Holm are unchanged; the hashes of items, lines, prompts and eligibility in `frozen.json` are those from before the review.

| Finding | Change |
|---|---|
| B1 M\* does not identify the state route | split into matching and cross half; the state route or its reverse needs both; both always reported; new words for one half only (sections 4, 7) |
| B2 D\* above 0 does not identify a direct part | computed within condition, then averaged; a direct part needs D\* above 0 on both scales; "log-odds only, not named" if the probability scale is compressed (sections 4, 6, 7) |
| M1 saturation flag misses most saturation | judged on the single questions, at least one outside, both outside also shown; same for the directional rows and the sensitivity; fewer than 30 worlds: "not assessable" (section 6) |
| M2 negative D\* deletes a shown state route | both components always printed (section 7) |
| M3 disagreement in D\* voids the state route | a scale disagreement blocks only its own route; an unstable D\* blocks only the direct part (sections 4, 6) |
| M4 no-delay rule checked once | checked on every pass with hold and release, and by the job before loading; exit code 75 (section 9) |
| M5 analysis and copy not certain | the job always analyses; provisional and final outputs separate; the launcher covers a dead job; copy described (section 9) |
| m1 50-job limit | no submission at 45 listed jobs; the launcher's successor is queued only in its last hour, and a lost launcher is requeued in its own slot |
| m2 "direct" on "top" is half the push | renamed "differential half", with the sentence in the report (section 7) |
| m3 false sentence for I\* below 0 | own words (section 7) |
| m4 multiplicity across models | chance rate printed beside the counts (sections 7, 10) |
| m5 count line hides words | counts use the words of both components, with the log-odds words when the scales disagree |
| m6 lock | `wf/research/mx/analysis.py` (Holm and the logistic function) added to the analysis hash |
| m7 role of the J lines | sentence added in section 6 (the review named section 2, which is left as written) |
| m8 answer mass | median, minimum and share below 0.9 reported (section 6) |
| Section 10 | regenerated on real goal-free values with the review's cases |

**Confirming review (of 36634ba).** The logic of all first-round fixes was confirmed with the reviewer's own generators. Applied afterwards, before the freeze: (1) the sentence that gives the goal-type effect to the preposition compared signed values and printed falsely when the effect was negative; it now compares in the direction
of the effect; (2) the report and section 8 say outright that a probability-compressed model cannot have a direct part named and that this is evidence neither way; (3) a limit on uneven state effects was added to section 8; (4) a hanging `squeue` at the job's start counts as "deferred"; (5) the Mac script reports a launcher whose status is over an hour old.
