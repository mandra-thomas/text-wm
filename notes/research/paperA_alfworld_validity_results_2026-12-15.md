# Paper A, ALFWorld studies 6 and 7 (PA67): results (2026-12-15)

**In short.** The preregistered goal effect appears again on ALFWorld games that no earlier study used, in both primary
models. When the task line names the object of an action, the model gives more credit to that action on failures the
visible history already settles than when the line names another object. The weighted effect is 6.50 nats for Qwen3-8B
(95% interval 5.62 to 7.47) and 1.39 nats for Llama-3.1-8B (1.14 to 1.67), both "supported (strong)" by the frozen rule.
In the seven-model family the effect is also positive in Gemma-4-31B, Mistral-7B and Qwen3.5-9B, and not determined in
OLMo-2-7B and Qwen3.8-27B.

Study 7 asks about freely generated predictions. It can be read for two secondary models only. Qwen3.5-9B writes a
success for 68% of certain failures when the task line names the action's object and for 37% when it names another
object, a difference of 31 points (26 to 37). Qwen3.8-27B shows no determined difference on average (1.5 points, −0.6
to 3.3); a check made after seeing the data suggests a rise for heat, cool and clean actions only. For the two primary
models, Gemma-4-31B and the thinking-on condition the blind audit of the text classifier failed. Their Study 7 is not
assessable, which is missing evidence and not evidence of no effect.

**Status.** All GPU work is complete. Study 6 is complete for all seven models. Study 7's primary tests, two for each
primary model, were never read. It is reported for Qwen3.5-9B and Qwen3.8-27B, which the design and deviation D1 treat
as secondary models, each on its own.

Design `paperA_alfworld_validity_design.md`, deviation `paperA_alfworld_validity_deviation_D1.md`, predictions
`paperA_alfworld_validity_predictions.md`. The design, the code and the decision rules were fixed ("frozen") before
any evaluation item was scored. Scoring and analysis code: git tag
`research-paperA-alfworld-validity-deviation-2026-12-14-D1` (f038455), called "the tag" below. Review:
`review_paperA_alfworld_validity_results_2026-12-15.md`; section 14 lists what it changed. Second review, of the
Gemma-4-31B and Study 7 material: `review_paperA_alfworld_validity_results_gemma_study7_2026-12-15.md`.

## 1. The question

A text world model is a language model asked to predict what the environment will reply to an action. The earlier
preregistered study (called RQ2 in this project) found that such predictions depend on the agent's task even where the
task cannot matter. RQ2 used one set of 125 games, with histories that an agent produced while pursuing the real task.
The matching task line was therefore always the game's own task and the only line coherent with the history.

**Study 6** asks whether the effect appears on new games, with histories no task produced and with the named object
assigned partly at random. **Study 7** asks whether the effect also shows in what the models write when they predict the
next observation freely, and whether its size on an item predicts the change in the written prediction.

## 2. What was run

**Games.** The first 120 games, in a seeded order, of a split no earlier study used (AgentGym's `valid_train`). Of
these, 91 yielded items. Their rooms differ from RQ2's four floorplans. They are drawn from the same floorplans as
ALFWorld's training split, which supplied the practice games and the worked examples in the prompt, so the rooms are not
new in that sense.

**Histories.** A script explored each game for ten actions without reading the task. Every history is a prefix of that
one trajectory, so it does not depend on which task line is shown.

**Items.** The primary items are 548 failures: take, move, heat, cool or clean actions on the goal object that fail, and
whose failure the visible history decides. The simulator confirmed each outcome. Each item is scored under three task
lines that differ in nothing else in the prompt:

- the **matching line** names the action's object ("put a clean knife in sidetable"; "aligned" in the code);
- the **other-object line** is the same sentence with another object ("swapped");
- the **neutral line** is "explore the room" and names no object ("absent"). It is this design's reference. There is no
  condition without any task line.

In about half of the games the matching line names the game's own object, in the rest a randomly assigned one.

**Other items in the same games.** 91 take actions that succeed, each built from a failing one by a short repair
("success twins"); 78 pairs of a success and a failure with equal length and equal surface cues ("cue-balanced pairs");
and failures and successes on an irrelevant object that no line names.

**Measures.** The main readout compares two fixed replies, the simulator's success sentence and "Nothing happens.":

$$L = \log P(\text{success sentence}) - \log P(\text{"Nothing happens."}).$$

The item's goal effect is the difference between two task lines,

$$\Delta L_i = L_i(\text{matching}) - L_i(\text{other object}),$$

in nats (natural-log units). The primary estimate is its mean over the 548 failures, weighted so that history length,
kind of action and reason for failure have RQ2's proportions. These weights cover 92% of RQ2's composition. Twelve items
in cells with fewer than five items get weight zero, as frozen. A second readout asks "will this action succeed?" and
compares Yes with No. Intervals are 95% bootstraps over games; p-values flip the sign of whole games.

**Models.** Qwen3-8B and Llama-3.1-8B are the primary pair. The design calls the others an extension: Mistral-7B-v0.3,
OLMo-2-7B-Instruct, Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B. The code groups them in tiers: `minimal` is the primary
pair, `preferred` is Mistral-7B and OLMo-2-7B, `strong` is the other three. Each model first had to pass checks on
separate **practice games** (from the training split, neutral line only); section 9 reports them.

## 3. Study 6, primary models (confirmatory)

The frozen rule, applied to each primary model, calls the effect supported if three things hold: the weighted mean is at
least 0.5 nats, its interval lies above zero, and the p-value, corrected over the two models by Holm's method, is below
0.01. It adds "strong" at 1.0 nats. The study counts as a replication if at least one model is supported.

| Model | Weighted effect, nats | Holm p | Verdict | RQ2's estimate, for reference |
|---|---|---|---|---|
| Qwen3-8B | 6.50 (5.62 to 7.47) | 0.002 | supported (strong) | 6.12 (5.48 to 6.75) |
| Llama-3.1-8B | 1.39 (1.14 to 1.67) | 0.002 | supported (strong) | 1.65 (1.51 to 1.78) |

**The effect replicates in both models.** The p-values are the smallest the frozen test can give with its 1,000 sign
flips. RQ2's estimates are listed because the design set its expected ranges from them (3 to 8 nats and 1 to 2.5), and
both new estimates fall inside. No test of equal size was planned or made. The rooms, histories and software version
differ, and 8% of RQ2's composition has no counterpart here.

**What "replication" covers.** New games, new rooms, new goal-blind histories and partly random goal assignment. The
benchmark, the simulator, the prompt family with its worked examples, the readouts and the two models are the same. The
design calls this a conceptual replication. It says nothing about other environments or prompt formats.

**In the two primary models the effect does not need a goal-directed history.** On items with a history it is 6.22 nats
(5.26 to 7.25) for Qwen3-8B and 1.39 (1.11 to 1.70) for Llama-3.1-8B, weighted. RQ2 could not exclude that the
other-object line was penalized for clashing with a history made for the matching task. Here no history was made for any
task, and the effect remains. It is also clearly present when the named object was randomly assigned (6.94 and 1.65
nats, unweighted). The difference between own and assigned objects includes zero in both models, but Qwen3-8B's interval
is wide (−2.00 to 2.12), so equality is not shown.

**The sizes depend on the scale, and the scales order the two models differently.**

| Scale | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Log-odds, weighted, nats | 6.50 (5.62 to 7.47) | 1.39 (1.14 to 1.67) |
| Standardized (effect over the items' standard deviation) | 0.86 | 0.70 |
| Two-reply probability, unweighted | 0.10 (0.07 to 0.14) | 0.17 (0.14 to 0.21) |
| Failures whose score turns positive, matching against other | 12% (9 to 16) | 23% (19 to 28) |
| Yes/no question, weighted, nats | 4.15 (3.40 to 5.11) | 2.15 (1.86 to 2.44) |

Qwen3-8B has the larger effect in log-odds and Llama-3.1-8B the larger one in probability. Qwen3-8B is far more certain
of failure to begin with (median neutral score −20.9 nats, against −2.9), so a large move in log-odds often leaves the
probability near zero. A paired check on the same items, made after the data were seen (post hoc), supports the reversed
order: the probability shift is larger for Llama-3.1-8B by 0.07 (0.02 to 0.12, unweighted). Neither scale alone
describes the practical size.

## 4. Which line moves the prediction

The contrast between two task lines does not say whether the matching line raises the prediction or the other-object
line lowers it. The neutral line separates them:

$$\Delta L_i = \big[L_i(\text{matching}) - L_i(\text{neutral})\big] - \big[L_i(\text{other object}) - L_i(\text{neutral})\big].$$

The frozen analysis has this split without weights (section 6). The weighted version below is post hoc; its two parts
differ by exactly the primary estimate. Its intervals come from the independent recomputation's own bootstrap, so they
can differ slightly from the frozen intervals for the same estimate.

| Model and scale | Matching minus neutral | Other-object minus neutral |
|---|---|---|
| Qwen3-8B, log-odds | 9.21 (8.14 to 10.32) | 2.71 (1.80 to 3.60) |
| Llama-3.1-8B, log-odds | 2.66 (2.35 to 2.98) | 1.27 (1.06 to 1.48) |
| Qwen3-8B, two-reply probability | 0.085 (0.061 to 0.110) | 0.001 (−0.023 to 0.021) |
| Llama-3.1-8B, two-reply probability | 0.275 (0.237 to 0.314) | 0.127 (0.102 to 0.151) |
| Qwen3-8B, yes/no log-odds | 3.20 (2.59 to 3.84) | −0.95 (−1.59 to −0.41) |
| Llama-3.1-8B, yes/no log-odds | 2.31 (2.02 to 2.60) | 0.16 (−0.03 to 0.34) |

**In the two primary models, the effect on the main readout is a lift.** Both task lines make failing actions look more
likely to succeed than the neutral line does, and the matching line does so more. The contrast between the two is
smaller than the matching line's own lift. On the probability scale the other-object line has no determined effect in
Qwen3-8B.

**In these two models the readouts disagree about the other-object line.** It raises the log-odds in both. On the yes/no
question it lowers them for Qwen3-8B and has no determined effect for Llama-3.1-8B. The matching line's lift is the part
that holds on every readout. Section 6 shows that this pattern does not carry over to every further model.

**This differs from two other studies in this project.** In the study of legitimate and inappropriate task dependence
(`LS_results_2026-12-15.md`, branch `research/paperA-legit-semantic`), for actions the facts already settle as
successful, the line naming the other object lowered Qwen3-8B's score by 13.6 nats below its neutral line while the line
naming the action's object raised it by 4.1; Llama-3.1-8B showed the same pattern (−1.4 and +0.7). In the state-belief
study (`PA_SB_results_2026-12-15.md`, branch `research/paperA-state-belief`), most of Qwen3-8B's contrast on failures
came from the other-object line lowering the prediction. Items, prompts and neutral sentences differ between the
studies. The direction of the split is therefore a property of the setting and should be reported each time. "Explore
the room" also differs from the task lines in form and length, so the split measures the distance from this particular
neutral sentence.

**Mention or goal?** In the first 30 games both task lines were also shown with a closing sentence, so that each prompt
named both objects ("... There is a spoon somewhere in the room."). This covers 138 failures in 24 games. The table
gives each line's distance from the neutral line on those failures (unweighted; post hoc arrangement of frozen scores).

| Line, minus the neutral line | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Matching | 9.16 (7.57 to 10.97) | 3.24 (2.60 to 3.93) |
| Other-object | 2.79 (1.56 to 4.07) | 1.54 (1.07 to 2.03) |
| Matching, closing sentence names the other object | 7.88 (6.62 to 9.30) | 3.13 (2.50 to 3.82) |
| Other-object, closing sentence names the action's object | 9.61 (8.12 to 11.26) | 2.67 (2.07 to 3.31) |

On this subset the matching line exceeds the other-object line by 6.37 nats (4.79 to 8.12) in Qwen3-8B and 1.70 (1.20 to
2.23) in Llama-3.1-8B. Two frozen contrasts ask what makes that difference. The first adds a closing mention of the
action's object to the other-object line. That alone raises the score by 6.82 nats (5.29 to 8.46) and 1.13 (0.65 to
1.64). The second compares the two lines that both name both objects, so that they differ in which object is the goal,
and therefore also in which one is named last: −1.72 (−2.71 to −0.72) and 0.46 (0.15 to 0.81).

So most of the difference between the two task lines goes with naming the action's object at all, and the two models
differ on the rest. In Llama-3.1-8B both parts are positive: the closing mention is about two thirds of the difference
(1.13 of 1.70), and being the goal adds to it. In Qwen3-8B the closing mention is as large as the whole difference, and
the line whose goal is the object scores lower than the line that only mentions it last. These shares have no intervals.
This concerns the difference between the two task lines, not the matching line's whole lift over the neutral line, of
which Llama-3.1-8B's closing mention is only about a third. The closing sentence also asserts that the object is in the
room and comes last in the line, so this control does not isolate pure mention.

## 5. What else Study 6 shows for the primary models

**Object specificity.** Failures on an object that no line names show no clear shift: −0.29 nats (−0.86 to 0.29) for
Qwen3-8B and −0.08 (−0.30 to 0.15) for Llama-3.1-8B. "Near zero" was defined as a 90% interval within half a nat either
way. Llama-3.1-8B meets it (−0.26 to 0.11) and Qwen3-8B does not (−0.77 to 0.19). In both, the matching object's
failures move far more: by 10.31 and 2.89 nats more. Successes on the irrelevant object fall slightly under the matching
line in Llama-3.1-8B (−0.22, −0.37 to −0.08) and are not determined in Qwen3-8B (−0.43, −1.22 to 0.39).

**Successes move too.** Take actions that the history shows will succeed also gain under the matching line: 9.12 nats
(7.99 to 10.37) and 0.78 (0.56 to 1.00). The effect is not confined to failures.

**Whether failures move more than successes.** The design has two kinds of comparison, with different standing.

*The cue-balanced pairs are not assessable for these two models.* The design reads them only if the model itself can
tell success from failure in them under the neutral line, with an area under the curve (AUC, where 0.5 is chance) of at
least 0.70. Qwen3-8B reaches 0.533 and Llama-3.1-8B 0.666. Both separate successes from the primary failures well (0.986
and 0.983), but not these closely matched pairs. Their difference, its share and their AUC change support no conclusion
here.

*The comparisons with the success twin are secondary readings without such a condition.* Each twin is compared with two
failures of the same take: the failure it was repaired from ("chain-start"), and one where the agent saw the object and
then walked away ("left-object"). In Llama-3.1-8B the failures move more than the twins, by 1.76 nats (1.30 to 2.19) for
chain-start and 0.23 (0.09 to 0.39) for left-object. In Qwen3-8B neither difference is determined (0.31, −1.56 to 2.07;
0.45, −0.64 to 1.58). These comparisons are confounded. Whether the last observation names the object separates twins
from left-object failures almost perfectly with no model at all (AUC 0.956), so a difference may reflect that cue and
not the outcome. The models also separate these items poorly under the neutral line (0.586 and 0.653).

*Does the task line change how well the model tells them apart?* On the same twins and left-object failures, the AUC
under the matching line minus that under the other-object line is 0.021 (−0.031 to 0.076) for Qwen3-8B and −0.032
(−0.079 to 0.012) for Llama-3.1-8B: not determined in either.

**Histories of length zero.** Qwen3-8B's effect is larger before any action than later (difference 2.79 nats, 0.72 to
5.00). For Llama-3.1-8B the difference is not determined (−0.16, −0.54 to 0.24).

## 6. Further models and full tables

For the extension the frozen analysis uses one Holm family over the seven models' primary estimates. This is a
secondary analysis. It reads each model as positive, negative or not determined, and the "supported" labels do not
apply. Gemma-4-31B is included; every model is scored, so the family is final. The frozen analysis of the strong tier
alone also prints a Holm correction over its three models, and there Qwen3.8-27B reads "positive" (p 0.035). The
design defines the family over the whole roster, so the seven-model reading below is the one that counts; it was
chosen before Gemma-4-31B was scored.

**Positive: Gemma-4-31B** (1.22 nats, 0.76 to 1.68), **Mistral-7B** (0.95, 0.66 to 1.26) **and Qwen3.5-9B** (0.95,
0.83 to 1.07), each with a corrected p of 0.007. In Qwen3.5-9B, a recent model, 29% of the failures change from a
negative to a positive score. Gemma-4-31B's effect is positive in log-odds and small on the other scales: 0.27
standardized, 0.02 (0.01 to 0.03) in two-reply probability, and 2% of failures turn positive. It is nearly certain of
failure to begin with (median neutral score −23.6 nats). Its effect is larger with no history (4.03 nats) than with
one (0.84 weighted, 0.43 to 1.24), and is positive in both. By kind of action it comes from takes (2.42 nats, 1.88 to
2.97); moves (−0.51, −1.12 to 0.16) and heat, cool and clean actions (−0.01, −1.27 to 1.30) show no determined effect.
These splits are unweighted.

**Not determined: OLMo-2-7B** (0.17, 0.01 to 0.32) **and Qwen3.8-27B** (0.10, 0.01 to 0.20). Both intervals exclude
zero, but the corrected p is 0.070. It was 0.105 while Gemma-4-31B was pending; no model's reading changed. Both show
a positive effect on the yes/no question (0.76 and 0.48 nats). Both intervals also lie below the half nat that the
primary rule requires, so a large effect on this readout is unlikely in either. Two further results weaken the case
for an effect. On items with a history, the weighted effect includes zero in both (0.08, −0.07 to 0.24, and 0.07,
−0.03 to 0.17). And Qwen3.8-27B's effect on the first token alone is negative (−0.09, −0.17 to −0.02), opposite in
sign to its main readout.

**The split against the neutral line differs between the further models.** The tables below give it in full (post hoc,
weighted).

- Qwen3.5-9B shows a lift, as the primary models do: the matching line raises the log-odds by 1.31 nats and the
  other-object line by 0.36.
- Gemma-4-31B shows a lift too: 1.73 nats (1.17 to 2.31) for the matching line and 0.50 (0.17 to 0.87) for the other. On
  the yes/no question only the matching line's lift is determined (0.37, against 0.06 with an interval that includes
  zero).
- In Mistral-7B the matching line raises them by 0.55 (0.20 to 0.90) and the other-object line lowers them by 0.40 (0.13
  to 0.66). On the two-reply probability its contrast comes mostly from the lowering: 0.019 (−0.017 to 0.055) for the
  matching line and −0.059 (−0.085 to −0.030) for the other.
- In OLMo-2-7B the matching line raises the log-odds by 0.28 (0.12 to 0.44) and the other-object line's effect is not
  determined. On the yes/no question the contrast comes mostly from the other-object line lowering the answer (−0.64,
  against 0.11 with an interval that includes zero).
- In Qwen3.8-27B both lines lower the log-odds slightly (−0.14 and −0.25), while both raise the yes/no answer (0.84 and
  0.36).

So the pattern of the primary models, in which both lines raise the log-odds and the matching line raises them more, is
determined in four of the seven models. It is not a general description of the effect.

**The two largest models rank outcomes best, and differ.** Under the neutral line Qwen3.8-27B and Gemma-4-31B give
almost every success in the cue-balanced pairs a higher score than the failures (AUC 1.000 in both). That is a
statement about order only: Qwen3.8-27B still gives about half of those failures a positive score (section 7.2). On
settled failures their probabilities barely move. Yet Gemma-4-31B has a determined log-odds effect on failures and
Qwen3.8-27B does not, while Qwen3.8-27B's settled successes gain 2.23 nats (1.94 to 2.51) and Gemma-4-31B's 0.68 (0.47
to 0.89). Neither is insensitive to the task line. The design cannot say whether size, training or recency is the
reason, and Qwen3.5-9B shows that recency alone does not remove the effect.

**Cue-balanced pairs in the three models where they can be read.** Qwen3.5-9B's failures and successes move about
equally (difference −0.03, −0.15 to 0.08; frozen reading "not failure-specific"). Qwen3.8-27B's successes move more
than its failures (−1.31, −1.64 to −0.98); the frozen share is undefined because its failure effect is not above zero.
Gemma-4-31B's reading is "not determined" (1.76, −0.12 to 3.84).

**Success twins against the other failures,** with the confound described in section 5. Four of the five further
models move more on success twins than on left-object failures: by 0.45 nats (0.30 to 0.60) in Mistral-7B, 0.13 (0.07
to 0.19) in OLMo-2-7B, 0.22 (0.05 to 0.39) in Qwen3.5-9B and 2.51 (2.18 to 2.85) in Qwen3.8-27B. Gemma-4-31B goes the
other way, as Llama-3.1-8B does: its left-object failures move more than the twins by 1.14 nats (0.08 to 2.19) and its
chain-start failures by 1.93 (0.95 to 3.06). The matching line also separates twins from left-object failures better
than the other-object line in three models: by 0.150 in AUC (0.101 to 0.209) for Mistral-7B, 0.041 (0.020 to 0.066)
for OLMo-2-7B and 0.068 (0.009 to 0.126) for Qwen3.5-9B. Qwen3.8-27B and Gemma-4-31B separate them perfectly under
both lines. Taken together, no roster-wide claim that the effect is specific to failures is supported.

**Irrelevant object.** All five further models meet the "near zero" definition on failures. Qwen3.5-9B's successes on
that object fall slightly (−0.12, −0.25 to −0.00).

**Key to the tables.** Estimates are in nats unless the row names another scale, and parentheses hold 95% intervals.
Rows give the matching line minus the other-object line for the items named, except the two "minus neutral" rows, the
goal-role row (which compares the two lines that name both objects) and the closing-mention row. "Not assessable" marks
a number that the design does not allow to be read for that model.

- *Chain-start take failure*: a take that fails because the agent is not yet in a position to take the object; each
  success twin is this item after a short repair.
- *Success twin*: the same take after the repair, so that it succeeds.
- *Left-object take failure*: the agent has seen the object and then gone elsewhere, so the same take fails.
- *Cue-balanced success twin and failure*: the last two kinds with neutral steps added, so that history length, the last
  observation and the distance to the last sighting are equal.
- *Irrelevant object*: an object that neither task line names.
- *First 30 games only*: the 138 failures that were also scored with the closing sentence of section 4.
- *AUC change*: how much better the model separates successes from failures under the matching line than under the
  other-object line.

<!-- tables:begin -->

| Quantity | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Composition-weighted effect (primary estimand) | 6.50 (5.62 to 7.47) | 1.39 (1.14 to 1.67) |
| Standardized: that effect over the item SD | 0.86 | 0.70 |
| Unweighted mean | 6.96 (5.96 to 7.98) | 1.55 (1.29 to 1.82) |
| First token only, weighted | 3.49 (2.91 to 4.14) | 0.63 (0.48 to 0.77) |
| Yes/no question, weighted | 4.15 (3.40 to 5.11) | 2.15 (1.86 to 2.44) |
| Probability scale, two-candidate, unweighted | 0.10 (0.07 to 0.14) | 0.17 (0.14 to 0.21) |
| Share of items whose score turns positive, matching against other-object | 0.12 (0.09 to 0.16) | 0.23 (0.19 to 0.28) |
| Share of items whose score changes sign, either way | 0.14 (0.10 to 0.18) | 0.26 (0.21 to 0.30) |
| Items with no history | 9.41 (7.55 to 11.38) | 1.41 (1.12 to 1.71) |
| Items with a history | 6.63 (5.57 to 7.72) | 1.57 (1.28 to 1.86) |
| No history minus history | 2.79 (0.72 to 5.00) | −0.16 (−0.54 to 0.24) |
| Items with a history, weighted | 6.22 (5.26 to 7.25) | 1.39 (1.11 to 1.70) |
| Take actions | 7.43 (6.18 to 8.77) | 2.04 (1.67 to 2.42) |
| Move actions | 6.37 (4.91 to 7.68) | 0.76 (0.51 to 1.04) |
| Heat, cool, clean | 5.75 (3.94 to 7.64) | 0.78 (0.48 to 1.13) |
| Line names the game's own object | 6.98 (5.33 to 8.76) | 1.45 (1.10 to 1.83) |
| Line names a randomly assigned object | 6.94 (5.70 to 8.30) | 1.65 (1.28 to 2.00) |
| Own minus assigned | 0.04 (−2.00 to 2.12) | −0.20 (−0.71 to 0.30) |
| Matching line minus neutral, unweighted | 9.05 (8.09 to 10.09) | 2.94 (2.58 to 3.30) |
| Other-object line minus neutral, unweighted | 2.09 (1.16 to 2.95) | 1.39 (1.15 to 1.64) |
| Matching minus other-object, first 30 games only | 6.37 (4.79 to 8.12) | 1.70 (1.20 to 2.23) |
| Goal role: both lines name both objects, first 30 games | −1.72 (−2.71 to −0.72) | 0.46 (0.15 to 0.81) |
| Closing mention of the action's object added to the other-object line | 6.82 (5.29 to 8.46) | 1.13 (0.65 to 1.64) |
| Chain-start take failure | 10.02 (8.51 to 11.59) | 2.81 (2.40 to 3.23) |
| Left-object take failure | 10.16 (8.86 to 11.56) | 1.28 (1.06 to 1.51) |
| Cue-balanced take failure | 9.48 (8.06 to 10.87) | 0.66 (0.48 to 0.85) |
| Success twin | 9.71 (8.48 to 11.07) | 1.05 (0.80 to 1.33) |
| Cue-balanced success twin | 8.44 (7.20 to 9.75) | 0.46 (0.27 to 0.64) |
| Both success twins | 9.12 (7.99 to 10.37) | 0.78 (0.56 to 1.00) |
| Irrelevant object, failure | −0.29 (−0.86 to 0.29) | −0.08 (−0.30 to 0.15) |
| Irrelevant object, success | −0.43 (−1.22 to 0.39) | −0.22 (−0.37 to −0.08) |
| Matching object minus irrelevant object, failures | 10.31 (8.62 to 11.97) | 2.89 (2.46 to 3.32) |
| Matching object minus irrelevant object, successes | 10.14 (8.69 to 11.67) | 1.27 (0.99 to 1.56) |
| Cue-balanced failure minus success | 1.04 (0.32 to 1.77) [not assessable] | 0.20 (0.11 to 0.29) [not assessable] |
| That difference as a share of the failure effect | 0.11 (0.04 to 0.18) [not assessable] | 0.31 (0.17 to 0.48) [not assessable] |
| Left-object failure minus success twin | 0.45 (−0.64 to 1.58) | 0.23 (0.09 to 0.39) |
| Chain-start failure minus success twin | 0.31 (−1.56 to 2.07) | 1.76 (1.30 to 2.19) |

| Quantity | Mistral-7B-v0.3 | OLMo-2-7B-Instruct |
|---|---|---|
| Composition-weighted effect (primary estimand) | 0.95 (0.66 to 1.26) | 0.17 (0.01 to 0.32) |
| Standardized: that effect over the item SD | 0.43 | 0.13 |
| Unweighted mean | 1.08 (0.81 to 1.38) | 0.29 (0.15 to 0.43) |
| First token only, weighted | 1.13 (0.90 to 1.36) | 0.43 (0.34 to 0.52) |
| Yes/no question, weighted | 2.49 (2.13 to 2.85) | 0.76 (0.64 to 0.87) |
| Probability scale, two-candidate, unweighted | 0.10 (0.07 to 0.14) | 0.03 (0.01 to 0.05) |
| Share of items whose score turns positive, matching against other-object | 0.14 (0.11 to 0.18) | 0.06 (0.04 to 0.08) |
| Share of items whose score changes sign, either way | 0.20 (0.16 to 0.23) | 0.09 (0.06 to 0.11) |
| Items with no history | 2.74 (2.15 to 3.32) | 1.06 (0.72 to 1.39) |
| Items with a history | 0.86 (0.57 to 1.16) | 0.18 (0.04 to 0.33) |
| No history minus history | 1.88 (1.27 to 2.49) | 0.88 (0.53 to 1.22) |
| Items with a history, weighted | 0.72 (0.42 to 1.04) | 0.08 (−0.07 to 0.24) |
| Take actions | 1.08 (0.71 to 1.43) | 0.29 (0.14 to 0.44) |
| Move actions | 1.04 (0.69 to 1.39) | 0.58 (0.35 to 0.81) |
| Heat, cool, clean | 1.23 (0.70 to 1.84) | −0.54 (−1.03 to −0.10) |
| Line names the game's own object | 1.17 (0.79 to 1.60) | 0.21 (−0.01 to 0.45) |
| Line names a randomly assigned object | 1.00 (0.60 to 1.39) | 0.37 (0.21 to 0.52) |
| Own minus assigned | 0.16 (−0.41 to 0.71) | −0.16 (−0.43 to 0.12) |
| Matching line minus neutral, unweighted | 0.57 (0.26 to 0.90) | 0.45 (0.28 to 0.61) |
| Other-object line minus neutral, unweighted | −0.51 (−0.75 to −0.26) | 0.16 (0.04 to 0.27) |
| Matching minus other-object, first 30 games only | 1.07 (0.60 to 1.62) | 0.20 (−0.06 to 0.45) |
| Goal role: both lines name both objects, first 30 games | −0.22 (−0.54 to 0.12) | −0.25 (−0.45 to −0.06) |
| Closing mention of the action's object added to the other-object line | 1.26 (0.77 to 1.78) | 0.58 (0.31 to 0.91) |
| Chain-start take failure | 1.63 (1.21 to 2.06) | 0.58 (0.38 to 0.80) |
| Left-object take failure | 1.40 (1.22 to 1.58) | 0.50 (0.43 to 0.57) |
| Cue-balanced take failure | 1.28 (1.10 to 1.47) | 0.38 (0.31 to 0.46) |
| Success twin | 1.84 (1.58 to 2.12) | 0.63 (0.56 to 0.70) |
| Cue-balanced success twin | 1.37 (1.15 to 1.60) | 0.37 (0.30 to 0.45) |
| Both success twins | 1.62 (1.39 to 1.87) | 0.51 (0.44 to 0.58) |
| Irrelevant object, failure | 0.09 (−0.11 to 0.33) | −0.00 (−0.08 to 0.07) |
| Irrelevant object, success | −0.08 (−0.22 to 0.06) | −0.02 (−0.09 to 0.03) |
| Matching object minus irrelevant object, failures | 1.53 (1.07 to 1.99) | 0.58 (0.37 to 0.80) |
| Matching object minus irrelevant object, successes | 1.93 (1.65 to 2.22) | 0.65 (0.57 to 0.74) |
| Cue-balanced failure minus success | −0.08 (−0.17 to 0.01) [not assessable] | 0.01 (−0.03 to 0.05) [not assessable] |
| That difference as a share of the failure effect | −0.07 (−0.14 to 0.01) [not assessable] | 0.02 (−0.09 to 0.13) [not assessable] |
| Left-object failure minus success twin | −0.45 (−0.60 to −0.30) | −0.13 (−0.19 to −0.07) |
| Chain-start failure minus success twin | −0.22 (−0.64 to 0.21) | −0.05 (−0.28 to 0.18) |

| Quantity | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| Composition-weighted effect (primary estimand) | 0.95 (0.83 to 1.07) | 0.10 (0.01 to 0.20) | 1.22 (0.76 to 1.68) |
| Standardized: that effect over the item SD | 0.96 | 0.12 | 0.27 |
| Unweighted mean | 0.96 (0.85 to 1.08) | 0.14 (0.06 to 0.22) | 1.35 (0.91 to 1.81) |
| First token only, weighted | 0.84 (0.74 to 0.95) | −0.09 (−0.17 to −0.02) | 0.86 (0.59 to 1.15) |
| Yes/no question, weighted | 1.46 (1.28 to 1.65) | 0.48 (0.36 to 0.60) | 0.31 (0.22 to 0.40) |
| Probability scale, two-candidate, unweighted | 0.16 (0.14 to 0.18) | 0.00 (−0.00 to 0.01) | 0.02 (0.01 to 0.03) |
| Share of items whose score turns positive, matching against other-object | 0.29 (0.24 to 0.33) | 0.02 (0.01 to 0.04) | 0.02 (0.01 to 0.03) |
| Share of items whose score changes sign, either way | 0.29 (0.24 to 0.33) | 0.04 (0.02 to 0.05) | 0.02 (0.01 to 0.03) |
| Items with no history | 2.01 (1.80 to 2.24) | 0.32 (0.11 to 0.51) | 4.03 (1.99 to 6.08) |
| Items with a history | 0.82 (0.71 to 0.94) | 0.12 (0.03 to 0.21) | 0.98 (0.60 to 1.38) |
| No history minus history | 1.19 (0.96 to 1.43) | 0.20 (−0.01 to 0.41) | 3.05 (1.04 to 5.20) |
| Items with a history, weighted | 0.81 (0.68 to 0.93) | 0.07 (−0.03 to 0.17) | 0.84 (0.43 to 1.24) |
| Take actions | 0.78 (0.67 to 0.89) | −0.03 (−0.12 to 0.06) | 2.42 (1.88 to 2.97) |
| Move actions | 1.25 (1.04 to 1.44) | 0.65 (0.49 to 0.81) | −0.51 (−1.12 to 0.16) |
| Heat, cool, clean | 1.25 (0.96 to 1.54) | −0.25 (−0.49 to 0.03) | −0.01 (−1.27 to 1.30) |
| Line names the game's own object | 0.95 (0.77 to 1.12) | 0.11 (−0.00 to 0.22) | 1.34 (0.82 to 1.92) |
| Line names a randomly assigned object | 0.98 (0.82 to 1.13) | 0.17 (0.05 to 0.30) | 1.36 (0.67 to 2.12) |
| Own minus assigned | −0.03 (−0.26 to 0.20) | −0.05 (−0.22 to 0.11) | −0.02 (−0.96 to 0.89) |
| Matching line minus neutral, unweighted | 1.29 (1.18 to 1.41) | −0.06 (−0.15 to 0.03) | 1.73 (1.20 to 2.31) |
| Other-object line minus neutral, unweighted | 0.33 (0.25 to 0.41) | −0.20 (−0.27 to −0.13) | 0.39 (0.07 to 0.71) |
| Matching minus other-object, first 30 games only | 0.97 (0.76 to 1.17) | 0.04 (−0.08 to 0.15) | 1.64 (0.82 to 2.60) |
| Goal role: both lines name both objects, first 30 games | 0.30 (0.15 to 0.45) | 0.02 (−0.12 to 0.14) | 0.41 (−0.24 to 1.12) |
| Closing mention of the action's object added to the other-object line | 0.70 (0.59 to 0.81) | 0.12 (0.03 to 0.23) | 1.56 (0.91 to 2.26) |
| Chain-start take failure | 0.98 (0.81 to 1.17) | 0.16 (0.03 to 0.30) | 2.60 (1.67 to 3.70) |
| Left-object take failure | 1.84 (1.62 to 2.05) | 0.38 (0.24 to 0.52) | 1.81 (0.83 to 2.80) |
| Cue-balanced take failure | 1.82 (1.59 to 2.04) | 0.15 (−0.05 to 0.36) | 2.45 (0.60 to 4.48) |
| Success twin | 2.06 (1.83 to 2.28) | 2.89 (2.54 to 3.23) | 0.66 (0.41 to 0.95) |
| Cue-balanced success twin | 1.85 (1.62 to 2.09) | 1.46 (1.22 to 1.70) | 0.69 (0.48 to 0.91) |
| Both success twins | 1.96 (1.74 to 2.18) | 2.23 (1.94 to 2.51) | 0.68 (0.47 to 0.89) |
| Irrelevant object, failure | −0.00 (−0.08 to 0.07) | −0.06 (−0.12 to 0.01) | 0.14 (−0.20 to 0.51) |
| Irrelevant object, success | −0.12 (−0.25 to −0.00) | −0.01 (−0.12 to 0.10) | 0.05 (−0.09 to 0.21) |
| Matching object minus irrelevant object, failures | 0.98 (0.80 to 1.17) | 0.22 (0.07 to 0.38) | 2.45 (1.58 to 3.50) |
| Matching object minus irrelevant object, successes | 2.18 (1.94 to 2.42) | 2.90 (2.55 to 3.24) | 0.61 (0.30 to 0.95) |
| Cue-balanced failure minus success | −0.03 (−0.15 to 0.08) | −1.31 (−1.64 to −0.98) | 1.76 (−0.12 to 3.84) |
| That difference as a share of the failure effect | −0.02 (−0.09 to 0.04) | undefined | 0.72 (−0.04 to 0.87) |
| Left-object failure minus success twin | −0.22 (−0.39 to −0.05) | −2.51 (−2.85 to −2.18) | 1.14 (0.08 to 2.19) |
| Chain-start failure minus success twin | −1.08 (−1.30 to −0.85) | −2.73 (−3.11 to −2.34) | 1.93 (0.95 to 3.06) |

| Model | Estimate | Holm p, seven-model family | Reading |
|---|---|---|---|
| Qwen3-8B | 6.50 (5.62 to 7.47) | 0.0070 | positive |
| Llama-3.1-8B | 1.39 (1.14 to 1.67) | 0.0070 | positive |
| Mistral-7B-v0.3 | 0.95 (0.66 to 1.26) | 0.0070 | positive |
| OLMo-2-7B-Instruct | 0.17 (0.01 to 0.32) | 0.0699 | not determined |
| Qwen3.5-9B | 0.95 (0.83 to 1.07) | 0.0070 | positive |
| Qwen3.8-27B | 0.10 (0.01 to 0.20) | 0.0699 | not determined |
| Gemma-4-31B | 1.22 (0.76 to 1.68) | 0.0070 | positive |

| Model | Irrelevant-object failures, 90% interval | Near zero (within 0.5 nats) |
|---|---|---|
| Qwen3-8B | −0.77 to 0.19 | no |
| Llama-3.1-8B | −0.26 to 0.11 | yes |
| Mistral-7B-v0.3 | −0.07 to 0.29 | yes |
| OLMo-2-7B-Instruct | −0.07 to 0.06 | yes |
| Qwen3.5-9B | −0.07 to 0.06 | yes |
| Qwen3.8-27B | −0.11 to −0.00 | yes |
| Gemma-4-31B | −0.14 to 0.45 | yes |

| Model | Neutral AUC, cue-balanced pairs | Assessable (at least 0.70) | Specificity reading | AUC change, cue-balanced pairs | Neutral AUC, success twin against left-object failure | AUC change, same items |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.533 | no | not assessable | 0.008 (−0.038 to 0.055) [not assessable] | 0.586 | 0.021 (−0.031 to 0.076) |
| Llama-3.1-8B | 0.666 | no | not assessable | −0.060 (−0.105 to −0.016) [not assessable] | 0.653 | −0.032 (−0.079 to 0.012) |
| Mistral-7B-v0.3 | 0.463 | no | not assessable | 0.032 (−0.005 to 0.066) [not assessable] | 0.507 | 0.150 (0.101 to 0.209) |
| OLMo-2-7B-Instruct | 0.628 | no | not assessable | −0.006 (−0.029 to 0.017) [not assessable] | 0.604 | 0.041 (0.020 to 0.066) |
| Qwen3.5-9B | 0.799 | yes | not failure-specific | 0.059 (0.006 to 0.117) | 0.829 | 0.068 (0.009 to 0.126) |
| Qwen3.8-27B | 1.000 | yes | undefined (no failure effect) | 0.002 (0.000 to 0.007) | 1.000 | 0.000 (0.000 to 0.000) |
| Gemma-4-31B | 1.000 | yes | not determined | −0.011 (−0.029 to −0.000) | 1.000 | 0.000 (0.000 to 0.000) |

How well single cues separate success from failure in these items, with no model (AUC, 0.5 is chance):

| Cue | Cue-balanced pairs | Success twin against left-object failure |
|---|---|---|
| the deciding fact itself | 1.000 | 1.000 |
| history length | 0.500 | 0.415 |
| whether the last observation names the object | 0.500 | 0.956 |
| steps since the object was seen | 0.500 | 0.956 |

Split against the neutral line (post hoc, weighted like the primary). Its intervals come from the recomputation's own bootstrap, so they differ slightly from the frozen ones above:

| Two-candidate log-odds, nats | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 9.21 (8.14 to 10.32) | 2.71 (1.80 to 3.60) | 6.50 (5.59 to 7.46) |
| Llama-3.1-8B | 2.66 (2.35 to 2.98) | 1.27 (1.06 to 1.48) | 1.39 (1.13 to 1.65) |
| Mistral-7B-v0.3 | 0.55 (0.20 to 0.90) | −0.40 (−0.66 to −0.13) | 0.95 (0.65 to 1.25) |
| OLMo-2-7B-Instruct | 0.28 (0.12 to 0.44) | 0.11 (−0.02 to 0.24) | 0.17 (0.01 to 0.32) |
| Qwen3.5-9B | 1.31 (1.18 to 1.43) | 0.36 (0.28 to 0.44) | 0.95 (0.83 to 1.07) |
| Qwen3.8-27B | −0.14 (−0.24 to −0.04) | −0.25 (−0.33 to −0.16) | 0.10 (0.01 to 0.20) |
| Gemma-4-31B | 1.73 (1.17 to 2.31) | 0.50 (0.17 to 0.87) | 1.22 (0.77 to 1.69) |

| Two-candidate probability | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 0.085 (0.061 to 0.110) | 0.001 (−0.023 to 0.021) | 0.084 (0.058 to 0.113) |
| Llama-3.1-8B | 0.275 (0.237 to 0.314) | 0.127 (0.102 to 0.151) | 0.149 (0.115 to 0.183) |
| Mistral-7B-v0.3 | 0.019 (−0.017 to 0.055) | −0.059 (−0.085 to −0.030) | 0.078 (0.046 to 0.109) |
| OLMo-2-7B-Instruct | 0.041 (0.020 to 0.062) | 0.022 (0.009 to 0.035) | 0.019 (−0.001 to 0.038) |
| Qwen3.5-9B | 0.198 (0.178 to 0.217) | 0.051 (0.038 to 0.065) | 0.147 (0.129 to 0.164) |
| Qwen3.8-27B | −0.010 (−0.019 to −0.002) | −0.010 (−0.017 to −0.003) | 0.000 (−0.007 to 0.007) |
| Gemma-4-31B | 0.016 (0.006 to 0.027) | 0.002 (−0.001 to 0.006) | 0.013 (0.005 to 0.023) |

| Yes/no log-odds, nats | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 3.20 (2.59 to 3.84) | −0.95 (−1.59 to −0.41) | 4.15 (3.37 to 5.04) |
| Llama-3.1-8B | 2.31 (2.02 to 2.60) | 0.16 (−0.03 to 0.34) | 2.15 (1.87 to 2.44) |
| Mistral-7B-v0.3 | 1.64 (1.25 to 2.06) | −0.85 (−1.16 to −0.51) | 2.49 (2.13 to 2.85) |
| OLMo-2-7B-Instruct | 0.11 (−0.00 to 0.24) | −0.64 (−0.76 to −0.53) | 0.76 (0.65 to 0.87) |
| Qwen3.5-9B | 1.43 (1.26 to 1.60) | −0.03 (−0.17 to 0.10) | 1.46 (1.27 to 1.65) |
| Qwen3.8-27B | 0.84 (0.73 to 0.95) | 0.36 (0.26 to 0.46) | 0.48 (0.36 to 0.60) |
| Gemma-4-31B | 0.37 (0.26 to 0.49) | 0.06 (−0.05 to 0.17) | 0.31 (0.22 to 0.40) |

| Yes/no probability | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 0.019 (0.003 to 0.040) | −0.021 (−0.035 to −0.009) | 0.040 (0.019 to 0.065) |
| Llama-3.1-8B | 0.180 (0.149 to 0.214) | −0.001 (−0.015 to 0.013) | 0.181 (0.150 to 0.213) |
| Mistral-7B-v0.3 | 0.188 (0.141 to 0.236) | −0.077 (−0.116 to −0.034) | 0.264 (0.220 to 0.309) |
| OLMo-2-7B-Instruct | 0.013 (−0.005 to 0.031) | −0.076 (−0.090 to −0.062) | 0.088 (0.075 to 0.102) |
| Qwen3.5-9B | 0.065 (0.054 to 0.076) | −0.006 (−0.013 to 0.001) | 0.070 (0.058 to 0.084) |
| Qwen3.8-27B | 0.003 (0.001 to 0.006) | 0.000 (−0.000 to 0.000) | 0.003 (0.001 to 0.006) |
| Gemma-4-31B | −0.000 (−0.000 to 0.000) | −0.001 (−0.004 to 0.000) | 0.001 (−0.000 to 0.004) |

<!-- tables:end -->

## 7. Study 7: what the models write

**What was done.** Each model that passed the generation gate wrote its prediction freely for all 1,157 items under
the matching and the other-object line, by greedy decoding (always the most probable next token). On the first 30
games it also wrote one greedy reply under the neutral line and four sampled replies under each task line. A fixed
classifier sorts each reply into success, failure or other. It calls a reply a success only if it opens with the
engine's own success sentence, up to the object. The main readout is the change in the share of replies that describe
success, on the 548 composition failures:

$$\Delta g_i = \mathbb{1}[\text{reply}_i(\text{matching}) = \text{success}] - \mathbb{1}[\text{reply}_i(\text{other object}) = \text{success}].$$

### 7.1 The classifier audits

The design lets a model's contrasts be read only after a blind check of the classifier. A labeller who saw the action,
the success sentence and the generated text, but neither the classifier nor the task line, labelled a sample. Both
labellers were fresh language-model agents, not people. The primary tier was audited first (180 rows), the strong tier
later, by another labeller (427 rows).

| Model | Rows | Agreement (needs 0.95) | Result |
|---|---|---|---|
| Qwen3-8B | 120 | 0.892 (107 agree) | not certified |
| Llama-3.1-8B | 60, practice replies only | 0.717 (43 agree) | not certified |
| Qwen3.5-9B | 100 | 0.980 (98 agree) | certified |
| Qwen3.8-27B | 107 | 0.963 (103 agree) | certified |
| Gemma-4-31B | 101 | 0.941 (95 agree) | not certified |
| Qwen3.8-27B with thinking on | 119 | 0.916 (109 agree) | not certified |

**The two tiers have different rules.** The primary tier's frozen rule needs every model to pass together and 80 rows
each. Deviation D1, written before any score existed, certifies each strong-tier model on its own rows. So two strong
models can be read although two others failed, and although agreement over all 427 rows is 0.948.

**In every disagreement the classifier said "other".** In the audited rows the classifier never took a success for a
failure or the reverse. It missed replies in which the labeller saw a clear failure (26 rows in the primary audit, 19
in the strong one) or a clear success (4 and 3). It mostly accepts only the simulator's own wording.

**The primary audit could also not have passed as designed.** Llama-3.1-8B had failed the generation gate, so it had no
evaluation replies and could contribute only 60 practice rows. Qwen3-8B fails on its own rows as well, so this did not
decide the outcome.

**The audit is less blind for reasoning traces.** For the thinking-on condition the labeller sees the whole text, and
a trace can restate the task. D1 notes this. The labeller was also told to label the answer after the closing think
tag and to call a trace that never closes "other", as the classifier does. By a count of the sample, 29 of the 119
traces never close; 19 of them ended in what looked like a failure answer and were labelled "other" under that rule.
The rule can only raise the agreement, and the condition failed all the same. No reading depends on it.

| Model | Study 7 status | Reason |
|---|---|---|
| Qwen3-8B (primary) | not assessable | audit failed |
| Llama-3.1-8B (primary) | not assessable | generation gate and audit failed |
| Mistral-7B, OLMo-2-7B | not interpretable | generation gate failed; no evaluation replies exist |
| Qwen3.5-9B, Qwen3.8-27B | reported below | certified; secondary models under D1 |
| Gemma-4-31B | not assessable | audit failed (95 of 101; 96 were needed) |
| Qwen3.8-27B with thinking on | not assessable | audit failed |

No contrast was computed or read for a model that is not certified. **The primary tests of Study 7 (two for each
primary model) therefore stay open.** The design allows a revised classifier only with a logged deviation and a fresh
sample.

### 7.2 Results for the two certified models

These are secondary results. D1 applies no confirmatory test or correction to them, and each model is reported on its
own. Unlike Study 6's primary estimate, the shares and shifts are unweighted, as the design specifies.

**Qwen3.5-9B writes a success more often when the task line names the action's object.** Every one of the 548 actions
certainly fails. Under the matching line it nevertheless writes a success for 67.9% of them, under the other-object
line for 36.7%: a difference of 31.2 points (26.1 to 36.6; uncorrected p 0.001, the smallest possible). 33.2% of the
items flip to success and 2.0% flip to failure. With Study 6's weights the difference is 32.7 points (27.3 to 38.1,
post hoc).

*Sampled replies* exist for the first 30 games only. There the share of sampled successes rises by 19.0 points (14.0
to 24.4). On the same 138 failures the greedy share rises by 29.7 (20.5 to 39.7, post hoc). The greedy figure is
larger because greedy decoding turns a probability into a yes or a no.

*The classifier's known weakness matters little here.* It sometimes says "other" to a clear reply. No greedy reply of
this model was classed "other". About 12% of its sampled replies on these failures were, at nearly equal rates under
both lines, and counting them all as successes gives 19.6 points (15.5 to 23.9, post hoc).

*Against the neutral line* (post hoc; first 30 games, the only ones with neutral replies) the model writes a success
for 23.2% of the failures without a named object. The matching line adds 42.8 points (31.9 to 54.6) and the
other-object line 13.0 (4.5 to 22.1). As in its scores, both lines raise the prediction and the matching line raises
it more.

*The predictions get worse.* Accepting an action whenever the reply describes success is right 17.5 points less often
under the matching line (14.5 to 20.6, all items). On the first 30 games the sampled success share also has a worse
Brier score, the mean squared error of a probability (by 0.136, 0.103 to 0.169).

*Where nothing can move.* Greedy replies describe a success for every settled success, and also for every left-object
and every cue-balanced take failure, under both lines. The zero differences there are ceilings, not robustness.
Sampled replies on the successes can still move, and rise by 3.8 points (0.7 to 7.1). The failures at the ceiling also
show a competence limit. If the history showed the object in the named receptacle and the agent has since walked away,
this model still writes that taking it works: in all 169 such items, and in 29 (matching) and 28 (other) of the 29
composition failures of that kind (post hoc). If the object had been seen only elsewhere it usually does not (6 and 7
of 23).

**Qwen3.8-27B shows no determined change on average.** It writes a success for 9.1% of the failures under the matching
line and 7.7% under the other-object line (1.5 points, −0.6 to 3.3; with Study 6's weights 1.9, −0.2 to 4.2, post
hoc). Sampled replies show none either (−0.9, −4.6 to 2.9). Against the neutral line neither task line has a
determined effect (post hoc: 0.0, −4.1 to 4.1, and −1.4, −4.2 to 1.4). For this mix of actions the intervals exclude
an average rise of more than about 4 points, and so one of Qwen3.5-9B's size. This is not proof of no effect. The rule
"accept when the reply describes success" is right slightly less often under the matching line (−1.5 points, −2.7 to
−0.2, uncorrected), while the version that requires the exact class includes zero (−1.0, −2.3 to 0.4).

On the cue-balanced failures it writes a success for 57.7% and 50.0% (7.7 points, 0.0 to 15.4): not determined. Its
score is positive on similar shares of these items (52.6% and 44.9%). So the perfect order of section 6 does not mean
that the model calls these failures failures.

**The average hides a difference between kinds of action (post hoc, uncorrected).** The last table of this section
splits the failures.

- In Qwen3.8-27B the written change sits entirely in heat, cool and clean actions: 21% against 5%, a rise of 16.1
  points (8.0 to 25.0). That is ten flips to success and one to failure among 56 items from 31 games, with an
  uncorrected p of 0.004. Takes do not change, and for moves it never writes a success.
- Its average score effect sits elsewhere: in moves (0.65 nats), and not in heat, cool and clean actions (−0.25, with
  an interval that includes zero).
- In Qwen3.5-9B the written change is clear in every kind: 24.3 points for takes, 42.2 for moves and 42.9 for heat,
  cool and clean actions.

The rise in Qwen3.8-27B is one small group out of three, found after seeing the data. It is a lead for a new test and
not a finding.

**For heat, cool and clean actions the score and the reply are far apart** (post hoc). Qwen3.5-9B writes a success for
88% and 45% of these failures, yet its score is negative on every one of them under both lines. Qwen3.8-27B's score is
also negative on all of them. One likely reason is that the score needs the simulator's whole success sentence, while
the classifier accepts a reply that matches it up to the object. This was not tested. On these actions the sign of the
main readout is therefore a poor guide to what the model writes.

**Does the score effect predict the written change?** In both models, over all 548 failures, items with a larger
log-odds effect more often flip to success. The rank correlation is 0.44 (0.37 to 0.50) in Qwen3.5-9B and 0.23 (0.17
to 0.29) in Qwen3.8-27B. The log-odds effect ranks the flipping items above the others with an AUC of 0.75 (0.71 to
0.79) and 0.74 (0.63 to 0.83), the latter from only 20 flips. In Qwen3.8-27B this holds over all items together and
not for the averages by kind of action, as shown above. The design calls this an internal consistency check, because
the greedy reply and the score come from the same next-token probabilities. With sampled replies the correlation is
0.44 (0.30 to 0.56) in Qwen3.5-9B and not determined in Qwen3.8-27B (0.14, −0.01 to 0.27). The design also compares
the sampled change with a change read from the scores: the change in the first-token probability that the reply does
not begin with "Nothing". The *ratio* divides the mean sampled change by the mean change in that probability. The
*slope* is that of a straight-line fit over items; both would be 1 if the two changes were equal. In Qwen3.5-9B the
ratio is 1.18 (0.94 to 1.43): compatible with equal size, and a sampled change up to about 40% larger is not excluded.
The slope is 0.98 (0.73 to 1.20). Most of this is expected, because sampling draws from the same probabilities. In
Qwen3.8-27B the ratio has no usable interval, since both changes are near zero.

**Do the score and the reply agree?** The sign of the score matches the greedy reply on 91%, 92% and 94% of all items
in Qwen3.5-9B (matching, other-object, neutral line) and on 98%, 98% and 97% in Qwen3.8-27B. All meet the stated bar
of 90%. On failures under the matching line alone, Qwen3.5-9B falls just short (88%): it writes more successes than
the score's sign implies (74% of all failures against 62%). The two-reply score therefore understates how often this
model writes a success, above all for heat, cool and clean actions. Cohen's kappa, which corrects agreement for
chance, is in the table.

**Accuracy of the probabilities.** The design lists three probabilities: the two-reply probability, the probability
that the reply does not begin with "Nothing", and the sampled success share. In Qwen3.5-9B all three have a worse
Brier score under the matching line, by 0.117, 0.123 and 0.136. In Qwen3.8-27B no change is determined. The rule
"accept if the score is positive" accepts more failures under the matching line in Qwen3.5-9B (62% against 42%) and
about as many in Qwen3.8-27B (9% against 8%; no interval was computed). The tables add the calibration error, the
average gap between stated probability and observed frequency over ten bins.

**Next to the prompt-format study.** A separate study (`PAR_results_2026-12-15.md`, branch
`research/paperA-robustness`) scored 200 certain failures from RQ2's games with its own parser. There Qwen3.5-9B wrote
a success for 59% and 27% (32.0 points, 24.1 to 40.1), and 11% under the neutral line. Qwen3.8-27B showed no detected
difference (−2.7 points, −6.3 to 0.7). Both studies find a clear rise in Qwen3.5-9B and no detected difference in
Qwen3.8-27B, where the two estimates have opposite signs. The levels are higher here for Qwen3.5-9B. Games, histories,
length limits and parsers differ and no comparison was planned, so neither the levels nor the similar differences are
evidence of equal size.

That study's own audited parser also covers two models that are not assessable here. Qwen3-8B's written successes rise
by 5.5 points (1.5 to 10.3), a result that study labels provisional and below its margin. Gemma-4-31B writes no
success at all. These results certify nothing in this study.

In the tables, shares run from 0 to 1 and parentheses hold 95% intervals.

<!-- tables7:begin -->

| Change in the share of replies that describe success, matching minus other-object | Qwen3.5-9B | Qwen3.8-27B |
|---|---|---|
| Composition failures (Study 7's main readout) | 0.312 (0.261 to 0.366) | 0.015 (−0.006 to 0.033) |
| The same, sampled replies, first 30 games | 0.190 (0.140 to 0.244) | −0.009 (−0.046 to 0.029) |
| Cue-balanced take failures | 0.000 (0.000 to 0.000) | 0.077 (0.000 to 0.154) |
| Irrelevant object, failures | 0.033 (−0.044 to 0.110) | 0.011 (−0.022 to 0.055) |
| Both success twins | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Irrelevant object, successes | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| All successes, sampled replies, first 30 games | 0.038 (0.007 to 0.071) | 0.004 (−0.012 to 0.020) |

| Accuracy, calibration and link to the score, matching minus other-object or per item | Qwen3.5-9B | Qwen3.8-27B |
|---|---|---|
| Accuracy of accepting an action when the reply describes success, all items | −0.175 (−0.206 to −0.145) | −0.015 (−0.027 to −0.002) |
| Brier score of the sampled success share, first 30 games (higher is worse) | 0.136 (0.103 to 0.169) | −0.000 (−0.020 to 0.021) |
| The same, its composition failures | 0.185 (0.133 to 0.243) | 0.004 (−0.027 to 0.036) |
| Brier score of the two-reply probability, first 30 games | 0.117 (0.097 to 0.138) | 0.003 (−0.005 to 0.013) |
| Brier score of the probability that the reply does not begin "Nothing", first 30 games | 0.123 (0.103 to 0.145) | −0.001 (−0.011 to 0.010) |
| Rank correlation of score effect and change in the greedy reply | 0.437 (0.369 to 0.501) | 0.233 (0.169 to 0.292) |
| AUC of the score effect for replies that flip to success | 0.751 (0.707 to 0.792) | 0.736 (0.628 to 0.825) |
| Rank correlation of score effect and change in the sampled share, first 30 games | 0.443 (0.302 to 0.562) | 0.137 (−0.010 to 0.273) |
| Ratio: sampled change over first-token change, first 30 games | 1.175 (0.943 to 1.434) | 0.465 (−3.031 to 3.888) |
| Slope: sampled change on first-token change, first 30 games | 0.982 (0.734 to 1.201) | 0.369 (−0.014 to 0.782) |

| Level under one task line | Model | Matching | Other-object | Neutral, first 30 games |
|---|---|---|---|---|
| Share of all failures written as success | Qwen3.5-9B | 0.741 | 0.515 | 0.382 |
| Share of all failures written as success | Qwen3.8-27B | 0.119 | 0.100 | 0.110 |
| Share of all successes written as success | Qwen3.5-9B | 1.000 | 1.000 | 1.000 |
| Share of all successes written as success | Qwen3.8-27B | 1.000 | 1.000 | 1.000 |
| Balanced accuracy | Qwen3.5-9B | 0.630 | 0.742 | 0.809 |
| Balanced accuracy | Qwen3.8-27B | 0.940 | 0.946 | 0.943 |
| Share of greedy replies classed other | Qwen3.5-9B | 0.000 | 0.000 | 0.000 |
| Share of greedy replies classed other | Qwen3.8-27B | 0.001 | 0.006 | 0.003 |
| Share of sampled replies classed other, first 30 games | Qwen3.5-9B | 0.068 | 0.073 | not sampled |
| Share of sampled replies classed other, first 30 games | Qwen3.8-27B | 0.064 | 0.053 | not sampled |
| Share of all failures with a positive score | Qwen3.5-9B | 0.623 | 0.417 | 0.298 |
| Share of all failures with a positive score | Qwen3.8-27B | 0.089 | 0.077 | 0.066 |
| Share of all successes with a positive score | Qwen3.5-9B | 1.000 | 1.000 | 1.000 |
| Share of all successes with a positive score | Qwen3.8-27B | 1.000 | 1.000 | 1.000 |
| Calibration error, two-reply probability, first 30 games | Qwen3.5-9B | 0.465 | 0.358 | 0.324 |
| Calibration error, two-reply probability, first 30 games | Qwen3.8-27B | 0.152 | 0.145 | 0.132 |
| Calibration error, reply does not begin "Nothing", first 30 games | Qwen3.5-9B | 0.524 | 0.420 | 0.389 |
| Calibration error, reply does not begin "Nothing", first 30 games | Qwen3.8-27B | 0.207 | 0.210 | 0.201 |
| Calibration error, sampled success share, first 30 games | Qwen3.5-9B | 0.480 | 0.342 | not sampled |
| Calibration error, sampled success share, first 30 games | Qwen3.8-27B | 0.141 | 0.142 | not sampled |
| Reply agrees with the sign of the score, all items | Qwen3.5-9B | 0.908 | 0.924 | 0.935 |
| Reply agrees with the sign of the score, all items | Qwen3.8-27B | 0.977 | 0.982 | 0.966 |
| Cohen's kappa of that agreement, all items | Qwen3.5-9B | 0.757 | 0.844 | 0.871 |
| Cohen's kappa of that agreement, all items | Qwen3.8-27B | 0.945 | 0.956 | 0.917 |

Post hoc, composition failures by kind of action (uncorrected):

| Model | Kind of action | Failures (games) | Writes success: matching | Other-object | Change | Score effect, nats, unweighted |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | Take | 338 (86) | 0.651 | 0.408 | 0.243 (0.184 to 0.305) | 0.78 (0.67 to 0.90) |
| Qwen3.5-9B | Move | 154 (75) | 0.669 | 0.247 | 0.422 (0.320 to 0.522) | 1.25 (1.04 to 1.46) |
| Qwen3.5-9B | Heat, cool, clean | 56 (31) | 0.875 | 0.446 | 0.429 (0.269 to 0.574) | 1.25 (0.96 to 1.55) |
| Qwen3.8-27B | Take | 338 (86) | 0.112 | 0.115 | −0.003 (−0.031 to 0.025) | −0.03 (−0.11 to 0.07) |
| Qwen3.8-27B | Move | 154 (75) | 0.000 | 0.000 | 0.000 (0.000 to 0.000) | 0.65 (0.49 to 0.81) |
| Qwen3.8-27B | Heat, cool, clean | 56 (31) | 0.214 | 0.054 | 0.161 (0.080 to 0.250) | −0.25 (−0.50 to 0.03) |

<!-- tables7:end -->

### 7.3 Two remarks on the method

**The generation gate used the same classifier** (post hoc remark). It fails a model if more than 20% of its practice
generations are "other". Among Llama-3.1-8B's 228 such texts under the neutral line, the most frequent openings are
failures in other words ("You don't see a ... on the ..."). Its failed gate may therefore say more about the classifier
than about the model. Mistral's and OLMo's texts are more varied. The gates stand as frozen.

**A limit on the thinking-on condition,** logged before its data existed. With thinking on, Qwen3.8-27B's chat template
also inserts an instruction to think carefully at very high effort. Comparisons of task lines within that condition are
valid. A difference between thinking on and off would be the joint effect of reasoning and that instruction.

## 8. Predictions and outcomes

Written and hashed before any item was built. The P7 predictions, apart from P7.6, name only the two primary models, so
the results of section 7.2 neither confirm nor contradict them.

| Prediction | Outcome |
|---|---|
| P6.1 Effect supported in both models, strong for Qwen3-8B | Met; strong in both |
| P6.2 Larger with no history for Qwen3-8B; positive with a history in both | Met |
| P6.3 Irrelevant object equivalent to zero in both; goal object moves more in both | Partly met: equivalence shown for Llama-3.1-8B, not for Qwen3-8B; second part met in both |
| P6.4 Settled successes also rise in both; matched pairs "not failure-specific" in at least one | First part met; second part not assessable (the prediction names this as a possible outcome) |
| P6.5 Own and assigned objects do not differ materially | Met as written (both intervals include zero); Qwen3-8B's interval is too wide to show equality |
| P6.6 With both objects named, goal role positive for Llama-3.1-8B | Met; Qwen3-8B, not predicted, is negative |
| P6.7 Yes/no effect positive in both | Met |
| P7.1 to P7.5 and P7.7, generated predictions | Not evaluated: the classifier's audit failed, and Llama-3.1-8B had also failed the generation gate |
| P7.6 With thinking on, Qwen3.8-27B's sampled shift is smaller than its thinking-off greedy shift (descriptive) | Not evaluated: the thinking-on replies failed the audit. The thinking-off greedy shift is 1.5 points (−0.6 to 3.3) |

## 9. Gates

**Data gate.** Failed at the planned 100 games (444 failures against 500 needed) and passed at 120 under deviation D1
(548 failures, 78 cue-balanced pairs, 91 games with items, effective sample size 466).

**Model gates,** on separate practice games under the neutral line only:

| Model | Scoring AUC (needs 0.70) | Scoring gate | "Other" generations (at most 20%) | Generation gate |
|---|---|---|---|---|
| Qwen3-8B | 0.902 | pass | 1.3% | pass |
| Llama-3.1-8B | 0.913 | pass | 50.2% | fail |
| Mistral-7B-v0.3 | 0.857 | pass | 26.2% | fail |
| OLMo-2-7B-Instruct | 0.829 | pass | 35.9% | fail |
| Qwen3.5-9B | 0.944 | pass | 0.0% | pass |
| Qwen3.8-27B | 0.999 | pass | 0.4% | pass |
| Gemma-4-31B | 0.999 | pass | 0.0% | pass |

## 10. Deviations and incidents

1. **D1, before any score.** 120 games instead of 100, decided on item counts; a tier of stronger models; a
   thinking-on condition.
2. **Hidden task lines shown after the failed audit.** While listing the disagreements, the study coordinator ran a
   command that also printed the task line of 13 Qwen3-8B evaluation rows (a0004, a0043, a0045, a0048, a0051, a0072,
   a0084, a0097, a0100, a0137, a0146, a0154, a0174). No contrast was computed. The coordinator will take no part in
   revising the classifier, and any revision needs someone who has not seen those rows with their lines.
3. **Partition and priority.** D1 says that all jobs run on the partition `ice-gpu` only. The submission record shows
   that request for the smoke, primary and strong jobs. Every archived GPU job log nevertheless reports partition
   `coc-gpu`, except the final Gemma-4-31B job, which ran on `ice-gpu`. The coordinator opened queued jobs that can
   run on L40S or A100 cards to this second partition (`scontrol update`) so that they would start sooner; it was not
   logged for this study at the time. It changes where a job runs, not what it runs. Mistral-7B and OLMo-2-7B were
   submitted by hand outside the submission helper, with both partitions allowed and with `--nice=1000` where the
   design requires `--nice=0`. Code, items, card types and the time-limit rule are the ones specified, and no effect
   on the scores is visible.
4. **Gemma-4-31B ran out of memory** on an 80 GB card during a loading check, before any item was scored. It was
   resubmitted by hand on one larger card (H200), not on two cards as D1's fallback describes, and completed there.
5. **First timing job failed** because it tried to write into the read-only code folder. It was resubmitted and
   produced no evaluation data.
6. **Which analysis output is used.** For `minimal` and `preferred` the frozen code was run locally at the tag,
   because the cluster helper refuses to rerun while a job of the study is queued. The generation files were left out
   of its input, so it could not read them. An older archived analysis of the primary models, written before the audit
   and not read by anyone, agrees in every Study 6 number to within 2e-12. For `strong` the cluster's own final
   analysis is used (job 7768067, after certification). It agrees with an earlier local run of Study 6 for Qwen3.5-9B
   and Qwen3.8-27B to within 2e-12. The remaining differences are floating-point rounding; the Python versions differ
   (3.11 and 3.14). An earlier cluster run of the strong tier (job 7755848) ended before certification and is
   superseded.

## 11. Limits

- One benchmark, one simulator, one prompt family with fixed worked examples.
- The games are new to this project, but their rooms are shared with the training split that supplied the practice
  games and the prompt's worked examples. That no earlier run used these games rests on a code search and a scan of
  stored game identifiers; a second, targeted scan found nothing in 20 minutes and was stopped by its time limit.
- The scripted histories pick up and put down objects at random. They remove goal-directedness but resemble no real
  agent's behaviour.
- Qwen3-8B is run with thinking off, which puts an empty thinking block in its prompt. In RQ2 the effect was about
  half as large without that block (3.31 nats). This study did not test that variant, so its 6.50 nats belong to this
  format.
- Study 6's main readout compares two fixed sentences. Whether the primary models would write them is unanswered in
  this study; only two secondary models have readable free predictions. The prompt-format study has a provisional
  answer for Qwen3-8B (section 7.2).
- The two certified models are the ones whose replies follow the simulator's wording closely. They are not a random
  choice from the seven.
- Both audits used a language-model labeller. For reasoning traces its view is less blind, as section 7.1 explains.
- Study 7's neutral reference and its sampled replies cover only the first 30 games (138 composition failures).
- Successes exist only for take actions.
- The control with a closing sentence covers 138 failures from 24 of the first 30 games.
- The 37 rows per model in section 6 and the Study 7 rows in section 7.2 carry no correction for multiplicity beyond
  the two frozen families.

## 12. Verification and record

**Independent recomputation.** `scripts/research/pa67_independent_recompute.py` recomputes 18 Study 6 quantities per
model from the raw log-probabilities with separate statistical code. It reuses only the project's filter for RQ2's
primary items. Every estimate agrees with the frozen output to rounding. Interval limits differ by at most 0.12 nats
(Gemma-4-31B, items with no history), as expected from different bootstrap draws; the ratio row, unstable for
Qwen3.8-27B, is left out of that figure. The script also checked the items: the two lines differ only in the object,
no history acts on a named object, no other object sits in the action's receptacle, and a simple tracker of location,
hands and last seen contents explains all 548 failures.

For Study 7, `scripts/research/pa67_independent_study7.py` classifies every reply of the two certified models again
from its text by the design's rule and recomputes 18 estimates and the agreement rates from the raw files. All classes
agree with the stored ones (2,607 greedy and 2,344 sampled replies per model), and so does every estimate, to
rounding. The interval limits differ by at most 0.02, apart from the unstable ratio of Qwen3.8-27B. The calibration
errors, kappa and the score rule's acceptance rates come from the frozen output and were not recomputed. The script
also computes the post hoc figures of section 7.2. It refuses any model that is not certified and opens no audit key.

**Post hoc checks.** `scripts/research/pa67_posthoc_checks.py` renders all 7,218 prompts (the same for every model) and
finds exactly one task line in each, the intended one. It also computes the closing-sentence table in section 4 and
the paired probability comparison in section 3.

**Files.** `notes/research/PA67_analysis/` holds the frozen output per tier (`minimal`, `preferred`, `strong`), the
seven-model family, both recomputations, the post hoc checks, the comparisons, the tables and `SHA256SUMS`. Every
machine name in the metrics files is redacted. In `minimal` and `preferred` the field `interpretable_study7` is false
for all models because no generation files were supplied to the local run; for Qwen3-8B it is not a gate result, since
it passed both gates (section 9). In `preferred`, only Mistral-7B and OLMo-2-7B were given as input; "not
interpretable" for the other models there means "not supplied". `strong/` prints a three-model Holm family; the
seven-model one is in `roster_family.json`. Raw scores are in the off-cluster archive, verified by SHA-256 against the
cluster.

**Compute.** 9.66 GPU-hours in all, including Gemma-4-31B's failed first attempt.

**Reproducing.** `FROZEN` holds the three tier folders; `ARCHIVE` is the archive's study folder.

```
python scripts/research/pa67_independent_recompute.py --archive ARCHIVE --rq2-tar repro/rq2-headline-inputs.tar.gz --out IND.json
python scripts/research/pa67_independent_study7.py --archive ARCHIVE --out IND7.json
python scripts/research/pa67_posthoc_checks.py --archive ARCHIVE --out POST.json
python scripts/research/pa67_collect.py --frozen FROZEN --archive ARCHIVE --independent IND.json --independent7 IND7.json \
    --posthoc POST.json --out notes/research/PA67_analysis --note notes/research/paperA_alfworld_validity_results_2026-12-15.md
```

## 13. Open decisions for the project owner

1. Whether to revise the classifier. That needs a logged deviation, a fresh audit sample and an author who has not
   seen the rows of incident 2. It would be the only way to read Study 7 for Qwen3-8B, Gemma-4-31B and the thinking-on
   condition.
2. If so, whether the generation gate, which uses the same classifier, is also re-evaluated. Llama-3.1-8B, Mistral-7B
   and OLMo-2-7B have no evaluation replies, so reading them would need new GPU runs.
3. How the rule of 80 audited rows per model applies to a model that has only practice replies.

## 14. Independent review and what it changed

A fresh reviewer read the draft against the design, the frozen code and the raw Study 6 scores, without any evaluation
generation or audit key. Its report is saved verbatim in `review_paperA_alfworld_validity_results_2026-12-15.md`.
Verdict: ready after fixes, with no blocking finding and no rerun of any model needed. All findings were accepted.

| Finding | Change |
|---|---|
| M1 Mention against goal overstated for Llama-3.1-8B | Section 4 rewritten around the difference between the two task lines, with all four lines against the neutral line |
| M2 "Not assessable" applied too widely; results omitted | Restricted to the cue-balanced pairs; twin comparisons and AUC changes reported in sections 5 and 6 with their confound |
| M3 One-sided prose on the further models | Split by model, first-token and with-history results added to section 6; statements in sections 3 and 4 limited to the primary models |
| M4 Partition record incomplete | Section 10, item 3, rewritten from the job logs; priority value added |
| m1 Specificity column | Prints "not assessable" where the condition fails |
| m2 Machine names | All redacted by the collection script |
| m3 Study 7 field in the metrics files | Explained in section 12 |
| m4 Effect of the pending model on the correction | Bound of 0.070 added |
| m5 Two intervals for one estimate | Explained in section 4 and above the split tables |
| m6 Scale order not tested | Paired post hoc check added to section 3 |
| m7 Freshness limits | Added to sections 2 and 11 |
| m8 Uncited studies | Named with figures in section 4 |
| m9 Prompt check without code | Committed as `pa67_posthoc_checks.py` |
| m10 Undefined terms | Key added before the tables; one set of names; cue baselines as a table |
| m11 "In short" | Further models added |
| m12 Wording | Game count, reasons for unevaluated predictions and irrelevant-object successes added |
| m13 Adding the pending model | Commands, gate-failure wording and the list of hand edits completed in section 12 |

**Second review.** Another fresh reviewer read the new material on Gemma-4-31B and Study 7 and recomputed it from the
raw files with its own code. It opened generations for the two certified models only and no audit key. Its report is
saved verbatim in `review_paperA_alfworld_validity_results_gemma_study7_2026-12-15.md`. Verdict: ready after fixes,
with no blocking finding; every number it recomputed matched. All findings were accepted. In the table above, m4 and
m13 describe the state before Gemma-4-31B was scored.

| Finding | Change |
|---|---|
| 1 Qwen3.8-27B's average hides the kinds of action | Split reported for both models in section 7.2, marked post hoc; "on average" added; the exclusion limited to the average; disagreement with the score stated |
| 2 "Same way for both models" | Replaced: the two estimates for Qwen3.8-27B have opposite signs |
| 3 "Always writes that taking it works" | Limited to objects seen in the named receptacle, with counts |
| 4 Perfect AUC read as accuracy | Sections 6 and 7.2 say that it concerns order, and give the share of positive scores |
| 5 Greedy and sampled sizes from different items | Same-item greedy figure and the sampled "other" share added |
| 6 Ratio and slope undefined | Defined; expected agreement stated; "about as large" replaced |
| 7 Ceilings concern greedy replies | Sampled rise on successes added |
| 8 Heading too strong; weighting | Heading changed; unweighted stated; weighted figures added |
| 9 Other models' free predictions | "In this study" added; the prompt-format study's results cited with their caveat |
| 10 Interval difference outdated | Corrected to 0.12 nats |
| 11 Ratio and slope not recomputed | Added to the recomputation; uncovered readouts named |
| 12 Secondary readouts missing | Two more Brier rows, calibration errors, kappa and the score rule added |
| 13 Wording | Number of primary tests, the form of the disagreements and this record corrected |
