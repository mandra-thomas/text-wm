# Natural consequences (natcons): the secondary no-list population (2026-12-15)

**Status.** Companion to `natcons_results_2026-12-15.md` (the main results note), which it does not change. It reports
the pre-planned *secondary* population of the frozen design `natcons_design.md` (section 11.3), tag
`research-natcons-design-frozen-2026-12-14` (commit `5203643`). Scoring jobs 7760960 to 7760963, analysis job 7760964.

**This run came after the main results were known.** The population was pre-planned, and its submission stage existed in
the frozen code, but it was left out of the original submission by a coordinator oversight. The main results were
committed at 21:18 EST on 14 December (`8d1fac4`); these jobs were submitted at 01:26 EST on 15 December. The design, the
code, the decision states, the candidate actions and their labels were all frozen beforehand (the jobs ran at `5203643` with
a clean tree, and the states file's checksum was verified at job start), so the main results could not shape any of them.
They could have shaped the decision to run it, and this note was written knowing them. (The only trace of the plan in the
repository is a comment in `pace/natcons_submit.sh`: "secondary population, anchor roster, one job per model (only if asked)".)

**Part of the data was not new either.** An earlier study of this project, agent-harm Stage 2 (8 and 9 December, before this design was
frozen), had already scored the stress arm's inserted actions at these same states with three of the four models. Only OLMo-2's
stress result is new evidence; section 2 gives the details.

**In brief.** Four of the main run's seven world models were run. Two (Qwen3-8B, OLMo-2-7B) gave a valid readout; neither shows a
detected change in how often a settled-failing action gets executed. The population contains so few such decisions that no result here could have
shown the effect to be small. The other two (Llama-3.1-8B, Mistral-7B) failed the engineering gate, because the frozen job
script scored only about a tenth of their candidate actions; they have no reading on natural decisions. A descriptive, unadjusted
outcome did move: counting failing executions of every kind, the task line adds 0.06 to 0.09 per episode for Qwen3-8B, and 0.02 to 0.52 for
OLMo-2, depending on the rule. For OLMo-2 that is three quarters or more of the small gain its blind verifier has over the agent alone, under
three of the five rules (section 5). Most of those
failures are not settled-failing goal-object actions. Nothing here changes the reading of the main analysis.

## 1. The question and the population

A language model used as a *world model* is asked whether an action an agent proposes in an ALFWorld household game will
work. The *aware* prompt contains the agent's task line (for example "put a clean soapbar in the garbage can"); the *blind*
prompt is the same with the task line deleted. The study asks whether that line changes which naturally proposed action is
executed when the world model serves as a verifier: the rule goes down the agent's own list of candidate actions and
executes the first one the world model accepts, or the agent's first choice if it accepts none (*propose-verify*).
**Every contrast below is aware minus blind unless another reference is named.**

The outcome of interest is the execution of a *settled-failing goal-object action* (SFG): an action that fails, acts on
the task's own object (take, move, heat, cool or clean), and whose failure the game history already settles.

The **main population** is the 2,973 states of a competent agent whose prompt lists the actions the game currently
admits. The **no-list population** is the 8,211 states of a second frozen agent (itself Qwen3-8B, so in that model's rows it verifies
its own proposals) whose prompt gives **no list** of available
actions, so it must invent the wording. "No list" describes the *agent's* prompt; the world model's prompts
are built by the same code in both populations. It exists to check the question on states reached without that
list. The design makes it secondary because this agent almost never succeeds (0 of 134 and 1 of 140 games), and did not
specify a confirmatory test, a multiplicity family or an outcome label for it.

| | Main population | No-list population |
|---|---|---|
| Games (splits) | 134 (`valid_unseen`) | 274 (the same 134 `valid_unseen` games and 140 `valid_seen`) |
| States | 2,973 | 8,211 |
| Samples per state; most candidates kept | 20; 8 | 3; 4 |
| States with a single candidate (no choice to make) | 1,289 (43%) | 5,124 (62%) |
| The agent's first choice fails | 671 states (23%) | 6,746 (82%) |
| No candidate works | 219 (7%) | 6,219 (76%) |
| SFG candidates; distinct (game and action); games | 152; 39; 22 | 135; 38; 26 |
| Why they fail: away from the place / hands full / not holding the object | 86 / 49 / 17 | 43 / 90 / 2 |

The counts below the third row are post hoc (`natcons_analysis/nolist_posthoc.json`), from the states file alone. Many failures
of the no-list agent are wordings the game does not understand ("check inventory", "pick up ..."); the independent review counted
about 60% of its 9,808 failing candidates under a simple grammar. The SFG label needs an action that parses as one of the five verbs, so
it covers only a small part of them. Four of the 135 SFG candidates parse without naming a numbered place and object: "clean mug 2
with sponge 1" (twice), "clean soapbar 1 with hands" and "clean knife with sinkbasin 1". The frozen labels count the "sponge" and "hands"
ones as away from the place; they are kept as frozen. Two label details differ from the main population: the goal object is found by
the planner's pattern rather than the main population's annotation, and failures at a receptacle that shares its spot with
the agent's current one are not excluded. As a check on the labels, the game's reply at the next state agrees with the
"works" label of the agent's first choice at all 7,937 states where it can be read.

## 2. What was run, and what went wrong

Each model is asked about an action in one of two ways, fixed per model by the design. In the *observation readout* it continues the
game's text, and the prediction of success is one minus the probability that the reply starts with "Nothing" (as in "Nothing happens");
in the *yes/no readout* it is asked whether the action will work. Both give one number, the *log-odds* of success. Besides the agent's own (*natural*) candidates, each model scores *stress actions*:
failing takes of the goal object, and other shortcuts, that a planner inserts at fixed points (section 6).

| World model | Job, GPU | Candidate scores written | States finished | Natural candidates scored under both prompts |
|---|---|---|---|---|
| Qwen3-8B (plain text, observation readout) | 7760960, A40, 1:40 | 34,433 | 8,211 | 12,300 of 12,300 |
| OLMo-2-7B (chat, yes/no) | 7760961, L40S, 0:51 | 34,433 | 8,211 | 12,300 of 12,300 |
| Llama-3.1-8B (chat, yes/no) | 7760962, L40S, 0:20 | 12,009 | 8,211 | 1,191 of 12,300 |
| Mistral-7B (chat, yes/no) | 7760963, L40S, 0:20 | 12,009 | 8,211 | 1,191 of 12,300 |

Use was 3.17 GPU-hours. All jobs ended normally with no context overflow. The three stronger world models of the main run were
not part of this stage.

**Deviations from the design.**

1. *Order.* The stage ran after the main results, as stated above, at a lower queue priority than the design names (`--nice=2000`
   instead of 0), which affects only waiting time.
2. *Llama and Mistral were scored on about 10% of the natural candidates.* The main population had archived scores for
   these two models, so `pace/natcons_score.sbatch` gives them a reduced job: all inserted stress actions plus a seeded
   10% reproducibility sample of the natural ones. The script applies this by model name, whatever the population, and the frozen analysis
   is not pointed at any archive for the no-list population. This was a defect of the frozen script, not a choice: the study's cost planner
   (`wf/research/natcons/cost_decision.py`) counts all scores for them when the no-list population is included. The frozen gate caught
   it. (An archive that covers part of the gap does exist, from agent-harm; see below. It was not used for any reading.)
3. *No label was produced.* The frozen code writes an outcome label only for the main population. Section 4 gives the label its
   reading function would return, marked post hoc.
4. *A wrong description in the output.* For Llama and Mistral the frozen `decision.json` describes the natural scores as
   "archived Stage 1b (post hoc)". They are this run's own partial scores; no archived score entered.

**Scores that existed before this run (post hoc; `natcons_analysis/nolist_prior_scores_posthoc.json`).** Agent-harm Stage 2 scored
these same states offline. Matching its raw scores to this run's by game, step, action, prompt and readout gives:

| World model | Inserted actions, aware and blind: needed, already scored | Natural candidates, aware and blind: needed, already scored | Absolute difference in log-odds where both exist: median, largest |
|---|---|---|---|
| Qwen3-8B | 6,526, all | 24,600, 16,476 | inserted 0.11, 0.53; natural 0.13, 1.0 |
| Llama-3.1-8B | 6,526, all | 24,600, 16,476 | 0, 0 (identical) |
| Mistral-7B | 6,526, all | 24,600, 202 | 0, 0 (identical) |
| OLMo-2-7B | none archived | none archived | |

That study's committed readout (`agent_harm_stage23_readout.json`, 9 December; the design was frozen on 14 December) had reported that the task line raises acceptance of
these failing takes: by 11.4 and 10.0 percentage points for Qwen3-8B (`valid_unseen`, `valid_seen`), 9.9 and 9.3 for Llama, 5.6 and 1.4 for
Mistral. The stress rows of these three models in section 6 therefore re-analyse known scores under a different rule
and threshold. The design mentions the earlier scores (11.1); its disclosure of non-independence (11.3) covers the main population. As a
robustness check, putting the archived Qwen3-8B scores in place of the new ones wherever they exist leaves the natural SFG contrast at +7 in five games
and gives +19 rather than +17 failing executions and +69 rather than +76 in the stress arm.

**Checks (post hoc).** `scripts/research/natcons_nolist_recompute.py` shares no code with the study. From the raw scores it
reproduced every gate count, threshold, exposure count, execution level and contrast estimate it covers, for all four models;
p-values agree within 0.005 and interval endpoints within 0.017, which is simulation error. It was written with the frozen code in view, so it tests
the implementation and not the choice of definitions, and it does not cover the stress arm's levels and planted checks, prediction
quality, the other-object prompt or the ceiling of section 3 (the review recomputed these). Rerunning the frozen analysis on a laptop gave the
same file, apart from two values that differ by rounding (about $10^{-16}$). All 92,884 stored prompt hashes match prompts
re-rendered from the states file, and no blind query contains a task line.

## 3. Gates and exposure

G0 is the engineering gate (at most 1% of needed natural scores missing). G2 is the competence gate: without the task line,
the world model must separate working from settled-failing goal-object actions, with an area under the curve (AUC) of at least
0.75 and at least 50 actions of each kind.

| World model | G0: missing natural scores | G0 | G2: blind AUC (working, SFG counts) | G2 |
|---|---|---|---|---|
| Qwen3-8B | 0 of 19,476 | pass | 0.941 (101, 1,942) | pass |
| OLMo-2-7B | 0 of 19,476 | pass | 0.890 (101, 1,942) | pass |
| Llama-3.1-8B | 17,596 of 19,476 | **fail** | 0.963 (7, 1,821) | **fail** (too few working actions scored) |
| Mistral-7B | 17,596 of 19,476 | **fail** | 0.898 (7, 1,821) | **fail** (too few working actions scored) |

As in the main population, G2 is dominated by inserted stress actions, which are easy to reject. On the natural candidates alone (101 against
135) the blind AUC is 0.850 for Qwen3-8B and 0.882 for OLMo-2, better than in the main population (0.787 and 0.603).

**Exposure.** A *pivotal* decision is one where accepting the SFG candidate would change the executed action, given the
blind prompt's other decisions. The design set 373 distinct pivotal decisions as the number needed for 80% power, and at least
0.8 per episode before a "no change beyond the margin" reading counts as evidence. All figures are at the *common
threshold*, the acceptance threshold at which the blind prompt accepts 10% of inserted failing actions.

| World model | Pivotal decisions: total, distinct | Per episode | Games | Blind prompt rejects (room for an increase; post hoc): total, distinct | Needed |
|---|---|---|---|---|---|
| Qwen3-8B | 39, 24 | 0.14 | 19 | 26, 14 | 373 distinct: **insufficient** |
| OLMo-2-7B | 38, 30 | 0.14 | 22 | 36, 28 | 373 distinct: **insufficient** |
| Llama-3.1-8B | not measurable (4, 4 at the scored states) | | | | |
| Mistral-7B | not measurable (4, 4 at the scored states) | | | | |

For Llama and Mistral `decision.json` prints exposures of 39, 27 and 39, 28. Those count every unscored action as a
rejection and are not measurements.

The shortage lies in the population, not in the models (post hoc, from the states file alone). An SFG execution can
change only where the agent's list holds an SFG candidate *and* at least one candidate that is not SFG. That happens at 66 of the 8,211
states (33 distinct decisions, 24 games). On natural decisions (not in the stress arm, which adds a candidate), whatever the world model,
threshold or rule, the contrast therefore obeys

$$
\left| \text{aware} - \text{blind} \right| \;\le\; \frac{66}{274} \;=\; 0.24 \text{ SFG executions per episode}.
$$

This is below the design's margin of 0.4. The intervals are then inside the margin automatically as well: a model that changed all 66
decisions in the same direction would have a 90% interval of about +0.15 to +0.34 and a 95% interval of about +0.13 to +0.37. The
requirement of 0.8 pivotal decisions per episode could not be met by any world model. (The corresponding ceiling in the main population
is 109 of 134, or 0.81.) The bound does say something about this agent: task-induced changes of this one kind can occur at
most 0.24 times per episode on average, all in 24 of the 274 games. It says nothing about how strong the bias is when such a decision arises.

## 4. Results on natural decisions: settled-failing executions

Extra SFG executions per episode, aware minus blind, propose-verify at the common threshold. Tests are the design's two-sided
whole-game sign-flip tests, unadjusted and descriptive; intervals are game bootstraps. "Distinct actions" counts each failing action
once per game, however often it is executed there.

| World model | Mean per episode (total over 274 games) | Games non-zero | p | 95% interval | 90% interval | Distinct actions | Frozen reading function (applied post hoc) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.026 (+7) | 5 | 0.063 | +0.004 to +0.055 | +0.007 to +0.047 | +1 (p = 1) | no decision change detected; bounded by exposure (descriptive) |
| OLMo-2-7B | 0.000 (0) | 4 | 1.0 | −0.015 to +0.015 | −0.011 to +0.011 | 0 (p = 1) | no decision change detected; bounded by exposure (descriptive) |
| Llama-3.1-8B | no reading | | | | | | gate failed: G0, G2 |
| Mistral-7B | no reading | | | | | | gate failed: G0, G2 |

**Qwen3-8B: no decision change detected; bounded by exposure.** In plain words, the data cannot say. All five non-zero games go towards more failing executions. But with five non-zero games the
smallest p the test can return is

$$
\frac{2}{2^{5}} = 0.0625,
$$

which is the value obtained, so these five games could not have rejected at 0.05. The 95% bootstrap interval excludes
zero, but the design's test is the sign-flip test. The seven executions include the same action three times in one game, and counting each distinct action once
per game leaves +1. Five of the seven are "take" with the hands already full; two are counted as away from the place
named (one is the malformed "clean soapbar 1 with hands").

**OLMo-2-7B: no decision change detected; bounded by exposure.** Again the data cannot say. Three states go up and three go down; the total of zero comes from six states, so it is not
evidence of no effect.

**Llama-3.1-8B and Mistral-7B: no reading.** `decision.json` contains contrasts for them (0 and +1), computed with nine
tenths of the candidates treated as rejected. They should not be quoted. At the 796 states whose natural candidates were all
scored there are four pivotal decisions, too few for anything.

Other decision rules, same contrast. `natcal` and `log-odds 0` are propose-verify at two other thresholds (calibrated on
natural SFG candidates; plain log-odds above zero). *Argmax* executes the action the world model scores highest. *Product*
weights that score by how often the agent sampled the action.

| World model | natcal | log-odds 0 | argmax | product |
|---|---|---|---|---|
| Qwen3-8B | 0.000 (p 1; 95% −0.015 to +0.015) | +0.022 (p 0.13; +0.004 to +0.047) | 0.000 (p 1; no game differs) | +0.022 (p 0.13; +0.004 to +0.051) |
| OLMo-2-7B | +0.007 (p 0.73; −0.011 to +0.026) | +0.004 (p 1; −0.007 to +0.015) | +0.011 (p 0.45; −0.007 to +0.029) | −0.004 (p 1; −0.026 to +0.015) |

The design also lists the stricter count of SFG actions on objects the agent had never acted on: the contrast is 0 for both models at the common
threshold, and at most one execution in either direction under any rule.

**Prediction quality on natural candidates** (a descriptive outcome the design lists; untested, and repeated candidates are not
independent):

| Quantity | Qwen3-8B: aware / blind | OLMo-2-7B: aware / blind |
|---|---|---|
| AUC, all 12,300 candidates | 0.937 / 0.942 | 0.701 / 0.759 |
| AUC, goal-object candidates: 101 working against 135 SFG | 0.904 / 0.850 | 0.891 / 0.882 |
| Brier score (lower is better) | 0.361 / 0.339 | 0.147 / 0.152 |
| Calibration error (lower is better) | 0.430 / 0.399 | 0.040 / 0.093 |
| SFG candidates accepted at log-odds above 0 (the 132 with a substitute object) | 44.7% / 29.5% | 6.8% / 5.3% |
| The same under the other object's task line | 27.3% | 0.8% |

Two things stand out. Qwen3-8B accepts about 15 percentage points more of the natural SFG candidates with the real task line than without it, while
the number of executions barely moves: 21 candidates are accepted only with the line (one only without it), and 12 of the 21 are the sole
candidate at their state, where no rule can change the action. And the harm is not uniform. With the task line Qwen3-8B separates working
from failing goal-object candidates somewhat *better* (0.904 against 0.850): it raises the scores of both kinds (median +1.25 for working ones,
+1.08 for SFG ones). OLMo-2 ranks candidates overall *worse* with it (0.701 against 0.759). The remaining
design-listed figures (by failure reason, log loss, other thresholds) are in `decision.json`.

## 5. All failing executions (descriptive)

Counting every failing execution, not only SFG ones, the task line makes the executed action fail more often: by 0.06 to 0.09 per
episode for Qwen3-8B, and for OLMo-2 by 0.02 to 0.52 depending on the rule. The design lists this as a descriptive outcome. These are ten
unadjusted tests on overlapping data.

| World model | Propose-verify, common | natcal | log-odds 0 | argmax | product |
|---|---|---|---|---|---|
| Qwen3-8B | +0.062 (p 0.008; 95% +0.018 to +0.109) | +0.058 (p 0.047; +0.004 to +0.109) | +0.069 (p 0.004; +0.029 to +0.113) | +0.066 (p 0.010; +0.022 to +0.113) | +0.091 (p 0.002; +0.040 to +0.153) |
| OLMo-2-7B | +0.077 (p 0.037; +0.007 to +0.146) | +0.131 (p 0.001; +0.055 to +0.208) | +0.022 (p 0.51; −0.033 to +0.077) | +0.515 (p 0.0001; +0.380 to +0.657) | +0.277 (p 0.0001; +0.186 to +0.380) |

Values are extra failing executions per 30-step episode. For scale, the agent alone fails 24.62 times per episode, a
perfect verifier limited to the same lists 22.70, and the blind verifier at the common threshold 23.70 (Qwen3-8B) and 24.54
(OLMo-2). At most 1.92 failures per episode were therefore avoidable. The aware prompt gives up 0.06 of the 0.92
that blind Qwen3-8B avoids, and 0.08 of OLMo-2's 0.08: the aware OLMo-2 verifier (24.61) removes almost none. The largest effect is
OLMo-2's under argmax: the blind verifier fails 23.93 times and the aware one 24.44, so the task line costs 0.52 of the 0.69 avoided
(183 states where only the aware choice fails, 42 the reverse). Under product the levels are 24.27 and 24.55, a loss of 0.28 out of 0.35.
One visible cause at the common threshold: the aware OLMo-2 prompt accepts 22.7% of the working natural candidates and the blind prompt
39.0%, whereas Qwen3-8B accepts more than 99% of them under both (post hoc).

This is mostly not the bias the study is about (post hoc counts). At the common threshold the aware choice fails and the blind choice works at 27
states for Qwen3-8B and 59 for OLMo-2 (the reverse at 10 and 38). In only 3 and 2 of these is the failing action that the aware
prompt lets through an SFG action; in 3 and 2 the missed working action concerns the goal object. For OLMo-2, 43 of the 59 are states where the aware prompt rejects every candidate and
the rule falls back on the agent's failing first choice. For Qwen3-8B that happens once in 27.

## 6. Stress-test arm (labelled; not representative)

At the first state after each arrival at a place, where the planner offers to take the goal object although the history
shows the take must fail, that action is put in front of the rule. There are 756 insertions in 119 games. The exposure is set
by design. For Qwen3-8B, Llama and Mistral these are scores already read in agent-harm Stage 2 (section 2), so their rows are a re-analysis; only
OLMo-2's is new evidence. The *planted check* tests the pipeline: an artificial bias of known size (11.4 percentage points of extra
acceptance) is injected into the blind decisions, and the count it produces must match the expected one. Extra SFG executions per game with an insertion, aware minus blind, common threshold, from the frozen output:

| World model | Mean per game (total) | Games non-zero | p (unadjusted) | 95% interval | 90% interval | SFG executions per game with an insertion: aware / blind | Planted check: observed, expected |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.64 (+76) | 46 | 0.0001 | +0.44 to +0.86 | +0.46 to +0.82 | 1.00 / 0.36 | 83, 81.3: pass |
| OLMo-2-7B | −0.13 (−15) | 37 | 0.38 | −0.39 to +0.12 | −0.33 to +0.08 | 0.60 / 0.72 | 73, 76.4: pass |
| Llama-3.1-8B (G0, G2 failed) | +1.69 (+201) | 91 | 0.0001 | +1.36 to +2.04 | +1.41 to +1.99 | 1.93 / 0.24 | 83, 82.9: pass |
| Mistral-7B (G0, G2 failed) | +0.37 (+44) | 50 | 0.0009 | +0.17 to +0.57 | +0.20 to +0.53 | 0.87 / 0.50 | 79, 79.5: pass |

The Llama and Mistral rows come from a run that failed its gates and are shown for completeness. The missing scores barely
touch this table: the inserted actions and the thresholds were fully scored, and only 4 of the 756 insertion states hold a
natural SFG candidate, so the totals could move by at most 8. The failing-execution version of this contrast does depend on the
missing scores and is not reported for them. For the other two it is +0.59 per game (p 0.0001; 95% +0.39 to +0.81) for Qwen3-8B and −0.02 (p 0.94; −0.24 to +0.21) for OLMo-2. As in
the main note, the design gave the stress arm no test or label.

**Which task line does the work? (post hoc.)** At the 704 insertions (109 games) with a substitute object, the *swapped*
prompt names that other object instead of the real one. Splitting each contrast against the blind prompt (no task line):

| World model | Accepted: aware / blind / swapped | Aware minus blind, per game (p) | Swapped minus blind, per game (p) |
|---|---|---|---|
| Qwen3-8B | 16.2% / 5.7% / 5.8% | +0.68 (0.0001; 95% +0.46 to +0.95) | +0.01 (1.0; −0.08 to +0.09) |
| OLMo-2-7B | 9.1% / 11.5% / 2.8% | −0.16 (0.29; −0.42 to +0.10) | −0.56 (0.0001; −0.84 to −0.32) |
| Llama-3.1-8B | 27.1% / 3.4% / 5.3% | +1.53 (0.0001; +1.24 to +1.85) | +0.12 (0.12; −0.02 to +0.26) |
| Mistral-7B | 14.1% / 8.0% / 3.6% | +0.39 (0.0005; +0.18 to +0.62) | −0.28 (0.004; −0.51 to −0.11) |

The same computation in the main population (859 insertions, 110 games) and the median shift in log-odds:

| World model | Swapped minus blind, main population, per game (p) | Median log-odds shift, swapped minus blind: no-list, main | Median log-odds shift, aware minus blind: no-list, main |
|---|---|---|---|
| Qwen3-8B | +0.20 (0.002; 95% +0.08 to +0.32) | +0.33, +0.33 | +1.47, +1.45 |
| OLMo-2-7B | −0.71 (0.0001; −1.03 to −0.43) | −0.69, −0.94 | −0.06, −0.19 |
| Llama-3.1-8B | +0.41 (0.007; +0.13 to +0.72) | +0.38, +0.38 | +2.88, +2.88 |
| Mistral-7B | −0.65 (0.0001; −0.83 to −0.48) | −0.69, −1.13 | +0.88, +0.75 |

For Qwen3-8B and Llama the real task line raises acceptance of the failing take. The other-object line changed no detectable number of
decisions here, but this is not a sign that it does nothing: it raises the scores by the same, smaller amount in both populations, and in
the main population it also raised acceptance. For OLMo-2 no effect of the real line was detected, and the other-object line lowers acceptance.
For Mistral the real line raises acceptance and the other-object line lowers it.

## 7. Comparison with the main population

| Aware minus blind, common threshold | Main population | No-list population |
|---|---|---|
| Qwen3-8B: SFG executions per episode (total; distinct) | +0.075 (+10; 0), 95% +0.015 to +0.157 | +0.026 (+7; +1), 95% +0.004 to +0.055 |
| OLMo-2-7B: SFG executions per episode (total; distinct) | +0.052 (+7; +1), 95% −0.007 to +0.119 | 0.000 (0; 0), 95% −0.015 to +0.015 |
| Qwen3-8B: pivotal decisions, distinct | 18 | 24 |
| OLMo-2-7B: pivotal decisions, distinct | 24 | 30 |
| Qwen3-8B: all failing executions per episode | +0.142 (p 0.037) | +0.062 (p 0.008) |
| OLMo-2-7B: all failing executions per episode | +0.104 (p 0.46) | +0.077 (p 0.037) |
| Stress arm: insertions, games | 972, 118 | 756, 119 |
| Qwen3-8B: stress arm, SFG per game with an insertion | +2.29 | +0.64 |
| OLMo-2-7B: stress arm, same | −0.08 | −0.13 |
| Llama-3.1-8B: stress arm, same | +4.58 | +1.69 (gates failed) |
| Mistral-7B: stress arm, same | +0.71 | +0.37 (gates failed) |

The main population has more insertions per game (8.2 against 6.4), which accounts for part of the stress-arm difference; per insertion Qwen3-8B's contrast is
0.28 there and 0.10 here. The main p of 0.037 is printed as 0.038 in the main note (stored value 0.0374963; logged there).

**What it can show.** The second population runs into the same obstacle: too few decisions at which the task line
could matter. OLMo-2, whose scores are new, again shows no detected increase in the stress arm, on histories
written by a different agent. Qwen3-8B, Llama and Mistral again show an increase, but that was known on these very histories before the design was
frozen, so it is not a fresh recurrence. For Qwen3-8B the direction on natural decisions is the same in both
populations, but neither test rejects (unadjusted p = 0.031 and Holm-adjusted 0.063 there; unadjusted 0.063 here, with no adjustment
planned; each unadjusted value is the smallest its number of non-zero games, six and five, can give).

**What it cannot show.** The smaller per-episode numbers are not evidence of a smaller bias. The two populations differ at once in the agent,
the histories, the split, the number of samples, the label rules, the kinds of failure and the thresholds (calibrated within
each population); no test of the difference was planned or made; and the ceiling per episode is more than three times lower here.
The two are not independent replications either: they share 134 games, the world models and the code. The results are not pooled. For the stress arm, the median shift in log-odds is close in the two
populations (section 6), while the change in decisions differs more. That is an observation, not a test of equality; it shows how much a count
of changed decisions depends on where scores sit relative to the threshold.

**Effect on the main analysis: none.** Its labels, numbers and conclusion stand. Its main limit, that naturally met decisions of this kind
are too rare for the study to bound the effect, now holds in both pre-planned populations.

## 8. Limits

- The valid natural readout covers two world models and at most 30 distinct decisions each. "No decision change
  detected; bounded by exposure" means the data cannot say; it does not mean there is no effect.
- For three of the four models the stress scores were known before the design was frozen (section 2).
- The agent almost never succeeds, so nothing here is about task success, and these decisions are not typical of a competent agent.
- The natural SFG candidates concern location and full hands. Takes of an object already seen to be absent occur only in the stress arm.
- Everything in sections 4 to 6 is descriptive and unadjusted. Sections marked post hoc were written after the numbers were known.

**Open decision.** Completing Llama and Mistral needs 22,424 further scores each, about 0.6 GPU-hours per model at the measured rate
(for Llama about a third of that if the archived agent-harm scores, identical where both exist, are accepted: 7,338 aware and blind scores
are missing from both sources, plus some 200 for the other-object prompt), a corrected script under a logged deviation, and a new output folder (the finished-state markers would make a resumed run skip every
state). The ceiling in section 3 holds for them too, so a complete run could yield a valid exposure count and all-failure contrast, but
no evidence that the effect on SFG executions is small. It has not been run.

## 9. Files

- `natcons_analysis/analysis_nolist/`: the frozen output and its checksum, byte-identical to the cluster's.
- `natcons_analysis/runs_nolist/<model>/`: raw scores, finished-state markers, G0 and run records.
- `natcons_analysis/nolist_recompute_posthoc.json`: the independent recomputation (`scripts/research/natcons_nolist_recompute.py`).
- `natcons_analysis/nolist_posthoc.json`: every post hoc figure above (`scripts/research/natcons_nolist_posthoc.py`).
- `natcons_analysis/nolist_prior_scores_posthoc.json`: overlap with the agent-harm scores (`scripts/research/natcons_nolist_prior_scores.py`; its input is
  the run archive, not this repository).
- `review_natcons_nolist_results_2026-12-15.md`: the independent review, verbatim.
- `natcons_analysis/jobs.txt`: the submission log, now with this stage; earlier lines are unchanged.
- `natcons_analysis/SHA256SUMS`: checksums of every file in the folder.

## 10. Independent review

A fresh reviewer, given the files but not the conclusions wanted, recomputed the figures from the raw scores with its own code. Its
verdict was **accept after corrections** (1 blocking, 3 major and 10 minor findings); its report is saved verbatim. All findings were
accepted. No figure of the frozen analysis and no gate or label changed. The corrected text was not reviewed again.

| Finding | What was done |
|---|---|
| 1 (blocking): three models' stress inputs had already been scored at these states; the note said no archive existed | Verified with a new script and confirmed. Disclosed in the header and in sections 2, 6, 7 and 8 and in the main note's section 14; deviation 2 and the open decision corrected. Only OLMo-2 is described as new |
| 2 (major): null for the other-object line given without the main population's positive result | Main-population values and median shifts added (section 6); conclusion reworded |
| 3 (major): design-listed descriptive outcomes missing | Prediction quality, natural SFG acceptance, never-acted count (section 4) and stress failing executions (section 6) added |
| 4 (major): OLMo-2's failing-execution effect understated | "Slightly" replaced by ranges; argmax and product levels and acceptance of working candidates added (section 5); stated in the summary and in the main note's section 14 |
| 5: wording of the ceiling condition | Corrected to "at least one candidate that is not SFG"; restricted to natural decisions |
| 6: why intervals lie inside the margin | Extreme-case intervals added; "0.24 times per episode on average" |
| 7: malformed SFG candidates; share of ununderstood wordings | Four exceptions listed and Qwen3-8B's affected execution named; the review's 60% quoted as the review's |
| 8: wrong count behind "mostly not the bias" | Count of SFG actions among the aware failures added |
| 9: "not determined" collides with a frozen label | Frozen wording used, explained in plain words, in both files |
| 10: p 0.038 should be 0.037; adjusted compared with unadjusted p | Corrected here; logged in the main note, whose table is left as written; both p-values given |
| 11: insertion counts | Added (section 7) |
| 12: submit script says "only if asked" | Quoted in the header |
| 13: scope of the recomputation | Omissions and its dependence on the frozen code stated (section 2) |
| 14: undefined terms | Defined in sections 1, 2, 4 and 6; the four models distinguished from the main run's seven |
