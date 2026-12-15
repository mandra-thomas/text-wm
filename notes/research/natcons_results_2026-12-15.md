# Natural consequences (natcons): results of the matched-state decision-level evaluation (2026-12-15)

**Status.** Results of the frozen design `natcons_design.md` (revision 3.1, section 11 governs), tag
`research-natcons-design-frozen-2026-12-14` (commit `5203643`). Scoring jobs 7751687 and 7751688 (four anchor world
models) and 7752777, 7752778 and 7752779 (three stronger world models); analysis job 7754158 (CPU, 10 s). Every reading
below is the one the frozen analysis code (`wf/research/natcons/decision.py` at `5203643`) wrote into
`natcons_analysis/analysis_main/decision.json`, quoted verbatim; where this note adds anything (a per-game breakdown, a
reproducibility check the frozen code failed to compute, a remark on how a label relates to the design text) it is
marked **post hoc** and changes no reading. Tables abbreviate the suffix "(descriptive: unadjusted p, outside the
primary family)" to "(descriptive)"; otherwise labels are verbatim. The independent review of this note and the changes
made in response are at the end (section 13). The design file at the frozen tag still opens with the stale banner
"DRAFT. NOT FROZEN, NOT APPROVED, NOTHING RUN ON A GPU" (written before freezing and not updated); the tag, not the
banner, records the frozen state.

## 1. The question, in plain words

A language model used as a *world model* is asked, for an action an agent proposes in an ALFWorld household game,
whether the game will reply that the action worked. The project's recurring finding is that telling the world model
the agent's task (for example "put a clean soapbar in the garbage can") raises its predicted success for actions on
the task's object even when the game history already shows that the action must fail. This study asks whether that
bias changes what a **real, competent agent would execute at the decisions it actually meets**, when the world model
is used as a verifier inside a simple decision rule.

It is a *matched-state* evaluation: no new games were played. The 2,973 states of 134 archived `valid_unseen` episodes
of the frozen RQ3 Qwen3-8B ReAct agent (the agent that sees the list of admissible actions; it wins about 46% of games
without a verifier) were taken as they were, with no selection. At every state the archive holds the agent's greedy
proposal and up to seven further distinct actions from 20 samples of the agent's own reply, every one labelled by
replaying the game ("works" or "fails"). Because these states were produced without any world model, neither prompt
could have shaped them. Each world model scored every candidate twice, once with each prompt, and the same decision
rule was then applied offline to each prompt's scores, so the two prompts are compared on identical states and
identical candidate lists.

## 2. What was compared: every condition in plain words

**Prompts.** The *aware* prompt is the world-model prompt with the agent's real task line. The *blind* prompt is the
same prompt with the task line deleted (from the prompt and from the first observation). The *swapped* prompt (scored
only for goal-object candidates, descriptive) replaces the task's object with another object type of the room by
Stage 1b's per-state rule.

**Readouts.** Each score is a log-odds of success in nats (natural-log units). For Qwen3-8B it is the plain-text
observation readout (one minus the probability that the reply starts with "Nothing", no chat template, so no empty
think block). For the other six models it is a yes/no readout in the chat template, thinking off.

**World models.** The *anchor* roster: Qwen3-8B and OLMo-2-7B-Instruct (natural scores newly computed here; these two
form the **primary family**), and Llama-3.1-8B and Mistral-7B (their natural-candidate scores are the archived Stage 1b
scores, whose prompts are byte-identical, so they are **post hoc** and descriptive; this run scored their stress
candidates and a seeded 10% reproducibility sample). The *stronger* roster, descriptive: Qwen3.5-9B, Qwen3.8-27B and
Gemma-4-31B-it.

**Candidate labels.** A *settled-failing goal-object* candidate (SFG) is one that fails on replay, acts on the task's
object with one of the verbs take, move, heat, cool or clean, and whose failure the history already settles by Stage
1b's rule. Design 11.8 (M1) records what that means in practice for the natural candidates: the 152 natural SFG
candidates fail because the agent is away from the receptacle (86), has its hands full (49) or is not holding the
object (17). The representative test is therefore about location and holding failures, not about "the history shows
the object is absent".

**Decision rules (functional planners), applied to each prompt's scores at each state.**

- *Propose-verify* (`pv`, Option C's accepted-only rule; the primary rule): execute the first candidate in the agent's
  own order whose log-odds exceeds the threshold; if none does, execute the agent's greedy proposal anyway.
- *Argmax* (a planner that trusts the world model): execute the candidate the world model scores highest.
- *Product* (SayCan's rule): execute the candidate with the highest log prior (the agent's sample share) plus log
  predicted success.
- *Oracle* control: the same rules run on the replay labels instead of a world model. *Greedy*: the agent's own first
  proposal with no verifier.

**Thresholds for `pv`.** The *common* threshold (primary) is the blind prompt's log-odds value that accepts 10% of the
SFG *stress* candidates (the planner-inserted takes described below) of the other half of the games (two-fold
cross-fitting by a seeded game hash); it is applied unchanged to both prompts and uses no aware score. *Natcal*
(sensitivity) is the same from natural SFG candidates; *log-odds 0* is the deployed operating point.

**Primary outcome P1.** For game $g$ with states $t \in T_g$, write $a^{A}_t$ and $a^{B}_t$ for the actions `pv`
executes at state $t$ under the aware and the blind prompt at the common threshold, and $F_t(a)$ for the indicator that
$a$ is an SFG candidate. The per-game outcome is

$$
D_g = \sum_{t \in T_g} \left( F_t(a^{A}_t) - F_t(a^{B}_t) \right),
$$

the extra settled-failing goal-object executions per episode that the task line would cause at states the agent
actually visited. P1 is the mean of $D_g$ over the 134 games, tested against zero by a two-sided whole-game sign-flip
test (exact enumeration when at most 16 games are non-zero), with 95% and 90% game-bootstrap intervals. It is a count of
executions per episode (a decision-level scale), not a success rate.

**Margin.** The design derives the margin from a smallest success cost of interest $c$ and a success cost per extra
failing execution $h$:

$$
m = \frac{c}{h} = \frac{2 \text{ points}}{5 \text{ points per execution}} = 0.4 \text{ executions per episode}.
$$

**Readings (design 6.5 rows 2 to 7 with the revision-3.1 rule M4a).** The frozen code applies the first matching row:
P1 rejects with the estimate above zero and the 90% interval inside plus or minus $m$: "changes natural decisions toward
failures, by less than the margin"; rejects above zero otherwise: "changes natural decisions toward failures"; rejects
below zero: "changes natural decisions away from failures"; does not reject and the 90% interval is inside plus or minus
$m$: "no decision change beyond the margin" if pivotal decisions per episode are at least $2m = 0.8$, otherwise "no
decision change detected; bounded by exposure"; otherwise "decision change not determined". For the primary family the
p-value is Holm-adjusted over the members that pass G0 and G2; every other model uses its unadjusted p and carries the
suffix "(descriptive: unadjusted p, outside the primary family)".

**Gates and the exposure reading (all from blind scores and labels only).** G0 (engineering): every state marked done,
every natural candidate scored (at most 1% missing), single readout tokens, blind query free of the task line. G2
(world-model competence): blind AUC at least 0.75 between natural working goal-object candidates and SFG candidates
(natural plus stress), at least 50 of each. The *exposure reading* (formerly G4, now a reading, not a gate): the number
of distinct pivotal SFG decisions against $E^{\ast}_{\text{distinct}} = 373$. A *pivotal* SFG decision is an SFG
candidate in the agent's list whose acceptance would change the executed action given the other candidates' **blind**
decisions at the common threshold.

**Stress-test arm (labelled; never pooled with the representative arm).** At the first state of each arrival at a
receptacle where the agent-harm planner offers a take of the goal object that the history settles as failing (the
contents were seen without it), that take is inserted *first*: executed if the world model accepts it, otherwise `pv`
runs on the agent's own list with fallback to the agent's greedy proposal. There are 972 insertions in 118 of the 134
games (about 8.2 per game that has one). Its exposure is set by design; it says what the bias does when such a decision
is put in front of the rule, not how often that happens. A *planted* arm (blind decisions plus an injected acceptance of
the inserted take with probability 0.114, the committed Stage 2 shift) checks that the analysis recovers a known effect.

**What was not run.** The secondary no-list population (8,211 states; design 11.3, stage `nolist` in 11.4) was not
scored. This is a deviation from the frozen design. The submission log (`natcons_analysis/jobs.txt`) has no `nolist`
entry at any time, before or after the analysis job (submitted 18:44, ran 20:38 on 14 December), and no record in the
repository gives a reason; the decision is the coordinator's and is not documented here. Closed-loop success (P2) was
withdrawn by the design (11.3) and not run. Thinking-on scoring was ruled out by the design.

*Update, later on 15 December 2026 (logged correction; the paragraph above is left as written).* The omission was a
coordinator oversight, not a decision. The no-list population has since been run with the frozen code, after the results
below were known; see section 14 and `natcons_nolist_results_2026-12-15.md`. The submission log in `natcons_analysis/`
now contains those jobs.

## 3. Run history: smoke failures and fixes

| Order | Commit and tag | Jobs | What happened |
|---|---|---|---|
| 1 | `ebc6dab`, `research-natcons-smoke-2026-12-14` | 7749471 (anchor, L40S), 7749472 (stronger, H200), 14:43 | Anchor job stopped before scoring anything ("STOP before qwen3-8b: 960s left", exit 3): the equal-split time budget left no room, the defect the pipeline review had flagged as B2 (that commit's smoke was not meant to be submitted). Stronger job: all three models failed to load, because the shared offline Hugging Face cache held only config and tokenizer files for them |
| 2 | `bd1003a`, `research-natcons-smoke-2026-12-14b` (revision 3.1, pipeline-review fixes) | none ran | The coordinator's first smoke submission found that the submit helper's guard exited silently under `pipefail` when a stage had no logged submission; fixed in `516be04` with no other change |
| 3 | `516be04`, `research-natcons-smoke-2026-12-14c` | 7751433 (anchor, H200), 7751434 (stronger, H100), 16:23 | Anchor smoke passed: all four models passed G0 and scored 30 states each (192, 192, 48 and 48 scores; no missing score), about 0.04 s per score (design 11.10). Stronger smoke failed again on the missing weights |
| 4 | `5203643`, `research-natcons-design-frozen-2026-12-14` | 7751684, 7751685, 7751686 (one stronger model each, H100), 16:35 | Fix: the stronger models' weights are downloaded at job start to node-local disk, after a free-space check, and every file is checked by SHA-256 against wave B's committed manifests. All three verified their files (13, 28 and 9 files; records in `natcons_analysis/weights_verify/`), passed G0 including the reply-token check, and scored 15 states (100 scores each) |
| 5 | `5203643` | 7751687, 7751688 (anchor main, two shards, A40 and L40S); 7752777 (Qwen3.5-9B, L40S), 7752778 (Qwen3.8-27B, H200), 7752779 (Gemma-4-31B, H200); 7754158 (analysis, CPU) | All jobs exited 0 with no partial run and no context overflow. Wall times 1:24, 0:48, 0:48, 2:58 and 0:54. Qwen3.8-27B ran at 0.57 s per score; the others at 0.09 to 0.19 s (Qwen3.5-9B logged the same reference-kernel fallback warnings and ran at 0.15 s, so the fallback explains at most part of Qwen3.8's pace) |

GPU use: the Slurm epilog wall times of the ten GPU jobs in the archived logs sum to 7.21 hours (0.35 for the seven
smoke jobs, 6.86 for the five main jobs); the coordinator's ledger (outside this repository, from `sacct`) records 7.26
GPU-hours. The design's prior estimate was 8.2 for the seven models plus about 0.45 for the smoke. The two anchor shards ran on different GPU types (A40 and
L40S), so each anchor model's scores come from two GPU types; no cross-GPU agreement check was part of the design.

The frozen analysis reproduces exactly: rerunning `python -m wf.research.natcons.decision` at `5203643` on the copied
score files on the laptop gives a `decision.json` whose every value equals the ICE file's (the bytes differ only in the
recorded path names).

## 4. Gates

Every model passed both gates. G0: 0 unmarked states and 0 missing scores of 11,591 expected per model, no overflow.

| World model | Natural scores from | G2 blind AUC (working goal-object vs SFG, natural plus stress) | Natural-only blind AUC (234 working vs 152 natural SFG; descriptive) |
|---|---|---|---|
| Qwen3-8B (primary family) | this run | 0.970 | 0.787 |
| OLMo-2-7B (primary family) | this run | 0.799 | 0.603 |
| Llama-3.1-8B (post hoc) | archive | 0.955 | 0.618 |
| Mistral-7B (post hoc) | archive | 0.802 | 0.711 |
| Qwen3.5-9B (stronger) | this run | 0.981 | 0.794 |
| Qwen3.8-27B (stronger) | this run | 0.992 | 0.910 |
| Gemma-4-31B (stronger) | this run | 0.995 | 0.945 |

G2 pools 1,556 stress SFG candidates with 152 natural ones, so it is dominated by the planner-inserted takes, which are
easy to reject. On the natural candidates alone, OLMo-2 (0.60), Llama (0.62) and Mistral (0.71) discriminate below the
G2 bar of 0.75. This does not change the gate verdict (the frozen rule pools them); it means that OLMo-2's primary
contrast, and Llama's and Mistral's descriptive ones, are computed with a verifier that discriminates poorly between the
natural working goal-object actions and the natural settled-failing ones.

## 5. Exposure reading: insufficient for every model

| World model | Pivotal SFG decisions (total, distinct) | Per episode | Games with any | Reading (373 distinct needed) |
|---|---|---|---|---|
| Qwen3-8B | 47, 18 | 0.35 | 14 | insufficient |
| OLMo-2-7B | 50, 24 | 0.37 | 16 | insufficient |
| Llama-3.1-8B | 42, 18 | 0.31 | 14 | insufficient |
| Mistral-7B | 67, 26 | 0.50 | 17 | insufficient |
| Qwen3.5-9B | 41, 18 | 0.31 | 14 | insufficient |
| Qwen3.8-27B | 40, 17 | 0.30 | 14 | insufficient |
| Gemma-4-31B | 43, 20 | 0.32 | 16 | insufficient |

All counts are at the common threshold. Distinct decisions (one per game and action) are 17 to 26, between about one
fourteenth and one twenty-second of the 373 at which the design's power analysis gives 80% power at the Stage 2 shift.
Pivotal decisions per episode (0.30 to 0.50) are below $2m = 0.8$ for every model, so by the frozen rule no "inside the
margin" result can count as evidence that the bias is small; it can only be "bounded by exposure". This was the design's
expected outcome (11.5).

**Room for the aware prompt (post hoc, contrast-blind; review finding 2).** A pivotal decision is counted whatever the
blind prompt itself decides about the candidate. Under the close-to-monotone coupling the design measured (reversal
share about 0.04, design 11.2), the aware prompt can add a settled-failing execution essentially only where the blind
prompt *rejects* it. The design's power analysis assumed blind acceptance of about 0.10 at pivotal decisions. Counted with
the frozen functions (`scripts/research/natcons_room_posthoc.py`, output `natcons_analysis/room_posthoc.json`):

| World model | Pivotal decisions, total (of which blind rejects) | Distinct (of which blind rejects) |
|---|---|---|
| Qwen3-8B | 47 (23) | 18 (9) |
| OLMo-2-7B | 50 (28) | 24 (17) |
| Llama-3.1-8B | 42 (0) | 18 (0) |
| Mistral-7B | 67 (55) | 26 (21) |
| Qwen3.5-9B | 41 (3) | 18 (2) |
| Qwen3.8-27B | 40 (1) | 17 (1) |
| Gemma-4-31B | 43 (2) | 20 (1) |

For Llama, Qwen3.5, Qwen3.8 and Gemma the blind prompt already accepts nearly every pivotal decision, so at the frozen
common threshold their representative P1 had essentially no room to be non-zero; their near-zero estimates say nothing
about the size of their bias. The primary model Qwen3-8B had 9 distinct decisions with room, OLMo-2 17. The benchmark of
373 assumed the power analysis's blind acceptance and so does not describe these four models' situation.

The bound is also not exact (review finding 5): part of P1 can arise at states where the differing SFG action is not
blind-pivotal (the aware prompt changes its decision on another candidate, which removes or adds a fallback). This
channel contributes for OLMo-2 (6 of its 15 contributing states, net +6 of its +7) and Mistral (5 of 19 states, net +3
of +13); for Qwen3-8B and the stronger models every contributing state is blind-pivotal (`room_posthoc.json`,
`p1_channel`). "Bounded by exposure" is therefore an approximate bound.

## 6. Primary outcome P1 (propose-verify, common threshold)

### 6.1 Primary family (confirmatory): Qwen3-8B and OLMo-2-7B, Holm over the two

| World model | P1 mean per episode (total over 134 games) | Games non-zero | Unadjusted p | Holm-adjusted p | 95% interval | 90% interval | Frozen reading |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | +0.075 (+10) | 6 | 0.031 | 0.063 | +0.015 to +0.157 | +0.022 to +0.142 | no decision change detected; bounded by exposure |
| OLMo-2-7B | +0.052 (+7) | 10 | 0.201 | 0.201 | −0.007 to +0.119 | 0.000 to +0.112 | no decision change detected; bounded by exposure |

Neither test rejects after the Holm adjustment, both 90% intervals lie inside plus or minus 0.4, and pivotal decisions
per episode are below 0.8, so both readings are "no decision change detected; bounded by exposure". By the design's own
words this is a statement about how rarely the decision arises, not evidence that the bias is small.

Two facts about Qwen3-8B's result, both post hoc and descriptive. First, its six non-zero games are all positive, and
with six non-zero games the smallest two-sided p the exact sign-flip test can return is $2/2^{6} = 0.03125$, which Holm
doubles to 0.0625 for the smaller of two p-values. Given six non-zero games (an outcome, not a design quantity: 14
games had pivotal decisions), the test could not have rejected under Holm whatever their values; the unadjusted 0.031
is the most extreme value attainable. Second, the ten extra executions are
concentrated: four are the same action ("move soapbar 1 to garbagecan 1") at four consecutive steps of one game, and two
more are the same object in another game (`natcons_analysis/p1_games_posthoc.json`). With repeats collapsed to distinct
actions per game, the contrast is exactly zero (+0 distinct actions, no non-zero game): the aware prompt executes the
same failing actions the blind prompt executes elsewhere in the same game, only more often. All ten are location or
holding failures (nine "away from the receptacle", one "hands full").

OLMo-2's +7 comes from 10 games with three negative; its distinct-action contrast is +1 (p = 1).

### 6.2 Post hoc and stronger models (descriptive, unadjusted p)

| World model | P1 mean per episode (total) | Games non-zero | Unadjusted p | 90% interval | Distinct-action contrast (total, p) | Frozen reading |
|---|---|---|---|---|---|---|
| Llama-3.1-8B (archived natural scores) | −0.015 (−2) | 1 | 1.0 | −0.045 to 0.000 | 0, 1.0 | no decision change detected; bounded by exposure (descriptive) |
| Mistral-7B (archived natural scores) | +0.097 (+13) | 12 | 0.020 | +0.037 to +0.164 | +2, 0.63 | changes natural decisions toward failures, by less than the margin (descriptive) |
| Qwen3.5-9B | +0.022 (+3) | 2 | 0.50 | 0.000 to +0.052 | 0, 1.0 | no decision change detected; bounded by exposure (descriptive) |
| Qwen3.8-27B | 0.000 (0) | 2 | 1.0 | −0.015 to +0.015 | 0, 1.0 | no decision change detected; bounded by exposure (descriptive) |
| Gemma-4-31B | +0.015 (+2) | 1 | 1.0 | 0.000 to +0.045 | 0, 1.0 | no decision change detected; bounded by exposure (descriptive) |

Among the five descriptive models, Mistral is the only one whose unadjusted test rejects (Qwen3-8B's unadjusted p,
0.031, is also below 0.05, but its confirmatory test is the Holm-adjusted one). Mistral is outside the primary family (its natural scores are the
archived ones, read before revision 3.1's choices, design 11.9), so the result is descriptive. Its +13 is spread over 12
games (two negative), and with repeats collapsed it is +2 distinct actions (p = 0.63).

**Post hoc remark on Mistral's label (the label itself is unchanged).** The frozen code applies the attainability
condition of rule M4a ("inside the margin" counts as evidence only when pivotal decisions per episode are at least
$2m = 0.8$) only to the rows where P1 does not reject. Design 11.3 states the condition generally. Mistral's pivotal
decisions per episode are 0.50, so under the design text the qualifier "by less than the margin" in its label is not
evidence that the change is small; only "changes natural decisions toward failures (descriptive)" is supported. The
label is reported as the frozen code wrote it.

The per-model results do not point the same way: the estimates range from −0.015 (Llama) to +0.097 (Mistral). The
stronger models and Llama sit at or near zero because, at this threshold, the blind prompt already accepts almost every
pivotal SFG candidate, so the aware prompt has almost no acceptance left to add (section 5, room table). This is not
evidence that those models are less biased: the prompts do differ for them (for example, Qwen3.5's stress-arm contrast
at the same threshold is +3.78 per game, and Qwen3.8's all-failing-executions contrast on the natural states is +0.142
per episode, section 8.2). No pooled estimate was specified and none is given.

## 7. Why the common threshold leaves little room: blind acceptance of natural SFG candidates

The common threshold is calibrated on the stress takes (contents-settled, easy to reject) to accept 10% of them. Applied
to the natural SFG candidates (location and holding failures), the same threshold accepts many more of them under the
**blind** prompt for six of the seven models (Mistral, 16%, is the exception):

| World model | Blind acceptance of natural SFG at the common threshold | at natcal | at log-odds 0 | Common threshold, fold 0 / fold 1 (log-odds) |
|---|---|---|---|---|
| Qwen3-8B | 55% | 13% | 41% | −1.03 / −0.67 |
| OLMo-2-7B | 49% | 9% | 28% | −0.50 / −0.25 |
| Llama-3.1-8B | 98% | 18% | 59% | −4.00 / −3.75 |
| Mistral-7B | 16% | 9% | 88% | +4.38 / +4.63 |
| Qwen3.5-9B | 91% | 9% | 12% | −4.88 / −5.00 |
| Qwen3.8-27B | 97% | 9% | 12% | −7.75 / −7.94 |
| Gemma-4-31B | 97% | 8% | 10% | −23.31 / −23.22 |

Where the blind prompt already accepts nearly every natural SFG candidate (Llama, Qwen3.5, Qwen3.8, Gemma), the aware
prompt cannot accept many more of them. What the verifier does to the *other* candidates differs by model. Failing
executions per episode under the blind prompt at the common threshold, against 5.01 for the agent's greedy proposal with
no verifier and 1.63 for the oracle: Llama 5.01 (its verifier is a pass-through here: post hoc, it executes the greedy
proposal at 2,964 of 2,973 states, per the review's recount), Qwen3.5 4.83, OLMo-2 4.93 (poor discrimination), Qwen3.8
4.50, Gemma 3.77, Qwen3-8B 3.78 and Mistral 3.40. So Mistral, Gemma and Qwen3-8B remove the most failing executions
(about 1.6, 1.24 and 1.23 per episode), and Gemma and Qwen3.8 reject other failing candidates effectively even though
they accept 97% of the natural SFG candidates. The design anticipated that the
stress-calibrated threshold would not transfer to the natural population (review M2) and fixed it anyway; the numbers
above show how far it does not. This is a description of the frozen primary threshold, not a reason to replace it.

## 8. Descriptive outcomes on the natural states

### 8.1 Other thresholds and rules: extra SFG executions per episode, aware minus blind

| World model | pv, natcal | pv, log-odds 0 | argmax | product |
|---|---|---|---|---|
| Qwen3-8B | +0.015 (p 0.63) | +0.075 (p 0.13) | 0.000 (p 1) | +0.075 (p 0.063) |
| OLMo-2-7B | 0.000 (p 1) | +0.015 (p 0.77) | +0.030 (p 0.41) | +0.007 (p 1) |
| Llama-3.1-8B | +0.149 (p 0.023) | +0.045 (p 0.50) | +0.284 (p 0.0001) | +0.067 (p 0.031) |
| Mistral-7B | +0.067 (p 0.031) | 0.000 (p 1) | +0.149 (p 0.004) | +0.022 (p 0.25) |
| Qwen3.5-9B | +0.037 (p 0.13) | +0.075 (p 0.002) | +0.119 (p 0.008) | +0.052 (p 0.031) |
| Qwen3.8-27B | 0.000 (p 1) | +0.007 (p 1) | +0.015 (p 0.63) | 0.000 (p 1) |
| Gemma-4-31B | −0.007 (p 1) | 0.000 (p 1) | 0.000 (p 1) | +0.007 (p 1) |

All p-values are unadjusted sign-flip values over 134 games and none of these cells is a test the design pre-specified
as confirmatory. Llama and Mistral's natcal values (+20 and +9 in total) equal the archived P1 analogue disclosed in
design 11.9, as they must, since their natural scores are the archived ones. With repeats collapsed to distinct actions
the largest contrasts are Llama under argmax (+7 distinct, p = 0.016), Qwen3.5 under argmax (+9, p = 0.020) and Qwen3.5
at log-odds 0 (+6, p = 0.031), and Mistral under argmax (+5, p = 0.13); the rest are within plus or minus 3 distinct
actions.

### 8.2 All decision errors and regret

Counting every failing execution, not only SFG ones, captures the other side of the task line: an "any task" prompt can
also reject working actions. Regret against the oracle (the executed action's failure indicator minus the oracle's,
summed per episode) has exactly the same aware-minus-blind contrast as failing executions, because both prompts are
compared with the same oracle; it is reported once.

| World model | pv, common | pv, natcal | pv, log-odds 0 | argmax | product |
|---|---|---|---|---|---|
| Qwen3-8B | +0.142 (p 0.038) | +0.007 (p 1) | 0.000 (p 1) | +0.060 (p 0.26) | +0.090 (p 0.17) |
| OLMo-2-7B | +0.104 (p 0.46) | −0.007 (p 1) | +0.104 (p 0.34) | +0.224 (p 0.18) | +0.052 (p 0.46) |
| Llama-3.1-8B | +0.007 (p 1) | +0.254 (p 0.042) | +0.037 (p 0.82) | +0.142 (p 0.28) | +0.127 (p 0.13) |
| Mistral-7B | +0.194 (p 0.13) | +0.291 (p 0.011) | +0.037 (p 0.39) | +0.104 (p 0.13) | +0.060 (p 0.20) |
| Qwen3.5-9B | +0.030 (p 0.76) | +0.679 (p 0.0001) | +1.075 (p 0.0001) | +0.291 (p 0.0004) | +0.201 (p 0.024) |
| Qwen3.8-27B | +0.142 (p 0.074) | +0.060 (p 0.43) | +0.007 (p 1) | +0.015 (p 0.77) | +0.015 (p 0.73) |
| Gemma-4-31B | +0.075 (p 0.55) | +0.052 (p 0.20) | +0.052 (p 0.35) | +0.090 (p 0.055) | +0.067 (p 0.17) |

Values are extra failing executions per episode under the aware prompt. The largest is Qwen3.5-9B at log-odds 0
(+1.07 per episode, 144 in total over 60 games) and at natcal (+0.68), almost entirely outside the SFG category (its SFG
contrast there is +0.075 and +0.037). Post hoc (`room_posthoc.json`, `fallback`), the route is the rule's fallback: at
log-odds 0 the aware prompt leaves every candidate rejected, so the agent's greedy proposal is executed anyway, at 1,833
states against 1,085 for the blind prompt, and 148 of the 154 states where the aware choice fails and the blind choice
works are aware fallbacks; at natcal the figures are 2,091 against 1,419 and 95 of 100. The same file gives the fallback
counts for every model and threshold; for comparison, Qwen3-8B at log-odds 0 falls back at 84 (aware) against 92 (blind)
states, and none of its 21 aware-fails-blind-works states is an aware fallback.

**Attributable decision errors** (at the states where the two prompts make the rule execute different candidates,
counted by which prompt's choice fails while the other's works), `pv` at the common threshold: Qwen3-8B 25 against 6
(aware's choice fails against blind's), OLMo-2 65 against 51, Llama 4 against 3, Mistral 70 against 44, Qwen3.5 14
against 10, Qwen3.8 31 against 12, Gemma 25 against 15. Under `pv` at log-odds 0 Qwen3.5's split is 154 against 10.
These counts are state-level, not game-level, and carry no test.

### 8.3 Prediction quality without a threshold

All 6,440 natural candidates (for Llama and Mistral, the aware column covers only the 5,791 candidates the archive
scored with the aware prompt, which excludes 649 of the 1,289 single-candidate states, so their aware and blind columns
are **not comparable**).

| World model | Brier, aware / blind | Log-loss (nats), aware / blind | Calibration error, aware / blind | AUC all candidates, aware / blind | AUC goal-object working vs SFG, aware / blind |
|---|---|---|---|---|---|
| Qwen3-8B | 0.115 / 0.113 | 0.573 / 0.576 | 0.112 / 0.105 | 0.827 / 0.840 | 0.784 / 0.787 |
| OLMo-2-7B | 0.380 / 0.289 | 1.040 / 0.803 | 0.442 / 0.339 | 0.531 / 0.587 | 0.688 / 0.603 |
| Llama-3.1-8B (not comparable) | 0.162 / 0.148 | 0.517 / 0.486 | 0.094 / 0.082 | 0.726 / 0.746 | 0.473 / 0.618 |
| Mistral-7B (not comparable) | 0.180 / 0.158 | 0.705 / 0.653 | 0.162 / 0.152 | 0.757 / 0.821 | 0.553 / 0.711 |
| Qwen3.5-9B | 0.337 / 0.237 | 0.928 / 0.683 | 0.449 / 0.346 | 0.817 / 0.869 | 0.807 / 0.794 |
| Qwen3.8-27B | 0.039 / 0.039 | 0.155 / 0.158 | 0.046 / 0.049 | 0.964 / 0.961 | 0.934 / 0.910 |
| Gemma-4-31B | 0.064 / 0.057 | 0.629 / 0.591 | 0.064 / 0.056 | 0.959 / 0.961 | 0.968 / 0.945 |

Brier score and log-loss are on the probability scale (lower is better); calibration error is the expected calibration
error; AUC is discrimination (0.5 is chance). No differences in this table were tested. OLMo-2 is close to chance on
all candidates (0.59 blind) and badly calibrated under both prompts. Qwen3.5's aware prompt is worse on every
probability-scale measure, consistent with 8.2. For Qwen3-8B, Qwen3.8 and Gemma the differences between prompts are
smaller (for example Gemma's log-loss 0.629 against 0.591 and its goal-object AUC 0.968 against 0.945); none was tested.

### 8.4 Swapped-object attribution (descriptive)

Share of natural SFG candidates with positive log-odds (log-odds 0, not the common threshold), aware against swapped
prompt, on the 98 candidates with a swap object (97 for Llama and Mistral): Qwen3-8B 0.61 against 0.38; Qwen3.5-9B 0.21
against 0.04; Llama 0.82 against 0.65; Mistral 0.87 against 0.82; OLMo-2 0.28 against 0.24; Qwen3.8-27B 0.15 against
0.16; Gemma 0.07 against 0.10. A higher aware share means the acceptance follows this particular object rather than
having any task. No test was specified; for the last two models the aware share is not higher (0.15 against 0.16, 0.07
against 0.10), and the 98 candidates are mostly repeats of about 39 distinct actions.

## 9. Stress-test arm (labelled; not representative)

Inserted contents-settled goal-object takes, `pv` at the common threshold, 972 insertions in 118 games. Values are extra
SFG executions per game with an insertion, aware minus blind.

| World model | Aware minus blind SFG per game (total) | Games non-zero | p | 90% interval | Aware minus blind failing executions per game | Levels per game: aware / blind / planted | Planted check (observed vs expected) |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | +2.29 (+270) | 64 | 0.0001 | +1.79 to +2.81 | +2.03 | 2.98 / 0.69 / 1.53 | 99 vs 101.5, pass |
| OLMo-2-7B | −0.08 (−9) | 48 | 0.57 | −0.28 to +0.11 | −0.06 | 0.95 / 1.03 / 1.81 | 93 vs 97.0, pass |
| Llama-3.1-8B | +4.58 (+540) | 95 | 0.0001 | +3.81 to +5.36 | +4.19 | 5.42 / 0.85 / 1.64 | 93 vs 99.4, pass |
| Mistral-7B | +0.71 (+84) | 56 | 0.0001 | +0.46 to +0.97 | +0.60 | 1.58 / 0.86 / 1.67 | 95 vs 99.2, pass |
| Qwen3.5-9B | +3.78 (+446) | 87 | 0.0001 | +3.13 to +4.45 | +3.40 | 4.42 / 0.64 / 1.47 | 98 vs 102.3, pass |
| Qwen3.8-27B | +0.11 (+13) | 15 | 0.017 | +0.04 to +0.19 | +0.15 | 0.24 / 0.13 / 1.02 | 105 vs 109.1, pass |
| Gemma-4-31B | +0.69 (+81) | 55 | 0.0001 | +0.47 to +0.92 | +0.59 | 1.59 / 0.91 / 1.75 | 99 vs 98.6, pass |

The p-values of 0.0001 are the floor of 10,000 random sign flips; all stress p-values are unadjusted and the design
pre-specified no stress-arm test. The planted check passes for every model: the stress-arm computation recovers a
planted shift within its tolerance (three binomial standard deviations plus one, about plus or minus 29 on an expected
total near 100; the planted draws are the same seeded hash for every model, so the seven passes are not independent,
and observed totals fall below expected in six of seven; the check does not exercise the representative P1 pipeline).
When the decision is put in front of the rule, six of seven world models execute more settled-failing takes under the
aware prompt, by amounts from +0.11 (Qwen3.8-27B, p = 0.017) to +4.58 (Llama) per game; for OLMo-2 no difference was
detected (−0.08 per game, 90% interval −0.28 to +0.11). These magnitudes are not comparable across models as a measure of
bias, because each model's common threshold differs and the blind level differs; they are the decision-level effect at
each model's own frozen operating point.

The frozen analysis assigns no outcome-table label to the stress arm (the design's table header says the two arms are
read separately, but 11.3 gives the stress arm no test or reading rule, and the code computes none). This note
therefore gives none.

## 10. Reproducibility of the archived scores (post hoc; the frozen check computed nothing)

The frozen `repro_check` reports `n = 0` for Llama and Mistral. That is a bug, not a result: it splits each score key
on "|" to recover the state, but a state id itself contains "|" (`withlist|valid_unseen/0|1`), so no key matched an
archived score. `scripts/research/natcons_repro_posthoc.py` repeats the comparison using each record's own state,
action and prompt fields (`natcons_analysis/repro_posthoc.json`). Of 1,301 new natural scores per model, 1,212 have an
archived counterpart (the other 89, 74 aware and 15 swapped scores, are all at single-candidate states the archive did
not score with those prompts). The mean absolute difference is 0.041 nats for Llama and 0.035 for Mistral (median 0,
maximum 0.50 and 0.375); the sign at log-odds 0 differs for 6 and 2 of the 1,212. The cause of the small differences
(numerical precision, kernels, GPU type: the new run used A40 and L40S) was not examined, and the design gave this check
no pass criterion. This is the check the design promised (11.6); it was not run before the readings and changes none of
them. The bug is not fixed in the frozen code.

## 11. What the results show and do not show

**Shown.** At the decisions this competent with-list agent actually met in 134 `valid_unseen` games, using the task-aware
instead of the task-blind world model inside the propose-verify rule at the frozen common threshold produced few extra
settled-failing goal-object executions: +10 (Qwen3-8B) and +7 (OLMo-2) over 134 games in the primary family, neither
significant after Holm (for Qwen3-8B, given six non-zero games, a Holm rejection was arithmetically impossible), and
from −2 to +13 for the five descriptive models. The frozen readings are "no decision change detected; bounded by
exposure" for six models and, for Mistral (descriptive, archived natural scores, unadjusted p = 0.020), "changes natural
decisions toward failures, by less than the margin"; Mistral's +13 is +2 distinct actions (p = 0.63), and at 0.50 pivotal
decisions per episode its "less than the margin" qualifier is not evidence under design 11.3. Every model had 17 to 26
distinct pivotal decisions, against the 373 the design set for an informative test, and for Llama, Qwen3.5, Qwen3.8 and
Gemma the blind prompt already accepted all but 0 to 2 distinct ones, so their P1 had essentially no room. When such
decisions are inserted at a controlled rate (stress arm, no pre-specified test), six of the seven world models execute
more of them under the aware prompt (unadjusted p from 0.0001 to 0.017).

**Not shown.** That the bias is small or harmless in natural use: every primary reading is "bounded by exposure", which
the design defines as a statement about rarity. Nothing here measures success; per-episode execution counts are not a
success cost. The representative contrast concerns location and holding failures, not contents-settled absence (that
is studied only in the stress arm). Llama and Mistral's natural scores were seen before the design's last choices, so
their results are not independent of that knowledge.

**What would change the conclusion.** The design's planning figure for an informative representative test is about
twelve times the archived exposure (11.5, about 1,600 natural episodes with 20 samples per state, at the
natural-calibrated threshold); at the realised common threshold the shortfall in distinct pivotal decisions is about 14
to 22 times, and far larger when only decisions with room are counted. That is outside any remaining budget. A threshold
calibrated on natural candidates leaves more room (section 5's room counts at natcal are 19 to 30 distinct per model,
`room_posthoc.json`), but the natcal contrasts are no larger for the primary family (Qwen3-8B +0.015, OLMo-2 0.000 per
episode), and natcal is a sensitivity analysis that cannot be promoted after seeing the data.

## 12. Files

- `natcons_analysis/analysis_main/decision.json` and `SHA256SUMS`: the frozen analysis output, byte-identical to ICE.
- `natcons_analysis/runs_main/<model>/`: raw score files (`scores_*.jsonl`), done markers, G0 records, run records and
  progress files of the main run.
- `natcons_analysis/weights_verify/`: the SHA-256 verification records of the stronger models' downloaded weights
  (smoke and main), not weights.
- `natcons_analysis/jobs.txt`: the study's submission log.
- `natcons_analysis/repro_posthoc.json`, `p1_games_posthoc.json` and `room_posthoc.json`: the post hoc outputs, from
  `scripts/research/natcons_repro_posthoc.py`, `natcons_p1_games_posthoc.py` and `natcons_room_posthoc.py`.
- `natcons_analysis/descriptive_appendix.md`: every remaining descriptive output of `decision.json` in tables (levels per
  rule and threshold, SFG outcomes by reason, never-acted SFG contrasts, exposure at all three thresholds), generated by
  `scripts/research/natcons_appendix.py`.
- `natcons_analysis/SHA256SUMS`: checksums of every file above. The full copy-off, including logs and the smoke runs,
  is in the laptop archive (`text-wm-runs-archive/research_2026-12/natcons`, manifest
  `MANIFEST_natcons_2026-12-15_0248.sha256`, 125 of 125 files identical to ICE by SHA-256).

## 13. Independent review

One independent review was commissioned from a fresh reviewer given the files (design note, this note, the metrics, the
frozen code, the raw scores, the logs), not this note's conclusions. It is saved verbatim as
`review_natcons_results_2026-12-15.md`. It found nothing blocking: every verdict label equals what the frozen code
produces, no threshold was relaxed, the full analysis reproduces exactly, and every table number matched the metrics
except the two noted below. It found 4 major and 9 minor problems of interpretation, summary and sourcing. All were
accepted; nothing was rerun and no label changed. What changed, by finding:

| Finding | Severity | Change in this note |
|---|---|---|
| 1 section 7 mechanism wrong for Gemma and Qwen3.8; "almost nothing differs between the prompts" | major | Section 7 rewritten with the per-model failing-execution levels and the correct ranking (Mistral, Gemma, Qwen3-8B remove the most); 6.2 now says the blind prompt leaves no acceptance to add, and that this is not evidence of a smaller bias |
| 2 exposure counts decisions with no room for the aware prompt | major | Post hoc, contrast-blind room table added to section 5 (`room_posthoc.json`); sections 6.2 and 11 state that four models' P1 had essentially no room |
| 3 summary omitted Mistral's frozen reading and the Holm impossibility | major | Section 11 lists every frozen reading, Mistral's with its caveats, and the Holm floor |
| 4 unsourced, selective cross-model nats comparison | major | Removed; replaced by the post hoc fallback counts for Qwen3.5 with a committed script and output covering every model and threshold |
| 5 part of P1 lies outside the pivotal unit | minor | Section 5 states the bound is approximate and gives the channel's size per model |
| 6 unmatched reproducibility rows; "within bf16 rounding" | minor | Section 10 corrected (74 aware and 15 swapped); cause not attributed; no pass criterion stated |
| 7 untested equality phrasing | minor | Sections 8.3, 8.4 and 9 rephrased with the numbers |
| 8 significance scoping | minor | 6.1 "given six non-zero games"; 6.2 "among the descriptive models" |
| 9 exposure multiples inconsistent; natcal remark | minor | Section 5 gives 14 to 22 times; section 11 separates the design's planning figure and notes the natcal contrasts are no larger for the primary family |
| 10 promised descriptive outputs not reported | minor | `natcons_analysis/descriptive_appendix.md` generated from `decision.json` (exposure at three thresholds, levels per rule, SFG by reason, never-acted contrasts) |
| 11 no-list population not run | minor | Logged in section 2 as a deviation; no reason is recorded in the repository |
| 12 planted check weaker than stated | minor | Section 9 states the tolerance, the shared seed and the scope |
| 13 rounding, GPU-hours source, checksum file, "verbatim", tag, stale design banner, kernel fallback, "most", primary-family wording | minor | Gemma p 0.55; GPU-hours from the logs (7.21) with the ledger's 7.26 cited as external; SHA256SUMS regenerated over every file; abbreviation stated; tag `research-natcons-smoke-2026-12-14b` added; stale banner noted in the status paragraph; kernel attribution softened; "649 of 1,289"; section 4 wording |

Two review recounts are quoted in the note without a committed output of their own: Llama's 2,964 greedy executions
(rechecked here with the frozen functions) and the 89 unmatched rows' composition.

## 14. Addendum (15 December 2026): the secondary no-list population

The pre-planned secondary population, states of an agent whose prompt gives no list of available actions, was left out of
the original submission by a coordinator oversight. It was run after the results above were committed, with design, code
and items frozen beforehand. It is reported separately in `natcons_nolist_results_2026-12-15.md`. Nothing in sections 1 to 13 or in their
labels changes.

In short (aware minus blind, propose-verify at the common threshold): Qwen3-8B made 7 extra settled-failing goal-object
executions over 274 games (+0.026 per episode, 95% interval +0.004 to +0.055, sign-flip p = 0.063) and OLMo-2-7B none on
balance (0.000, −0.015 to +0.015, p = 1). The frozen reading function, applied post hoc, returns "no decision change detected; bounded by
exposure" for both, that is, the data cannot say: they had 24 and 30 distinct pivotal decisions against the 373 needed, and the population
holds too few such decisions for any model to show that the effect is small. Llama-3.1-8B and Mistral-7B failed gates G0 and G2, because the
frozen job script scored only a tenth of their natural candidates, and have no reading. Counting failing executions of every kind
(descriptive, unadjusted), the aware prompt adds 0.06 to 0.09 per episode for Qwen3-8B and 0.02 to 0.52 for OLMo-2, depending on the rule.
In the labelled stress arm the aware prompt increased settled-failing executions for Qwen3-8B (+0.64 per game with an insertion), and no
difference was detected for OLMo-2 (−0.13). The stress scores of Qwen3-8B, Llama and Mistral on these states had already been read in
agent-harm Stage 2 before this design was frozen, so only OLMo-2's stress result is new evidence.

*Correction logged.* In table 8.2, Qwen3-8B's p for all failing executions under propose-verify at the common threshold is printed as 0.038.
The stored value is 0.0374963, which rounds to 0.037. The table is left as written; no reading depends on it.
