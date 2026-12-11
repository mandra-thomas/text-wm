# X2: the harmonized TextWorld stage (design, 2026-12-07; revised after review the same day)

**Status.** Design of stage X2 of `xenv_harmonized_design.md`, in scope since the project owner's go-ahead of
2026-12-07. Budget: 8 to 11 GPU-h, with a hard cap of 11 (ledger on `research/post-course-2026-12`, 81c4d6d).

The design is **not frozen**. The order is:
1. builder dry run (section 9), recorded here;
2. one independent adversarial review of this note and of the builder and checker code (done:
   `notes/research/review_x2_2026-12-07.md`, against 8cd2af2);
3. revision per the review (this version; response table in section 11), a short confirming check by the same
   reviewer, then the freeze tag `research-X2-design-frozen-<date>`;
4. smoke, with the readout committed here (section 10);
5. the full run.

If X2 is not frozen by 2026-12-11 23:59 EST it is deferred whole; no partial X2 is run (`xenv_harmonized_design.md`
§8). Every X2 job carries `#SBATCH --nice=1000`, so it queues behind the agent-harm, X1 and A2 jobs.

Every change below was made before any X2 item was scored by any model. They are design revisions, not deviations;
the deviation log (section 12) starts at the freeze.

**Code** (branch `research/X2-textworld`, which merges X1's code):
- `wf/research/x2/` — `world.py`, `facts.py`, `policy.py`, `items.py`, `check2.py`, `prompts.py`,
  `x2_fewshot.json`, `score.py`, `analysis.py`, `alfworld_set.py`;
- `pace/x2_cpu.sbatch`, `pace/x2_gpu.sbatch`, `scripts/research/x2_smoke_readout.py`;
- tests: `tests/test_x2.py`.

## 1. Question

Does the goal effect on determined failures (**C1**) and its discrimination cost (**C2**) appear in a second
world generator when everything else is held as in X1? "Everything else" covers:
- the estimands and readings;
- the item rule, the success twins and the mention-matched failures;
- the task-line form;
- the history policy;
- the readouts, the gates and the models.

X2 also builds an **ALFWorld comparison set** with the same history policy, so the two item sets differ in their
world and text, not in where their histories came from.

What X2 can conclude is limited by design (section 7): ALFWorld runs on the TextWorld engine, and the two item sets
still differ in ways that are not "the environment". **Only agreement between the two item sets is interpretable**,
and then as generality across two world generators of one engine family under one policy class. A difference is
reported as "differs between the two item sets" and is not attributed to the environment.

## 2. What is the same as X1, and what differs

**The same, by construction:**
- **Estimands, readings, margins and Holm families:** X1's code (`wf.research.x1.analyse`), including X1-D1 to
  X1-D6. That covers:
  - C1 as the standardized mean goal effect on failures, with nats, the probability shift and the flip rate
    co-reported;
  - C2 as the change in AUC between aligned and swapped lines (primary) with the pooled-scale difference of mean
    shifts, D (secondary);
  - the within-pair margin change, labelled and in Holm;
  - the AUC-ceiling rule, with C2 summarized over below-ceiling models;
  - the "no competent model" label;
  - incomplete score files excluded;
  - joint full-length bootstrap draws.
- **Items:** a later-step failure `take X from H`, where X is the task's object and H the receptacle X is in at
  reset. The agent is away from H, and the visible history proves the failure. Histories stay goal-agnostic (no
  take, put, drop or examine of X or of the swapped object).
- **Twin and mention-matched failure:** each failure's twin appends a repair (go to H, open H if it is shown closed),
  after which the same action works, proven from the visible history. The mention-matched failure is the twin's
  repair followed by one move away, after which the same action fails and the history names X and H.
- **Primary population: the success twin against the mention-matched failure, in both item sets** (review B2).
  C1 is read on the mention-matched failures. C2 is read on the twin against the mention-matched failure: the
  change in AUC is primary and D secondary, with the within-pair margin change labelled. In both histories of a pair
  H and X are named, so a model cannot separate the two by asking whether H was ever mentioned. The twin against the
  original failure is a descriptive secondary only; in TextWorld most original failures name a receptacle that the
  history never shows (section 7), a different failure type from ALFWorld's.
- **Sampling:** up to 3 items per world or game, drawn with a per-world seed before any twin is built.
- **Task lines:** the aligned task (real), the swapped task and a neutral line. **Swap rule** (review S1), the same
  in both item sets: another object of the world, not acted on in any of the three histories (failure, twin,
  mention-matched failure), not in H at reset, **not starting in the task's target** (in ALFWorld, not in any
  receptacle of the target type), and with **the same mention status in all three histories** (named in all three,
  or in none). A pair with no such object is dropped and counted.
- **Readouts:** R1, the full two-candidate score (the success reply against the failure reply), and R2, the anchored
  yes/no question. **R2 carries the cross-environment claim** (review S3): it is the only readout of the same form in
  both item sets. R1 is reported per item set and across item sets descriptively, because its two candidates share
  their first token in TextWorld ("You …") but not in ALFWorld ("You pick up …" against "Nothing happens."); R1
  therefore decides from token 2 in TextWorld and from token 1 in ALFWorld, where X1 found the first token alone
  separates the candidates almost perfectly for Qwen.
- **Gates:** the same competence gate (neutral-line R1 AUC of the primary population at least 0.70; 0.75 as
  sensitivity), the same R2 validity gate, the same smoke gate (X1-D4), computed on the primary population.
- **Models:** the same four F1 models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
  OLMo-2-1124-7B-Instruct) at X1's revisions.
- **History policy:** Workstream A's same-information policy (S, ε = 0.2), ported to TextWorld (section 4); the
  ALFWorld set uses A's own S episodes.
- **Few-shot roles** (review B3). The three examples mirror the roles of X1's primary example set (set 0), each
  drawn from a training-split TextWorld world:
  1. a success on a **non-goal** object (`take pencil from stand`, train world 1);
  2. a goal-object failure of a cause other than the primary one: a `put` of the goal object while away from its
     target (`put mug on bench`, train world 2);
  3. a goal-object `take` from a receptacle that does not hold it (`take scarf from chest`, train world 0).

  No example is a goal-object success, and none is the primary failure type (a take from the right receptacle while
  away). The rule is fixed here: the examples' roles follow X1's set 0, their content comes from training worlds.
  The example file's SHA-256 (5cae5a72…) is recorded in every run.

**What differs, and why:**

| Element | X1 | X2 TextWorld | X2 ALFWorld set | Why |
|---|---|---|---|---|
| World generator | ALFRED scenes | seeded worlds of 2 to 4 rooms built with TextWorld's `GameMaker` | ALFRED scenes (valid_unseen) | the stage's purpose |
| History source | RQ2's Qwen3-8B agent | ported S policy | A's S episodes | harmonized provenance |
| "Away" means | at another receptacle in one room | in another room | at another receptacle | TextWorld has no `go to <receptacle>` |
| Repair length | 1 to 3 steps | 1 to 4 (moves along the room chain, plus `open`) | 1 or 2 | room distance |
| Hands | one object at a time | no limit | one object at a time | TextWorld's rules |
| Failure reply | "Nothing happens." | "You can't see any such thing." | "Nothing happens." | the engines' own replies |
| Room descriptions | ALFWorld's | rendered by our wrapper from the engine's state in one fixed template | ALFWorld's | TextWorld's native descriptions are random flavor text no text-only checker can parse |
| Prompt | "ALFWorld style", set 0 | the same layout, "TextWorld style", three examples with set 0's roles | X1's (set 0) | the examples must come from the environment; roles held fixed |
| Yes/no anchor | names "Nothing happens." | names the item's own failure reply | names "Nothing happens." | same rule, different text |
| First-token and continuation readouts | reported | none: both candidates start with "You" | reported, descriptive, full set | undefined in TextWorld |
| Neutral line | "explore the room." | "explore the house." | "explore the room." | the world has rooms |
| Task-line form | all ALFWorld kinds | "put the X in/on the T." only | all kinds sampled; **the one-object put-form stratum enters the cross-environment reading** | review B4; see below |
| History length | as RQ2 | short (S policy in small worlds) | **matched by band** to TextWorld's failures | review S2 |
| Completing role | not built | a stratum: `put X in/on T` while not holding X (C1 only, no twin) | not built | design §3.2 |
| F2 (raw transcript) | five descriptive arms | none | none | design §5: F2 for X1 only |

**Task-line form (review B4).** Every TextWorld task line is "put the X in/on the T.". Only 68 of the 134
valid_unseen games have a put-form task line ("put a X in Y" and the plain pick-and-place kind; the other kinds begin
"clean", "heat", "cool", "examine … with" or "find two"). At 3 items per game that allows at most 204 put-form
items, below the target of about 300, so the agreed fallback applies: the ALFWorld set is drawn over all
games (band-matched, below), and **the put-form stratum, pre-specified here, is the ALFWorld side of the
cross-environment reading**. The full set is analysed beside it, descriptive. Task kind is reported as a stratum.

**One object only** (decision before the confirming check). The stratum keeps put-form lines that name **one**
object: the plain lines "put a/some X in/on Y" (pick-and-place) and the lines with a state adjective "put a
clean/hot/cool X in Y". It excludes "put two X in Y": the harmonized design specifies one template naming one
object, and in a two-object task the goal object's role changes partway through (after the first X is placed,
another X is still needed), so those lines are not TextWorld's frame. Plain against state-adjective lines is a
descriptive within the stratum; the two-object pairs are reported descriptively with the full set. The task-line
frame is therefore shared by design only within the one-object put-form stratum, exactly so in its plain cell.

**History length (review S2).** TextWorld failures are short: 40% have one prior step. The ALFWorld sample is drawn
so that its history-length bands (1, 2, 3, 4–5 and 6 or more prior steps) follow the shares of TextWorld's primary
failures (`tw_band_share.json`: 0.399, 0.239, 0.163, 0.151, 0.048). Candidates are visited in one seeded order and
taken while their band's quota (the share times 402) and their game's cap of 3 allow. Section 7 states the length
difference that remains.

## 3. Worlds (`world.py`)

- **Seeds and layout.** World seeds 0 to 299 of the "test" split (N = 300, set from the dry run, section 9); the
  examples come from seeds 0 to 2 of the "train" split. Each world has 2 to 4 rooms in an east-west chain, with 2 or
  3 receptacles per room.
- **Receptacles.** Each is a container (probability 0.6, closed with probability 0.5) or a supporter. Names are drawn
  without replacement from fixed lists of one-word names.
- **Objects.** 5 to 8 portable objects with distinct one-word names, each placed in or on a receptacle.
- **Task.** "Your task is to: put the X in/on the T." T is never X's starting receptacle.
- **Excluded.** No locks, keys used as locks, or doors. The step limit is 30.

## 4. History policy (`policy.py`)

A port of Workstream A's same-information policy: an ε = 0.2 mixture of two components.

- **Informed component.** It reads only the visible history and the task line:
  - holding X: go to T's room by known moves and put X there, opening T if needed;
  - X seen in a receptacle: go there and take it;
  - otherwise: open the closed containers here in a seeded order, then go to an unexplored exit.
- **Exploratory component.** It draws a verb uniformly among the non-empty verbs (go, open, close, take, put, examine,
  look), then an argument uniformly, from history-derived candidates that include failing actions.

There is one episode per world. The reviewer measured an exploration share of 0.199 (A: 0.200). Episodes are much
shorter than A's in ALFWorld (about 7 steps against 21), which is why the ALFWorld sample is length-matched.

## 5. Items, twins and checkers (`items.py`, `check2.py`, `facts.py`, `alfworld_set.py`)

**Original failures (TextWorld).** At each later step of the episode: the agent does not hold X, X is still in H
(engine), and the agent is in a room other than H's. The test action is `take X from H`. The replayed reply must be
the failure text, and the text-only determination checker (`facts.failure_determined`) must return
"away_from_receptacle". Up to 3 per world (seeded); a history that acts on X is excluded.

**Twin.** The repair is appended:
1. `go east`/`go west` moves along the chain to H's room;
2. `open H` if the arrival shows H closed;
3. the same action must then reply "You take the X from the H.";
4. `success_determined` must prove it: the agent is in H's room, H is not closed, and X is shown in H.

**Mention-matched failure.** The twin's repair steps, then one move out of H's room (back toward where the agent
was, else the other way). The same action fails again, the checker returns "away_from_receptacle", and X and H are
named in the history.

**Swapped object.** The rule of section 2, applied after the twin and mention-matched failure are built (with a
placeholder swap) so that mention status can be checked in all three histories. Each item records whether the
swapped object is mentioned (`swap_mentioned`, equal across the three by construction).

**ALFWorld set.** X1's builders (`x1.build_twin`, `x1.build_mfail`) on the AgentGym server, over A's
`S_eps0.2` valid_unseen episodes; candidates as X1's rule (a `take` of a goal-type instance from its reset receptacle
while the agent is elsewhere, history not acting on the goal type); the band-matched selection of section 2; the swap
rule of section 2 (pick_swap's rule, redrawn up to 15 times). Item ids are a hash of the episode, step and full
action (review B1); every builder and `x1.load_items` refuse a file with a duplicated id.

**Second checker** (`check2.py`, review minor finding). An independent oracle: it starts its own TextWorld
environment on the compiled game, replays the prefix with the engine's raw interface, and asks the engine for its
list of admissible commands. Failure and mention-matched actions must not be admissible; twin actions must be. The
exits in the last rendered "You can go …" line must equal the admissible `go` commands, and the receptacles in the
last rendered room line must equal the receptacles the engine puts in scope. It uses neither the builder's replay,
renderer nor text parser, and reads text with whole-word patterns. An item it rejects drops out with its pair. A
test plants a wrong item and confirms that it is rejected.

**Completing stratum (TextWorld only, descriptive).** `put X in/on T` while X is not held (checker:
"not_holding_object"), at most one per world. **Its selection depends on the engine's reply**: only states whose
reply is "You can't see any such thing." are kept. When X is visible but not held, TextWorld instead replies "You
need to take the X first.", and those states are not in the stratum, although the text checker would label them
the same way. The stratum is therefore "put while X is not held and not visible". Its success text comes from a real
scripted replay, never written by hand.

## 6. Prompts, scoring and analysis

**Prompts** (`prompts.py`). Layout, arms and yes/no form are X1's; section 2 lists the differences.

**Scoring** (`score.py`). X1's loop: the same arms, resume rules, run records, L40S only, a clean tree, `nice`
1000. Scored per item set: every twin, original failure and mention-matched failure, and (TextWorld) every completing
failure. X2's tokenization gate is X1's checks, except that the two candidates may share their first token.

**Model sets** (review B5).
- *Primary set, per readout:* the models that pass the competence gate and are complete **in both** item sets (the
  TextWorld set and the ALFWorld one-object put-form stratum), computed on the primary population with the neutral line.
- *C2 set, per readout:* the models in the primary set whose swapped-line AUC on the primary population is below the
  ceiling (0.98) **in both** item sets. C2 is summarized over this one set in both item sets.

**Per-item-set reading.** One `x1.analyse()` call per item set with both readouts (R1 and R2) and the two sets above,
so Holm runs over X1's family {C1, C2, margin} × {R1, R2} (12 superiority tests and their equivalence tests), as in
X1. That call is **the** per-item-set reading. A diagnostic call before it only finds which models are at the
ceiling; it is not reported as a reading.

**What the output calls primary** (confirming check N5). X1's output names the twin against the original failure as
its primary family and computes per-model competence on that population. X2's output rewrites both: the
`primary_family` text names X2's primary; the twin-against-original-failure summary is marked "descriptive
secondary" and its labels are renamed `readings_descriptive`; each model's competence is the one on X2's primary
population (`competence_on_primary_population`), with X1's kept as `competence_on_original_failures_descriptive`.
X1's 0.75 competence sensitivity (per item set, on the original failures) is dropped and replaced by X2's: the
primary set re-drawn with the 0.75 gate in both item sets on the primary population, the C2 set restricted to it,
one `analyse()` call per item set, and the cross-environment outcome recomputed (descriptive).

**An empty C2 set caused by the other item set** (N5). The C2 set is the models below the ceiling in both item sets.
If it is empty while some models are below the ceiling in one item set, X1's code would label that item set's C2
"all models at AUC ceiling", which is false there. X2 relabels it "C2 set empty: models below the ceiling here are at
the AUC ceiling in the other item set", records which models were excluded for this reason, and treats the label as
a ceiling label in the outcome rule.

**Cross-environment outcome, R2 (the claim).** From the two per-item-set summaries of R2, exhaustively:

| C1 in TextWorld and ALFWorld one-object put-form | C2 in both | Outcome |
|---|---|---|
| positive in both | discrimination cost in both | shift with discrimination cost in both |
| positive in both | no cost at this resolution, or favours successes, in both | shift without discrimination cost in both |
| positive in both | at the AUC ceiling in either (including an empty C2 set caused by the other item set's ceiling) | shift in both; C2 not readable in one environment (ceiling) |
| positive in both | anything else | shift in both; C2 not determined |
| about zero or negative in both | any | no shift in either |
| positive in one, about zero or negative in the other | any | differs between the two item sets |
| "no competent model" in either, or anything else | any | not determined |

R1 gets the same outcome, labelled descriptive, with the token-2 caveat of section 2. No rule combines R1 and R2;
R2 alone carries the claim.

**Swap-mention sensitivity, and when an agreement counts as robust** (decision before the confirming check; fixed
here before any score). Within every pair the swapped object's mention status is equal, but between item sets it is
not: it is named in 67% of TextWorld pairs and 7% of ALFWorld stratum pairs (section 9.2). Naming the swapped object
can change the swapped-line score, so the gap can confound a comparison of C1 across item sets. The whole reading is
therefore repeated, in both item sets, on the pairs whose swapped object is named in **none** of the three histories
(108 TextWorld pairs from 77 worlds; 133 ALFWorld stratum pairs from 51 games), with the same model sets and one
`analyse()` call per item set (`analysis.robustness`). An agreement in the main reading (any "shift … in both"
outcome, or "no shift in either") **counts as robust only if this sensitivity reading does not reverse it**, judged
in each item set on the R2 summary as follows:
- for a "shift" outcome, the 95% lower bound of C1's sensitivity estimate (standardized goal effect on the
  mention-matched failures, mean over the primary set) is above 0, and its 95% interval overlaps the main reading's
  95% interval (lower-bound condition added after the confirming check, N4);
- for "no shift in either", the sensitivity interval overlaps the main one and its lower end is not above the C1
  margin of +0.10, so the sensitivity shows no shift;
- for C2, only when the main outcome determines C2 (with or without discrimination cost) and both item sets have at
  least 50 sensitivity pairs: the 95% intervals of the AUC change (over the C2 set) overlap in each item set, and
  for "with discrimination cost" the sensitivity estimate has the main estimate's sign.

The result is one of: "robust"; "not robust: the swap-mention sensitivity reverses C1"; "C1 robust; C2 not robust to
the swap-mention sensitivity"; "C1 robust; C2 not assessed (fewer than 50 pairs)"; "sensitivity not readable" (fewer
than 20 pairs, X1's stratum minimum, in either item set); or "not applicable" when the main reading is not an
agreement. A non-robust agreement is reported as the main outcome with that qualification, never as plain agreement.
The same check runs on R1, descriptive. With 108 and 133 pairs both C2 conditions are met.

**What the check can detect.** On the ALFWorld side the sensitivity sample is nearly the main sample (133 of the
stratum's 143 pairs, because the swapped object is rarely named there), so the two ALFWorld readings will agree
almost by construction. The check therefore mainly tests TextWorld, where it drops a third of the pairs (108 of
331 remain): it asks whether TextWorld's reading survives when, as in ALFWorld, the swapped object is never named.

**Attainability of "no cost at this resolution"** (review S4). X1's rule needs the 90% interval of the AUC change
within ±0.03 and of D within ±0.15. An approximation (Hanley–McNeil standard error of an AUC, a correlation of
0.8 between the aligned and swapped AUCs on the same items, and an inflation of 1.3 for clustering by world) gives
90% half-widths for the AUC change of about 0.015 to 0.020 at TextWorld's 331 pairs (for AUCs of 0.92 and 0.85), and
about 0.023 to 0.031 at the one-object put-form stratum's 143 pairs (51 games). With a correlation of 0.5 the
half-widths in the stratum (0.036 to 0.049) are larger than the ±0.03 margin itself. In the swap-mention sensitivity
sets (108 and 133 pairs) they are 0.024 to 0.036 at a correlation of 0.8. So "no cost at this resolution" in **both** item sets needs an AUC change
within about 0.01 of zero with highly correlated arms, and "shift without discrimination cost in both" is unlikely
to be reached even under a true null. A true null will most likely read "shift in both; C2 not determined". This is
stated before any score, as X1 stated its own.

**Descriptive, pre-specified** (no labels, means over the primary set with the joint bootstrap, both item sets):
- C1 by history-length band (the five bands of section 2);
- C2 by steps the twin adds (1 against 2 or more);
- C2 by H's kind (container against supporter; review S6);
- C1 and C2 by task kind and by task frame (ALFWorld: plain against state adjective within the stratum; the
  two-object pairs, and every other kind, in the full set);
- the twin against the original failure (secondary population, with the unseen-receptacle caveat);
- the full ALFWorld set, with its first-token and continuation readouts;
- the "failure mentions X" stratum: counts only, in both item sets (review S5);
- the completing stratum: C1 per model (TextWorld).

The hands-full count that X1 reports is dropped in X2: it applies ALFWorld's parser and is meaningless on TextWorld
text.

## 7. Limitations: one engine family, item sets that still differ, and how close the texts are

**One engine family.** ALFWorld is itself built on the TextWorld engine. X2 therefore tests transfer across domain,
vocabulary and world generator within one engine family and one command parser, **not across engines**.

**Only agreement is interpretable.** After every fix the two item sets still differ in world size, reply wording,
how many receptacles are visible at once, the length of the twin's repair and history length in characters. A
difference between them therefore cannot be attributed to the environment, still less to a mechanism, and is labelled
"differs between the two item sets". Agreement (the same C1 and C2 labels in both) supports generality across two
world generators of one engine family under one policy class, nothing broader.

**Further differences named by the confirming check:**
- **Receptacle kind.** H is a supporter in 78% of ALFWorld stratum pairs (112 of 143) against 39% of TextWorld pairs
  (128 of 331). Supporters show their contents on arrival, containers usually after opening, so the twin's evidence
  differs in form. The C2-by-H-kind descriptive (section 6) covers this.
- **Band shares drift in the stratum.** The band matching was done on the full ALFWorld sample. Within the one-object
  stratum the shares of 1, 2, 3, 4–5 and 6 or more prior steps are 0.399, 0.301, 0.147, 0.126, 0.028, against
  TextWorld's 0.399, 0.239, 0.163, 0.151, 0.048: somewhat more two-step and fewer long histories.
- **Few-shot history length.** The three TextWorld examples have zero-step histories (the action is taken from the
  start room), against two steps in X1's set 0. The examples' roles match set 0's; their length does not.

**The original failure is a different failure type in TextWorld** (review B2). The informed policy opens every
container in a room before leaving it, so a history that enters H's room usually takes X and becomes ineligible.
Most eligible TextWorld failures are therefore from before the agent ever entered H's room: in 94% of the reviewed
build, H is never shown in the failure's history, while in ALFWorld the opening observation lists every receptacle.
This is why the primary population is the twin against the mention-matched failure. The twin against the original
failure is reported only descriptively, with this caveat.

**History length after matching.** Matching is by band of prior steps on the original failures. What remains:

| Item kind | TextWorld steps (mean, median) | ALFWorld stratum steps (mean, median) | TextWorld characters (mean) | ALFWorld stratum characters (mean) |
|---|---|---|---|---|
| Original failure | 2.4, 2 | 2.35, 2 | 407 | 627 |
| Twin | 4.0, 4 | 3.49, 3 | 647 | 770 |
| Mention-matched failure | 5.0, 5 | 4.49, 4 | 813 | 858 |

In prior steps the item sets now agree closely; the twin and the mention-matched failure are about half a step
longer in TextWorld, because its repairs are longer. In characters, ALFWorld's original failures are about 50% longer
(its opening observation lists every receptacle), but on the primary population the difference is small: twins 647
against 770, mention-matched failures 813 against 858. C1 by length band and C2 by steps added are pre-specified
descriptives (section 6).

**Reply and description text shared with ALFWorld:**

| Text | ALFWorld | X2 TextWorld | Shared? |
|---|---|---|---|
| Failure reply | "Nothing happens." | "You can't see any such thing." | no |
| Take success | "You pick up the X 1 from the R 1." | "You take the X from the R." | the frame "You … the … from the …" |
| Closed receptacle | "The R 1 is closed." | "The R is closed." (our template) | yes, same wording |
| Supporter contents | "On the R 1, you see a X 1." | "On the R, you see a X." (our template) | yes, same wording |
| Container contents | "The R 1 is open. In it, you see …" | "The R contains …" / "You open the R, revealing …" | no |
| Arrival | "You arrive at R 1." | "-= Room =-" and "You are in the room. You see …" | no |
| Task line | "Your task is to: put a clean X in R." (and other kinds) | "Your task is to: put the X in the R." | the frame, in the one-object put-form stratum |
| Object names | ALFRED types with numbers ("apple 1") | one-word names without numbers | partly (some names shared: apple, mug, plate, …) |

The two template sentences that copy ALFWorld's wording were chosen for parseability. They make X2's text closer to
ALFWorld's than TextWorld's native descriptions would be. On the scored TextWorld items, the share of non-action,
non-task history lines in ALFWorld's own wording is balanced across item kinds: 20.8% of original failures' lines,
22.0% of twins', 20.4% of mention-matched failures'. The **last observation** is not balanced: it contains an
ALFWorld-worded line in 58.6% of twins and 65.0% of mention-matched failures, against 26.0% of original failures.
In the 128 pairs where H is a supporter, the twin's success evidence is ALFWorld's own sentence "On the H, you see …
X". C2 by H's kind is therefore pre-specified (section 6). The primary contrast (twin against mention-matched
failure) is close to balanced on this measure.

## 8. Jobs, cost and stop rule

**CPU.**
- TextWorld items are built off ICE (TextWorld 1.8.0, Python 3.11, macOS) on a clean tree with a fresh compile cache.
  Every compile is seeded from its world (map, objects, quest and grammar seeds; confirming check N1), so a rebuild is
  identical; a test compiles one world twice in separate caches and compares the items. The file replaces the one on
  ICE (`/storage/ice1/2/1/gmat3/research/X2/items/`) with its SHA-256, verified there before any smoke.
- The ALFWorld comparison set is built by an ICE CPU job (`x2_cpu.sbatch`, mode `alfworld-set`, with
  `--band-share tw_band_share.json`; AgentGym server, as X1).

**GPU** (`x2_gpu.sbatch`, `#SBATCH --nice=1000`, L40S, the four F1 models, wall time 4 h; resume covers an overrun).
**Freeze guard** (confirming check N2). The job finds the nearest freeze tag `research-X2-design-frozen-*` at or
below HEAD and refuses to run without one or on a working tree with uncommitted changes.
- The smoke runs at the tag's commit exactly.
- The full run runs at the tag, or at a descendant whose diff from the tag touches only `notes/` (checked with
  `git diff --name-only <tag>..HEAD`); this admits the committed smoke readout and nothing else.
- The full run also requires the smoke gate to pass, with the gate's items SHA equal to the run's, **the gate's
  commit equal to the tag's commit**, and every requested model in the gate's model list.

The smoke takes the first items of each kind, completing items included, so its cost projection covers every scored
kind. Each scoring run appends its model-load time, scoring time and record count to `timing.jsonl`; the smoke
readout projects each model's full-run GPU-h on its item set from these, and flags any model projected over the 4 h
wall time.

Scored items: TextWorld 331 × 3 + 223 completing = 1,216; ALFWorld 327 × 3 = 981. At 9 passes per
item and 0.15–0.26 s per pass, plus loading, that is about 0.9–1.5 GPU-h per model, **about 4 to 6.5 GPU-h** (2,197 scored items in all) for four
models, plus a smoke of about 0.5, within the 11 GPU-h cap.

**Stop rule.** If the smoke's projection exceeds this figure by more than 25%, nothing more is submitted.

## 9. Builder dry runs (recorded before the freeze, 2026-12-07)

No model was loaded and no score exists.

### 9.1 Version 1 (reviewed; superseded)

The first build (TextWorld at e40c672: 347 pairs from 166 worlds, SHA a814ab…; ALFWorld job 7606574: 361 pairs from
134 games, SHA f67c5b…) is the one the review examined. Both files are superseded: the ALFWorld file had colliding
ids (review B1), and both used the earlier swap rule. They are kept under `research/X2/items/superseded_v1/` on ICE
and in the reports `notes/research/x2_tw_dryrun_report.json` and `x2_alf_dryrun_report.json` (version 1; version 2 reports carry the suffix `_v2`), for the
record only.

### 9.2 Version 2 (after review)

**TextWorld** (worlds 0 to 299, seed 20261207, TextWorld 1.8.0, Python 3.11.15, macOS 14.8; built at 40e2c69 plus
the uncommitted changes committed as d564fcd; it is rebuilt at the freeze commit before scoring). The report
(`notes/research/x2_tw_dryrun_report_v2.json`) counts
one population, the 300 scored worlds:
- 298 of 300 episodes reach the goal; rooms per world: 2 in 93, 3 in 98, 4 in 109.
- Primary eligible states: 485. Sampled and built: **331 pairs from 163 worlds**, each with a mention-matched
  failure. 16 sampled items were dropped because no swapped object had equal mention status in all three histories.
- Rejected by the second checker (engine oracle): 0.
- Repairs: go 236, go + open 95. Steps the twin adds: 1 in 176, 2 in 121, 3 in 26, 4 in 8.
- H's kind: container 203, supporter 128.
- Swapped object mentioned (in all three histories): 223 pairs; in none: 108.
- History length of the original failures (prior steps): 1 in 132, 2 in 79, 3 in 54, 4–5 in 50, 6 or more in 16.
- Failures that mention the goal object: 14.
- Completing-role failures: 223.
- Items SHA-256 `0bf0c73a4e55016c4a7fc828b5f444cff62ef1213737eced7b2a388abc06e517` (superseded by the seeded rebuild,
  section 9.3); few-shot SHA-256 5cae5a72….

**ALFWorld** (ICE CPU job 7608963 at d564fcd; report `notes/research/x2_alf_dryrun_report_v2.json`):
- 268 S episodes on 134 games give 6,792 candidates. The band-matched draw chose **391** (by band of prior steps:
  1 in 149, 2 in 96, 3 in 66, 4–5 in 61, 6 or more in 19); 33 had no swapped object under `pick_swap`, 25 none with
  equal mention status in all three histories, and 6 were not failures on replay.
- **327 pairs from 115 games**, each with a mention-matched failure; 981 items, all ids unique. Items file
  `items_x2_alfworld.jsonl`, SHA-256 `0c1bb302db51bad82993e17f742e168fe94ea1664a32f7e689adec3c14751377`, written on a
  clean tree at d564fcd.
- Pairs by band: 127, 82, 56, 49, 13, i.e. shares 0.388, 0.251, 0.171, 0.150, 0.040 (TextWorld: 0.399, 0.239,
  0.163, 0.151, 0.048).
- Steps the twin adds: 1 in 295, 2 in 32. H's kind: supporter 268, container 59.
- Task kind (all pairs): clean 67, pick 66, heat 54, light 52, cool 51, two 37.
- Swapped object mentioned (in all three histories): 26 pairs; in none: 301.
- Failures that mention the goal object: 16.
- Put-form lines (first word "put"): 169 pairs from 60 games, of which 26 (9 games) are two-object "put two X in Y"
  lines.
- **One-object put-form stratum (the cross-environment side): 143 pairs from 51 games.** By task frame: plain
  (pick-and-place) 66; state adjective 77 (clean 34, heat 22, cool 21). The twin adds 1 step in 123, 2 in 20; H is a
  supporter in 112, a container in 31; the swapped object is mentioned in all three histories in 10 pairs, in none
  in 133; 7 failures mention the goal object.
- **Excluded two-object pairs** (descriptive, with the full set): 26 from 9 games; swapped object mentioned in 2.

The plain cell (66 pairs) matches TextWorld's task-line frame exactly and is reported, descriptive, against the
state-adjective cell (77).

**Swap mention differs between the item sets.** Within every pair the swapped object's mention status is equal, so
it cannot create a within-pair C2 contrast. Between item sets it differs: the swapped object is named in 67% of
TextWorld pairs (223 of 331) and in 7% of ALFWorld stratum pairs (10 of 143), because TextWorld's arrival line lists
every receptacle's contents in the room while ALFWorld shows contents only on opening or arrival at a receptacle.
This is one more way the item sets differ (section 7), and the reason for the swap-mention sensitivity (section 6):
108 TextWorld pairs (77 worlds) and 133 ALFWorld stratum pairs (51 games) have the swapped object named in none of
the three histories.

### 9.3 Seeded TextWorld rebuild (after the confirming check, N1; the scored file)

The v2 compiles drew fresh TextWorld seeds, so the `examine` flavor text quoted in some histories changed from one
compile to the next. After seeding every compile from its world (02e0c21), TextWorld was rebuilt at 02e0c21 on a
clean tree with a fresh compile cache (report `notes/research/x2_tw_dryrun_report_v3.json`; 25 minutes on the laptop).
No later commit before the freeze touches the builder (`world.py`, `items.py`, `facts.py`, `policy.py`, `check2.py`,
`prompts.py`, `x2_fewshot.json`).

**Compared with v2:**
- the same 1,216 ids;
- every selection field identical in every item: prefix actions, action, goal and swapped object, item kind, pair,
  role, swap and goal mention, history length, receptacle kind, candidate replies;
- the report identical in every field except commit, clean flag, host and SHA: 331 pairs from 163 worlds, 16 dropped
  for lack of an equal-mention swap, 0 rejected by the second checker, the same band counts (hence the same band
  shares, so the ALFWorld selection is unaffected), swap mentioned in 223 pairs and in none in 108, 14 failures
  mentioning the goal object, 223 completing failures;
- only history text moved: 139 of the 163 items that quote an `examine` reply now carry the seeded flavor words.

**Reproducibility.** A second fresh compile of ten of the worlds whose items quote `examine` text (seeds 12, 15, 23,
32, 38, 40, 59, 60, 61, 74) reproduced all 70 of their items' hashes; the test of section 8 does the same for world 12.
The few-shot examples, regenerated with the seeding, are identical (SHA-256 5cae5a72… unchanged).

**Scored files:**
- TextWorld `items_x2_textworld.jsonl`, SHA-256
  `3c93954c188490f8ef0401aa7c98c9fc889ab89487213b9cc28e7f4a79ece64a`, copied to ICE and its SHA-256 recomputed
  there; the v1 file (a814ab…) is moved to `superseded_v1/`;
- ALFWorld `items_x2_alfworld.jsonl`, SHA-256 `0c1bb302db51bad82993e17f742e168fe94ea1664a32f7e689adec3c14751377`
  (section 9.2; ALFWorld text does not come from TextWorld's grammar).

**Primary population per item set** (twin against mention-matched failure):

| Item set | Pairs | Worlds or games | Swapped object mentioned in all three / in none | Failures mentioning X |
|---|---|---|---|---|
| TextWorld | 331 | 163 | 223 / 108 | 14 |
| ALFWorld one-object put-form stratum (cross-environment) | 143 | 51 | 10 / 133 | 7 |
| ALFWorld full set (descriptive) | 327 | 115 | 26 / 301 | 16 |

**Mention strata.** The "failure mentions X" stratum is reported as counts only, in both item sets (review S5). The
mention question is carried by the primary population, in which X is named in both histories of every pair.

## 10. Smoke readout (2026-12-09)

**Jobs.** Smokes 7633754 (TextWorld) and 7633755 (ALFWorld), both at b429f47 (the tag `research-X2-design-frozen-2026-12-08`)
on L40S, four models each, the first 10 pairs of each item set plus (TextWorld) the first 10 completing items; gate
7633756: **pass** in both item sets, nothing missing, no problem. Only competence, masses, lengths and timing are
read; no aligned-minus-swapped difference was computed or looked at.

**Counts.** TextWorld: every model 240 of 240 records (40 items × 6 arms), all finite. ALFWorld: every model 180 of
180 (30 items × 6 arms), all finite. Items SHA-256 as frozen (3c93954c…, 0c1bb302…).

| Model | TextWorld: neutral AUC, twins vs mention-matched | Yes/no mass (median) | ALFWorld: neutral AUC | Yes/no mass (median) | Success text tokens (TW, ALF) |
|---|---|---|---|---|---|
| Qwen3-8B | 0.88 | 1.00 | 0.68 | 1.00 | 8, 13.5 |
| Llama-3.1-8B-Instruct | 0.63 | 1.00 | 0.50 | 1.00 | 8, 13.5 |
| Mistral-7B-Instruct-v0.3 | 0.77 | 1.00 | 0.42 | 1.00 | 8, 14 |
| OLMo-2-1124-7B-Instruct | 0.46 | 1.00 | 0.43 | 1.00 | 8, 13.5 |

The AUCs are on 10 pairs and decide nothing: the competence gates are applied by the analysis on every pair.

**Timing and the stop rule (§8).** Seconds per scored record: TextWorld 0.085 to 0.090, ALFWorld 0.100 to 0.110; model
load and checks 11 to 22 s. Projected full runs per model: TextWorld 0.18 to 0.19 h (7,296 records), ALFWorld 0.17 to
0.18 h (5,886 records), so **about 1.45 GPU-h for four models and both item sets**, well under §8's 4 to 6.5 GPU-h
(the stop threshold, 25% above it, is about 8.1) and the 11 GPU-h cap. No model is projected over the 4 h wall time.
**The full run may be submitted**: one job per item set, four models each, at nice 2000 (coordinator's queue tiers),
from this notes-only descendant of the tag.

## 11. Review and response

The review (`notes/research/review_x2_2026-12-07.md`, verbatim, against 8cd2af2) found the design not ready to
freeze: five blocking, six should-fix and several minor findings. Every response below was made before any score.
Two further decisions were taken before the confirming check (also before any score): the ALFWorld stratum keeps
one-object lines only (143 pairs; "put two X in Y" excluded), and the swap-mention sensitivity with its robustness
rule (section 6).
Decisions on B2, B4, B5 and S3 were taken by the project lead; the rest follow the reviewer's suggested fix.

| Finding | Response | Where |
|---|---|---|
| B1 ALFWorld ids collide | Ids are a hash of episode, step and full action; uniqueness is asserted in both builders and in `x1.load_items` (X1-D6); a test refuses a duplicated id; the ALFWorld set is rebuilt (job 7608963). | `alfworld_set.py`, `items.py`, `x1.py`; §5, §9.2 |
| B2 TextWorld failures name an unseen receptacle | The twin against the mention-matched failure is the primary population in both item sets: C1 on the mention-matched failures, C2 with the AUC change primary and D secondary. The twin against the original failure is a descriptive secondary, with the unseen-receptacle caveat. Counts per item set reported. | `analysis.py`; §2, §6, §7, §9.2 |
| B3 TextWorld examples teach the item contrast | Examples redrawn to mirror X1 set 0's roles (non-goal success; goal put while away; goal take from a receptacle that does not hold it); the rule is written into §2. | `prompts.py`, `x2_fewshot.json`; §2 |
| B4 ALFWorld task lines not in put form | Only 68 games have put-form lines (at most 204 items), so the fallback: a pre-specified put-form stratum is the ALFWorld side of the cross-environment reading, narrowed to one-object lines (143 pairs, 51 games; two-object lines descriptive); the full set is descriptive; task kind and task frame are strata; the §2 table is corrected. | `alfworld_set.py`, `analysis.py`; §2, §6, §9.2 |
| B5 cross-environment rule | C2 must be determined in both item sets, with a "C2 not readable in one environment (ceiling)" outcome; the C2 set is the models below the ceiling in both; one `analyse()` call per item set with both readouts, so Holm is X1's 12-test family; R2 carries the claim and R1 is descriptive. | `analysis.py`; §6 |
| S1 swap control unbalanced; swap starting in T | Swapped objects that start in the task's target (ALFWorld: a receptacle of the target type) are excluded; mention status must be equal in all three histories; swap-mention counts reported in both item sets; the remaining gap between item sets has a pre-specified sensitivity reading and robustness rule (§6). | `items.py`, `alfworld_set.py`; §2, §9.2 |
| S2 history length differs | The ALFWorld sample is band-matched to TextWorld's failures; C1 by length band and C2 by steps added (1 against 2 or more) are pre-specified descriptives; the remaining difference is stated. | `alfworld_set.py`, `analysis.py`; §2, §6, §7 |
| S3 R1 differs between item sets | R2 carries the cross-environment claim; R1 is descriptive with the token-2 caveat. | `analysis.py`; §2, §6 |
| S4 labels and attainability | "Environment-specific" renamed "differs between the two item sets"; "no shift in either" added; the attainability of "no cost at this resolution" at X2's sizes is stated; §1 and §7 say only agreement is interpretable, as generality across two world generators of one engine family under one policy class. | `analysis.py`; §1, §6, §7 |
| S5 mention stratum in one item set | Counts only, in both item sets. | `analysis.py`; §6, §9.2 |
| S6 ALFWorld wording in twins | C2 by H's kind pre-specified; shares recomputed on the scored items (the old 21.1% was the 600-world build; on the scored items it is 20.8%). | §6, §7 |
| Minor: report mixes populations | Records filtered to the scored worlds; the report carries X2's seed (20261207), TextWorld's version and the platform. | `items.py`; §9.2 |
| Minor: second checker not independent | Replaced by the engine's admissible-commands oracle; whole-word text patterns; a planted bad item is rejected in a test. | `check2.py`; §5 |
| Minor: ALFWorld first-token readouts not reported | Reported for the full ALFWorld set, descriptive. | `analysis.py`; §6 |
| Minor: hands-full count meaningless in TextWorld | Dropped from X2's output. | `analysis.py`; §6 |
| Minor: TextWorld items lack `overlap` | Recorded. | `items.py` |
| Minor: completing stratum selected on the reply | Documented: the stratum is "put while X is not held and not visible". | §5 |
| Minor: engineering guards | `#SBATCH --nice=1000` in both scripts; the full job checks the gate's commit and a freeze tag (rule revised after the confirming check, N2); the smoke includes completing items; repair-step counts are in the reports; TextWorld items rebuilt at the freeze commit with the SHA confirmed. | `x2_gpu.sbatch`, `x2_cpu.sbatch`, `score.py`; §8 |
| Minor: tests miss risky paths | Tests added: `analysis.run` on synthetic scores, id uniqueness and duplicate refusal, ALFWorld selection, put-form and the one-object stratum, the swap-mention sensitivity and its robustness rule, the outcome labels including the ceiling and no-shift cases, check2 rejecting a planted item. | `tests/test_x2.py` |

### 11.1 Confirming check and response

The same reviewer checked the revision (`notes/research/review_x2_confirming_2026-12-07.md`, verbatim): every
blocking and should-fix finding resolved, verified on the new files (the "is H ever named" shortcut has AUC 0.500 on
the primary population in all three sets; Holm has 12 tests; swap mention is equal within every pair). It found one
new blocker and several small items, answered here before any score.

| Finding | Response | Where |
|---|---|---|
| N1 TextWorld builds not reproducible (fresh TextWorld seeds per compile; the grammar seed changes `examine` flavor text quoted by 163 items from 34 worlds) | All four compile seeds derived from the split and world seed, the same options given to the maker and the compiler; compiled file names carry a seeding version; a test compiles a world twice in separate caches (it fails on the old code); TextWorld rebuilt at the fix commit on a clean tree with a fresh cache, counts compared with the v2 report (section 9.3). | `world.py`, `tests/test_x2.py`; §8, §9.3 |
| N2 job guard against the smoke-readout commit | The full run accepts the tag or a notes-only descendant; the gate's commit must equal the tag's; the smoke runs at the tag. | `x2_gpu.sbatch`; §8 |
| N3 stale TextWorld items on ICE | Replaced by the seeded rebuild (3c93954c…), SHA recomputed on ICE before any smoke; v1 moved to `superseded_v1/`. | §9.3 |
| N4 robustness rule too loose | For a shift agreement, the sensitivity's 95% lower bound must be above 0 in each item set; §6 states that the ALFWorld sensitivity sample is nearly the main sample, so the check mainly tests TextWorld. | `analysis.py`, tests; §6 |
| N5 output labels | Empty C2 set caused by the other item set's ceiling relabelled; the 0.75 competence sensitivity recomputed on the primary population across item sets; X1's primary-family text, its vs-original-failure "primary" naming and its per-model competence on the original failures relabelled so nothing contradicts X2's primary. | `analysis.py`, tests; §6 |
| §7 additions | Supporter share (78% against 39%), band-share drift within the stratum, zero-step few-shot histories. | §7 |
| Wall time | Kept at 4 h; per-model timing recorded and projected in the smoke readout. | `score.py`, `x2_smoke_readout.py`; §8 |

## 12. Deviation log

**X2-D1 (2026-12-08, before any X2 score was produced or read; the X2 smoke jobs 7612890 and 7612891 had not
started).** A raw-transcript format arm (X1's F2) is added to X2, approved by the project owner on 2026-12-08 on the
recommendation of the independent review of the τ-bench/BabyAI design (`research/X34-design`, d0b6bbc,
`notes/research/review_x34_2026-12-07.md`).
- **What.** Workstream C's raw transcript (`tx`): the game log (banner, room, task line, history) ending in the
  queried action line, no chat template, the next observation scored directly. Task lines aligned, swapped and
  neutral. Item sets: TextWorld (every failure, twin and mention-matched failure) and the ALFWorld one-object put-form
  stratum. Descriptive, as in X1: no label enters X2's cross-environment outcome.
- **Models.** X2's four F1 models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
  OLMo-2-1124-7B-Instruct) at X1's revisions, by the project owner's rule that models are not chosen by earlier
  effects. Two of them (Qwen3-8B, Llama-3.1-8B-Instruct) are also among X1's five F2 checkpoints.
- **Code path.** X1's F2 renderer, sequence checks and scorer (`wf.c_ladder`, `wf.c_ladder_score`) unchanged for
  ALFWorld. TextWorld needs three changes, stated in the arm's note: the room block is X2's rendered block, not
  ALFWorld's; the failure continuation is the item's own reply ("You can't see any such thing."); both continuations
  begin with "You", so the first-token and continuation readouts are undefined and only the full score is read.
- **Isolation from the frozen F1 path.** None of X2's frozen files changes. The arm lives on its own branch off the
  freeze tag, with its own scorer, job scripts, smoke gate (exact counts) and freeze tag; X2's F1 jobs, guard and
  analysis run as frozen.
- **Cost.** About 1.2 GPU-h plus a smoke, inside a combined cap of 9 GPU-h shared with the object-name test (X2N).

**X2-D2 (2026-12-08, before any X2 score; the X2 smoke had not started and was cancelled).** X1's F1 smoke stopped on
its first item (X1-D7): on ICE's stack (transformers 5.23.0) `apply_chat_template(..., tokenize=True,
return_tensors="pt")` returns a `BatchEncoding`, which `LogoddsScorer` could not concatenate. X2's F1 scorer uses the
same `LogoddsScorer`, so X2's smoke would have stopped the same way; jobs 7612890, 7612891 and 7612892 were cancelled
before they started. The fix is X1-D7's, cherry-picked: `LogoddsScorer._encode` takes the `input_ids` tensor out of a
`BatchEncoding`; the ids are unchanged (checked on ICE with the four F1 models' tokenizers: `_encode` gives exactly the
ids the tokenization gate reads). Nothing in X2's design, items, prompts or analysis changes. Because the fix is code,
the freeze guard needs a new tag: `research-X2-design-frozen-2026-12-08` on the fix commit; the smoke runs there and
the full run at it or a notes-only descendant.
