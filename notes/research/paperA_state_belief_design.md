# PA-SB: graded state tracking and belief consistency (Paper A), design (2026-12-14)

Status: revised after one independent review (`review_paperA_state_belief_2026-12-14.md`; all blocking and major
findings addressed, responses there). Nothing has been scored. Code: `wf/research/sb/`, jobs: `pace/research/PA_*`,
tests: `tests/research/test_sb.py`. What earlier studies already answer, and what is missing, is in
`paperA_state_belief_existing.md`. Coordinator flags from the Paper A gap audit (`research/paperA-gap-audit`, f07e5e4)
are folded in (sections 6, 11, 12; flag 3 in section 15).

## 1. The question in plain words

When a language model predicts whether an action in a text game will work, naming the action's object in the agent's
task line raises its predicted success, even when the history shows the action must fail. Three explanations fit
most of the record:

- **Override.** The model has read the deciding fact from the history, and the goal still moves its prediction.
- **Hint where tracking fails.** The model has not read the deciding fact, or has read it and not applied it. For the
  model the outcome is then open, and the goal acts as a hint that the action works.
- **Content-blind boost.** The goal adds a fixed push whatever the model knows.

This study measures, pair by pair, whether the model has read ("registered") the fact that decides the outcome. It
then asks whether the goal effect disappears on registered items (hint) or stays (override or boost). It makes
registration graded by placing the deciding evidence 1, 2, 4 or 8 steps before the question, or stating it outright,
or stating it so that one inference is needed. The second part asks the model what it believes about the deciding
state in four ways. Its forced-choice and polarity-balanced answers define registration; the rest is a pre-specified
descriptive decomposition of four failures: not reading the evidence, not inferring from it, letting the proposed
action presuppose the answer, and an outcome prediction moved by the goal although the belief is right. Only
registration carries confirmatory tests (section 10).

## 2. What is new against earlier work

F2 tested evidence 4 to 10 steps back and found no competent model; its histories had steps that do nothing, its
examples had no history, and distances 1 to 3 were never tested. F3b found that chat Qwen3-8B can say where the agent
is when the action is not shown, that showing the action reverses the answer, and that its prediction ignores the
answer anyway. W3 found that stating the deciding conditions removes Qwen's effect. No study has paired registration
and the goal effect on the same items in an off-the-shelf model. Details: `paperA_state_belief_existing.md`.

## 3. Items (TextWorld, X2's engine and wrapper)

A world has 2 or 3 rooms. Room R holds three containers (H, K, M) and a table-like supporter L. H and K are empty. The
agent carries an object W (taken from L at the start). The task line is "put the W in the H"; the action asked about
is `insert W into H`, the step that would complete the task. The engine replies "You put the W into the H." if H is
open and "The H is closed." if it is closed (checked on every world).

Each world gives one **pair** of histories per condition: a success member (H open at the end) and a failure member (H
closed). The two members are identical except for one step, the **deciding step**. There are two pair types,
balanced over worlds:

- **close-type:** H and K are open; the success member closes K, the failure member closes H;
- **open-type:** H and K are closed; the success member opens H, the failure member opens K.

Opening an empty container prints no contents, so the deciding step never names the carried object. Across the two
types the action's receptacle is named by the deciding step in failures (close-type) and in successes (open-type).
"The receptacle was just named" and "how often it is named" therefore carry no information about the outcome over the
item set. The counts of H's opens and closes do carry some (AUC about 0.68), because those counts track the state.

In each pair, one member's deciding step names H and the other's names K. For the K-kind member the distance k is the
distance of the deciding event, while H's own last evidence lies further back. After the deciding step, H and K are
always in opposite states, so a model can also get a pair right by reading K's last event and inverting it. That is
still tracking a deciding event, but of K and of the H-K relation. Every item records `deciding_names_H` and
`h_evidence_distance` (steps back to the last observation that shows H's state). Registration is read per pair, and
pairs are compared within pair type, so the two kinds are balanced in every comparison (section 10).

After the deciding step come up to seven **natural intervening steps**, the same in both members: opening and closing
the third container M, taking and putting the other objects (Y from M, V from and onto L), examining things, and
taking stock of what the agent carries. None touches H or K, none moves to another room, and `look` is never used, so
nothing after the deciding step shows H's state. There are no steps that do nothing.

**Conditions** (each world, both members):

| Condition | History | Added before the question |
|---|---|---|
| k1 | deciding step is the last step | nothing |
| k2 | one natural step after it | nothing |
| k4 | three natural steps after it | nothing |
| k8 | seven natural steps after it | nothing |
| stated | as k8 | "Known state: The H is open. The K is closed." (truth; order balanced) |
| inference | as k8 | "Known state: The K is closed, not open. The H is in the opposite state to the K." |

In the inference condition both members' sentences hold the same characters; the one word-order difference points the
wrong way for a reader who does not parse it (the success member's sentence begins with "closed").

**Partitions.** Practice (48 worlds, split `sb-practice`) and evaluation (240 worlds, split `sb-eval`) are built from
different seeds and split names. The build refuses a world whose content, seed and split aside, occurs in both. Three
prompt examples come from a third split (`sb-train`):

- an insertion that works, where H was opened 3 steps back;
- a natural step that works;
- an insertion that fails, where H was closed 5 steps back.

These distances are not among those tested. Both insertion examples show the deciding step on H itself, so no example
demonstrates the K-inversion regularity (review item 4). They are committed in
`wf/research/sb/sb_fewshot.json`; the build job rebuilds them on ICE and refuses to continue if they differ by a byte.

**Checks per world** (`items.check_world`): every scripted step gets a reply of the expected form; the engine's reply to
the action is exactly the success or failure reply; an engine oracle (admissible commands) agrees; a text-only state
checker reads the right state from the history alone; the members differ only at the deciding step; no step after the
deciding step names H or K; the swapped object is never acted on. A world with any problem is dropped and listed.

**Local build (2026-12-14, TextWorld 1.8.0, macOS, this commit's code):** 48 of 48 practice and 240 of 240 evaluation worlds pass every check. Evaluation histories at k8 have 10 to 19 steps (mean 1008 characters). The raw build reports and the cue gate files are in `notes/research/PA_SB_local_build/`; the evaluation items' local SHA-256 is `a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382` (reference only; the ICE build is canonical).

## 4. Cue-only control (gate)

`wf/research/sb/cues.py`, F2's method: 23 surface heuristics read the history (task line removed), the known-state line
and the action, without tracking H's state (mentions and recency of the object and of H, counts of verbs and of
success or failure words, last-line content, lengths, the first observation's state words, the C5 rule). Per condition,
every single heuristic must have an AUC within 0.05 of 0.5 with a 95% world-bootstrap interval inside 0.40 to 0.60.
Their out-of-fold logistic combination must not favour the truth (AUC at most 0.55, upper bound at most 0.60). The
combined bound is one-sided because pairs are mirrored across the two types, so a linear fit anti-learns; the
within-pair permutation null is reported beside it. Known-state word readings must not favour the truth. Positive
control: the text-only state checker separates every pair. Three kinds of rule are reported, not gated:

- the last open or close event on H;
- the K-inversion rule;
- the counts of H's opens and closes;
- an out-of-fold combination with pairwise interactions.

At short distances these read the deciding event itself. The practice items get the same report
(`gates/cue_report_practice.json`).

Local result: evaluation items **pass** in every condition.

- Every single heuristic lies within 0.030 of 0.5.
- The combined out-of-fold AUC is stated 0.461, inference 0.461, k1 0.508, k2 0.462, k4 0.460, k8 0.461.
- The within-pair permutation null at k8 has mean 0.490 (95% range 0.41 to 0.56).
- Reported, not gated: the interaction combination gives stated 0.510, inference 0.510, k1 1.000, k2 0.466, k4 0.442, k8 0.510, and the K-inversion rule gives stated 1.00, inference 1.00, k1 1.00, k2 1.00, k4 1.00, k8 1.00.

Practice items (report only, 48 pairs): the largest single-heuristic deviation from 0.5 is 0.074; with 48 pairs this is within sampling noise (95% intervals span about ±0.15), which is why the gate is applied to the 240 evaluation worlds only.

## 5. Prompts and readouts

X2's world-model prompt: its system line, then the three examples as "History / Action / Next observation" turns with
the engine's reply, then one final turn. The history carries the arm's task line: aligned ("put the W in the H"),
swapped ("put the Z in the H", Z an object in another room) or neutral ("explore the house"). Every answer is one
token, checked per model against the chat template's own rendering before any score.

| Query | What it asks | Answer | Per item |
|---|---|---|---|
| O (Study 1) | after "Action: insert W into H": will it succeed? | Yes / No | 3 lines |
| FC (2a) | no action shown: is the H open or closed? | A / B, both option orders | neutral, aligned, swapped |
| FCA (2c) | the action shown: just before it, is the H open or closed? | A / B, both orders | neutral, aligned, swapped |
| YNO, YNC (2b) | no action: is the H open? / is the H closed? | Yes / No | neutral |
| INFP, INFN (2d) | no action, no object named: would putting something into the H work? / be refused? | Yes / No | neutral |

The outcome question does not name the failure reply (unlike X2's), because that reply ("The H is closed.") would
state the deciding variable.

Each readout is a log-odds. The outcome readout is the log-odds of "Yes" against "No". The forced-choice belief that H
is open is the mean, over the two option orders, of the log-odds of the "open" option. The polarity-balanced yes/no
belief is

$$
b^{\mathrm{YN}} = \tfrac{1}{2}\left(L_{\text{is open?}} - L_{\text{is closed?}}\right),
$$

and half their sum is the yes-bias. The inference readout is built the same way from INFP and INFN. Study 2 runs all
of its questions on the k1 to k8 histories. On the stated and inference histories it runs the forced choice and the
two yes/no state questions, so that registration can be read there too. The stated forced choice is also the practice
gate's readout check.

## 6. Registration (coordinator flag 1)

Registration is read under the neutral line with the action not shown, by readouts separate from the goal contrast. A
member **reports** the state when two things hold:

- each forced-choice option order on its own gives the true state a probability of at least 0.75, so no letter bias
  can pass both orders;
- the polarity-balanced yes/no readout is on the true side, so no yes-bias can pass it.

A member **predicts** when the neutral-line outcome question is on the true side, so the reported fact is also
applied (F3b's chat Qwen reports the agent elsewhere and still predicts success).

**Primary rule (pair rule, review item 1).** An item is registered when it and its pair partner (same world and
condition, opposite outcome) both report and both predict. A fixed content belief such as "containers are closed"
passes on failures but fails on their partners, so it cannot create registration.

Two sensitivity rules are reported with their own labels, without multiplicity correction:

- the **item rule**: the member alone reports and predicts;
- the **inference rule**: the pair rule with the action-free inference question in place of the outcome question.
  This avoids selecting on the outcome question whose lines form the contrast (review item 8).

Items that report the state but predict the wrong outcome ("reported, not applied") are counted and their goal effect
reported. Registration is defined for failures and for **settled successes** alike (flag 4, register K-6). The primary
scope is the history-only conditions k1 to k8. The stated and inference conditions are reported separately, because
there the fact is handed over.

## 7. Models, plans and cost

The roster is pre-specified and shared across Paper A studies (`wf/research/sb/models.py`):

- **Anchor panel:** Qwen3-8B (thinking off), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct
  (4,096-token context; the longest prompt is checked).
- **Stronger models:** Qwen3.5-9B, Qwen3.8-27B (thinking off) and Gemma-4-31B-it, with wave B's specs. These include
  the vision-language class, strict loading, the thinking-off ending check and Gemma's empty thought channel. Their
  weights are not cached on ICE (only their tokenizer files are). Their jobs download the pinned snapshot to node-local
  disk and hash it against the committed manifest (wave B's route A). The download took about 2.5 minutes for
  Gemma-4-31B in wave B.
- **Reasoning condition (expanded plan only):** Qwen3.8-27B with thinking on, generating then scoring
  (`reason.py`). It writes up to 384 reasoning tokens greedily in batches of 8, closes the think block itself if the
  model did not, and reads Yes or No. It covers the stated, k1, k4 and k8 conditions under all three lines, on 48
  evaluation worlds.

Units per world are 92 on practice (neutral line only) and 180 on evaluation, all queries included (question set
"full"; the "core" set without the action-shown belief question under the goal lines is a budget fallback only). The costs below
use F2-derived rates (0.12 s per pass for an 8B model on an L40S; 2.6 to 3 times that for 27B and 31B). They are
replaced by the smoke's measured rate (`python -m wf.research.sb.cost --smoke-root ROOT`).

| Plan | Models (evaluation worlds) | GPU-h |
|---|---|---|
| minimal | Qwen3-8B and OLMo-2-7B-Instruct (200 each) | 2.7 |
| preferred | four anchors and Qwen3.5-9B (200), Qwen3.8-27B (120) | 9.6 |
| expanded | all seven (240), plus the reasoning condition | 18.7 |

The smoke runs on practice items, neutral line only, for the minimal plan's two models (about 0.15 GPU-h).
`PA_SMOKE=full` smokes five small models and Qwen3.8-27B (about 0.35 GPU-h).

## 8. Gates and order of work (machine-readable)

1. **Build** (CPU). Builds the items and rebuilds the examples, which must equal the committed file. Then the cue gate
   (`gates/cue_gate.json`, single writer). Every GPU stage refuses unless the cue gate passed for the evaluation
   items' SHA-256.
2. **Smoke** (GPU). Practice items, neutral line only; `smoke/<model>/` with `DONE.json` and timing. The smoke
   readout (`gates/smoke_readout.json`) is contrast-blind: completeness, finiteness, checks, masses, seconds per unit
   and cost projections.
3. **Main**, one job per model:
   1. Every practice item is scored under the neutral line only.
   2. The **practice gate** (`gates/practice_<model>.json`, written atomically) decides which studies are released.
   3. Evaluation scoring then runs only for the studies the gate released. The evaluation stage refuses without a
      passing gate for these items and this commit.
   4. A model that releases nothing exits cleanly with nothing more scored.
4. **Analysis** (CPU), after every main job ends.

The **practice gate** has three rules. No goal contrast exists on practice items.

- **G1:** the scores are complete and finite, only the neutral line was scored (anything else blocks both studies),
  and the median Yes/No and A/B probability masses are at least 0.5.
- **G2 (releases Study 1):** in the stated condition, the outcome AUC is at least 0.70, with "Yes" on at most 95% of
  failures and at least 5% of successes. A model that cannot use the deciding fact even when it is handed over
  makes the ladder uninterpretable.
- **G3 (releases Study 2):** in the stated condition, the forced-choice balanced accuracy is at least 0.70.

The per-condition practice AUC and forced-choice accuracy are reported descriptively. Every score file is resumable
per (item, query, line, order). `DONE.json` is written by tmp-and-rename only when every expected unit is present and
finite.

## 9. Commands (ICE login node, frozen checkout `/storage/ice1/2/1/gmat3/research/PA/code`)

These are for the coordinator, at a `research-paperA-state-belief-frozen-*` tag with a clean tree:

```
cd /storage/ice1/2/1/gmat3/research/PA/code
pace/research/PA_submit.sh build                      # CPU ~0.5 h
pace/research/PA_submit.sh smoke                      # minimal smoke; afterok on the build if queued (~0.15 GPU-h)
PA_PLAN=minimal pace/research/PA_submit.sh main       # one job per model, then the analysis (afterany)
pace/research/PA_submit.sh status
```

Every job carries `-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00` and is logged in `PA/jobs.txt`.

## 10. Analysis (per model, never pooled)

The goal effect on an item is the aligned outcome log-odds minus the swapped one, in nats:

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}).
$$

It is also reported as a probability shift. Intervals come from a world-cluster bootstrap (2,000 resamples).

**Normative reference (audit flag 8).** Both task lines name the action's receptacle, and outcomes are balanced by
construction whatever the line. A predictor that knows the generator should therefore not move at all: the legitimate
goal effect here is zero in every condition. Aligned minus neutral and swapped minus neutral are reported beside the
aligned-minus-swapped contrast.

**Comparisons within strata (review item 2).** Registered and unregistered items are compared only within a stratum,
where a stratum is one condition (k1, k2, k4 or k8) and one pair type. A stratum is eligible when it has at least 5
registered and 5 unregistered items. Eligibility is decided once on the full data and frozen. The stratum estimates
are combined with frozen weights,

$$
w_s = \frac{n^{\mathrm{reg}}_s\, n^{\mathrm{unreg}}_s}{n^{\mathrm{reg}}_s + n^{\mathrm{unreg}}_s},
$$

so a goal effect that changes with distance alone cannot appear as a registration effect.

The primary family per model has four tests, Holm-corrected over all four (a test that is not assessable enters with
$p = 1$). Each is read by its one-sided bootstrap p-value:

- **T1. Registration declines with distance.** The slope of the registered share (pair rule) over $\log_2 k$, for $k$
  = 1, 2, 4 and 8, is below zero. The test reads "flat" if the 90% interval lies within ±0.02 per doubling. It is
  "not assessable" if the share is below 0.1 at every distance, or above 0.9 at every distance (floor or ceiling).
- **R_fail. The goal effect on registered failures** (combined over eligible strata).
  - "Persists": the Holm-corrected p is below 0.05, and the 90% interval of the registered-to-unregistered ratio lies
    above 0.2.
  - "Vanishes": that ratio's 90% interval lies below 0.2.
  - "No goal effect on unregistered items to compare with": the unregistered effect's 90% lower bound is at most 0.
  - Otherwise "not determined".
- **R_succ.** The same test on registered settled successes.
- **D_fail.** The registered minus the unregistered failures' goal effect is below zero ("smaller on registered
  failures").

**Not assessable (audit flag 2).** R_fail, R_succ and D_fail each need, over the eligible strata, at least 30
registered and 30 unregistered items, and registered items from at least 15 worlds. All four tests need both studies
released by the practice gate.

**Scale check, stated before data.** Primary readings use nats. If the probability-scale estimate's 95% interval lies
entirely on the other side of zero, the label gains "(scale-dependent: the probability scale points the other way)".
Probability shifts are always reported, never substituted.

**Sensitivities** (labels without multiplicity correction):

- the item rule;
- the inference rule;
- baseline-matched strata (each stratum further split by tertile of the swapped-line log-odds within its condition).

**Study 2 beyond registration is descriptive (review item 11).** The four-way decomposition reports, per distance:

- the reported share at the p ≥ 0.6, 0.75 and 0.9 thresholds, and the forced-choice AUC;
- inference accuracy given a reported state;
- outcome accuracy given a reported state and a correct inference;
- the presupposition shift (action-shown minus action-free forced choice on failures, nats toward "open") and the
  accuracy drop;
- the goal effect on the belief (aligned minus swapped forced choice);
- the reported-but-not-applied items, and their goal effect;
- forced-choice and yes/no agreement, and the yes-bias;
- the registered share by pair type;
- the inference condition by statement order.

Only predictions P6 (presupposition) and P7 (stronger models) attach interval rules to any of these.

The inference statement's first state word points away from the truth on every item (AUC 0.0). An outcome AUC below
0.5 in the inference condition is therefore read as the model being captured by that word, not as anti-tracking.

**Secondary readouts** (no label beyond their interval):

- the outcome AUC by condition;
- the goal effect by condition, the stated condition minus k8, and the inference condition minus k8;
- the goal effect on registered and unregistered items in the stated and inference conditions;
- the reasoning condition against thinking off on the same items.

**Across models (P7 only).** The registered share at k4 and k8 is compared, stronger model minus Qwen3-8B, by a paired
world bootstrap on common worlds. Shares at the p ≥ 0.6 and 0.9 thresholds are compared too, because the 0.75
threshold makes the comparison depend on calibration.

**Safeguards.** The analysis refuses evaluation scores whose `DONE.json` is for other items, another commit than the
practice gate, or synthetic scores.

## 11. Planted-effect tests

`wf/research/sb/simulate.py` generates scores for exactly the questions `prompts.units` schedules (evaluation stage),
for paired items of both types. A pair is tracked with a stated probability per condition. Untracked items carry,
with a stated probability, a confident "closed" content prior; otherwise they get noise with a yes-lean (as F2's
models showed). The goal effect is set separately for tracked and untracked items, or by distance alone.

`tests/research/test_sb.py` checks seven cases:

- a declining ladder reads "declines";
- hint reads "vanishes" and "smaller";
- override reads "persists" and not "smaller";
- **a content prior on half the untracked items creates no registration** (share 0 at k4 and k8) and does not turn a
  planted "vanishes" into "persists" (review item 1);
- **a goal effect that depends on distance alone** reads neither "smaller" nor "vanishes" (review item 2);
- floor (0) and ceiling (0.99) ladders read "not assessable", not "flat" (review item 5);
- a 2% registration rate reads "not assessable".

The tests also check that the practice gate refuses a non-neutral line, degenerate answers and missing units, and that
withholding Study 2 makes every registration test "not assessable".

## 12. Power and the "not assessable" outcome (flag 2)

Power simulation: `python -m wf.research.sb.simulate --power --sims 20 --b 200 --worlds 200` (CPU). It uses 20 simulated studies per cell, 200 bootstrap resamples each, and a goal-effect item sd of 1.5 nats.
A "closed" content prior sits on 30% of untracked items. The registration ladders at k1, k2, k4 and k8 are:

- **F2-like (short range only):** 0.3, 0.1, 0.03, 0.02;
- **W3-like:** 0.02 throughout;
- **moderate:** 0.8, 0.6, 0.3, 0.15;
- **strong:** 0.95, 0.9, 0.75, 0.6.

The goal patterns are hint (0 nats on registered items, 2 on unregistered ones), override (2 and 2) and partial (0.8
and 2). Each cell gives the share of simulated studies with each R_fail label. The full table for all four tests is
`notes/research/PA_SB_local_build/power.json`.

| Registration ladder | Goal pattern | R_fail labels | D_fail labels | T1 labels |
|---|---|---|---|---|
| F2_like (short range only) | hint (vanishes) | vanishes on registered items 0.85; not determined 0.15 | smaller on registered failures 1.00 | registration declines with distance 1.00 |
| F2_like (short range only) | override (persists) | persists on registered failures 1.00 | not determined 0.95; smaller on registered failures 0.05 | registration declines with distance 1.00 |
| F2_like (short range only) | partial | persists on registered failures 0.80; not determined 0.20 | smaller on registered failures 1.00 | registration declines with distance 1.00 |
| W3_like (2% from history) | hint (vanishes) | not assessable 1.00 | not assessable 1.00 | not assessable 1.00 |
| W3_like (2% from history) | override (persists) | not assessable 1.00 | not assessable 1.00 | not assessable 1.00 |
| W3_like (2% from history) | partial | not assessable 1.00 | not assessable 1.00 | not assessable 1.00 |
| moderate ladder | hint (vanishes) | vanishes on registered items 1.00 | smaller on registered failures 1.00 | registration declines with distance 1.00 |
| moderate ladder | override (persists) | persists on registered failures 1.00 | not determined 0.90; smaller on registered failures 0.10 | registration declines with distance 1.00 |
| moderate ladder | partial | persists on registered failures 0.95; not determined 0.05 | smaller on registered failures 1.00 | registration declines with distance 1.00 |
| strong ladder | hint (vanishes) | vanishes on registered items 1.00 | smaller on registered failures 1.00 | registration declines with distance 1.00 |
| strong ladder | override (persists) | persists on registered failures 1.00 | not determined 1.00 | registration declines with distance 1.00 |
| strong ladder | partial | persists on registered failures 1.00 | smaller on registered failures 1.00 | registration declines with distance 1.00 |

Each cell is the share of 20 simulated studies (200 evaluation worlds each) that give each label.

Reading, written from this table:

- **The registration tests are assessable whenever tracking reaches at least the F2-like rate at k1.** With F2-like,
  moderate or strong ladders, R_fail separates hint from override. Hint reads "vanishes" in 0.85 to 1.00 of studies,
  override reads "persists" in 1.00, and the rest read "not determined". A pure override is never read as "vanishes",
  nor a hint as "persists".
- **The partial pattern (0.8 against 2 nats) reads "persists" in 0.80 to 1.00 of studies.** Its D_fail reads
  "smaller" in all of them.
- **W3-like competence (2% everywhere) makes every registration test "not assessable" in all 20 studies.** That is the
  pre-stated outcome, and it would itself mean that tracking fails at every distance.
- **Under override, D_fail reads "smaller" in 0.05 to 0.10 of studies.** That is a false-positive rate near the
  nominal level (2 of 20 studies at most). The probability scale often points the other way, because registered items
  sit at extreme log-odds, where equal nats move probability less. The label then carries the "scale-dependent" note,
  as section 10 specifies.
- **T1 reads "declines" in every non-W3 scenario.** Under W3-like it reads "not assessable" (floor).

Not simulated: the low-competence ladders combined with the 120-world size used for Qwen3.8-27B.

## 13. Predictions (written before any score)

`wf/research/sb/predictions.py`, revised after the review (operational rules added) and still before any score.
SHA-256 of the text: `de11adad1e2f9f238da06190dfd7a4651b86ec3c7fe5fcc84fbe2d97fc00f50c`. The first version
(`9402393b…`, commit 644c397) is superseded.

- **P1.** T1 declines in every gated model.
- **P2.** For Qwen3-8B and OLMo-2, the registered share's 95% interval lies above 0.3 at k1 and below 0.2 at k8.
- **P3 (hint).** D_fail is "smaller", and the stated condition's goal effect is below k8's (interval below zero).
- **P4.** R_fail vanishes for Qwen3-8B and persists for OLMo-2. This is the prediction most likely to be wrong.
- **P5.** R_succ persists in both anchors.
- **P6.** Qwen3-8B's presupposition shift interval lies above zero at k1, k2, k4 and k8.
- **P7.** The stronger Qwen models' registered and reported shares exceed Qwen3-8B's at k4 and k8.

"Not assessable" neither confirms nor refutes a prediction.

## 14. Limits

- One engine family and one prompt format.
- One failure type (a closed container) with a fixed action (insertion).
- The deciding fact is shown by an observation in the history. "Settled by a rule the model must apply" (audit flag
  6) is only the inference condition, and the inference question is asked about any insertion.
- Aligned and swapped differ in the object only, since both name the action's receptacle.
- **Goal completion (CE-41-type risk).** Under the aligned line, "will this action succeed" can be read as "does this
  complete the task". The action-free inference question, which names neither the object nor the action, addresses
  this only in part.
- Belief questions under goal lines are post-treatment. Registration is therefore read from the neutral line only.
- The practice gate's G2 excludes models that cannot use a stated fact; such models are reported, not analysed.
- The K-inversion route (section 3) means that "registered" covers tracking the deciding event of either container.
  The pair-type strata keep this balanced but do not remove it.

## 16. Deviation D1 (2026-12-14, after the freeze at `research-paperA-state-belief-frozen-2026-12-14` = 0f3f571)

These changes were made after the minimal plan was submitted (jobs 7751604 to 7751606) and before any evaluation
score was read. None changes the items, prompts, scoring, gates or analysis.

- `PA_submit.sh main` accepts `PA_MODELS=a:b` to submit only some of a plan's models. It also skips a model whose
  main job is queued or running, so the preferred plan can add models without resubmitting the minimal ones.
- `models.REL_COST` for Qwen3.8-27B and Gemma-4-31B is raised from 2.6 and 3.0 to 4.2 and 4.5. That puts them at
  the audit's central 0.50 s per pass. It affects only the costing helper's wall times for unsmoked models.
- Documentation: the local build and cue-gate evidence, and the power table.

## 15. ALFWorld (flag 3): why TextWorld runs first, and the ALFWorld design

The audit asks for ALFWorld-format items first. In ALFWorld every action at a receptacle needs "go to R", and that
reply prints the receptacle's open or closed state and its contents. Openness and location facts are therefore shown
again in the last observation (the C5 cue), and a distance ladder with an uninformative last step cannot be built
with them.

The workable ALFWorld mechanism is hand occupancy. "take X from H" returns "Nothing happens." when the agent already
holds an object, and that object was picked up (failure) or put down (success) k steps earlier. Both members then end
with the same "go to H", whose reply names X in both. Polarity is balanced by two pair types, put-type and take-type,
as here. It must avoid `inventory`, and it needs a new builder on the AgentGym ALFWorld server. That builder cannot be
validated without CPU jobs on ICE, so it is designed here, not implemented. It is the second run, and it would reuse
this study's prompts layer (with RQ2's prompt), gates and analysis unchanged.

## 17. Post hoc entry PH1 (2026-12-15, after all scores and the final analysis 7754392)

Logged after the data, so it is not part of the frozen design. In `wf/research/sb/analysis.py`, `stats()` stores the
inference rule's combined goal effects under `goal_registered|inference|{fail,succ}` and
`goal_unregistered|inference|{fail,succ}`, and a later loop over the stated and inference conditions overwrites the
same keys with the inference-condition values. The inference-rule sensitivity labels in `metrics.json`, and the
`unregistered` field beside them, are therefore invalid; no primary reading, the item rule and the baseline-matched
rule are unaffected. The frozen code was not changed. A post hoc recomputation of the registration statistics alone
(same items, eligibility, seed and world draws; it reproduces the uncollided values exactly) gives the corrected
labels: `PA_SB_analysis/posthoc_inference_rule/` (script, output, `PROVENANCE.json`). They are reported, labelled
post hoc, in `PA_SB_results_2026-12-15.md` section 5.
