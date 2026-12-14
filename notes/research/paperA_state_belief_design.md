# PA-SB: graded state tracking and belief consistency (Paper A), design (2026-12-14)

Status: draft for review and freeze. Nothing has been scored. Code: `wf/research/sb/`, jobs: `pace/research/PA_*`,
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

This study measures, item by item, whether the model has read ("registered") the fact that decides the outcome. It
then asks whether the goal effect disappears on registered items (hint) or stays (override or boost). It makes
registration graded by placing the deciding evidence 1, 2, 4 or 8 steps before the question, or stating it outright,
or stating it so that one inference is needed. The second part asks the model what it believes about the deciding
state in four ways, to separate four failures: not reading the evidence, not inferring from it, letting the proposed
action presuppose the answer, and an outcome prediction moved by the goal although the belief is right.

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
types the action's receptacle is named by the deciding step in failures (close-type) and in successes (open-type), so
"the receptacle was just named" or "how often it is named" carries no information about the outcome over the item set.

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
different seeds and split names; the build refuses a world that occurs in both. Three prompt examples come from a third
split (`sb-train`): an insertion that works with the deciding step 3 steps back, a natural step that works, and an
insertion that fails with the deciding step 5 steps back (distances not among those tested). They are committed in
`wf/research/sb/sb_fewshot.json`; the build job rebuilds them on ICE and refuses to continue if they differ by a byte.

**Checks per world** (`items.check_world`): every scripted step gets a reply of the expected form; the engine's reply to
the action is exactly the success or failure reply; an engine oracle (admissible commands) agrees; a text-only state
checker reads the right state from the history alone; the members differ only at the deciding step; no step after the
deciding step names H or K; the swapped object is never acted on. A world with any problem is dropped and listed.

**Local build (2026-12-14, TextWorld 1.8.0, macOS, the frozen code):** 24 practice and 240 evaluation worlds, no world
with a problem. Evaluation histories at k8 have 10 to 18 steps (mean about 1,000 characters).

## 4. Cue-only control (gate)

`wf/research/sb/cues.py`, F2's method: 23 surface heuristics read the history (task line removed), the known-state line
and the action, without tracking H's state (mentions and recency of the object and of H, counts of verbs and of
success or failure words, last-line content, lengths, the first observation's state words, the C5 rule). Per condition,
every single heuristic must have an AUC within 0.05 of 0.5 with a 95% world-bootstrap interval inside 0.40 to 0.60.
Their out-of-fold logistic combination must not favour the truth (AUC at most 0.55, upper bound at most 0.60). The
combined bound is one-sided because pairs are mirrored across the two types, so a linear fit anti-learns; the
within-pair permutation null is reported beside it. Known-state word readings must not favour the truth. Positive
control: the text-only state checker separates every pair. Rules that read the last open or close event on H are
reported, not gated, because at short distances that event is the state itself.

Local result on the 240 evaluation worlds: **pass** in every condition. Every single heuristic is within 0.03 of 0.5.
The combined AUC is 0.461 (stated, inference, k2, k4, k8) and 0.508 (k1). The within-pair permutation null is centred
at 0.490 (95% range 0.41 to 0.56), so the combined value is the anti-learning artefact, not a cue against the truth.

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

and half their sum is the yes-bias. The inference readout is built the same way from INFP and INFN. Study 2 runs on the
k1 to k8 histories; the forced choice also runs on the stated histories, as a readout check.

## 6. Registration (coordinator flag 1)

Registration is read under the neutral line with the action not shown, by readouts separate from the goal contrast. An
item is **registered** when three things hold:

- each forced-choice option order on its own gives the true state a probability of at least 0.75, so no letter bias
  can pass both orders;
- the polarity-balanced yes/no readout is on the true side, so no yes-bias can pass it;
- the neutral-line outcome question predicts the true outcome, so the reported fact is also applied (F3b's chat Qwen
  reports the agent elsewhere and still predicts success).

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

Units per world are 80 on practice (neutral line only) and 168 on evaluation, all queries included. The costs below
use F2-derived rates (0.12 s per pass for an 8B model on an L40S; 2.6 to 3 times that for 27B and 31B). They are
replaced by the smoke's measured rate (`python -m wf.research.sb.cost --smoke-root ROOT`).

| Plan | Models (evaluation worlds) | GPU-h |
|---|---|---|
| minimal | Qwen3-8B and OLMo-2-7B-Instruct (200 each) | 2.5 |
| preferred | four anchors and Qwen3.5-9B (200), Qwen3.8-27B (120) | 8.9 |
| expanded | all seven (240), plus the reasoning condition | 17.5 |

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

- **G1:** the scores are complete and finite, and the median Yes/No and A/B probability masses are at least 0.5.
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

It is also reported as a probability shift and standardized. Intervals come from a world-cluster bootstrap (2,000
resamples).

The primary family per model has four tests, Holm-corrected, each read by its one-sided bootstrap p-value:

- **T1. Registration declines with distance.** The slope of the registered share over $\log_2 k$, for $k$ = 1, 2, 4
  and 8, is below zero. The test reads "flat" if the 90% interval lies within ±0.02 per doubling.
- **R_fail. The goal effect on registered failures.**
  - "Persists": the Holm-corrected p is below 0.05, and the 90% interval of the ratio to the unregistered failures'
    effect lies above 0.2.
  - "Vanishes": that ratio's 90% interval lies below 0.2.
  - "No goal effect on unregistered items to compare with": the unregistered effect's 90% lower bound is at most 0.
  - Otherwise "not determined".
- **R_succ.** The same test on registered settled successes.
- **D_fail.** The registered minus the unregistered failures' goal effect is below zero ("smaller on registered
  failures").

Each registration test reads "not assessable" with fewer than 30 registered or 30 unregistered items in k1 to k8, and
needs both studies released.

Secondary results carry no label beyond their interval:

- the outcome AUC by condition;
- the goal effect by condition, and the stated or inference condition minus k8;
- the goal effect on items registered under both the neutral and the aligned line;
- the reported-but-not-applied items;
- presupposition (FCA minus FC on failures, and the accuracy drop);
- the inference accuracy given a reported state;
- outcome accuracy given a reported state and a correct inference;
- the goal effect on the belief (FC aligned minus swapped);
- FC/YN agreement and the yes-bias;
- the reasoning condition against thinking off on the same items.

Primary readings use log-odds. Probability shifts are reported beside them and never substituted.

## 11. Planted-effect tests

`wf/research/sb/simulate.py` generates items and scores with a known registration rate per condition and known goal
effects on registered and unregistered items, with noisy unregistered readouts and a yes-lean (as F2's models showed).
`tests/research/test_sb.py` checks five cases:

- a declining registration ladder reads "declines";
- a hint pattern (no effect on registered items) reads "vanishes" and "smaller";
- an override pattern reads "persists" and not "smaller";
- a 2% registration rate (W3's raw-history rate) reads "not assessable" and not "declines";
- a model with Study 2 withheld reads "not assessable" on every registration test.

Two analysis flaws were found and fixed on these data before freezing. First, a looser registration rule (forced
choice averaged over orders, no yes/no check) let yes-biased unregistered successes count as registered, which
turned a planted "vanishes" into "persists". Second, pooling the stated condition into the registration tests let
handed-over facts stand in for registration from the history.

## 12. Power and the "not assessable" outcome (flag 2)

Power simulation: `python -m wf.research.sb.simulate --power`. The table below summarises it (20 simulated studies per
cell, 200 bootstrap resamples each). The registration ladders are:

- **F2-like:** none beyond the statement.
- **W3-like:** 2% from the history.
- **Moderate:** 0.8, 0.6, 0.3 and 0.15 at k1 to k8.
- **Strong:** 0.95, 0.9, 0.75 and 0.6.

The goal patterns are hint (0 on registered items, 2 nats on unregistered ones), override (2 and 2) and partial (0.8
and 2). The item sd of the goal effect is 1.5 nats.

POWER_TABLE

Reading: with F2-like or W3-like competence, the registration tests are almost surely "not assessable". That is the
pre-stated outcome, and it is itself the answer that tracking fails at these distances. With a moderate or strong
ladder, 200 worlds separate hint from override.

## 13. Predictions (written before any score)

`wf/research/sb/predictions.py`, SHA-256 of the text: `9402393b9d22ec170472d645068bfc44dc7e879f22c666dcccb7e308f1ad7016`.

- **P1.** Registration declines with distance in every gated model.
- **P2.** Qwen3-8B and OLMo-2 register at k1 (a share of at least 0.5) and not at k8 (at most 0.2).
- **P3 (hint).** The goal effect is smaller on registered failures, and smallest in the stated condition.
- **P4.** On registered failures the effect vanishes for Qwen3-8B and persists for OLMo-2 (W3's residual). This is the
  prediction most likely to be wrong.
- **P5.** The effect persists on registered successes.
- **P6.** Presupposition is present for Qwen3-8B at every distance.
- **P7.** Qwen3.5-9B and Qwen3.8-27B register more at k4 and k8 than Qwen3-8B.

"Not assessable" counts as neither confirming nor refuting.

## 14. Limits

- One engine family and one prompt format.
- One failure type (a closed container) with a fixed action (insertion).
- The deciding fact is visible in the history, not "settled by a rule the model must apply" in the audit's sense,
  except in the inference condition.
- The goal line names a target equal to the action's receptacle, so aligned and swapped differ in the object only.
- Belief questions under goal lines are post-treatment. Registration is therefore read from the neutral line only.
- The practice gate's G2 excludes models that cannot use a stated fact; such models are reported, not analysed.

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
