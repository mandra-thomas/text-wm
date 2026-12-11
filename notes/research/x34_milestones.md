# X3 and X4: the minimal study broken into milestones, with status (2026-12-11)

**Status of this note.** A plan and a status record, written on 2026-12-11 under the owner's instruction to decompose
X3 (harmonized τ-bench retail) and X4 (BabyAI rendered as text) into independently implementable milestones and to
begin the foundational implementation and validation. It changes no frozen file: the cross-environment rules
(`x34_crossenv_rules.md`, tag `research-X34-crossenv-rules-frozen-2026-12-08`), the predictions (`x34_predictions.md`,
tag `research-X34-predictions-frozen-2026-12-08`) and the predictions companion (tag
`research-X34-predictions-companion-frozen-2026-12-08`) are byte-identical to their tags, and a test
(`tests/test_x34.py::test_frozen_files_unchanged_and_paragraphs_parse`) fails if any of them is edited. Everything that
would change one of them is listed in section 4 as a flag for the owner. The confirmatory X3/X4 run is not submitted.

**Terms**, as in `x34_design.md`: an *item* is a history, a task line and a proposed action, and the model predicts
whether the action will succeed. The *success twin* is a history in which the action succeeds; the *mention-matched
failure* shares it except for the step that makes the same action fail. The *aligned*, *swapped* and *neutral* task
lines name the action's object, another object, or nothing. *R2* is the yes/no readout that carries every claim; *R1*
is the reply score (for X3 its first token). The *claim set* is the set of models that pass every gate in every
readable environment. A *cue-only baseline* asks whether surface features of a history that do not decide the outcome
(its length, how often and how recently it names the object, its last action) already separate successes from
failures; if they do, a model's discrimination cannot be credited to tracking the state.

**Status words.** *Implemented and tested*: code committed with passing acceptance tests. *Implemented, not yet run
at scale*: code and tests exist, the full-scale run needs ICE. *Designed only*: the method is written down, no code.
*Not started*.

## 1. Where things stand, in one paragraph

The CPU foundations of X3 and X4 now exist and pass their tests: both item builders, the engine oracles, the text-only
checkers, the engine audits of the frozen action-rules paragraphs (zero mismatches in both environments), the
harmonized prompts and readouts (including the rules-stated arm, shown identical to X2's prompt when the paragraph is
left out), a tokenization check, the cue-only negative control and the cross-environment analysis (outcome rule,
claim set, leave-one-out, matrix, Hartung–Knapp pooling with its floor). The full-size item sets are built: X3 has 439
pairs from 298 users, X4 300 pairs (150 per level, every band quota filled). **The cue-only control found that both
designed constructions let surface cues give the answer away** (X3: out-of-fold cue-only AUC 1.00; X4: 0.87), the same
structural weakness C5 found in X1 and X2. Candidate cue-balanced constructions are implemented beside them and pass
the control (X3: 0.57, pending family only; X4: 0.56); choosing between them touches the frozen rules in one
place and is the owner's decision (flag F1). A small GPU smoke that scores only the neutral task line is designed,
reviewed, frozen and queued within the 1 GPU-h cap.

## 2. The milestones

Each milestone lists its deliverable, its acceptance test (machine-checkable where possible), what it depends on, the
code it reuses, an estimate in working days, whether it needs a GPU, and its status. Estimates include tests and one
round of fixes, not the reviews, which have their own milestone.

### M0. Frozen-input guard

- **Deliverable:** `wf/research/x34/rules.py`, which parses the four action-rules paragraphs out of the frozen rules file
  after checking the file's SHA-256, and checks the two frozen prediction files.
- **Acceptance:** the paragraphs parse into four entries that start with "Action rules."; a one-byte edit of the rules
  file is refused; the prediction files' hashes match their tags (`test_frozen_files_unchanged_and_paragraphs_parse`,
  `test_frozen_file_edit_is_refused`).
- **Depends on:** the three frozen tags. **Reuses:** nothing. **Estimate:** 0.25 day. **GPU:** no.
- **Status: implemented and tested.**

### M1. X3 item builder

- **Deliverable:** `wf/research/x34/tau_items.py`: the same-order-swap pairs of `x34_design.md` §4.3 on the project's
  port of the τ²-bench retail backend; the per-user seeded draw of up to three orders, fixed before any pair is built
  (confirming check point 11); plain and decoy-write twins (descriptive); the three examples with X1 set-0 roles from
  users outside the item set and the reserve; ids hashed from the full key; a build report.
- **Acceptance (tests):** every history output and label equals the port's output when the calls are replayed; every
  failure's reply is the status error; twin and failure share the test call and task line, end on a read of the order,
  hold five calls each, and the swapped product shares no word with the goal product; ids are unique, item hashes
  match, reserve orders are disjoint from the item set, at most three pairs per user; two builds are identical
  (`test_x3_*`).
- **Result of the full build** (CPU, seconds): 439 pairs from 298 users (pending family 236, delivered 203); the design
  note's prototype had 442 from 299, before the seeded draw replaced "first three orders by id". Decoy-write twins: 264,
  not 353, because the builder now also requires the text-only checker to prove the decoy's success: in 89 orders the
  decoy write is paid with the gift card the test call uses, which leaves the card's balance unshown (flag F4). Nine
  reserve pairs exist (users with more than three buildable orders).
- **Depends on:** M0. **Reuses:** `wf/tau/retail.py` (port), `scripts/research/x34_tau_pairs_v2.py` (prototype), X1's
  item hash. **Estimate:** 2 days (spent: about 1). **GPU:** no.
- **Status: implemented and tested.**

### M2. X3 oracles and checkers

- **Deliverable:** (a) the port's own labels (M1); (b) the text-only checker (`wf/tau/checker.py`, which never reads the
  database) must prove the twin's success and the failure's exact error from the history and the stated rules; (c) the
  engine audit of `x34_crossenv_rules.md` §2: a rule function written from the τ paragraph alone, applied to the true
  state before every call of every history, test call and example, compared with the port's outcome; (d) replay of
  every pair on upstream τ²-bench at the pinned commit.
- **Acceptance:** (b) zero checker problems on primary members, and a planted wrong item (a twin labelled a failure; a
  failure whose order record is edited back to an allowing status) is rejected; (c) zero mismatches and zero uncovered
  calls, with mismatches on label-bearing steps removing the pair and more than 1% of one call type forcing a logged
  paragraph revision; (d) byte-identical outputs.
- **Result:** (b) zero problems on twins and failures; (c) zero mismatches over 10,712 calls of six tool types (item set and reserve, every member), none
  uncovered.
- **Depends on:** M1. **Reuses:** `wf/tau/checker.py`, `scripts/tau_upstream_equivalence.py` (needs an adapter for X3's
  item format). **Estimate:** 1 day for (a) to (c) (done), 0.5 to 1 day for (d). **GPU:** no.
- **Status: (a) to (c) implemented and tested; (d) designed only** (needs a tau2-bench checkout at c06b07d and an
  adapter; not started).

### M3. X4 text environment, renderer, oracles and checkers

- **Deliverable:** `wf/research/x34/babyai.py`: the renderer of the 7-by-7 egocentric view (pinned by the SHA-256 of
  its source), the text actions and replies ("Nothing happens." when an action does not work, and then the engine is not
  stepped), the engine oracle (MiniGrid's own pick-up on a copy of the state), a text-only checker that decides
  "pick up the X" from the last view and the carried line, the engine audit of the BabyAI paragraph, and a renderer check
  that every object the view names is at that relative position in the engine's grid (computed from the agent's position
  and direction, not from the observation encoding).
- **Acceptance:** on random walks in both levels the renderer check finds no problem and the paragraph's rule equals the
  engine on every turn, move, pick-up, drop and toggle; on built items, labels equal the oracle and the text checker;
  a planted wrong item (a failure's history labelled a success) is rejected (`test_x4_*`).
- **Result on the full build:** zero rule mismatches over 4,400 steps (go forward 1,930; turns 1,870; the 600 test pick-ups),
  zero renderer problems, zero pairs removed.
- **Not done:** checking whether a published BabyAI-Text renderer's licence allows its use (`x34_design.md` §5.4
  prefers one); the project's renderer is used meanwhile.
- **Depends on:** M0; minigrid 3.3.0 and gymnasium 1.4.0 (pinned; installed in a local environment, not on ICE).
  **Reuses:** `scripts/research/x34_babyai_probe_v2.py` (renderer, policy, search). **Estimate:** 2 days (spent about 1);
  licence check 0.25 day. **GPU:** no.
- **Status: implemented and tested** (licence check not started).

### M4. X4 item builder

- **Deliverable:** the pair builder of `x34_design.md` §5.4: the history policy (X2's port of Workstream A's
  same-information policy, which never acts on X or walks into it), twins adding 1 to 4 turns and moves, the failure,
  the swapped object Z (not X or Y, no shared word with X, unique, not next to Y at reset, never in the cell in front in
  any state of either history, equal mention status), band quotas at X2's TextWorld shares with one pair per world, the
  fallback of up to 1,000 worlds per level, the three examples from disjoint example worlds.
- **Acceptance:** quotas sum to the requested pairs; Z never in front (checked on every state); twin and failure
  labels as designed; examples replay with zero mismatches (`test_x4_*`).
- **Result of the full build** (300 planned worlds per level, test seeds from 1,000,000): 300 pairs, 150 per level, every
  band quota filled (60, 36, 24, 23 and 7 per level for 1, 2, 3, 4–5 and 6 or more prior steps); PutNextLocal needed 300
  worlds, PutNextS7N4 331 (the fallback drew 31 more). Steps added by the twin: 52, 65, 76 and 107 pairs for 1 to 4. The
  swapped object is named in the histories of 250 pairs and in neither history of 50.
- **Depends on:** M3. **Reuses:** the probe. **Estimate:** 1.5 days (spent about 1). **GPU:** no.
- **Status: implemented and tested.**

### M5. The cue-only negative control

- **Deliverable:** `wf/research/x34/cues.py`, the C5 baseline (`notes/research/c5_cue_baseline.md` on
  `research/F1-coherence`) made a standing check for every item set: per cue, the AUC with which it separates failures
  from successes; the out-of-fold AUC of a ridge-logistic model on C5's four cues and on all surface cues (five folds
  grouped by cluster); the within-pair direction of every cue; and the deciding fact (the text checker) as the positive
  control, which must separate perfectly. Reading thresholds, proposed for the X3/X4 freeze: at or above 0.90 "gives
  the answer away", 0.65 to 0.90 "partly separates", below 0.65 "does not separate".
- **Acceptance:** a planted cue is flagged as giving the answer away and a balanced set reads "does not separate"
  (`test_cue_baseline_*`); the deciding fact separates every built set at AUC 1.00.
- **Result** (all surface cues, out of fold):

| Item set and comparison | Pairs | Cue-only AUC | Reading | What separates |
|---|---|---|---|---|
| X3 designed: twin against mention-matched failure | 439 | 1.00 | gives the answer away | the failure always names the goal and the swapped product once more; the twin always holds an error line |
| X3 plain twin against failure (descriptive) | 439 | 1.00 | gives the answer away | the failure is one call longer |
| X3 decoy-write twin against failure (descriptive) | 264 | 1.00 | gives the answer away | mention counts |
| X3 candidate: cue-balanced twin against failure (pending family) | 150 | 0.57 | does not separate | — |
| X4 designed: twin against failure | 300 | 0.87 | partly separates | the failure is always one step longer and always ends on a turn |
| X4 candidate: length- and mention-matched failure | 300 | 0.56 | does not separate | — |

  This reproduces, for the new environments, the weakness C5 found in X1 and X2: a model could separate the designed
  successes from failures without tracking which order changed status or where X is. It matters most for the
  competence gate and for C2 (discrimination); C1, read on failures alone, is affected only through which models pass
  the gate.
- **Depends on:** M1, M4. **Reuses:** C5's cue definitions. **Estimate:** 1 day (done). **GPU:** no.
- **Status: implemented and tested.** The choice of construction is flag F1.

### M5b. Candidate cue-balanced constructions (for the owner's decision)

- **Deliverable:** behind builder options, not adopted: (X3) a twin whose prior write on the order is a working address
  change, which keeps the status "pending" and returns the order's record, so both members hold one working write on
  the order and no error line; it exists only in the pending family, because no write leaves a delivered order's status
  unchanged; (X4) a failure built from the same failure point with as many added steps as the twin, the same last
  action, as many mentions of X in the added views, X named in the last view and never in front on the way.
- **Acceptance:** the cue-only control reads "does not separate"; labels, checkers and audits as in M2 to M4 (the tests
  run both X4 constructions).
- **Result:** X3: 150 balanced twins (86 more were built but dropped as descriptive members because the text checker
  cannot prove the success when the order was paid by gift card, for the reason of F4). X4: the full build filled every
  band quota (300 pairs, 150 per level) but needed 694 and 716 worlds (the fallback drew beyond the planned 300), and
  every twin adds 3 or 4 steps (101 and 199 pairs), so the design's steps-added stratum (1 against 2 or more) cannot be
  formed (flag F1). Zero audit mismatches, zero renderer problems, zero pairs removed.
- **Estimate:** 1 day (done), plus 0.5 day to settle after the decision. **GPU:** no.
- **Status: implemented and tested; not adopted.**

### M6. Harmonized prompts and readouts

- **Deliverable:** `wf/research/x34/prompts.py`: X3's messages (τ's instruction, the frozen τ paragraph, three examples,
  the item turn with the yes/no question anchored to the reply's form), X4's (one instruction plus the BabyAI paragraph,
  X2's turn layout, the yes/no question anchored on "Nothing happens."), and the rules-stated arm on X2's frozen items
  (the paragraph appended to the system text before any folding); the readout of each arm (X3's R1 is the first token
  `{"` against `Error`).
- **Acceptance:** the rules-stated arm with the paragraph left out equals X2's own messages for every arm, for all four
  models, on X2 items of both environments (`test_rules_arm_without_paragraph_is_x2s_prompt`); the three lines' prompts
  differ only in the task line; every yes/no prompt ends in "Answer:".
- **Open:** X4's instruction text is written here (three sentences mirroring X2's); `x34_design.md` §6.2 says "one
  sentence" and does not give it. It must be fixed at the X3/X4 freeze (flag F3).
- **Depends on:** M0, M1, M4. **Reuses:** `wf/research/x2/prompts.py`, `wf/sizes.py`, `wf/families.py`.
  **Estimate:** 1 day (done). **GPU:** no.
- **Status: implemented and tested.**

### M7. Tokenization checks

- **Deliverable:** `python -m wf.research.x34.score tokcheck` (CPU, tokenizers only): for every arm of every item of
  X3, both X4 constructions, the smoke file and X2's items under the rules-stated arm, the X2 gate generalized (every
  full candidate tokenizes alone as the template's reply; Yes, No, `{"` and `Error` are single tokens equal to the
  template's single-token reply after every prompt; `{"` and `Error` open the true replies), the longest prompt against
  each model's context, and each paragraph's length in words and tokens (the frozen file asks for both).
- **Acceptance:** `gates/tokcheck.json` with `"pass": true`.
- **Depends on:** M6; ICE (the tokenizers are in the shared cache). **Reuses:** `wf/research/x2/score.py`,
  `wf/families.py`, `wf/tau/token_check.py`. **Estimate:** 0.5 day. **GPU:** no.
- **Status: implemented; run on ICE as a CPU job (`x34_runs.md`); result to be read from `gates/tokcheck.json`.** The
  tokenization gate also runs inside the smoke for every model.

### M8. Measurement-validation smoke (GPU, neutral line only)

- **Deliverable:** `x34_smoke_design.md`, `wf/research/x34/{smoke_items,score,smoke_readout}.py`,
  `pace/x34_smoke_gpu.sbatch`, `pace/x34_cpu.sbatch`; an implementation review; a freeze tag; the job chain.
- **Acceptance:** the code refuses every arm except the neutral line's two (tested), the readout refuses a file holding
  any other arm (tested), a mock end-to-end run passes; on ICE, `gates/smoke/gate.json` with infrastructure criteria I1
  to I4 (complete finite scores, tokenization, identity with X2's stored scores within 0.01 nats, context).
- **Depends on:** M1 to M7. **Reuses:** X1's scorer loop, X2's resume and run-record conventions. **Estimate:** 1 day.
  **GPU:** yes, worst case 0.67 GPU-h.
- **Status: implemented, mock-tested, reviewed, frozen and queued** (job ids in `x34_runs.md`).

### M9. Cross-environment analysis

- **Deliverable:** `wf/research/x34/analysis.py`: the adapter that runs X1's `analyse()` unchanged on X3 and X4 (a
  stand-in failure per pair carrying the mention-matched failure's scores, so only X1's mention-matched blocks are read,
  as X2 does), the X3 per-family competence gate, the claim set, `outcome_k` (steps 1 to 5 of the frozen outcome rule),
  leave-one-environment-out, the model × environment matrix, and random-effects pooling.
- **Acceptance:** identical estimates give a pooled interval of positive width (the floor); the design table's
  "three positive, one null" example is reproduced (Hartung–Knapp without the floor about −0.05 to 1.25); every branch of
  `outcome_k` is reached; a planted C1 effect is read "positive" through X1's `analyse()` and a null is not
  (`test_pooling_*`, `test_outcome_k_every_branch`, `test_planted_c1_is_recovered_through_x1_analyse`).
- **Not done:** the run-level analysis job that reads every environment's score files, applies the gates, computes the
  swap-mention robustness of step 6, scores the predictions (M16) and writes the report; it needs the main-run file
  layout (M10).
- **Depends on:** M0. **Reuses:** `wf.research.x1.analyse`, X2's `analysis.py` structure. **Estimate:** 1.5 days (about 1
  spent); report job 1 day. **GPU:** no.
- **Status: core implemented and tested; report job not started.**

The pooling interval is the one of `x34_design.md` §2.2. With $k$ environments, per-environment summaries
$\hat y_e$ with standard errors $s_e$, the DerSimonian–Laird estimate $\hat\tau^2$ and weights
$w_e = 1/(s_e^2 + \hat\tau^2)$, the code computes

$$\hat\mu \pm t_{k-1}\sqrt{\frac{\max(1, q)}{\sum_e w_e}}, \qquad q = \frac{\sum_e w_e(\hat y_e - \hat\mu)^2}{k-1}.$$

### M10. Main-run scorer and job chain

- **Deliverable:** the six-arm scorer for X3, X4 and the rules-stated arm (the smoke's loop with every arm), freeze
  guards, a smoke-to-main gate that releases the main run automatically, the analysis job.
- **Acceptance:** mock end-to-end run; gate logic tests (a failed gate stops the chain); resume test.
- **Depends on:** M11 (the X3/X4 freeze). **Reuses:** M8's code. **Estimate:** 1 day. **GPU:** no (to write).
- **Status: not started.**

### M11. X3/X4 design freeze

- **Deliverable:** `x34_design.md` revised with the owner's decisions on F1 to F3 and with measured rates from M8; two
  independent reviews (methodological and implementation) of the full X3/X4 build, prompts and analysis, with response
  tables; a confirming check; the annotated tag.
- **Acceptance:** reviews saved verbatim; every point answered; the tag precedes any X3/X4 treatment score.
- **Depends on:** M1 to M10 and the owner's decisions. **Estimate:** 4 to 5 days (as `x34_design.md` §10).
  **GPU:** no.
- **Status: not started; needs the owner.**

### M12. The rules-stated arm on X2's items (GPU)

- **Deliverable:** six-arm scores of X2's two primary populations with the paragraphs, four models.
- **Depends on:** M10, M11. **Estimate:** 0.5 day. **GPU:** about 3 to 4 GPU-h (beyond this study's cap).
- **Status: not started.** M12a, the engine audit of the ALFWorld and TextWorld paragraphs on X2's items, is designed
  only: it needs a rule function per paragraph run against the TextWorld engine (`wf/research/x2/world.py`) and the
  ALFWorld server on every history step, about 1.5 days, CPU.

### M13. The confirmatory X3 and X4 runs (GPU)

- **Depends on:** M11, M12. **Estimate:** X3 minimal 4.5 to 5.8 GPU-h, X4 minimal 2.4 to 3.6 (`x34_design.md` §10; the
  smoke replaces these with measured rates). **Status: not started; not to be submitted this week.**

### M14. Raw-transcript component (exploratory, full programme)

- **Estimate:** 2 days, 4 to 5 GPU-h. **Status: not started.**

### M15. Option A size rule

- **Deliverable:** the owner's decision whether to adopt option A before the freeze, with the model list its rule
  selects. **Status: not started; owner decision.**

### M16. Scoring the frozen predictions

- **Deliverable:** code that scores `x34_predictions.md` under its companion (Brier scores of the binary predictions
  against the no-moderator baselines; calibration tables; the label mapping; the "not scorable" cases).
- **Acceptance:** unit tests over every companion rule, including the strict-lowest ordering event and the withdrawn
  claim-set table. **Estimate:** 0.5 to 1 day. **GPU:** no. **Status: not started.**

### Summary table

| Milestone | Status | Days left | GPU |
|---|---|---|---|
| M0 frozen-input guard | implemented and tested | 0 | no |
| M1 X3 builder | implemented and tested | 0 to 0.5 (after F1) | no |
| M2 X3 checkers (a–c) | implemented and tested | 0 | no |
| M2 X3 upstream replay (d) | designed only | 0.5 to 1 | no |
| M3 X4 environment and checkers | implemented and tested; licence check not started | 0.25 | no |
| M4 X4 builder | implemented and tested | 0 to 0.5 (after F1) | no |
| M5 cue-only control | implemented and tested | 0 | no |
| M5b cue-balanced candidates | implemented and tested, not adopted | 0.5 | no |
| M6 prompts and readouts | implemented and tested (X4 instruction open, F3) | 0.25 | no |
| M7 tokenization checks | implemented; run on ICE CPU | 0 | no |
| M8 measurement smoke | implemented, reviewed, frozen, queued | 0 | 0.67 worst case |
| M9 analysis core | implemented and tested | 0 | no |
| M9 report job | not started | 1 | no |
| M10 main-run scorer and chain | not started | 1 | no |
| M11 design freeze and reviews | not started; owner | 4 to 5 | no |
| M12 rules-stated arm run | not started | 0.5 | 3 to 4 |
| M12a ALFWorld/TextWorld engine audit | designed only | 1.5 | no |
| M13 confirmatory runs | not started | 1 | 7 to 9.5 |
| M14 raw-transcript component | not started | 2 | 4 to 5 |
| M15 option A | owner decision | — | 18 to 34 if adopted |
| M16 prediction scoring | not started | 0.5 to 1 | no |

Of the design's 17 to 18 working days for the minimal programme, about 6 are done (M0 to M9's core, about 5.5 of the
CPU days, and the smoke); about 11 remain, of which 4 to 5 are reviews and the freeze.

## 3. Reusable infrastructure

- **X1** (`wf/research/x1.py`): the scorer loop and run records, item hashing, `load_items`, the competence and validity
  gates, the joint cluster bootstrap, Holm families and readings, `analyse()` (used unchanged through M9's adapter).
- **X2** (`wf/research/x2/`): the turn layout and yes/no anchor (X4 uses them), the tokenization gate (generalized in
  `score.py`), the freeze-guarded sbatch pattern, the per-item-set analysis structure and the swap-mention robustness
  rule; X2's frozen items and stored scores (the identity check of M8).
- **X2N** (`research/X2N-names`): its name pools and per-model smoke readout pattern; not used yet.
- **τ-auth and the τ studies** (`wf/tau/`): the retail port with its upstream equivalence check, the text-only checker,
  the first-token readout and token check, the few-shot conventions.
- **families-waveb** (`wf/families.py`): the model specs, folding of system text, the template-reply tokenization
  check.
- **Agent harm** (`research/agent-harm`): its gate-and-release Slurm pattern and run-rule logging, to be reused by M10;
  nothing of its environment code applies.
- **C5** (`research/F1-coherence`): the cue definitions behind M5.

## 4. Flags for the owner (decisions that would change frozen files or validity)

- **F1. The designed constructions fail the cue-only control.** In X3 the mention-matched failure always names the goal
  product once more and the twin always holds an error line; in X4 the failure is always one step longer and always
  ends on a turn. Out-of-fold cue-only AUCs are 1.00 and 0.87. The cue-balanced candidates pass (0.57 and 0.56) but
  have costs: the X3 candidate exists only for pending orders (150 pairs from fewer users, against 439), and
  **`x34_crossenv_rules.md` §4 requires X3's competence gate in the pending and the delivered family separately**, so
  adopting a pending-only X3 would need a logged deviation of that frozen rule; the X4 candidate has only twins of 3 or
  4 added steps, so the steps-added stratum (1 against 2 or more) can no longer be formed, and it needs about 2.3 times as
  many worlds (694 and 716 per level against 300 and 331). Options: (a) keep the designed constructions and report the cue control beside every
  discrimination reading (as X1 and X2 now must); (b) adopt the cue-balanced constructions as primary, with the
  deviation for X3's family gate; (c) keep the designed constructions primary and add the balanced ones as a
  pre-specified sensitivity. Rule fixed now for the choice: it rests on the cue control and the frozen rules, never on
  the smoke's competence numbers.
- **F2. A gap in the frozen outcome rule.** Step 2 of `x34_crossenv_rules.md` §5 covers one model, none, and "two or
  more models from two or more developers", but not two or more models from one developer, which option A could
  produce. The code reports such a case with a `frozen_rule_gap` field and leaves the labels unprefixed; the owner
  should state the rule before option A is adopted.
- **F3. X4's instruction sentence** is not given in the design; the code uses a three-sentence text mirroring X2's
  instruction. It must be fixed at the freeze.
- **F4. Decoy-write twins fall from 353 to 264**, and 86 of 236 candidate balanced twins are dropped, because the
  text-only checker cannot prove a success when a write in the history is paid with the gift card the test call uses
  (the card's balance is no longer shown). The design note's counts were made without this check. The decoy-binding
  flag of the frozen rules (§5) is computed on the 264.
- **F5. X3 counts after the seeded per-user draw**: 439 pairs from 298 users (design: 442 from 299). No rule changes.

## 5. What this note does not claim

No model has scored any X3 or X4 item under any task line at the time of writing. The cue-only results are properties
of the item constructions, not of any model. The smoke, when it runs, measures only the neutral line.
