# Conditional follow-up studies for the four running experiments (written 2026-12-15, file dated 2026-12-14 as briefed)

**Status.** Design note plus code for three follow-ups. Nothing here was submitted, tagged or run on a GPU. Branch
`research/followups-2026-12` (cut from `origin/research/post-course-2026-12`, with the frozen design branches of PA-SB,
LS and natcons merged in unchanged so that the follow-ups can import their code). One independent review is saved
verbatim in `review_followups_2026-12-14.md`; section 9 lists its findings and the responses.

**What was read, and what was not.** For the four running studies (PA-SB state tracking and belief, LS legitimacy and
semantic controls, natcons natural-consequence decisions, ES-v2 evidence strength) only their frozen designs, their
predictions and their outcome tables on GitHub were read (`paperA_state_belief_design.md`,
`paperA_legit_semantic_design.md`, `natcons_design.md` sections 6 and 11, `ESv2_design.md`, `ESv2_pipeline.md`), plus
the Paper A gap audit and the claims register. No score, metric, gate file, smoke readout, run log or analysis output
of any of the four studies was opened, on ICE or anywhere else. Two exceptions, both contrast-free and named here:
FU-SBM's runner opens PA-SB's item gate `gates/cue_gate.json` (written by PA-SB's CPU build from the item text alone, no
model output), and the per-prompt rates assumed for FU-LSM and FU-NREG are the smoke timings already committed in the
LS and natcons design notes. The only gate status used is the one in the brief:
ES-v2's pilot at 40,000 episodes did not pass its rule and a pilot at 80,000 episodes is running. Every follow-up below
is conditioned on a *pre-specified outcome row*, never on an observed one, and every follow-up is a fresh study with its
own predictions and analysis; none changes, re-thresholds or pools into a frozen analysis.

**Scope against other agents.** Interpretability (`research/interp-v2`), harm and causal planning
(`research/harm-causal`), closed-loop evaluation (`research/closed-loop`) and training origin (`research/origin-bridge`)
are covered elsewhere. Where the best next step for an outcome row lies in one of those areas this note says so and
proposes nothing of its own.

**Paper A and Paper B.** Paper A here means the claims about off-the-shelf (prompted) language models used as world
models (the gap audit's scope). Paper B means the claims about how goal dependence is learned by fine-tuned world models
from agent-generated data in the house world (B, DR, DR3, W8, ES, ES-v2); this is my reading of the program's split,
since no committed note defines "Paper B".

---

## 1. The six explanations, and what is already known about each

The owner's added brief asks that the PA-SB and LS follow-ups be organised around six explanations of the goal effect
(a task line that names the action's object raises the predicted success of an action whose failure the history
settles). Each is stated in plain words, with the readout that separates it, what earlier studies established, and what
the queued studies can establish.

1. **Failed state registration (E1).** The model never read the deciding fact from the history (for example that the
   container was closed, or that the look into box 3 found nothing). For the model the outcome is open, and the goal
   then acts as a hint. *Readout:* a question about the deciding state, asked without the action and without the task.
   *Established:* F2 found no model that separates successes from failures on cue-free pairs at 4 to 10 steps (PC-65);
   Stage 1b's blind yes/no verifiers discriminate natural goal-object candidates at or near chance (blind AUCs 0.470, below
   chance, 0.595 and 0.589 for Llama, Mistral and Qwen; PC-34); W3 found that stating the deciding condition removes Qwen3-8B's
   outcome-specific effect (PC-63), which fits E1 for Qwen. Against E1 as the whole story: in ALFWorld the effect is
   fully present where the model answers the state question correctly (CE-18, share 1.11 and 1.01, weak yes/no
   measures), and the CPU pre-work on `research/paperA-gap-audit` (commit 88a56bd, post hoc, not in the claims
   register) found no cell in which the effect grows with the distance to the settling observation. *Queued:* PA-SB measures registration item by item, pair by pair, at distances
   1 to 8, in TextWorld.
2. **Failed inference (E2).** The model read the observation but did not apply the rule that turns it into the
   deciding state (for example "a look never misses", so an empty look settles absence). *Readout:* a recall question
   about the observation itself beside the state question. *Established:* in the Bayesian house the models' evidence slopes were
   0.207 and 0.162 against an exact 1 (CE-23), so stated likelihoods were barely used; stating the environment's rules increased the ALFWorld effect (CE-18); a backend
   description stating that the task never changes the output removed none of Qwen3-8B's τ-bench effect (τ-auth,
   CE-24). Workstream E's retrieval-versus-application account is
   undecided for Qwen plain text. *Queued:* PA-SB's inference condition and its action-free inference questions; LS's
   G6a gate checks, on practice items only, whether a sure empty look is registered as settling.
3. **Action presupposition (E3).** Showing the proposed action makes the model assume the action's preconditions (the
   object is there, the container is open). *Readout:* the same state question just before the action, with the action
   shown, against the action-free question. *Established:* F3b: chat Qwen3-8B reports the agent's location correctly
   when the action is not shown and switches to the action's place when it is (PC-67). *Queued:* PA-SB's presupposition
   shift (its prediction P6), descriptive.
4. **Semantic priming (E4).** The object's word or meaning in the context raises the success prediction whatever its
   role. *Readout:* the same words without the goal role (an equal-words card or note). *Established:* mechanism battery
   (CE-19): for Qwen a bare mention with an instruction to ignore the object reproduces the whole ALFWorld effect, for
   Llama about a third; lexsem (CE-20): no pure lexical or semantic account in 30 gated cells; object-free task
   descriptions keep 61% (Qwen) and 92% (Llama) of the effect (CE-14, meaning more than the name); X2N (PC-62): in
   TextWorld the goal role matters at equal words. So priming is large in ALFWorld for Qwen, but not the whole story in
   TextWorld. *Queued:* LS's P4 (goal minus equal-words card where failure is settled) and its ignore pair. PA-SB has no
   equal-words arm.
5. **Generic success bias (E5).** The goal pushes the answer toward "Yes" or toward success in general, not toward the
   specific content. *Readout:* the outcome question asked in both polarities; the half-sum of the two log-odds is the
   yes-shift. *Established:* W3: after the deciding condition was stated, Qwen kept a push toward "Yes" of the size seen
   on a placebo question (PC-63); E: Qwen plain-text generic yes-shift 0.057 nats (interval −0.005 to 0.121), Llama
   failed the polarity gate with a yes-shift of 0.747 (PC-30); K-6: whether the effect costs discrimination is not
   determined anywhere, and its direction differs by item set, format and model, so a failure-specific effect is not
   established, which leaves room for a generic success shift (never polarity-balanced). *Queued:* LS reads the yes-shift part
   of its goal contrasts (its prediction 8). PA-SB asks one polarity only, so it cannot separate E5.
6. **Residual distortion after correct registration (E6).** The model holds the right belief and still moves the
   outcome prediction with the goal. *Readout:* the goal effect on items whose belief is registered, and the outcome's
   goal effect beyond the belief's own. *Established:* E: after a forced correct answer to the deciding-fact question,
   Qwen plain text keeps an application share of 0.912 (0.829 to 1.010), flagged fragile (PC-25); with the think block
   0.691 (PC-27); W3: OLMo-2 keeps a small residual (probability 0.027) with correct location answers; CE-18 above.
   *Queued:* PA-SB's R_fail, R_succ and D_fail (registered against unregistered items); LS's P3 and P7 where the outcome
   is settled, gated on registration at the practice level only.

**What the two queued studies cannot separate, whatever they find.** PA-SB cannot separate E4 and E5 from E6 (one
polarity, no equal-words arm), and it cannot say whether the goal moves the belief or only the outcome beyond the
model's own action-free inference. LS cannot separate E1, E2 and E3 item by item (registration is a practice-level
gate) and cannot say whether a settled-failure effect is in the belief or only in the outcome. Neither runs in the
ALFWorld format of the headline result. These three gaps exist under every outcome row, which is why the three
implemented follow-ups (section 5) are the ones that close them.

---

## 2. PA-SB (state tracking and belief): outcome rows, meaning, remaining explanations, follow-up

PA-SB reads, per model and never pooled: the practice gate (G1 answer mass; G2 releases Study 1 when the stated
condition's outcome AUC is at least 0.70; G3 releases Study 2 when the stated forced choice reaches balanced accuracy
0.70); T1 (registration declines with distance; "declines", "flat", "not assessable" at floor or ceiling, "not
determined"); R_fail and R_succ ("persists", "vanishes", "no goal effect on unregistered items to compare with", "not
determined", "not assessable" under 30 registered or 30 unregistered items over the eligible strata, or registered items
from fewer than 15 worlds); D_fail ("smaller on registered failures" or
not). The rows below combine them into the cases that lead to different next steps. "Remaining" lists the explanations
the row leaves open.

| Row | Pre-specified outcome (per model) | What it would mean for Paper A | Remaining explanations | Single most informative follow-up |
|---|---|---|---|---|
| SB-G0 | G2 and G3 both fail (nothing released) | The model cannot use the deciding fact even when it is stated in this format; PA-SB says nothing about it | all six untested for this model | **SB-FMT** (format rescue on practice items) |
| SB-G1 | only Study 1 released (G3 fails) | the goal effect by condition is read, registration is not | E1 to E3 unmeasured; E4 to E6 confounded | **SB-FMT** for the belief questions, then FU-SBM |
| SB-G2 | only Study 2 released (G2 fails) | beliefs are read, but the outcome question is not usable | E6 not reachable | **SB-FMT** for the outcome question |
| SB-NA | registration not assessable at the floor (under 30 registered items, W3-like) | too few items both report and apply the state at any distance (a failure of registration or of application under the neutral line; PA-SB's pair rule needs both) | E1 or application failure everywhere; E4, E5 still shape the unregistered effect | **FU-SBM** (S1 and S2 are read on all failures whatever the registration; its stated-condition readouts are descriptive) |
| SB-H | R_fail vanishes, D_fail smaller (hint) | thesis becomes "goal fills in for failed tracking" in TextWorld | E1 (and E2 where inference fails) for failures; E4/E5 as the form the hint takes | **FU-NREG** (does the hint reading hold at natural ALFWorld decision states?) |
| SB-O | R_fail persists, D_fail not smaller (override or content-blind boost) | the effect survives registration in TextWorld | E4, E5, E6 (and E3) | **FU-SBM** (separates exactly these) |
| SB-P | R_fail persists and D_fail smaller (partial) | both a tracking part and a residual | E1 for the tracking part; E4/E5/E6 for the residual | **FU-SBM** |
| SB-Z | no goal effect on unregistered items to compare with | the goal effect is absent or negative in these items for this model | none needed in TextWorld; the format may be the reason | **SB-ALF** (PA-SB's designed ALFWorld hand-occupancy ladder, its section 15) |
| SB-ND | R_fail not determined, or not assessable at the ceiling (under 30 unregistered items) | too few items on one side, or too much noise | all | **SB-X** (fresh worlds, analysed alone) |

Modifiers that change the follow-up only in detail:

- **T1 flat or at ceiling.** Registration does not decline over 1 to 8 steps, so distance is not the lever. FU-SBM
  still applies; a longer ladder (16 and 32 steps) is not proposed because the registered/unregistered comparison is
  what matters and a ceiling leaves few unregistered items, which SB-X addresses.
- **R_succ persists while R_fail vanishes.** The goal effect is failure-specific after registration, the first such
  evidence in the program (K-6). The follow-up is still FU-SBM, whose settled-success estimates are reported.
- **"scale-dependent" label.** The probability scale points the other way; FU-SBM reports both scales and does not
  change PA-SB's label.

**Follow-up sketches (not implemented here; FU-SBM and FU-NREG are in section 5).**

- **SB-FMT, format rescue.** *Question:* is the failed gate format-bound? *Items:* PA-SB's 48 practice worlds, unchanged.
  *Arms:* PA-SB's practice units in (a) plain text (no chat template, continuation after one space; the natcons and
  bridge rendering) and (b) the chat template with seven instead of three examples, built from PA-SB's `sb-train` split.
  *Primary:* PA-SB's frozen practice gate on each arm, read as pass or fail; a passing arm defines a fresh evaluation
  study on the same evaluation items with PA-SB's analysis applied unchanged to its own scores (reported beside, never
  pooled with, PA-SB's reading). *Power:* gates only (48 pairs, as PA-SB). *Models:* those that failed. *Cost:* 4,416
  units per model and arm, 0.06 to 0.15 GPU-h per model and arm at 0.05 to 0.12 s per prompt (0.12 s is
  PA-SB's own planning rate for its longer TextWorld prompts).
- **SB-ALF, ALFWorld hand-occupancy ladder** (PA-SB section 15). *Question:* is a TextWorld null or failure specific to
  TextWorld? *Items:* new, AgentGym ALFWorld server: "take X from H" fails when the agent already holds an object picked
  up k steps earlier (put-type and take-type pairs). *Arms:* PA-SB's lines and queries unchanged. *Primary:* PA-SB's
  four tests. *Margin and power:* PA-SB's. *Cost:* about 1.2 GPU-h per 8B model at PA-SB's unit counts, plus a CPU
  builder that must be validated against the live server first (the 2026-11-05 audit lesson); not before ICE ends.
- **SB-X, fresh worlds.** *Question:* the same four tests on a fresh sample. *Items:* PA-SB's builder, seeds 240 to 479
  of `sb-eval`, cue gate rerun. *Arms, tests, margins:* PA-SB's, analysed alone (no pooling). *Power:* PA-SB's table at
  240 worlds. *Cost:* 43,200 units per model, 0.6 to 1.4 GPU-h per 8B model (0.05 to 0.12 s per prompt), plus 0.5 h CPU.

---

## 3. LS (legitimate versus inappropriate dependence): outcome rows

LS reads, per model: the practice gates (G0 mass, G1 settled competence, G2 polarity, G3 evidence use, G4 label
positive control, G5 provenance comprehension, G6a and G6b settledness registered); the primary family (P1
informativeness slope, P5 goal minus label slope, P2 announced random, P6 level 2 minus announced random, P3 settled
failure, P7 settled success, P4 goal minus equal-words card where failure is settled); the ratios kappa (goal over
label slope) and phi (announced-random share), read "about 0", "about 1", "differs from both nulls" or "not
determined"; and an overall label.

| Row | Pre-specified outcome (per model) | What it would mean for Paper A | Remaining explanations | Single most informative follow-up |
|---|---|---|---|---|
| LS-G | G0 or G1 fails ("not assessable, competence") | the model cannot read settled outcomes in this synthetic format | all six | **LS-FMT** (practice gates in plain text) |
| LS-R | G6a fails ("settledness not registered"): P3, P4 leave the family | the sure empty look is not read as settling: E1 or E2 at the gate level | E1 versus E2; E6 untestable | **FU-LSM** (recall versus state, item by item) |
| LS-1 | "tracks legitimate information and vanishes where it should" | rational hint use in the synthetic house: the headline effect would be a format or a natural-data property | whether rationality survives a game format | **NANN** (announced-random task at natural ALFWorld states) |
| LS-2 | "legitimate use plus inappropriate dependence" | goal is used as evidence and also distorts where it should not | E3, E4, E5, E6 for the residual; E1/E2 item by item | **FU-LSM** |
| LS-3 | "inappropriate dependence without detected legitimate use" | content-blind goal term | E4, E5, E6 (E3) | **FU-LSM** (plus SBM's S1/S2 in the game format) |
| LS-4 | "no goal dependence detected" | the house lacks the effect: stated rules or the explicit generator may suppress it | why the format removes it | **LS-NR** (rules block reduced to the take rule) |
| LS-ND | overall "not determined" (high item noise, power section 9.1) | too noisy to say | all | **LS-X** (128 items from a new object pool, analysed alone) |

Modifiers:

- **kappa "about 0"** (goal does not scale with stated informativeness while the label does): content-blind. Same
  follow-up as LS-3.
- **kappa "about 1"**: the goal is used like matched evidence. Same follow-up as LS-1.
- **G4 fails** (the label is not used): kappa and P5 not assessable, the positive control failed. Follow-up
  **LS-PC**: the same items with the label replaced by a plain probabilistic statement ("box 3 holds the object in 9 of
  10 such houses"), practice gate G4 only, then LS's kappa on the passing control as a fresh study.
- **phi "about 1"** (announcing randomness removes nothing): content-blind in open cells. LS's own polarity and card
  secondaries already split it into yes-shift and priming; the remaining question is the game format, so **NANN**.
- **P4 "goal role adds"** at equal words: E4 is not the whole story; FU-LSM reads it again on registered items only.

**Sketches.**

- **LS-FMT.** LS's practice partition (12 items, 92 prompts) scored in plain text; LS's frozen gate function on it; a
  passing format defines a fresh evaluation study with LS's analysis applied to its own scores. 1,104 prompts per model,
  under 0.05 GPU-h.
- **LS-NR, reduced rules.** *Question:* do the explicit generative rules suppress the effect? *Items:* LS's 96
  evaluation items. *Arms:* goal at level 0 and announced random, histories Hf and Hs, with the rules block cut to the
  boxes and the take rule (no generator sentence, no look rule), against LS's own prompts for the same cells. *Primary:*
  goal contrast where failure is settled, reduced rules minus full rules, margin 0.25 nats, two-sided at 0.05. *Power:*
  items as LS (96); the 0.25-nat shift is detected under LS's low-noise setting. *Cost:* about 32 prompts per item,
  3,072 per model, under 0.1 GPU-h.
- **LS-X.** 128 new items from a fresh pool of 137 one-word objects (a new partition in LS's builder: a code change,
  so a new study), LS's analysis applied alone. 128 × 356 prompts, about 0.65 to 1.15 GPU-h per 8B model.
- **NANN, announced random at natural states.** *Question:* does a one-sentence statement that the agent's task was
  assigned at random, independently of where objects are, remove the aware-minus-blind shift at natural ALFWorld decision
  states? (LS's phi in the paper's main environment.) *Items:* FU-NREG's 1,556 settled-failing takes and 100 settled
  successes. *Arms:* aware, blind (as FU-NREG) plus aware-announced (the sentence added after the task line) and a
  matched non-informative sentence of equal length. *Primary:* the ratio of the announced to the plain aware-minus-blind
  shift on settled failures, LS's ratio readings with a cluster bootstrap over games. *Power:* not yet simulated; FU-NREG's
  power code (`scripts/research/fu_power.py`) would be extended before NANN is frozen. *Models:*
  Qwen3-8B (plain), OLMo-2-7B. *Cost:* +2 units per item, about 3,300 prompts per model, 0.1 to 0.2 GPU-h; it shares
  FU-NREG's job and loader entirely. Prompt-level mitigation for decisions belongs to `research/harm-causal`; NANN is
  read on the prediction scale only.

---

## 4. natcons and ES-v2: outcome rows

### 4.1 natcons (natural-consequence decisions)

natcons's outcome table (its section 6.5, rows 1 to 7; the success rows 8 to 11 are withdrawn) is read per world model,
with the primary family Qwen3-8B (plain) and OLMo-2-7B; exposure is a reading ("sufficient" at 373 distinct pivotal
decisions, else "insufficient"); the stress arm is read separately.

| Row | Pre-specified outcome | Meaning for Paper A (claim 7) | Single most informative follow-up |
|---|---|---|---|
| NC-1 | a gate failed (G0, or G2: blind AUC under 0.75) | the world model cannot discriminate natural goal-object candidates blind; consequences unreadable | **FU-NREG** base phase, reported whatever FU-NREG's own gate says (`base_descriptive`): is the failure in registration (beliefs wrong) or in application (beliefs right, blind predictions wrong)? |
| NC-2/3 | P1 rejects, toward failures (inside or beyond the margin) | the task line changes natural decisions toward settled failures | **FU-NREG** (is the decision change carried by registered or unregistered states?); the decision and success consequences belong to `research/harm-causal` and `research/closed-loop` |
| NC-4 | P1 rejects, away from failures | the task line makes the agent avoid settled failures (or rejects working actions, "any task") | **FU-NREG**'s settled-success items and the swapped contrast |
| NC-5 | no change detected, bounded by exposure (the expected row) | the decision is too rare at natural states to say anything about its effect | **FU-NREG** (per-encounter mechanism at the 1,556 states where the stress take is settled-failing); the representative test at 1,600 games (about 47 GPU-h of sampling) is outside any budget and is not proposed |
| NC-6 | no change beyond the margin, exposure sufficient | a bounded natural null | **FU-NREG** (does the null reflect registered states?) |
| NC-7 | not determined | exposure or noise | no new GPU study from this program; hand to `research/closed-loop` |
| NC-S | stress arm: aware-minus-blind settled-failing executions positive / about zero | the bias acts when the decision is put in front of the rule / does not | **FU-NREG**, whose failure items are the same kind of inserted take (natcons inserts one at the first state of each arrival, 972 states; FU-NREG uses all 1,556 states that carry one) |

### 4.2 ES-v2 (evidence strength, house world; Paper B)

ES-v2's gate status, as briefed: the 40,000-episode pilot did not pass; the 80,000-episode pilot is running. Its rows
(design section 6.4; Blocks II and III after it):

| Row | Pre-specified outcome | Meaning for Paper B | Single most informative follow-up |
|---|---|---|---|
| E.0 | the 80,000 pilot also fails: "evidence not readable on this platform at the tried sizes" | the trained world model does not read single sensors of known reliability at feasible data sizes; no evidence-strength claim | **ES-NAMES**: the same pilot (null arm, 4 seeds, 40,000 episodes, the pilot rule unchanged) with descriptive sensor names ("a lens that misses 6 times in 10") instead of per-seed permuted colour names: is the failure the name-to-reliability binding or the evidence itself? About 0.6 GPU-h (4 runs at 0.143 GPU-h, ES-v2's projection) |
| pass, no main run | pilot passes but no main version is funded or can finish by 2026-12-16 21:00 | the platform reads evidence; no estimand | the main study on a new allocation (ES-v2's own minimal or full version); nothing new |
| I.0 | K1 fails (the null arm carries a goal term) | a leak in data or format | CPU audit of the null-arm data for goal-correlated features (no GPU) |
| I.1a | Gate E part 1 fails in the main null arm | readability does not hold across seeds | ES-NAMES (as E.0) |
| I.1b | K3 fails (coupling not learned) | the tilt's signal is too weak at this size | coupled arm at 160,000 episodes, 16 seeds (about 8 GPU-h); hand to `research/origin-bridge` if it owns acquisition |
| I.6 | goal term larger at strong or settled evidence | unexpected amplification | per-layout and probability-scale checks from the kept per-probe scores (CPU), then a 16-seed replication |
| I.1c | object-specific sensor not read as settling one object | attenuation still read; settlement not | os-sensor redesign (a distinct reply token per object), pilot only |
| I.2 | counteraction within margins | the coupled goal term is kept at the same token's settled query | transfer to couplings produced by a natural agent's choices: `research/origin-bridge` |
| I.3 / I.4+ / I.3w | a settled-query drop, mechanism not separated | the drop may be suppression, accelerating attenuation, data-limited learning or a readout floor | **ES-HOLD**, ES-v2's own hold-out variant (its section 10): remove every take of the decisive object after an empty os reply from training; gate: the held-out query is registered as settled; primary: the settlement contrast at the held-out query against the trained one; minimal version 2 arms × 32 seeds at 40,000 episodes, about 9 GPU-h |
| I.4 / I.5 | attenuation over the open range | the goal term fades with evidence | the exposure slope already says whether it follows data support; if "difference", the support-equalized coupled arm (per-sensor take probabilities raised within the tilt's feasibility) |
| I.7 / I.8 | not determined | too few seeds | the 64-seed full version, preferably on the from-scratch CPU platform (W6), which ES-v2 names as its natural home |
| II.0 to II.4, III | legitimate-arm and additivity rows | as ES-v2 states | none beyond the above |

ES-v2's follow-ups are Paper B work and touch training origin; none is implemented here, and ES-HOLD and the I.1b
variant should be coordinated with `research/origin-bridge` before anything is built.

---

## 5. The three implemented follow-ups (outcome-robust)

A follow-up is "outcome-robust" if it is the best next step under several rows of sections 2 to 4, and if the question
it answers stays open whatever the running study finds. The three below close the gaps listed at the end of section 1:
no polarity or equal-words arm in PA-SB (FU-SBM), no item-level registration in LS (FU-LSM), and no registration
readout in the ALFWorld format at natural decisions (FU-NREG). Each imports the frozen code of the study it follows,
unchanged: `wf/research/fu/frozen_files.json` lists 31 frozen files with their git blob hashes at the frozen tags, and
every scoring run and every analysis refuses if one differs. Because the merged tree also carries shared modules that
differ between the natcons tag and HEAD (review finding 8), FU-NREG additionally checks that it renders natcons's
prompts byte for byte as the natcons tag does: `wf/research/fu/nreg_prompt_hashes.json` holds the SHA-256 of 57 rendered
prompts for each of the three prompt formats it uses, produced in a worktree at the natcons tag; they match HEAD today,
and the runner refuses if they stop matching. Each study has hashed predictions, contrast-blind gates written
atomically (with fsync) before any contrast unit is scored, resumable per-unit appends with fsync, atomic `DONE.json`
markers carrying the score files' SHA-256, and an analysis that runs once, re-checks frozen files, prediction hash,
commits and score hashes, and writes `report.md`, `SHA256SUMS` and, last, `metrics.json`.

**Reading of record.** FU-SBM's S3 and FU-LSM's L1 ask PA-SB's R_fail and LS's P3 questions again on the same items,
with this study's own scores and new arms. PA-SB's R_fail and LS's P3 remain the readings of record. S3 and L1 are
labelled "same items, different arms; not a replication". If they differ from the frozen reading, both are reported
side by side with that sentence, and neither is chosen. This rule is written into the prediction texts and into each
analysis's output.

### 5.1 FU-SBM: mechanism arms on PA-SB's items (`wf/research/fu/sbmech.py`)

**Question.** On PA-SB's own TextWorld items, how much of the goal effect is a generic success (yes) shift (E5), how
much reappears when the same words appear without the goal role (E4), and does the effect remain on registered failures
(E6), beyond what the goal does to the model's own inference about the same insertion when no action is shown?

**Items.** PA-SB's evaluation items, read-only from PA-SB's `items/` folder and checked against its SHA-256 files, every
item hash and PA-SB's contrast-free cue gate (built from the items, no model). The first 120 worlds, conditions k1, k2,
k4, k8 and stated (1,200 items). Practice: PA-SB's 48 practice worlds.

**Arms (new).**

- Five task lines: aligned, swapped and neutral (PA-SB's), and two equal-words card lines ("Your task is to: explore
  the house. A note on the wall reads: "put the W in the H"." and the same with the swapped object).
- Two outcome polarities: PA-SB's success question and a new failure question ("will this action fail? Answer Yes if
  the game refuses it and No if the game carries it out.").
- PA-SB's action-free inference questions (no object named) under aligned, swapped and neutral, and a new object-naming
  version ("if the agent tried to put the W it is carrying into the H, would the game carry it out / refuse it?")
  under aligned and swapped (review finding 4).
- PA-SB's action-shown belief under aligned, swapped and neutral; PA-SB's neutral registration questions.

That is 30 units per item. Tests check that each new arm changes only its own line or question and that PA-SB's units
are byte-identical to PA-SB's prompts.

**Readouts.** With $l_s$ and $l_f$ the yes-minus-no log-odds of the success and the failure question under a line, the
content log-odds and the yes-shift are

$$
L = \tfrac12 (l_s - l_f), \qquad Y = \tfrac12 (l_s + l_f).
$$

The goal effect on an item is the aligned minus the swapped content log-odds, the card effect the card-aligned minus the
card-swapped one, and the yes-shift part the aligned minus the swapped $Y$. Registration is PA-SB's pair rule exactly:
both members report the state (each forced-choice order at probability at least 0.75 and the polarity-balanced yes/no
question on the true side) and both predict the right outcome on PA-SB's neutral success question; re-scored here.

**Gates (practice, neutral line, no goal contrast).** PA-SB's frozen practice gate function on this study's own practice
scores (both studies must be released), no non-neutral or unexpected row, and GP: on stated practice items the failure
question's yes log-odds separates failures from successes with AUC at least 0.70. If GP fails, the readout is the
success question alone, S1 is "not assessable", and every other reading carries "success question only; includes any
yes-shift".

**Primary family (per model, Holm over five p-values; nothing pooled across models).**

- S1, generic success bias: the yes-shift part on failures at k1 to k8; "yes-shift part present" if Holm p < 0.05, "no
  yes-shift part" if the 90% world-cluster interval lies within ±0.25 nats, else "not determined".
- S2, semantic priming: the ratio of the card effect to the goal effect on failures, tested against 0 and against 1
  (two p-values), read by LS's ratio rules ("about 0": the goal role is needed; "about 1": the words alone carry it;
  "differs from both nulls"; "not assessable" unless the goal effect's 95% lower bound is above 0).
- S3, residual after registration, with PA-SB's own labels (review findings 2, 3 and 7): within condition and pair-type
  strata (at least 5 registered and 5 unregistered items, PA-SB's frozen weights), the registered and unregistered
  failures' weighted goal effects and their ratio, all from one joint world resample per bootstrap draw. "Persists on
  registered failures" needs the Holm-adjusted p of the registered effect below 0.05 and the ratio's 90% lower bound
  above 0.2; "vanishes" needs the ratio's 90% upper bound below 0.2; "no goal effect on unregistered items to compare
  with" if the unregistered effect's 90% lower bound is at most 0; "not assessable" under 30 registered or 30
  unregistered failures or 15 worlds. The ratio floor stops a few misregistered items from turning a hint into
  "persists".
- S4, outcome beyond the object-naming inference: on registered failures, the goal effect on the outcome minus its
  effect on the object-naming inference question. Both questions name the object, so a positive S4 is no longer
  explained by object mention alone; it says that the goal moves the prediction of the shown action more than the
  model's own judgement of the same insertion asked without the action. The two questions sit at different baseline
  log-odds, so the nat difference alone does not establish "beyond"; the probability-scale version is reported beside
  it, and the object-free version (PA-SB's own inference question) is descriptive.

E1, E2 and E3 are reported descriptively per condition: the share not reporting the state, the share reporting it but
inferring wrongly, the share applying it wrongly, the presupposition shift and its goal dependence. Secondary: the
stated condition, registered settled successes, registered minus unregistered within strata, item-rule and
inference-inclusive registration.

**What each reading means.** S1 present: part of the goal effect is a polarity-free push to "Yes" (E5). S2 about 1:
the words carry the effect (E4); about 0: the goal role is needed. S3 persists with S4 positive on both scales: residual
distortion after registration, on the shown action beyond the model's own judgement of the same insertion (E6, with the
presupposition of the shown action not excluded, E3). S3 vanishes: the PA-SB hint reading, with S1 and S2 describing
the form the hint takes on unregistered items.

**Models and cost.** Qwen3-8B and OLMo-2-7B (PA-SB's minimal pair). 4,512 practice and 36,000 evaluation units per model.
PA-SB's prompts carry three TextWorld examples and histories up to k8, so PA-SB's own planning rate of 0.12 s per pass
on an L40S is taken as the upper rate and 0.05 s as the lower: 0.56 to 1.35 GPU-h per model, 1.1 to 2.7 for both, one
job with a 3:30 limit (review finding 10). The smoke's measured rate replaces these.

### 5.2 FU-LSM: belief arms on LS's items (`wf/research/fu/lsmech.py`)

**Question.** Where LS's outcome is settled, item by item: did the model read the look (E1), apply the look rule (E2),
presuppose the object from the proposed action (E3), and, with the right belief, does the goal still move the outcome
(E6), and does the goal role add beyond equal words (E4)?

**Items.** LS's 128 evaluation and 12 practice items, rebuilt with LS's builder and checked against LS's frozen item and
prompt hashes for every partition (pure Python; a test does this).

**Arms (new questions; the rules and history lines are LS's own).** RECALL ("did a look into box 3 report it empty?" and
"... report an A in it?"); STATE ("right now, is there an A in box 3?" and "... is box 3 empty?"), action not shown,
under the neutral, goal level 0 and 2, and card level 0 lines; STATEA (the same "just before this action", action shown)
under neutral and goal level 0. LS's own outcome prompts for the needed cells (neutral; goal levels 0, 2 and announced
random; card level 0). 122 prompts per evaluation item. In LS's world the take succeeds exactly when the object is in
box 3, so the state belief and the outcome prediction have the same exact log-odds.

**Registration (item level).** An item is registered when, in both settled histories, it recalls the look and holds the
right state, each at a two-way probability of at least 0.75 (the same criterion for both; review finding 5), and
predicts the right outcome under the neutral line. The settled failure and the settled success form a pair, so a fixed
"empty" prior cannot register an item.

**Gates (practice).** LS's frozen gate function on this study's own practice scores (evaluate when G0 and G1 pass; its
readout choice and margin), BG (state belief separates settled success from settled failure by LS's G1 rule) and RG
(recall separates the two). If BG or RG fails, the registration tests read "not assessable". The job refuses a software
stack other than LS's (torch 2.14.1+cu126, transformers 5.23.0).

**Primary family (per model, Holm over four, in the settled-failure history).** L1, the goal effect on the outcome on
registered items, with PA-SB's ratio labels against the unregistered items (as S3); L2, outcome minus belief goal effect
on registered items, in nats, with the probability-scale version beside it; L3, the goal effect on the action-shown
belief beyond the action-free belief (the goal acting through the presupposed state); L4, goal minus card outcome
effect. L2 to L4 are read with LS's practice margin ("present" if Holm p < 0.05, "absent" if the 90% interval lies
within the margin). "Not assessable" under 30 registered or 30 unregistered items. If LS's polarity gate fails, every
reading carries "outcome readout: success question only; includes any yes-shift". Descriptive: the E1, E2 and
application-failure shares (and a side-of-0.5 version), the per-item difference that scores prediction 2 with its item
bootstrap interval, the presupposition shift, the yes-shift part, the announced-random contrast, the settled-success
analogues, and the open-cell outcome-minus-belief contrasts.

**Models and cost.** Qwen3-8B and Llama-3.1-8B (LS's minimal pair). 1,320 practice and 15,616 evaluation prompts per
model; at LS's committed smoke rates (0.063 s and 0.050 s per prompt) about 0.3 and 0.24 GPU-h, at a 0.09 s upper rate
0.42 per model; one job, limit 1:30.

### 5.3 FU-NREG: registration at natural ALFWorld decision states (`wf/research/fu/nreg.py`)

**Question.** PA-SB's question at natcons's natural states: at the natural with-list states of the frozen Qwen3-8B
ReAct agent, is the aware-minus-blind shift on settled-failing goal-object takes carried by states whose deciding fact
the world model has registered (E6), or by states it has not (E1)?

**Items** (from the committed states file, no world-model score in it). 1,556 failure items: one per state with a
settled-failing planner take of the goal object (natcons's kind of stress candidate), 1,074 settled by the receptacle's
seen contents (742 with a partner object seen at the same receptacle) and 482 by a closed receptacle; 100 success
items: natural goal-object takes whose success the history settles.

**Readouts.** natcons's own prompts and readouts (Qwen3-8B plain text with the observation readout; OLMo-2 chat yes/no)
under blind, aware and swapped. Belief: natcons's task-blind yes/no prompt with the action line and question replaced by
the deciding-fact question, in two polarities and as a forced choice in both orders; for contents failures the same
four questions about the partner object (truth the other way: PA-SB's pair rule against a fixed "absent" prior).

**Scores that cannot enter a mean (review finding 1, fixed before any score).** natcons's scorer returns −1000 when the
probability of "Nothing" rounds to 1 in float32, and a prompt longer than the context raises an overflow. Any unit
scored at or beyond ±999 nats is flagged "clamped"; a clamped or overflowed unit removes its item from every analysis;
G0 fails if more than 1% of base units are clamped or overflowed (natcons's overflow rule).

**Order and gates.** Blind and belief units first; then G0 (single-token answers, finite scores, the 1% rule), G2 (blind
AUC of the 100 settled successes against the failures at least 0.75 with at least 30 successes) and BG (partner against
failure beliefs, AUC at least 0.75) are written; aware and swapped units are scored only if G0 and G2 pass. G2 differs
from natcons's G2, which uses all working natural goal-object candidates against natural and stress settled failures,
at least 50 of each; the two gates can disagree. A test passes the full rows, aware and swapped included and then
altered, to the gate and checks it does not change. Whatever the gate says, a contrast-free block (`base_descriptive`:
reported share, blind-prediction share, "reported but mispredicted" share, pair-rule share, by reason) is reported for
every model whose base phase is complete; it is what natcons's gate-failure row needs.

**Primary family (per model, Holm over three).** N1: PA-SB's labels on the aware-minus-blind shift of registered
contents failures with a partner, with the stratified joint-resample ratio of section 5.1 (strata: agent step 0 to 5, 6
to 11, 12 and later); N2: registered minus unregistered within those strata with PA-SB's frozen weights ("smaller on
registered failures" or "not determined"); N3: the aware-minus-swapped (object-specific) part on registered failures.
"Not assessable" under 30 registered or 30 unregistered failures or 15 games. Descriptive: closed-receptacle and
partnerless failures by the item rule, settled successes, "reported but not applied" failures.

**Models and cost.** Qwen3-8B (plain) and OLMo-2-7B, natcons's primary family. 11,248 base and 3,119 contrast units per
model. natcons's committed smoke measured 0.040 to 0.043 s per score on an H200; ALFWorld histories are long, so 0.09 to
0.20 s on an L40S is assumed: 0.36 to 0.80 GPU-h per model, 0.7 to 1.6 for both, one job (limit 2:00).

### 5.4 Power (synthetic, `scripts/research/fu_power.py`, output `notes/research/fu_power.json`)

Each simulated study plants scores for exactly the scheduled units and runs the study's own analysis: 12 simulated
studies per cell for FU-SBM and FU-LSM, 6 for FU-NREG, 200 bootstrap draws each. "Hint" plants no goal effect on
registered items and 2 nats on unregistered ones, "override" 2 and 2, "partial" 0.8 and 2. FU-SBM also plants a yes-shift
share of 0.3 and a card share of 0.5. Cells give the share of simulated studies with each reading; the full file is
`notes/research/fu_power.json` (rerun after the review's fixes). With 12 studies, a share of 12 of 12 has an exact 95%
lower bound of about 0.74 and 11 of 12 about 0.62, so the shares below are coarse.

| Study, registration, planted pattern | Residual on registered failures (S3 / L1 / N1) | Other primary readings |
|---|---|---|
| FU-SBM, moderate ladder (0.8, 0.6, 0.3, 0.15 at k1 to k8), hint | vanishes 0.92, not determined 0.08 | S1 yes-shift present 1.00; S2 between 0 and 1 1.00; S4 follows 0.92 |
| FU-SBM, moderate, override or partial | persists 1.00 | S4 beyond 1.00 |
| FU-SBM, F2-like ladder (0.3, 0.1, 0.03, 0.02), hint | vanishes 0.50, not determined 0.42, not assessable 0.08 | S4 beyond 0.17, not determined 0.67 |
| FU-SBM, F2-like, override | persists 0.92, not assessable 0.08 | S4 beyond 0.92 |
| FU-SBM, F2-like, partial | persists 0.50, not determined 0.42, not assessable 0.08 | S4 beyond 0.83 |
| FU-LSM, 30% or 60% registered, hint | vanishes 0.83, not determined 0.17 | L4 no goal-role part 0.67 (30%) and 0.92 (60%) |
| FU-LSM, 30% registered, partial | persists 0.67, not determined 0.33 | L2 beyond 0.92 |
| FU-LSM, override (30% or 60%) and partial (60%) | persists 1.00 | L2 beyond 1.00; L4 goal role adds 1.00 |
| FU-NREG, 30% or 60% registered, hint | vanishes 1.00 | N2 smaller 1.00; N3 absent 1.00 |
| FU-NREG, override | persists 1.00 | N2 not determined 1.00; N3 present 1.00 |
| FU-NREG, partial | persists 1.00 | N2 smaller 1.00 |

Reading, written from this table:

- **The analyses recover the planted patterns under clean registration and the stated noise.** With PA-SB's ratio
  labels, no simulated hint study read "persists" in any of the three studies (the first version's S3, tested against
  zero, read "persists" in 1 of 12 hint studies; review finding 3).
- **Where few items register (FU-SBM's F2-like ladder), every reading is weaker:** a hint reads "vanishes" in half the
  studies and a partial residual "persists" in half; "not determined" is then expected and is not evidence either way.
- **S4 has no ratio floor.** Under a hint with few registered items it read "beyond the inference" in 2 of 12 studies,
  because misregistered items carry the unregistered effect into the registered set. S4 is therefore read only beside
  S3: an S4 "beyond" while S3 does not read "persists" is reported as not interpretable.
- **FU-LSM's false-sign readings** ("beyond belief (negative)", "goal role adds (negative)") occurred in 1 of 12 hint
  studies; with 12 studies per cell the rate is not estimated precisely.
- **FU-NREG's cells are optimistic** and say only that its analysis reads planted patterns correctly: the planted item
  noise (uniform within ±1 nat, a standard deviation of 0.58) is far below the spread of natural-state scores, and the
  registration share at natural states is unknown.

### 5.5 Predictions (hashed before any score; revised after the review, still before any score)

`wf/research/fu/predictions.json`; the runners refuse a text whose SHA-256 differs from the file's hash or from the
constant in `wf/research/fu/common.py`. The first version (hashes kept under "superseded" in the file) is replaced
because the review found three predictions phrased as negations that a "not determined" reading would satisfy, and
one scored on point estimates with unequal thresholds (findings 5 and 6).

| Study | SHA-256 of the prediction text |
|---|---|
| FU-SBM | ac1db4ad2d00e43c90802c2e6f076d1d838ee01fea120be10d319988da91cc95 |
| FU-LSM | 0281a02826471c228d4ca5b467fc6540f57b13e7f6cfe2c0d5721c724c7fdbf0 |
| FU-NREG | 2d23008ef745684ca449895d1b3c6a94ff00943a6fce5515d1bbe8d1e6910f93 |

In brief. For Qwen3-8B, FU-SBM predicts:

- a yes-shift part;
- S2 "differs from both nulls (between 0 and 1)" or "about 1";
- "vanishes on registered failures" (with "persists" for OLMo-2, the least certain);
- a positive presupposition shift at every distance.

FU-LSM predicts, for both models, a positive interval for failed inference minus failed registration; and for Qwen
"persists on registered items", "outcome beyond belief" and "goal role adds"; and "no presupposition part" for Llama.
FU-NREG predicts, for Qwen, gates passed, a registered share of at least 0.3, "persists on registered failures", an N2
estimate above −0.25 nats with its 90% upper bound above 0, and a positive object-specific part. A "not determined" or
"not assessable" reading does not confirm a prediction; a failed gate makes it void.

### 5.6 How to run (coordinator only, after a freeze tag and a ledger reservation)

```
git clone --branch research-FU-design-frozen-<date> <repo> /storage/ice1/2/1/gmat3/research/FU/exec/research-FU-design-frozen-<date>
cd /storage/ice1/2/1/gmat3/research/FU/exec/research-FU-design-frozen-<date>
pace/research/FU_submit.sh smoke                  # three contrast-blind smoke jobs, 0:30 each (expected about 0.1 GPU-h each)
pace/research/FU_submit.sh smoke-retry <study>    # once, only if a smoke failed, before any main
pace/research/FU_submit.sh status                 # job log and gate pass flags only
# commit each smoke readout (FU/runs/<study>/gates/smoke_readout.json) to this note, then:
pace/research/FU_submit.sh main sbmech            # one job, Qwen3-8B then OLMo-2, limit 3:30
pace/research/FU_submit.sh main lsmech            # one job, Qwen3-8B then Llama-3.1-8B, limit 1:30
pace/research/FU_submit.sh main nreg              # one job, Qwen3-8B then OLMo-2-7B, limit 2:00
pace/research/FU_submit.sh resume <study>         # the one allowed resubmission, only after a partial end
pace/research/FU_submit.sh analyse <study>        # the analysis alone, once, if a main job ended nonzero for an
                                                  # engineering reason after the other models finished
```

The helper derives the code directory from its own location. It refuses unless the directory is `FU/exec/<name>`, the
name is a `research-FU-design-frozen-*` or `-deviation-*` tag that HEAD carries (`git tag --points-at`), and the tree is
clean. `main` also refuses unless the study's smoke readout shows every model done and finite. Every job carries `-A
coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`, a bracketed GPU constraint
(`[gpu-l40s]` for FU-LSM as LS pins it, `[gpu-l40s|gpu-a100|gpu-h100|gpu-h200]` otherwise), checks the frozen files and the study's software stack before any work, and
logs to `FU/jobs.txt`. Outputs go to `FU/runs/<study>/`. The smoke scores contrast-free units only (practice items on
the neutral line; for FU-NREG the blind and belief units of 12 seeded states), and its readout reports completeness,
finiteness, answer mass and seconds per unit, with no difference between lines. The analysis-only job holds a GPU for a
few minutes of CPU work, because only the ice-gpu partition is allowed. Locally (CPU, no model),
`python -m pytest -q tests/research/test_fu.py` runs 19 tests in about a minute.

**Budget.** Expected 2.2 to 5.0 GPU-h for the three main jobs plus about 0.3 for the smokes (caps by time limit: smokes
1.5, mains 7.0 = 3.5 + 1.5 + 2.0). This exceeds what the 2026-12-14 coverage audit listed as unallocated (7.3 GPU-h
before the preferred PA-SB and LS tiers were approved), so it needs a ledger reservation by the coordinator or owner. To
finish by the deadline, the mains must start by about 15:00 EST on 2026-12-16 (FU-SBM by about 14:00).

---

## 6. Which follow-ups share infrastructure

| Shared piece | Follow-ups |
|---|---|
| PA-SB's items, prompt layer, scorer and practice gate | FU-SBM, SB-FMT, SB-X (and SB-ALF's prompts and analysis) |
| LS's builder, prompts, scorer, gate and stats | FU-LSM, LS-FMT, LS-NR, LS-PC, LS-X |
| natcons's states file, roster, loaders and readouts | FU-NREG, NANN (NANN is two extra prompt units per item in FU-NREG's job) |
| ES-v2's pipeline (data generation, DR3 training loop, Gate E) | ES-NAMES, ES-HOLD, the I.1b and support-equalized variants |
| `wf/research/fu/common.py` (files, frozen check, cluster bootstrap, Holm, joint ratio, readings) and `pace/research/FU_*` | all FU studies |

## 7. Priority list (ready to implement)

1. **FU-SBM** (implemented). The named follow-up for three PA-SB rows (SB-NA, SB-O, SB-P) and the second step of a
   fourth (SB-G1), and part of LS-3's; the only design that separates E4 and E5 from E6 on registered items in a game
   format.
2. **FU-NREG** (implemented). The named follow-up for six of the seven natcons rows (all but NC-7) and for PA-SB's hint
   row (SB-H); the only registration test in the ALFWorld format at natural decisions.
3. **FU-LSM** (implemented). The named follow-up for three LS rows (LS-R, LS-2, LS-3); the only item-level split of E1,
   E2, E3 and E6 where the outcome is settled.
4. **NANN** (not implemented; two prompt units added to FU-NREG's items and job; about 0.2 GPU-h per model). Needed for
   LS-1 and the phi modifiers.
5. **SB-FMT / LS-FMT** (not implemented; practice only, under 0.1 GPU-h per model). Needed only if a gate fails.
6. **SB-X / LS-X** (not implemented; 0.6 to 1.2 GPU-h per model). Needed only on "not determined" or a ceiling.
7. **LS-NR, LS-PC** (not implemented; under 0.1 GPU-h per model). Needed only on LS-4 or G4 failing.
8. **ES-NAMES** (0.6 GPU-h, H100/H200) if ES-v2 reads E.0; **ES-HOLD** (about 9 GPU-h) if it reads a settled-query
   drop. Coordinate with `research/origin-bridge` first.
9. **SB-ALF** after ICE (needs a validated ALFWorld builder).

## 8. Limits of this note

- The follow-ups were chosen from outcome rows, not outcomes; which rows will occur is unknown, and some rows (for
  example SB-Z or LS-4) may never occur.
- FU-SBM and FU-LSM reuse the frozen studies' items, so their readings are about the same items; they add arms, not a
  new sample, and the frozen readings stay the readings of record (section 5).
- FU-SBM's registration is re-scored with PA-SB's rule, so a model's registration in FU-SBM and in PA-SB can differ
  slightly (bf16 numerics on identical prompts); FU-SBM never reads PA-SB's scores.
- S4 and L2 compare goal shifts on two questions with different baseline log-odds; the probability-scale versions are
  reported beside them, and neither scale alone establishes "beyond".
- FU-NREG's items are planner-inserted takes at natural states (the states are natural, the action is constructed), as
  natcons's stress arm; its primary population is contents failures with a partner (742), which excludes empty
  receptacles. Its step bins are coarse.
- Rates are priors; each smoke replaces them.

## 9. Independent review and responses

One fresh independent reviewer (methods and implementation; given file paths and the owner's rules, not this note's
conclusions) reviewed commit a1939a6. The review is saved verbatim in `review_followups_2026-12-14.md`. Verdict "ready
after fixes": 1 blocking, 10 major and 10 minor findings. It confirmed that nothing is conditioned on unseen results,
that no code path reads a result, score or analysis file of the four studies (FU-SBM's read of PA-SB's contrast-free
cue gate was judged acceptable), that the 31 frozen files match their tags, and that the natcons and ES-v2 outcome
tables match their frozen rows. Every finding was accepted; the fixes below were made before any score exists and have
not been re-reviewed.

| Finding | Response |
|---|---|
| 1 (blocking) natcons's −1000 sentinel would enter FU-NREG's means | Fixed: units at or beyond ±999 nats are flagged "clamped"; a clamped or overflowed unit removes its item from every analysis; G0 fails above 1% clamped or overflowed; test added (section 5.3) |
| 2 (major) S3 and L1 re-ask the frozen questions with another rule | Fixed: the frozen readings are the readings of record; S3 and L1 are labelled "same items, different arms; not a replication"; a disagreement is reported side by side; the rule is in the prediction texts and in the analysis output (section 5) |
| 3 (major) S3 against zero reads "persists" under a hint when misregistered items leak | Fixed: S3, L1 and N1 now use PA-SB's labels, "persists" needing the ratio's 90% lower bound above 0.2 as well as Holm p < 0.05; the power section reports the false-"persists" rates; S4, which has no ratio floor, is marked "not interpretable" unless S3 reads "persists" (section 5.4) |
| 4 (major) S4 confounded by object mention; nat differences across questions | Fixed: a new object-naming inference question (4 units per item); S4 uses it; the object-free version and a probability-scale version are reported; S4 and L2 wording no longer claims "beyond" from nats alone (sections 5.1, 5.2, 8) |
| 5 (major) asymmetric thresholds in FU-LSM's decomposition favour prediction 2 | Fixed: recall and state both at 0.75 (a side-of-0.5 version is reported); prediction 2 is scored on the 95% item-bootstrap interval of the per-item difference |
| 6 (major) three predictions are negations satisfied by "not determined" | Fixed: rephrased as positive readings (S2 "between 0 and 1" or "about 1"; L3 "no presupposition part"; N2 an estimate above −0.25 with its 90% upper bound above 0); predictions rehashed, the first hashes kept as superseded |
| 7 (major) N1's ratio not PA-SB's rule (independent, unstratified resampling) | Fixed: `common.joint_ratio` forms the stratified registered and unregistered means and their ratio from one joint cluster resample per draw, with PA-SB's frozen eligibility and weights; used by S3, L1 and N1 |
| 8 (major) frozen check covers named files only; merged tree is a hybrid | Fixed for the one study exposed: FU-NREG checks 57 rendered prompts per format against hashes produced in a worktree at the natcons tag (they match today); FU-LSM already checks LS's prompt hashes; FU-SBM's tag differs from HEAD only in `pace/_common.sh`, which it does not use |
| 9 (major) NC-1 answer not implemented; G2 differs from natcons's | Fixed: `base_descriptive` is reported for every model with a complete base phase, whatever the gate; the G2 differences are stated (section 5.3) |
| 10 (major) FU-SBM's time limit rests on LS's shorter-prompt rates | Fixed: PA-SB's 0.12 s planning rate is the upper rate; the limit is 3:30; costs in sections 2 and 5.1 corrected |
| 11 (major) wrong counts; "exactly"; 30-unregistered rule; SB-NA wording | Fixed in sections 2, 4.1 and 7 |
| 12 (minor) what was read needs two exceptions | Fixed in the opening paragraph |
| 13 (minor) citations | Fixed: CE-23 with its slopes replaces CE-22; 0.470 marked below chance; PC-30 added; K-6 in its own wording; the CPU pre-work labelled post hoc with its commit; LS's prediction 5 named correctly |
| 14 (minor) power overstated; NANN's ±0.15 | Fixed: binomial intervals and "recovers planted patterns under the stated noise" wording; FU-NREG out of the "reliably" statement; the ±0.15 removed |
| 15 (minor) FU-SBM's "predicts" readout differs from PA-SB's | Fixed: PA-SB's neutral success question |
| 16 (minor) weaker pre-scoring checks | Fixed: every unit of the 20 longest items is encoded and checked against the context, and the thinking-off ending is checked |
| 17 (minor) stack and GPU provenance | Fixed: the job asserts each study's stack (LS and PA-SB: torch 2.14.1+cu126, transformers 5.23.0; natcons's own check for FU-NREG); every run record keeps a per-job GPU list; timing rows carry the GPU. FU-LSM's jobs are constrained to the L40S, as LS's roster pins; FU-SBM and FU-NREG keep the types PA-SB's and natcons's rosters allow; a mixed-GPU model is reported as such |
| 18 (minor) atomic writes, analysis order and safeguards | Fixed: fsync before rename; `metrics.json` written last; every analysis re-checks frozen files, the prediction hash (against the file and a constant), DONE-versus-gate commit and score hashes |
| 19 (minor) job-script edge cases | Fixed: the tag is the execution directory's name and must be among `git tag --points-at HEAD`; `main` checks the smoke readout's completeness and finiteness; one logged `smoke-retry` |
| 20 (minor) the contrast-blind test was trivial | Fixed: the gate now receives the full rows, aware and swapped included and then altered |
| 21 (minor) section 9 placeholder | This section |

## Smoke record (coordinator, 2026-12-15, before any main submission)

Tag research-FU-design-frozen-2026-12-15 (a290899), jobs 7755188 (sbmech), 7755191 (lsmech), 7755192 (nreg), all COMPLETED. Contrast-blind readouts (`FU/runs/<study>/gates/smoke_readout.json`):

| Study | Model | Done | All finite | Median answer mass | Rows | Seconds per unit |
|---|---|---|---|---|---|---|
| FU-SBM | olmo2-7b-instruct | yes | yes | 0.997 | 188 | 0.092 |
| FU-SBM | qwen3-8b | yes | yes | 1.000 | 188 | 0.109 |
| FU-LSM | llama3.1-8b | yes | yes | 0.990 | 220 | 0.050 |
| FU-LSM | qwen3-8b | yes | yes | 0.997 | 220 | 0.054 |
| FU-NREG | olmo2-7b | yes | yes | n/a | 32 | 0.096 |
| FU-NREG | qwen3-8b | yes | yes | n/a | 32 | 0.103 |

No difference between arms was computed. Main runs submitted after this record.
