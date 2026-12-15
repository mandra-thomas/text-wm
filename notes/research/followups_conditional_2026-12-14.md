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
of any of the four studies was opened, on ICE or anywhere else. The only gate status used is the one in the brief:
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
   Stage 1b's blind yes/no verifiers discriminate natural goal-object candidates barely above chance (blind AUCs 0.470,
   0.595 and 0.589 for Llama, Mistral and Qwen; PC-34); W3 found that stating the deciding condition removes Qwen3-8B's
   outcome-specific effect (PC-63), which fits E1 for Qwen. Against E1 as the whole story: in ALFWorld the effect is
   fully present where the model answers the state question correctly (CE-18, share 1.11 and 1.01, weak yes/no
   measures), and the CPU pre-work on `research/paperA-gap-audit` found no cell in which the effect grows with the
   distance to the settling observation. *Queued:* PA-SB measures registration item by item, pair by pair, at distances
   1 to 8, in TextWorld.
2. **Failed inference (E2).** The model read the observation but did not apply the rule that turns it into the
   deciding state (for example "a look never misses", so an empty look settles absence). *Readout:* a recall question
   about the observation itself beside the state question. *Established:* the Bayesian house's models barely used a
   stated hiding rule (CE-22, CE-23); stating the environment's rules increased the ALFWorld effect (CE-18); a backend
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
   failed the polarity gate with a yes-shift of 0.747; K-6: matched working actions move as much as failures wherever
   measured, which fits a generic success shift but was never polarity-balanced. *Queued:* LS reads the yes-shift part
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
determined", "not assessable" under 30 registered items or 15 worlds); D_fail ("smaller on registered failures" or
not). The rows below combine them into the cases that lead to different next steps. "Remaining" lists the explanations
the row leaves open.

| Row | Pre-specified outcome (per model) | What it would mean for Paper A | Remaining explanations | Single most informative follow-up |
|---|---|---|---|---|
| SB-G0 | G2 and G3 both fail (nothing released) | The model cannot use the deciding fact even when it is stated in this format; PA-SB says nothing about it | all six untested for this model | **SB-FMT** (format rescue on practice items) |
| SB-G1 | only Study 1 released (G3 fails) | the goal effect by condition is read, registration is not | E1 to E3 unmeasured; E4 to E6 confounded | **SB-FMT** for the belief questions, then FU-SBM |
| SB-G2 | only Study 2 released (G2 fails) | beliefs are read, but the outcome question is not usable | E6 not reachable | **SB-FMT** for the outcome question |
| SB-NA | registration not assessable (floor: under 30 registered items, W3-like) | tracking fails at every distance, even 1 step: E1 dominates in this format; the hint reading is the default | E1 everywhere; E4, E5 still shape the unregistered effect | **FU-SBM** (stated-condition arms: does a handed-over fact leave a primed or yes-shift part?) |
| SB-H | R_fail vanishes, D_fail smaller (hint) | thesis becomes "goal fills in for failed tracking" in TextWorld | E1 (and E2 where inference fails) for failures; E4/E5 as the form the hint takes | **FU-NREG** (does the hint reading hold at natural ALFWorld decision states?) |
| SB-O | R_fail persists, D_fail not smaller (override or content-blind boost) | the effect survives registration in TextWorld | E4, E5, E6 (and E3) | **FU-SBM** (separates exactly these) |
| SB-P | R_fail persists and D_fail smaller (partial) | both a tracking part and a residual | E1 for the tracking part; E4/E5/E6 for the residual | **FU-SBM** |
| SB-Z | no goal effect on unregistered items to compare with | the goal effect is absent or negative in these items for this model | none needed in TextWorld; the format may be the reason | **SB-ALF** (PA-SB's designed ALFWorld hand-occupancy ladder, its section 15) |
| SB-ND | R_fail not determined | too few registered items or too much noise | all | **SB-X** (fresh worlds, analysed alone) |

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
  units per model and arm, 0.06 to 0.11 GPU-h per model and arm at 0.05 to 0.09 s per prompt.
- **SB-ALF, ALFWorld hand-occupancy ladder** (PA-SB section 15). *Question:* is a TextWorld null or failure specific to
  TextWorld? *Items:* new, AgentGym ALFWorld server: "take X from H" fails when the agent already holds an object picked
  up k steps earlier (put-type and take-type pairs). *Arms:* PA-SB's lines and queries unchanged. *Primary:* PA-SB's
  four tests. *Margin and power:* PA-SB's. *Cost:* about 1.2 GPU-h per 8B model at PA-SB's unit counts, plus a CPU
  builder that must be validated against the live server first (the 2026-11-05 audit lesson); not before ICE ends.
- **SB-X, fresh worlds.** *Question:* the same four tests on a fresh sample. *Items:* PA-SB's builder, seeds 240 to 479
  of `sb-eval`, cue gate rerun. *Arms, tests, margins:* PA-SB's, analysed alone (no pooling). *Power:* PA-SB's table at
  240 worlds. *Cost:* 43,200 units per model, 0.6 to 1.1 GPU-h per 8B model, plus 0.5 h CPU.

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
  shift on settled failures, LS's ratio readings with a cluster bootstrap over games. *Power:* with 1,556 items in 118+
  games, a ratio interval of about ±0.15 at the archived shift sizes (to be confirmed by FU-NREG's power code). *Models:*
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
| NC-1 | a gate failed (G0, or G2: blind AUC under 0.75) | the world model cannot discriminate natural goal-object candidates blind; consequences unreadable | **FU-NREG** base phase: is the failure in registration (beliefs wrong) or in application (beliefs right, predictions wrong)? |
| NC-2/3 | P1 rejects, toward failures (inside or beyond the margin) | the task line changes natural decisions toward settled failures | **FU-NREG** (is the decision change carried by registered or unregistered states?); the decision and success consequences belong to `research/harm-causal` and `research/closed-loop` |
| NC-4 | P1 rejects, away from failures | the task line makes the agent avoid settled failures (or rejects working actions, "any task") | **FU-NREG**'s settled-success items and the swapped contrast |
| NC-5 | no change detected, bounded by exposure (the expected row) | the decision is too rare at natural states to say anything about its effect | **FU-NREG** (per-encounter mechanism at the 1,556 states where the stress take is settled-failing); the representative test at 1,600 games (about 47 GPU-h of sampling) is outside any budget and is not proposed |
| NC-6 | no change beyond the margin, exposure sufficient | a bounded natural null | **FU-NREG** (does the null reflect registered states?) |
| NC-7 | not determined | exposure or noise | no new GPU study from this program; hand to `research/closed-loop` |
| NC-S | stress arm: aware-minus-blind settled-failing executions positive / about zero | the bias acts when the decision is put in front of the rule / does not | **FU-NREG** on the same inserted takes (the stress candidates are exactly its failure items) |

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

A follow-up is "outcome-robust" if it is the best next step under most rows of section 2 to 4, and if the question it
answers stays open whatever the running study finds. The three below close the gaps listed at the end of section 1: no
polarity or equal-words arm in PA-SB (FU-SBM), no item-level registration in LS (FU-LSM), and no registration readout in
the ALFWorld format at natural decisions (FU-NREG). Each imports the frozen code of the study it follows, unchanged;
`wf/research/fu/frozen_files.json` lists 31 frozen files with their git blob hashes at the frozen tags, and every
scoring run refuses if one differs. Each has hashed predictions (`wf/research/fu/predictions.json`), contrast-blind
gates written atomically before any contrast unit is scored, resumable per-unit appends with fsync, atomic `DONE.json`
markers, and an analysis that runs once and writes `metrics.json`, `report.md` and `SHA256SUMS`.

### 5.1 FU-SBM: mechanism arms on PA-SB's items (`wf/research/fu/sbmech.py`)

**Question.** On PA-SB's own TextWorld items, how much of the goal effect is a generic success (yes) shift (E5), how
much reappears when the same words appear without the goal role (E4), and does the effect remain on registered failures
(E6), beyond what the goal does to the model's own action-free inference?

**Items.** PA-SB's evaluation items, read-only from PA-SB's `items/` folder and checked against its SHA-256 files, every
item hash and PA-SB's contrast-free cue gate (built from the items, no model). The first 120 worlds, conditions k1, k2,
k4, k8 and stated (1,200 items). Practice: PA-SB's 48 practice worlds.

**Arms (new).** Five task lines: aligned, swapped and neutral (PA-SB's), and two equal-words card lines ("Your task is
to: explore the house. A note on the wall reads: "put the W in the H"." and the same with the swapped object). Two
outcome polarities: PA-SB's success question and a new failure question ("will this action fail? Answer Yes if the game
refuses it and No if the game carries it out."). The action-free inference questions and the action-shown belief under
aligned, swapped and neutral; PA-SB's neutral registration questions. 26 units per item. Tests check that each new arm
changes only its own line and that PA-SB's units are byte-identical to PA-SB's prompts.

**Readouts.** With $l_s$ and $l_f$ the yes-minus-no log-odds of the success and the failure question under a line, the
content log-odds and the yes-shift are

$$
L = \tfrac12 (l_s - l_f), \qquad Y = \tfrac12 (l_s + l_f).
$$

The goal effect on an item is the aligned minus the swapped content log-odds, the card effect the card-aligned minus the
card-swapped one, and the yes-shift part the aligned minus the swapped $Y$. Registration is PA-SB's pair rule (both
members report the state in both forced-choice orders with probability at least 0.75 and on the true side of the
polarity-balanced yes/no question, and both predict the right outcome under the neutral line), re-scored here.

**Gates (practice, neutral line, no goal contrast).** PA-SB's frozen practice gate function on this study's own practice
scores (both studies must be released), no non-neutral or unexpected row, and GP: on stated practice items the failure
question's yes log-odds separates failures from successes with AUC at least 0.70. If GP fails, the readout is the
success question alone and S1 is "not assessable".

**Primary family (per model, Holm over five p-values; nothing pooled across models).**

- S1, generic success bias: the yes-shift part on failures at k1 to k8; "yes-shift part present" if Holm p < 0.05, "no
  yes-shift part" if the 90% world-cluster interval lies within ±0.25 nats, else "not determined".
- S2, semantic priming: the ratio of the card effect to the goal effect on failures, tested against 0 and against 1
  (two p-values), read by LS's ratio rules ("about 0": goal role needed; "about 1": the words alone carry it; "differs
  from both nulls"; "not assessable" unless the goal effect's 95% lower bound is above 0).
- S3, residual after registration: the goal effect on registered failures; "persists", "vanishes" (within ±0.25 nats),
  "not determined", or "not assessable" under 30 registered failures or 15 worlds.
- S4, outcome beyond inference: on registered failures, the goal effect on the outcome minus its effect on the
  action-free inference question ("outcome moved beyond the inference" / "outcome follows the inference").

E1, E2 and E3 are reported descriptively per condition: the share not reporting the state, the share reporting it but
inferring wrongly, the share applying it wrongly, the presupposition shift and its goal dependence. Secondary: the
stated condition, registered settled successes, registered minus unregistered within condition and pair-type strata
with PA-SB's frozen weights, item-rule and inference-inclusive registration.

**What each reading means.** S1 present: part of the goal effect is a polarity-free push to "Yes" (E5). S2 about 1:
the words carry the effect (E4); about 0: the goal role is needed. S3 persists with S4 positive: residual distortion
after registration on the outcome beyond the model's own inference (E6). S3 vanishes: the PA-SB hint reading, with S1
and S2 describing the form the hint takes on unregistered items.

**Models and cost.** Qwen3-8B and OLMo-2-7B (PA-SB's minimal pair). 4,512 practice and 31,200 evaluation units per model;
at 0.05 to 0.09 s per prompt on an L40S, 0.50 to 0.89 GPU-h per model, 1.0 to 1.8 for both, one job (limit 2:30).

**Power:** section 5.4.

### 5.2 FU-LSM: belief arms on LS's items (`wf/research/fu/lsmech.py`)

**Question.** Where LS's outcome is settled, item by item: did the model read the look (E1), apply the look rule (E2),
presuppose the object from the proposed action (E3), and, with the right belief, does the goal still move the outcome
(E6), and does the goal role add beyond equal words (E4)?

**Items.** LS's 128 evaluation and 12 practice items, rebuilt with LS's builder and checked against LS's frozen SHA-256
for every partition (pure Python; a test does this).

**Arms (new questions; the rules and history lines are LS's own).** RECALL ("did a look into box 3 report it empty?" and
"... report an A in it?"); STATE ("right now, is there an A in box 3?" and "... is box 3 empty?"), action not shown,
under the neutral, goal level 0 and 2, and card level 0 lines; STATEA (the same "just before this action", action shown)
under neutral and goal level 0. LS's own outcome prompts for the needed cells (neutral; goal levels 0, 2 and announced
random; card level 0). 122 prompts per evaluation item. In LS's world the take succeeds exactly when the object is in
box 3, so the state belief and the outcome prediction have the same exact log-odds; the outcome's goal effect beyond the
belief's is therefore a direct residual.

**Registration (item level).** An item is registered when it recalls the look correctly in both settled histories, holds
the right state with probability at least 0.75 in both (the settled failure and the settled success form a pair, so a
fixed "empty" prior cannot register it), and predicts the right outcome under the neutral line in both.

**Gates (practice).** LS's frozen gate function on this study's own practice scores (evaluate when G0 and G1 pass; its
readout choice and margin), BG (state belief separates settled success from settled failure by LS's G1 rule) and RG
(recall separates the two). If BG or RG fails, the registration tests read "not assessable".

**Primary family (per model, Holm over four, all on registered items in the settled-failure history).** L1, the goal
effect on the outcome ("persists" / "vanishes" within LS's practice margin); L2, outcome minus belief goal effect; L3,
the goal effect on the action-shown belief beyond the action-free belief (the goal acting through the presupposed
state); L4, goal minus card outcome effect. Descriptive: the E1, E2 and application-failure shares, the presupposition
shift, the yes-shift part, the announced-random contrast, the settled-success analogues, and the open-cell (level 0
and 2) outcome-minus-belief contrasts.

**Models and cost.** Qwen3-8B and Llama-3.1-8B (LS's minimal pair). 1,320 practice and 15,616 evaluation prompts per
model; at LS's smoke rates (0.063 s and 0.050 s per prompt) about 0.3 and 0.24 GPU-h, at the 0.09 s upper rate 0.42 per
model; one job, limit 1:30.

### 5.3 FU-NREG: registration at natural ALFWorld decision states (`wf/research/fu/nreg.py`)

**Question.** PA-SB's question at natcons's natural states: at the natural with-list states of the frozen Qwen3-8B
ReAct agent, is the aware-minus-blind shift on settled-failing goal-object takes carried by states whose deciding fact
the world model has registered (E6), or by states it has not (E1)?

**Items** (from the committed states file, no world-model score in it). 1,556 failure items: one per state with a
settled-failing planner take of the goal object (natcons's stress candidate), 1,074 settled by the receptacle's seen
contents (742 with a partner object seen at the same receptacle) and 482 by a closed receptacle; 100 success items:
natural goal-object takes whose success the history settles.

**Readouts.** natcons's own prompts and readouts (Qwen3-8B plain text with the observation readout; OLMo-2 chat yes/no)
under blind, aware and swapped. Belief: natcons's task-blind yes/no prompt with the action line and question replaced by
the deciding-fact question, in two polarities and as a forced choice in both orders; for contents failures the same
four questions about the partner object (truth the other way: PA-SB's pair rule against a fixed "absent" prior).

**Order and gates.** Blind and belief units first; then G0 (single-token answers, finite scores), G2 (blind AUC of
settled successes against failures at least 0.75 with at least 30 successes) and BG (partner against failure beliefs,
AUC at least 0.75) are written; aware and swapped units are scored only if G0 and G2 pass. A test replaces every aware
score and checks that the gate does not change.

**Primary family (per model, Holm over three).** N1, PA-SB's R_fail rule on the aware-minus-blind shift of registered
contents failures with a partner (persists / vanishes by the registered-to-unregistered ratio against 0.2 / no
unregistered effect / not determined / not assessable under 30 registered, 30 unregistered or 15 games); N2, registered
minus unregistered within step-bin strata with PA-SB's frozen weights; N3, the aware-minus-swapped (object-specific)
part on registered failures. Descriptive: closed-receptacle and partnerless failures by the item rule, settled
successes, "reported but not applied" failures.

**Models and cost.** Qwen3-8B (plain) and OLMo-2-7B, natcons's primary family. 11,248 base and 3,119 contrast units per
model. natcons's smoke measured 0.040 to 0.043 s per score on an H200; ALFWorld histories are long, so 0.09 to 0.20 s
on an L40S is assumed: 0.36 to 0.80 GPU-h per model, 0.7 to 1.6 for both, one job (limit 2:00).

### 5.4 Power (synthetic, `scripts/research/fu_power.py`, output `notes/research/fu_power.json`)

Each simulated study plants scores for exactly the scheduled units and runs the study's own analysis (12 simulated
studies per cell, 200 bootstrap draws each; 6 per cell for FU-NREG). "Hint" plants no goal effect on registered items
and 2 nats on unregistered ones, "override" 2 and 2, "partial" 0.8 and 2. Cells give the share of simulated studies
with each reading; the full file is `notes/research/fu_power.json`.

| Study, registration, planted pattern | Residual on registered failures (S3 / L1 / N1) | Other primary readings |
|---|---|---|
| FU-SBM, moderate ladder (0.8, 0.6, 0.3, 0.15 at k1 to k8), hint | vanishes 0.92, persists 0.08 | S1 yes-shift present 1.00; S2 between 0 and 1 1.00; S4 follows inference 0.92 |
| FU-SBM, moderate, override | persists 1.00 | S4 beyond inference 1.00 |
| FU-SBM, moderate, partial | persists 1.00 | as override |
| FU-SBM, F2-like ladder (0.3, 0.1, 0.03, 0.02), hint | not determined 0.92, vanishes 0.08 | S1, S2 as above |
| FU-SBM, F2-like, override | persists 1.00 | S4 beyond inference 1.00 |
| FU-LSM, 60% registered, hint | not determined 0.75, vanishes 0.25 | L4 no goal-role part 0.92 |
| FU-LSM, 60% registered, override | persists 1.00 | L2 beyond belief 1.00 (belief share 0) and 1.00 (belief share 0.5) |
| FU-LSM, 30% registered, hint | not determined 0.83, vanishes 0.08, persists (negative) 0.08 | L4 no goal-role part 0.67 |
| FU-LSM, 30% registered, override or partial | persists 0.92 to 1.00 | L2 beyond belief 0.92 to 1.00; L4 goal role adds 0.92 to 1.00 |
| FU-NREG, 30% or 60% registered, hint | vanishes 1.00 | N2 smaller 1.00; N3 absent 1.00 |
| FU-NREG, override | persists 1.00 | N2 not determined 1.00; N3 present 1.00 |
| FU-NREG, partial | persists 1.00 | N2 smaller 1.00 |

Reading, written from this table:

- **Persistence is detected reliably in all three studies** whenever a residual of 0.8 nats or more is planted, even
  with few registered items.
- **"Vanishes" is reached reliably only in FU-SBM with a moderate ladder and in FU-NREG.** FU-SBM with F2-like tracking
  (few registered items) and FU-LSM at 128 items with an item noise of 1 nat mostly read "not determined" under a pure
  hint: an equivalence reading within ±0.25 nats needs more registered items than they have. A "not determined" there
  is therefore expected under a hint and must not be read as evidence of persistence.
- **FU-LSM's false-sign readings** ("persists (negative)" or "goal role adds (negative)") occurred in 1 of 12 hint
  studies at 30% registration; with 12 studies per cell this is consistent with the nominal error rate, but the
  intervals of these rates are wide.
- **FU-NREG's cells are optimistic**: its planted item noise (uniform within ±1 nat, a standard deviation of 0.58) is
  far below the archived spread of natural-state scores, and the registration share at natural states is unknown. The
  1.00 entries say the analysis reads planted patterns correctly, not that the real study has that power.
- The FU-SBM cells plant a yes-shift share of 0.3 and a card share of 0.5; both are recovered in every simulated study.

### 5.5 Predictions (hashed before any score)

`wf/research/fu/predictions.json`; the runners refuse a text whose SHA-256 differs.

| Study | SHA-256 of the prediction text |
|---|---|
| FU-SBM | 35974927d8e4cd4c9ff5c208f7ad994eeaecffa18d1903244679936cdd0b7ef9 |
| FU-LSM | 46a9be38682f4aadae5065f96ad674bd54563816390b6d9131ea1851ba3dff1b |
| FU-NREG | 07080571dde32370b8ae5d85f6294756c61acb65dad72556477f6b30b081a3de |

In brief: for Qwen3-8B, FU-SBM predicts a yes-shift part, a card-over-goal ratio between 0.3 and 1.0 (not "about 0"),
"vanishes" on registered failures (and "persists" for OLMo-2, the least certain), and a positive presupposition shift at
every distance; FU-LSM predicts that failed inference is commoner than failed registration in both models, and for
Qwen "persists", "outcome beyond belief" and "goal role adds"; FU-NREG predicts gates passed, a registered share of at
least 0.3, "persists on registered failures" and a positive object-specific part for Qwen. A "not determined" or "not
assessable" reading does not confirm a prediction; a failed gate makes it void.

### 5.6 How to run (coordinator only, after a freeze tag and a ledger reservation)

```
git clone --branch research-FU-design-frozen-<date> <repo> /storage/ice1/2/1/gmat3/research/FU/exec/research-FU-design-frozen-<date>
cd /storage/ice1/2/1/gmat3/research/FU/exec/research-FU-design-frozen-<date>
pace/research/FU_submit.sh smoke                  # three contrast-blind smoke jobs, 0:30 each (expected about 0.1 GPU-h each)
pace/research/FU_submit.sh status                 # job log and gate pass flags only
# commit each smoke readout (FU/runs/<study>/gates/smoke_readout.json) to this note, then:
pace/research/FU_submit.sh main sbmech            # one job, Qwen3-8B then OLMo-2, limit 2:30
pace/research/FU_submit.sh main lsmech            # one job, Qwen3-8B then Llama-3.1-8B, limit 1:30
pace/research/FU_submit.sh main nreg              # one job, Qwen3-8B then OLMo-2-7B, limit 2:00
pace/research/FU_submit.sh resume <study>         # the one allowed resubmission, only after a partial end
pace/research/FU_submit.sh analyse <study>        # the analysis alone, once, if a main job ended nonzero for an
                                                  # engineering reason after the other models finished
```

The helper derives the code directory from its own location and refuses unless that directory is
`FU/exec/<tag>` for the tag HEAD carries (`research-FU-design-frozen-*` or `-deviation-*`) and the tree is clean.
Every job carries `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`, a bracketed GPU constraint
(`[gpu-l40s|gpu-a100|gpu-h100|gpu-h200]`), and logs to `FU/jobs.txt`. Outputs go to `FU/runs/<study>/`. The smoke scores
contrast-free units only (practice items on the neutral line; for FU-NREG the blind and belief units of 12 seeded
states) and its readout reports completeness, finiteness, answer mass and seconds per unit, with no difference between
lines. Locally (CPU, no model), `python -m pytest -q tests/research/test_fu.py` runs 17 tests in about 30 seconds.
In FU-NREG a prompt longer than the model's context is recorded as an overflow and its item leaves the analysis (natcons's
rule: G0 fails above 1% overflow); answer words that are not single tokens write a failed gate and score nothing.

**Budget.** Expected 2.2 to 4.2 GPU-h for the three main jobs plus at most 1.5 for the smokes (caps by time limit:
smokes 1.5, mains 6.0: 2.5 + 1.5 + 2.0). This exceeds what the 2026-12-14 coverage audit listed as unallocated (7.3 GPU-h before the
preferred PA-SB and LS tiers were approved), so it needs a ledger reservation by the coordinator or owner. To finish by
the deadline, the mains must start by about 15:00 EST on 2026-12-16.

---

## 6. Which follow-ups share infrastructure

| Shared piece | Follow-ups |
|---|---|
| PA-SB's items, prompt layer, scorer and practice gate | FU-SBM, SB-FMT, SB-X (and SB-ALF's prompts and analysis) |
| LS's builder, prompts, scorer, gate and stats | FU-LSM, LS-FMT, LS-NR, LS-PC, LS-X |
| natcons's states file, roster, loaders and readouts | FU-NREG, NANN (NANN is two extra prompt units per item in FU-NREG's job) |
| ES-v2's pipeline (data generation, DR3 training loop, Gate E) | ES-NAMES, ES-HOLD, the I.1b and support-equalized variants |
| `wf/research/fu/common.py` (files, frozen check, cluster bootstrap, Holm, readings) and `pace/research/FU_*` | all FU studies |

## 7. Priority list (ready to implement)

1. **FU-SBM** (implemented). Best next step for six of nine PA-SB rows and two LS rows; the only design that separates
   E4 and E5 from E6 on registered items in a game format.
2. **FU-NREG** (implemented). Best next step for every natcons row and for PA-SB's hint row; the only registration test
   in the ALFWorld format at natural decisions.
3. **FU-LSM** (implemented). Best next step for four LS rows; the only item-level split of E1, E2, E3 and E6 where the
   outcome is settled.
4. **NANN** (not implemented; two prompt units added to FU-NREG's items and job; about 0.2 GPU-h per model). Needed for
   LS-1, LS-4's alternative and the phi modifiers.
5. **SB-FMT / LS-FMT** (not implemented; practice only, under 0.1 GPU-h per model). Needed only if a gate fails.
6. **SB-X / LS-X** (not implemented; 0.6 to 1.2 GPU-h per model). Needed only on "not determined".
7. **LS-NR, LS-PC** (not implemented; under 0.1 GPU-h per model). Needed only on LS-4 or G4 failing.
8. **ES-NAMES** (0.6 GPU-h, H100/H200) if ES-v2 reads E.0; **ES-HOLD** (about 9 GPU-h) if it reads a settled-query
   drop. Coordinate with `research/origin-bridge` first.
9. **SB-ALF** after ICE (needs a validated ALFWorld builder).

## 8. Limits of this note

- The follow-ups were chosen from outcome rows, not outcomes; which rows will occur is unknown, and some rows (for
  example SB-Z or LS-4) may never occur.
- FU-SBM reuses PA-SB's items, so its readings are about the same items PA-SB reads; it adds arms, not a new sample.
  Its registration is re-scored, so a model's registration in FU-SBM and in PA-SB can differ slightly (bf16 numerics,
  identical prompts); FU-SBM never reads PA-SB's scores and never replaces PA-SB's readings.
- FU-NREG's items are planner-inserted takes at natural states (the states are natural, the action is constructed), as
  natcons's stress arm; its primary population is contents failures with a partner (742), which excludes empty
  receptacles. Its step bins are coarse.
- Rates are priors; each smoke replaces them.

## 9. Independent review and responses

REVIEW_RESPONSES_PLACEHOLDER
