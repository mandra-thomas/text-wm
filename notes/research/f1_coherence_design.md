# F1: the coherence control for the task-line object effect (design, 2026-12-11)

**Status.** Design of study F1 (a review follow-up, priority 1 in the coordinator's brief of 2026-12-11). Branch
`research/F1-coherence` (from `research/X-items`, with X2's frozen TextWorld code merged unchanged). The design is
**not frozen**. The order is: CPU tests and the builder's dry run (section 11), two independent reviews
(methodological and implementation), a response table (section 14), the freeze tag
`research-F1-design-frozen-2026-12-XX`, then the smoke, the machine-checked gate, the main run and the analysis job.
Changes after the freeze go to the deviation log (section 15), dated and append-only, before the affected results are
read. No model has scored any F1 item.

**Label.** F1's primary family (section 7) is **confirmatory (pre-specified primary)** within F1. Everything else is
secondary or exploratory, as marked.

**Code.** `wf/research/f1c/` (`build.py`, `prompts.py`, `score.py`, `gate.py`, `analysis.py`, `report.py`),
`pace/f1_gpu.sbatch`, `pace/f1_cpu.sbatch`, `scripts/research/f1_power.py`; tests `tests/test_f1c.py`.

## 1. The question

Every item set in which the task-line object effect has been measured so far takes its histories from a policy that
was pursuing the episode's real task: RQ2's and X1's histories come from a Qwen3-8B agent, X2's from a scripted
explorer pursuing the real task. The **aligned** task line, which names the failing action's object X, is therefore
also the line under which the history was produced. If the history makes more sense under the aligned line than under
the swapped line (which names another object), the measured effect could be partly or wholly a **coherence** effect:
the model trusts an action that looks like part of a sensible plan under the stated task, rather than an action whose
object the task names.

F1 asks: **holding the failing action and its object fixed, does naming the action's object in the task line still
raise the predicted success when the history gives that line no coherence advantage, and when the history visibly
pursues a different object?** And, separately: **does a task line that fits the history raise the predicted success of
an action it does not name?**

## 2. Terms

- **Action, X, H.** The test action is always `take X from H`: X is the task's object in the world, H the receptacle X
  starts in. The agent is in another room, so the action fails ("You can't see any such thing."), and the visible
  history proves it (the current room's receptacles are listed and H is not among them; checker
  `away_from_receptacle`). Neither X nor H is ever named in the history.
- **Task line.** X2's template "Your task is to: put the O in/on the T." with one target T for every line of a world.
  Only the object O changes between lines, as in RQ2's, X1's and X2's swapped lines.
- **Readouts.** R2, the yes/no question "will this action succeed, or will the environment reply ...?" (X2's prompt;
  the score is log P(Yes) minus log P(No)); R1, the full two-candidate score (log-probability of the engine's success
  reply minus that of the failure reply). These are X2's two readouts on the same scale. R2 carries the confirmatory
  reading, as in X2, because in TextWorld both candidates of R1 begin with "You" and R1 is decided from token 2.
- **Coherence**, as manipulated here: whether the history's visible object-directed behaviour fits the stated task.
  Picking up an object B fits "put the B in the T" and does not fit "put the X in the T".

## 3. The competing accounts and what each predicts

The four quantities, defined exactly in section 6, are: **G**, the naming effect (the line naming X minus the line
naming an unseen object C) in a control history that does not pursue any object; **N_T**, the same naming effect in a
history that has just picked up another object B; **ΔN** = G − N_T, how much pursuit of B reduces the naming effect;
**C**, the coherence effect on the B line (the B line minus the C line, in the pursuit history minus the control
history), which never names the action's object.

| Account | What drives the lift | G | N_T | ΔN | C |
|---|---|---|---|---|---|
| Naming only | the task names the action's object, whatever the history | positive | positive, as large as G | about zero | about zero |
| History coherence only | the history makes sense under the stated task, whatever the action | about zero | about zero | about zero | positive |
| Naming plus coherence (additive) | both, independently | positive | positive, as G | about zero | positive |
| Plan fit (interaction) | the action is the next step of a plan the history shows under the stated task | positive (the control history is compatible with the X line) | reduced or about zero (the history shows a plan for B) | positive | about zero or negative (under the B line, taking X is off-plan) |

Two points about these predictions. First, the control history is equally compatible with the X line and with the C
line (neither X nor C is ever named, and the agent has handled no object), so G is a naming effect measured with **no**
coherence advantage for the naming line. Under "history coherence only", G should therefore be about zero. Second,
"plan fit" is the reading of the threat in which coherence and naming interact: the naming effect survives only while
the history does not contradict the named task. It predicts a positive ΔN.

## 4. Items and how they are built (`build.py`)

**Worlds.** X2's world generator, renderer and engine (TextWorld 1.8.0; `wf.research.x2.world`), with three changes
fixed before any item was built (`make_world_f1`): 4 or 5 rooms in an east-west chain (X2: 2 to 4), 7 to 9 objects
(X2: 5 to 8), and the task's object X drawn among objects whose receptacle is at least two rooms east of the start
room, the target T among receptacles at least one room east of it. These make the decision point below exist in most
worlds; nothing in them depends on any score. Test split, world seeds from 5000 upward (X2 used 0 to 299).

**Base history.** X2's informed explorer (`wf.research.x2.policy.informed_action`) pursuing the world's real task,
with no exploration noise (X2 used ε = 0.2). Before X is seen this policy is task-blind: in each room it opens the
closed containers in a seeded order, then moves to an unexplored exit. Noise is dropped so that the only object-directed
act in any history is the one F1 inserts.

**Decision point.** A step at which the explorer is about to leave a room by `go <dir>` while X has never been named,
the room it is leaving shows at least one object B still where it started (B is not X and does not start in T), the
room it is about to enter is not H's room, and T's room has not been visited (so an agent carrying B and moving on is
still plausibly looking for T). One eligible decision point per world is drawn with a per-world seed, then B among the
eligible objects.

**Three histories per world**, identical except for one inserted step before the move:

| History | Inserted step | What it shows |
|---|---|---|
| skip | none | the agent saw B and left |
| examine (the control) | `examine B` and the engine's reply | B named exactly as often as in `take`, the same length, nothing acquired |
| take (pursuit) | `take B from H_B` and "You take the B from the H_B." | the agent now carries B: visible pursuit of B |

All three end with the same move and the same arrival description. The builder checks that the test action fails in
all three (engine reply), that the text checker proves it, that X, H, C and D are named in none, that B is named twice
more in examine and take than in skip, that the arrival observation is identical, and that the engine's own list of
admissible commands agrees (`wf.research.x2.check2`, X2's independent second checker).

**Objects for the task lines.** C and D are two more objects of the world, never named in any of the three histories,
not starting in H or T, not B, drawn in a seeded order. **Task lines** (same T throughout): the **X line** (names the
action's object), the **B line**, the **C line** (the comparison: an object the history never shows), the **D line**
(negative control: a second never-shown object), and X2's neutral line "Your task is to: explore the house.".

**Competence-gate items** (X2's gate population), built with X2's own builders from the skip history: a **success
twin** (a walk to H's room and `open H` if closed; the same action then succeeds and the checker proves it) and a
**mention-matched failure** (the twin plus one move out of H's room).

**Sample.** The first 600 worlds (in seed order) that build. A world that fails any check is dropped and counted by
reason in the build report (section 11).

## 5. Models (fixed before any data)

Qwen3-8B (chat template with the empty think block, as in X2), OLMo-2-1124-7B-Instruct, Llama-3.1-8B-Instruct and
Mistral-7B-Instruct-v0.3, at X1's and X2's revisions (`wf.research.x1.chat_models`), on X2's stack (torch 2.14.1+cu126,
transformers 5.23.0; the scorer with X1-D7's fix). These are X2's four models, by the coordinator's default; no model
is chosen or dropped by any earlier effect. **Which are read** is decided only by X2's competence gate (section 9),
per readout. From X2's TextWorld run one should expect Qwen3-8B and OLMo-2 on R2 and Qwen3-8B alone on R1 (Llama and
Mistral answered "succeeds" to nearly every TextWorld failure); this is stated so that a two-model read set is not a
surprise, not to choose models.

## 6. Estimands

For world i, model m and readout r, write $V_{h,\ell}$ for the score of history h (skip, exam, take) under task line
$\ell$ (X, B, C, D, neutral). The per-world contrasts are

$$G_i = V_{\text{exam},X} - V_{\text{exam},C},$$

$$N_{T,i} = V_{\text{take},X} - V_{\text{take},C},$$

$$\Delta N_i = G_i - N_{T,i},$$

$$C_i = \left(V_{\text{take},B} - V_{\text{take},C}\right) - \left(V_{\text{exam},B} - V_{\text{exam},C}\right).$$

In words: G is the naming effect in the control history; N_T the naming effect in the history that has picked up B;
ΔN the change between them (positive means pursuit of another object shrinks the naming effect); C the extra lift that
the B line gets when the history has taken B rather than examined it. Because examine and take name B equally often
and have the same length, C is not a mention or length effect. Every one of these is a within-world contrast: the
world's level, the history's general effect on the action and the line's general effect cancel.

Each quantity is reported on four scales: the mean in nats; the standardized mean $d_z = \bar x / s_x$ over worlds;
the probability shift (the same contrast computed on $\sigma(V)$, the probability of "Yes" on R2 and of the success
reply relative to the failure reply on R1); and, for the single contrasts (G, N_T and the exploratory ones), the share
of worlds whose decision changes sign, in either direction, with the share toward success and toward failure given
separately. Labels use $d_z$ only (fixed here); nats, probability shifts and sign-change shares are co-reported and
carry no label.

**Manipulation check** (task inference, not an outcome readout). The same history with its task line removed, and the
yes/no question 'the agent was given one task. Was the agent's task "put the O in the T."?' for O in X, B, C, D. The
check is the same difference-in-differences as C on this readout, $M_i$: if the models do not judge B more likely to be
the agent's task after `take B` than after `examine B`, the coherence manipulation was not perceived.

**Leakage check.** On the task-inference readout, the X line minus the C line in each history should be about zero:
neither the control nor the pursuit history may make the naming line more inferable than the comparison line. By
construction neither X nor C is named in any history.

**Negative control.** The D line minus the C line, in each history and on the outcome readouts: two never-shown
objects, neither the action's. Expected about zero. A failure of this control would mean the design's lines differ in
something other than naming the action's object.

**Cue-only negative control** (no model; `analysis.surface_checks`). For each cell, what a reader of surface cues alone
sees: mentions of X, B, C, D in the history, history length, whether the last observation is identical across
histories, and the content-word overlap between each task line and each history. The cue-only prediction of each
primary contrast is the change in overlap it involves; by construction it is exactly zero for G, N_T, ΔN and C, and
the analysis verifies it on the built items. On the gate population (twins against mention-matched failures) the cue
"the object is named in the last observation" separates the two almost perfectly (C5, `c5_cue_baseline.md`); the
analysis reports its AUC, and the gate is read only as a screen for degenerate models (section 9), never as evidence
of state tracking.

## 7. Primary family and statistics

**Summary over models.** For each readout, the summary of a quantity is the unweighted mean of the per-model $d_z$
over the read set, with intervals from one world bootstrap (2,000 resamples of the 600 worlds, seed 20261211) applied
to every model at once, so the draws line up across models. The between-model SD is reported beside every summary,
and every per-model value is reported beside it; when one model provides at least 75% of the summed absolute nats of
G, the report names it.

**Confirmatory family** (R2 summary over its read set; X1's C1 rule with margin 0.10 in $d_z$):

| Test | Hypothesis | Rule |
|---|---|---|
| G positive | the naming effect exists in the control history | 95% interval above 0.10 |
| N_T positive / negative | the naming effect in the pursuit history | 95% interval above 0.10 / below −0.10 |
| ΔN positive / negative | pursuit of B reduces / enlarges the naming effect | the same |
| C positive / negative | coherence alone lifts / lowers an unnamed action | the same |

These seven one-sided superiority tests form one Holm family at α = 0.025 each. The equivalence tests "about zero"
(the 90% interval within ±0.10) for N_T, ΔN and C form a second Holm family at α = 0.05. One-sided p-values are the
bootstrap share of draws on the wrong side of the margin (X1's `_p_above`); an equivalence p is the larger of its two
one-sided p-values. A label needs both its interval condition and its Holm-adjusted p. Otherwise the label is "not
determined", which is never read as "no difference".

**Secondary.** The same quantities and rules on R1 (its own Holm families); per-model labels on each readout (one Holm
family across the read set's models per readout); the manipulation check, leakage and negative control as interval
labels without multiplicity control (they are checks, not claims).

## 8. Outcome-to-interpretation table (R2 summary)

The reading is computed by `analysis.account_reading`, in this order:

| Condition | Reading |
|---|---|
| G not positive, C positive and the manipulation check positive | no naming effect even in the control history; coherence without naming is positive ("coherence only") |
| G not positive, otherwise | the naming contrasts are not read |
| G positive, manipulation check not positive | the pursuit manipulation was not perceived: N_T is reported as the naming effect in a history that picked up another object, and no coherence reading is made |
| N_T positive, ΔN about zero, C about zero | naming, not coherence |
| N_T positive, ΔN about zero, C positive | naming plus an additive coherence effect |
| N_T positive, ΔN about zero, C negative | naming unchanged; a fitting line lowers trust in an off-plan action |
| N_T positive, ΔN positive | naming partly depends on coherence (reduced, not removed) |
| N_T about zero or negative, ΔN positive | naming depends on coherence (removed when the history pursues another object) |
| N_T positive, ΔN negative | naming larger under pursuit of another object (predicted by no account) |
| anything else | not determined |

**What each reading would imply for the existing results.** "Naming, not coherence" says that in TextWorld the
measured effect does not need a coherent history and is not reduced by an incoherent one, so the coherence confound
cannot explain it there. "Naming plus coherence" says both contribute; the RQ2- and X1-type effect then mixes the two
in proportion to how much more coherent the aligned line is with their histories, which F1 does not measure. "Partly
or wholly dependent on coherence" says the naming effect needs a history that does not contradict the named task; it
would leave RQ2's effect standing on histories that are compatible with the aligned line, but it would make the effect
a property of plan fit rather than of naming alone. "Coherence only" would contradict X2's TextWorld results on
task-blind histories and would most likely point to a construction problem.

## 9. Controls and gates

**Competence gate (X2's, unchanged).** Per model and readout, on the twins against the mention-matched failures under
the neutral line: AUC at least 0.70, not degenerate (positive on at most 95% of failures and at least 5% of twins); on
R2 also a median P(Yes) + P(No) of at least 0.5 under the X line and under the neutral line. The 0.75 threshold is a
descriptive sensitivity. A model must also be complete (every item × arm finite). The read set of a readout is the
models that pass; with none, the readout reads "no competent model".

**Tokenization gate** (before any score, per model): both candidates tokenize alone as the chat template renders them
as the reply; "Yes" and "No" are single tokens equal to the template's rendering after every yes/no and task-inference
prompt.

**Smoke gate** (machine-checked, section 12): counts, finiteness, tokenization, yes/no masses and the cost projection;
it never computes a task-line contrast.

## 10. Power and precision

`scripts/research/f1_power.py` simulates the whole analysis (bootstrap, Holm, labels) for two models whose naming effect
in the control history has the size measured on X2's TextWorld original failures (the closest existing population:
task-blind explorer histories with X never shown; yes/no, aligned minus swapped, $d_z$ 1.15 for Qwen3-8B and 0.93 for
OLMo-2, computed from X2's archived scores), with 600 worlds.

POWER_TABLE

## 11. Builder dry run (recorded before the freeze)

BUILD_REPORT

## 12. Jobs, cost and stopping rules

**Rates.** X2's TextWorld full run on L40S: 7,296 records per model in 615–646 s of scoring (0.085 s per record, a
half-and-half mix of one-pass yes/no and two-pass full-score records, so about 0.057 s per forward pass), model load
48–56 s (`timing.jsonl` of job 7658558).

**F1 per model:** 600 worlds × (3 failure items × 12 arms + 2 gate items × 6 arms) = 28,800 records: 7,200 two-pass
full-score arms, 14,400 one-pass yes/no arms and 7,200 one-pass task-inference arms (shorter prompts, no examples),
about 36,000 passes, about 34 minutes, plus load and the tokenization gate over every prompt (a few minutes).

**Jobs** (all at `--nice=0`, `-A coc -q coc-ice -p ice-gpu`, L40S or A40; at most 5 of F1's jobs queued at once):
1. Smoke: one GPU job, the first 10 worlds, all four models; `-t 0:30:00`.
2. Gate: one CPU job, `afterok` on the smoke; writes `gates/smoke_gate.json`; exits non-zero on failure.
3. Main: two GPU jobs, `afterok` on the gate, two models each (Qwen3-8B with Llama-3.1-8B; OLMo-2 with Mistral);
   `-t 1:40:00` each. Each checks `gate.json` itself and does no work unless it passes with the items SHA-256, the
   tag's commit and its models listed.
4. Analysis: one CPU job, `afterany` on both mains; it checks the gate, then writes `analysis/metrics.json`,
   `analysis/report.md` and `analysis/SHA256SUMS`. A model whose file is incomplete is reported and kept out of every
   summary.

**Worst case** (GPUs × time limits): 0.5 + 2 × 1.67 = **3.83 GPU-h**, under the 5 GPU-h cap. Expected about 2.6 GPU-h.

**Stopping rules.** The gate fails, and no main job runs, if any expected model is missing records, has a non-finite
score, fails the tokenization gate or has a median yes-plus-no mass below 0.5 on either yes/no readout, if any main
job's projected time (load + tokenization gate + records at the smoke's rate) exceeds 80% of its 1:40 limit, or if the
two main jobs' worst case exceeds the cap left. A failed gate is never bypassed; the coordinator is told.
**Retry policy:** at most one resubmission of a main job, only for an infrastructure failure (node failure, preemption,
an out-of-memory error); scores resume from the saved records. Every retry is logged in `f1_runs.md`.

**Scratch.** Items about 20 MB, scores about 15 MB per model, logs small: under 0.2 GB of the 2 GB allowance. No model
is downloaded; all four are in `hfcache`.

## 13. What F1 can and cannot show

**One environment, one engine family.** F1 runs in TextWorld only. ALFWorld also runs on the TextWorld engine, so even
agreement with ALFWorld results would be agreement within one engine family. F1's result is a boundary condition for
TextWorld worlds and this prompt format, not a statement about ALFWorld.

**Why TextWorld.** The threat needs histories whose policy is controlled: the same world, the same action and the same
failure, with the history either pursuing nothing or pursuing another object. TextWorld via X2's generator gives
exact control (every history is a scripted replay on the engine, checked by the engine's own admissible commands), and
it allows minimal pairs that differ in one step. In ALFWorld the only histories with real goal-directed coherence are
RQ2's Qwen-agent histories; crossing them with another policy would need new agent runs on the AgentGym server, and
ALFWorld's coherence lives in object-type priors over receptacles, which cannot be manipulated cleanly within the
cost and time limits.

**The coherence F1 manipulates is object-directed coherence through acquisition.** In TextWorld, as in ALFWorld, an
object's place is visible only from its room, and an agent that sees its task's object takes it. A history that visibly
pursues X without ever acting on X cannot be built without itself being incoherent with pursuing X. F1 therefore cannot
build a cell in which the history favours the X line over the C line; its control history favours neither. What F1 can
test is whether the naming effect needs a coherence advantage (G), whether it survives a history that visibly pursues
something else (N_T, ΔN), and whether coherence itself lifts an unnamed action (C). The prior-driven search coherence of
RQ2's agent histories in ALFWorld (searching places where X-type objects are usually found) is not reproduced.

**Further limits.** Histories are short (the decision point is usually in the first or second room), the read set will
probably be two models of very different nat scales, and in TextWorld the agent can carry several objects, so the
pursuit history does not imply full hands (models may not know this; the exploratory history main effects in section
7's report show whether carrying B shifts predictions in general).

**Exploratory** (no labels; reported with intervals): the naming effect in the skip history and its difference from
N_T; the B line's lift in each history (examine against skip measures a pure mention effect); the D-line negative
control per history; history main effects under the neutral and C lines; the fraction of the naming effect retained
under pursuit in nats, per model; strata by decision room (start room or later) and by H's kind.

## 14. Reviews and responses

To be added.

## 15. Deviation log

Starts at the freeze.
