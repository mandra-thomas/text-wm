# Second-round review of the cross-environment and training-origin designs, approved items (2026-12-06)

**Reviewed:** `notes/research/xenv_harmonized_design.md` and `notes/research/training_origin_design.md` at `86363f6`
(branch `research/generalization`), against the first-round review `review_xenv_training_origin_2026-12-05.md`
(`8807f4d`). Also read: `xenv_reanalysis_results.md`, `T0_curves_results.md`, and, for context, the agent-harm
branch's archived offline analysis (`research/agent-harm`, `agent_harm_offline_archived_plan.md`). No model was run
and no design was edited. The reviewer did not take part in the designs' development.

**Scope.** The approved items in the shared compute table (`training_origin_design.md` §7): rank 1, X1 (ALFWorld C2
with matched success twins, with the change in AUC as the primary C2 quantity); ranks 2 to 4 (the OLMo-2-7B
pretraining-checkpoint gate probe, Qwen3-8B-Base and Qwen3-8B in the raw-transcript format, the Llama-3.2-3B gate
probe); ranks 5 and 6 (training arms N′ and O′, each in its minimal three-seed version). X2 (TextWorld), T1b and the
deferred items are out of scope except where they bear on these.

**Classes.** *Blocking*: fix before the freeze tag. *Should-fix*: fix before the freeze unless a written reason is
given. *Minor*: wording or bookkeeping.

## 0. Verdict

**X1 (rank 1): ready to freeze after these fixes.** The revision adopts every first-round finding that touches X1:
C2 is now a test rather than a premise, AUC change is primary with the pooled mean-shift difference as a required
secondary, the strata and sampling seed are fixed, the competence threshold is 0.70 with 0.75 as sensitivity, the
original AgentGym server is pinned, and costs use ALFWorld rates. What is missing is the one thing a freeze must
contain for a builder study: the exact repair rule for each failure cause, including what in the action string
changes (B1). Two further gaps would make frozen readings ambiguous or uninformative: the AUC is likely to sit near
its ceiling for competent models (S1), and the Holm rule does not say which p-value a two-part label contributes (S3).

**Ranks 2 to 6: not ready to freeze as written.** The training-origin note is still a roadmap. It says itself (status
paragraph) that each GPU component needs its own design entry with reading rules, a re-review and a freeze tag before
any score, and those entries do not exist for ranks 2 to 6 (B2). Rank 3 is also not a gate-only probe as listed: it
computes the goal contrast. The content needed is small and mostly already decided in the note; writing it is about
half a day. N′ and O′ additionally need their comparison method and O′'s construction rule fixed (S6, S7).

## 1. Did the revision fix the first-round findings (approved items)?

| First-round finding | Fixed? | Residue (this review) |
|---|---|---|
| X-B1 (C2 assumed in ALFWorld; matched successes needed) | yes in framing; the twin builder is described but not specified | B1 |
| X-B2 (estimand did not measure discrimination) | yes: AUC change primary, pooled difference secondary, both must agree | S1 (ceiling), S3 (p-value of a two-part label) |
| X-B3 (task line differs by environment) | yes for X1 (RQ2's lines unchanged); X2 out of scope | — |
| X-B4 (history provenance) | yes for X1 (one provenance) | — |
| X-B5 (unattainable outcomes; ambiguous rule) | yes: "not determined", exhaustive outcomes, a one-environment reading | S4 (summary across correlated models), S5 (equivalence margin) |
| X-S1, X-S2, X-M1, X-M2, X-M3 | yes | — |
| X-S3 (readouts) | yes; R2 is co-primary | S3 (multiplicity across readouts) |
| X-S4 (multiplicity) | partly | S3 |
| X-S5, X-S6 (cost, timeline) | yes | S8 (shared ledger) |
| X-S7 (open choices) | yes | — |
| X-S9 (swapped-object salience) | yes for the swapped object | S2 (the twins change the aligned object's mention) |
| T-B1 (N cannot conclude with 3 seeds) | yes: minimal version states "only lower can be read" | S6 (pairing and interval method contradict each other) |
| T-B2 (N and O change the evaluation distribution) | yes: N′ and O′ | S7 (O′'s rule), M3 |
| T-B3 (compute) | yes: shared table, stop rules, coordinator asks the user | S8 |
| T-S1 (T1 storage and readability) | yes: gate probe first, download-score-delete | B2 (revisions not named), S9 |
| T-S4 (ladders) | yes: Qwen3 pair, Llama-3.2-3B probed first | B2 (rank 3 is not a probe) |
| T-S5, T-S6 (reading rules; readouts) | rules stated in §6 as requirements, not yet as entries | B2 |

## 2. Blocking findings

### B1. X1's twin builder is not specified per failure cause, and for absent-object failures "the same action" cannot be kept

**The problem.** X1's C2 rests entirely on success twins: "the same action on the same object at the same step made
to work". Section 3.1 gives two repairs (insert an `open` for a closed receptacle; replace an earlier `go to` so the
agent arrives where the object is) and "other repairs follow the same rule". Two things are missing.

First, RQ2's determined failures fall into several causes (object not at this receptacle, receptacle closed, hands
full, object already held or already placed, wrong appliance, and so on), and each needs its own repair. Without a
table, the builder's behaviour on the remaining causes is decided while building, after the failure population is
known, and the pass rate by cause cannot be judged against anything.

Second, for absence failures (the goal object is not at the receptacle named in the action), ALFWorld
gives no way to put `apple 1` on `countertop 2` before the agent arrives, short of the agent carrying it there (many
added steps and mentions). The `go to` replacement moves the agent to the receptacle where the object is, so the
twin's action is `take apple 1 from countertop 1`, not `... from countertop 2`. The verb and object are the same; the
receptacle token and the arrival observation are not. That is acceptable, but it is not "the same action", and it
should be stated, because the receptacle token is part of what the swapped and aligned lines are scored against.

**Fix.** Before the freeze, add to section 3.1:
1. a table with one row per failure cause in RQ2's determination labels: the repair, which tokens of the action
   string change, which history steps change, and the expected history-length change;
2. the rule for which step is repaired (the most recent `go to` or the step immediately before the action), and the
   rule for discarding a twin whose repair changes later observations in a way the replay rejects;
3. a CPU dry run of the builder on all RQ2 later-step failures, reporting pass counts by cause and verb, run and
   committed before the freeze. This needs no score and reveals no contrast, and it is already listed as a precondition
   ("builder verification, including a blind second checker"). Freeze only after it has run.

### B2. Ranks 2 to 6 have no frozen design entries, and rank 3 is not a gate-only probe

**The problem.** `training_origin_design.md` describes T1a, the T2 additions and T3's N′ and O′, and its §6 lists what
each entry must carry. The entries themselves (what exactly is scored, on which items, with which code, and how it is
read) do not exist. Specifically:

- **Rank 2 (T1a).** The three checkpoints are described ("stage-1 final", "near 1T tokens", "one stage-2 ingredient
  final") but not named. The OLMo-2-1124-7B repository has 928 stage-1 branches and three ingredients; the exact
  branch names and their commit hashes need to be in the entry. The item sets ("the neutral task and the competence
  sets"), the code commit of C's scorer, and the precise gate (C-D2's rule, its "not degenerate" condition) should be
  cited by path and commit.
- **Rank 3 (Qwen3-8B-Base and Qwen3-8B in `tx`).** The compute table lists ranks 2 to 4 together, and the request
  under review calls them gate-only probes, but rank 3 is a full scoring with the goal contrast (it "crosses format and
  lineage"). A goal contrast needs C's reading rules (higher, lower, the same within ±0.15, scale-dependent,
  inconclusive), the readout (full score primary, since the first token is degenerate in `tx`), the pair being
  compared (base against post-trained, and each against zero), and Holm within the lineage. Either write that entry,
  or restrict rank 3 to a gate probe (neutral and competence sets only) and say the contrast waits for its own entry.
- **Rank 4 (Llama-3.2-3B probe).** "Full scoring only if the base passes" needs the same contrast entry for the full
  scoring, and a rule for the case where the base passes and the Instruct model fails.
- **Ranks 5 and 6 (N′, O′).** Labels and seeds are given; the comparison method and O′'s construction are not (S6, S7).

**Fix.** Write one short entry per item in `training_origin_design.md` (or a sibling file), each with: exact model
revisions and hashes; item files and their hashes; code commit; prompts and readout; the gate rule; for any goal
contrast, the estimand, interval method, labels and Holm family; what the result decides; the stop rule from §7. For
probes, add the rule that only neutral-line prompts are built, so no aligned-minus-swapped difference can be computed
by accident.

## 3. Should-fix findings

### S1. The AUC change on twins is likely to sit at its ceiling for competent models

The twins are built so that the history proves success, and the failures are those whose history proves failure. For
a competent model the two populations will be far apart. RQ2's Qwen3-8B already separated unmatched successes from
failures at an AUC of 0.93 to 0.99 (`exploratory_results.md` lines 43 and 92), and the twins should be easier than
those unmatched successes. When the swapped-line AUC is 0.98 or more, a goal shift of a few nats on the failures
rarely changes any rank, so the AUC change is near zero with a narrow interval whatever the size of the differential
shift. The two-part rule protects against a false "no cost" (the pooled difference must also lie inside its margin),
but it also means "discrimination cost" is nearly unreachable for exactly the models the primary set selects, and
most competent cells will read "not determined" whenever the pooled difference is positive.

**Fix.** Keep the AUC change primary, as approved, and add three pre-stated elements:
1. report each cell's AUC under the swapped and neutral lines; the smoke may report the neutral-line AUC on pairs,
   since it is a competence quantity;
2. a ceiling rule: a cell whose swapped-line AUC is at least 0.98 reads "C2 at AUC ceiling" (with the pooled
   difference and the within-pair quantity below reported), never "no cost";
3. a within-pair secondary that is not bounded by the ceiling: for pair $i$, the change in the twin-minus-failure
   margin,

$$
m_i = \bigl(L^{+}_{i,\text{aligned}} - L^{-}_{i,\text{aligned}}\bigr) - \bigl(L^{+}_{i,\text{swapped}} - L^{-}_{i,\text{swapped}}\bigr) = \Delta^{+}_i - \Delta^{-}_i ,
$$

   where $L^{+}$ and $L^{-}$ are the twin's and the failure's scores. Its mean is the paired version of the pooled
   difference (with the opposite sign), uses the matching the builder pays for, and is game-clustered like everything
   else. A negative mean says the goal narrowed the margin between matched working and failing actions.

### S2. The twin's repair adds a mention of the goal object; stratify C2 by the failure's mention status

A successful twin's history necessarily shows the goal object at the action's receptacle (that is what makes success
history-determined), so the object is mentioned in every twin's history. A failure's history may never mention it.
The project found that a bare mention reproduces most of Qwen's effect (`cross_model_summary.md`, mechanism battery).
A difference between the goal's effect on twins and on failures can then come partly from mention rather than from the
outcome. This is partly intrinsic to history-determined pairs, but it can be bounded. Record for each failure whether
the goal object is mentioned anywhere in its visible history (for example, seen at another receptacle), and report C2
within the stratum of failures that do mention it, beside the full population. Also record the number of goal-object
mentions in each history.

### S3. The Holm rule does not say which p-value a two-part label contributes, or whether readouts are in the family

The C2 label "discrimination cost" needs the AUC change below zero **and** the pooled difference above zero. Holm
needs one p-value per hypothesis. For a label that requires both conditions, the valid choice is the intersection-union
test, whose p-value is the larger of the two one-sided p-values. Say so. Second, R1 (two-candidate) and R2 (yes/no) are
co-primary, but the primary family is "primary-set models × {C1, C2}". State whether the family is multiplied by the
two readouts, or whether a label needs agreement across readouts (then the p-value is again the larger of the two).
Third, the primary quantity is the summary across models, while Holm is described over per-model cells, which are
called secondary. State the primary family as the summary's C1 and C2 per readout, and Holm per-model labels
separately as secondary.

### S4. The summary across models treats correlated estimates as independent

All primary-set models are scored on the same items, so their cell estimates are positively correlated. A
random-effects mean with five or six models (DerSimonian–Laird) both ignores this correlation and has a known
anti-conservative interval at small numbers of models. Define the summary as the unweighted mean of the per-model
quantities across the primary set, with its interval from the same game-clustered bootstrap that resamples games once
for all models jointly. That handles the shared items exactly and needs no between-model variance estimate. Report the
between-model spread descriptively.

### S5. The ±0.02 equivalence margin for the AUC change is unreachable at the expected precision

Section 4 expects a 95% interval near ±0.03 for X1's AUC change. The corresponding 90% half-width is about 0.025,
larger than the ±0.02 margin, so "no cost at this resolution" cannot be reached even at an estimate of exactly zero.
The note says the margin is "reachable only if the estimate is near zero"; with these numbers it is not reachable at
all. Either justify a wider margin before any score (for example ±0.03, about what moving from 0.95 to 0.92 means for a
verifier at a fixed operating point), or state that the label is unreachable in X1 unless the smoke's projected
interval is narrower, and decide which before the freeze. Under the ceiling rule of S1 the question applies only to
cells below the ceiling.

### S6. N′ and O′: "paired by seed" and "3 seeds against P's 5" contradict each other; fix the interval method

The arms are "built on the privileged sample of each seed", so "the comparator is P paired by seed". With three N′
seeds there are three pairs, and a paired $t$ interval has 2 degrees of freedom ($t_{0.975} = 4.30$). The minimal
version is then stated as "3 seeds of N′ against P's 5", which is an unpaired comparison. The two give different
intervals. With the seed SD of about 0.2 measured in A, the unpaired Welch interval for 3 against 5 has a half-width
near 0.4. The paired interval is narrower only if pairing removes most of the seed variance, which A has not
measured. The claim that "a drop to the backbone's level (about 0.65) would be detected" holds roughly for the unpaired
version and may fail for the paired one.

**Fix.** Choose the method before the freeze, using A's data. Compute from A's existing runs the SD of the P-minus-S
difference within seed (their samples differ, so this is an upper bound for the paired case) against the SD across
seeds, and pick the method with the smaller expected half-width. Then simulate the probability that each method reads
"lower" for a true drop of 0.3, 0.5 and 0.65, and write that into the entry. Also state the rule when the estimate is
significant but below 0.3 in magnitude (currently "not determined"; say so explicitly).

### S7. O′'s construction rule is incomplete, and its information value is low as specified

O′ replaces each training task line with one "naming an object type present in the episode's room but never acted on
in the episode, using the real task's template". Open points: which slot changes (ALFWorld templates name an object and
often a receptacle; pick-two and examine-in-light templates have extra roles); what "present" means (in the room's
initial state, or mentioned in the visible trajectory); whether the line must describe a feasible task, as `pick_swap`
requires at evaluation; and what happens when no eligible object exists. Fix all of these by reusing `pick_swap`'s
rule, applied at the trajectory level, and report how many trajectories had no eligible object.

As specified, O′ is compared with P and can read only "lower". The randomized-goal arm R already reaches P's level,
and R's lines often name present object types too (first-round T-M4), so O′ is expected to equal P, which the minimal
version cannot read. The contrast that would make O′ informative is O′ against R, which is not pre-specified. Either
add O′ − R as a pre-specified descriptive contrast, or move O′'s 4.5 GPU-hours to N′ (three more N′ seeds, which narrows
the interval for the one contrast the study cares most about). I recommend the second.

### S8. The GPU ledger differs between branches, and the approved items pass the guideline together

This note's §7 puts post-course use at about 46 GPU-hours and the agent-harm study at 19 to 48; the agent-harm design
(revision 2, `f501a6c`) puts post-course use at about 54 and its minimal version at 18 to 34 (central 24). With A2
(25), A's two seeds (3), the agent-harm minimal version and the approved ranks 1 to 6 here (17 to 19.5), the total is
well above the 100 GPU-hour guideline even before B's remainder. Keep one ledger in one file, cite it from both
branches, and put the totals of the approved sets in front of the user as one decision.

### S9. Say what T1a's result decides while T1b is unfunded

T1a exists to decide whether T1b (10 to 12 GPU-hours, rank 8) is worth running, but T1b is not approved and is unlikely
to fit before 17 December. The released base passes the transcript gate only at 0.728 after the stage-2 anneal, so the
stage-1 checkpoints will probably fail. Write in T1a's entry what each outcome changes now (for example: if no stage-1
checkpoint is readable, T1 is dropped from the roadmap; if two are, T1b is proposed for a later allocation), so the
1 to 1.5 GPU-hours buy a decision.

## 4. Minor findings

- **M1.** Use the same swapped object for a failure and its twin, checked for `pick_swap` eligibility in both
  histories (the repair can make an object eligible or ineligible); drop the pair otherwise, and count the drops.
- **M2.** The competence gate (neutral-line R1 AUC at least 0.70) should name its population in X1: failures against
  their twins, later steps, per readout.
- **M3.** N′'s evaluation keeps the task line's format but not its content: N′ never sees an object named in a task
  line during training, while the aligned and swapped evaluation lines name one. That is the intended manipulation; say
  so instead of "not out of distribution".
- **M4.** The agent-harm branch's archived analysis found an AUC fall of 0.12 to 0.17 on goal-object working against
  history-determined failing candidates (Stage 1b, yes/no readout, chat format), at near-chance blind AUCs and partly
  reproduced by the neutral line. It is a different population and readout from X1, but the results note should
  reconcile X1 with it, since both bear on C2.
- **M5.** For downloads to node-local disk, set the Hugging Face cache to the node-local path and delete in an exit
  trap, so a failed job does not leave 29 GB behind.

## 5. Summary of required changes

X1 (rank 1). Blocking: a per-cause repair table with the action-token changes, and a committed CPU dry run of the
builder with pass counts, before the freeze (B1). Should-fix: report AUC levels, a ceiling rule and a within-pair
margin change (S1); a mention-status stratum (S2); the p-value of a two-part label and the primary family across
readouts (S3); a joint-bootstrap summary across models (S4); decide the equivalence margin (S5).

Ranks 2 to 6. Blocking: one frozen entry per item with exact revisions, items, code, readout, gate and, where a goal
contrast is computed, C's labels and Holm family; settle whether rank 3 is a probe or a contrast (B2). Should-fix:
fix N′'s and O′'s comparison method from A's data (S6); O′'s construction rule, and consider moving its budget to N′
(S7); one GPU ledger (S8); what T1a decides (S9).
