# Claims register (2026-12-09; updated the same evening; review corrections the same night)

Every result claim the project could make, course-era and post-course, with its status, its numbers as committed, the
evidence (path and the short hash of the last commit touching that file), the 2026-12-06 audit corrections that apply,
and its scope. Null and negative results are listed with the same prominence as positive ones. Nothing here upgrades a
reading: each claim carries the label its own study gave it, and corrections made by the audit of 2026-12-06 (recorded
in `A_results.md` §10–11, `C_results.md` §8, `E_results.md` §7, the generalization notes, the agent-harm notes, and on
`main` in commit 485c012) are used in place of the statements they corrected. Companion: `status_2026-12-09.md`
(what is finished, queued or blocked); its update with the evening's results is `status_2026-12-09b.md`.

## Review corrections 2026-12-09

Four independent reviews (provenance, statistics, leakage and selection, framing) of the version at 00d4982 produced a
fix list. Each item below was re-checked against its source file before it was applied; none was declined. A finding
that changes a claim is marked in the entry itself.

1. **Breadth (CE-4, CE-5, K-2).** "14 of 14 competent models move most failures toward Yes" → 13 of 14; Qwen3-4B's yes/no
   share is 0.491 (`qwen_effect_audit_forensic_metrics.json`), its mean 2.27 nats, carried by step 0. Range 0.49 to 0.90.
   K-2's verdict revised (its own "what would change it" condition was met).
2. **Selective-invariance scale (K-10, PC-59).** Dependence values (0.0068, 0.193, −0.118, −0.090, −0.156) are
   total-variation distances on the probability scale, not nats. In nats the natural arm's settled-family effect is
   +0.36, +0.27, −0.25 by seed. Intervals there are 90%.
3. **"Flip rate" → "sign-change rate"** everywhere: it counts sign changes in both directions. X1 R2: 0.137 any, 0.130 to
   "Yes"; R1: 0.177 any, 0.143 to success, net 0.108; OLMo R1 7.6% toward failure against 4.2% toward success.
4. **X2-D1 competence (K-3, PC-54, status table).** The low AUCs (0.47 to 0.81) are twins against mention-matched
   failures; against original failures they are 0.94 to 0.98 (TextWorld) and 0.89 to 0.98 (ALFWorld). "Weak transcript
   competence" dropped.
5. **PC-51.** Transcript C1 positive for four of five checkpoints, not three.
6. **Prose-only values marked:** CE-10's 37 matched successes, CE-43, the agent-harm "about 24 of 30 actions fail".
7. **Provenance preamble (Part 0):** "@hash" is the storing commit for metrics files without commit fields.
8. **K-6 TextCraft range** now per role only (−0.014 to +0.034).
9. **Rounding:** X1 R1 nats 2.32 (2.01 to 2.62); PC-50 bounds 1.22 and 4.67; PC-53 twin nats lower bound 3.21.
10. **X2 competence detail, definitions, costing:** Llama on ALFWorld yes/no not degenerate (AUC 0.546); completing
    failures named by readout; probability shift on the full score defined as relative to "Nothing happens." only;
    PC-37 costing 62–67; N′'s automatic co-report labels (infinite margin) not cited.
11. **X1 Llama narrowing (K-4, PC-49).** Llama-3.1-8B on the full score has the determined secondary label "margin
    narrows" (−0.54 standardized, failures +1.18 nats over twins, D +0.70). "No cost detected" is now "no cost detected on
    average in ALFWorld chat prompts; models disagree".
12. **X2 "same size" (K-5, PC-52, K-11).** Two-model means 1.25 and 1.26 are close by averaging; per model the item sets
    differ in opposite directions (Qwen 1.30 against 0.95; OLMo 1.20 against 1.57). The ALFWorld C2 mean +0.055 is OLMo
    +0.135 against Qwen −0.024, whose D and margin point toward a cost: "not determined; the models disagree", never
    "does not".
13. **Equality read from untested intervals** removed: randomized-arm standardized "unchanged" (K-8, K-11), "equal in
    nats" (K-4, K-11), "discrimination unchanged" for Qwen (K-9), CE-16's title, CE-2, CE-19's ratios marked as point
    estimates.
14. **Interval scope (Part 0 preamble, K-1):** intervals are over games for a fixed model set; between-model SDs added
    (X1 R1 0.555, t interval over models about −0.13 to 1.64); K-1's X1 support now led by yes/no (4 of 4 positive);
    twin and failure d_z no longer compared directly.
15. **Agent harm power (K-9, PC-57):** even with G2 passed, no null could be bounded and the minimum detectable
    difference (about 2.0 and 1.4 decision errors per episode) exceeded the expected 0.2 to 1.2; SayCan's rule was inactive.
16. **A's removal share (K-8, PC-7):** frozen 3 seeds first (0.017; about 70% of S's, 85% of P's); seed-bootstrap ranges
    43% to 93% (3 seeds) and 57% to 91% (5 seeds), computed during this review; the seed addition and the multi-scale
    reporting came after the standardized null.
17. **K-10 wording:** "keeps more task gain" → "keeps no more legitimate use than".
18. **Nats beside every standardized value:** CE-25 (0.44 → 3.59 nats full score); τ's post hoc 0.80 separated from its
    confirmatory readouts and its tag timing stated (K-5); PC-51 "descriptive intervals exclude zero"; PC-58 "small in
    Gemma"; K-3 rests on one run per stage, and OLMo's base first-token effect is −0.06 (−0.22 to 0.09).
19. **X1 as a re-measurement (K-1, PC-48):** a subset of RQ2's confirmatory sample, high-effect, selected for
    twin-buildability; not an independent replication.
20. **"No cost in chat prompts"** restricted to ALFWorld chat prompts, with the TextWorld chat cost and Llama's narrowing
    stated beside it.
21. **Origin evidence (K-8):** P − S on probability shift and sign-change rate, PC-4's opposite-signed pre-specified
    contrast, PC-5's nulls and CE-13's Word2World null or reversal added; PC-1 marked as having no pre-specified test.
22. **Omitted evidence added to Part 0:** CE-15, CE-37, CE-23, CE-40, CE-27, CE-42 and PC-50 now appear in K-2, K-7,
    K-9 and the new K-12 (rational use of the task line under the model's own beliefs, evidence on both sides).
23. **Limitations:** the cue-only baseline (C5) was then run: cues alone reach AUC 0.97 to 1.00 (new PC-61; K-3, K-4, K-6, X1 and X2 scopes restate "competent" as reading the latest observation); any agent design chosen after seeing exposure is a
    stress test (K-9).
24. **New contradictions 12 to 14** (the "14 of 14" count on `main`, X1's omitted Llama label, the "flip rate" reading).

## Update of 2026-12-09, evening (read this first)

Seven results finished on 2026-12-09 after the first version of this register (3c97a9c) was written: the agent-harm
Stage 3 and Stage 2 readout, X1 (ALFWorld failures against matched success twins), the probes P2–P4 and N′ (the
object-free training task line), X2 (harmonized TextWorld against an ALFWorld stratum), X2-D1 (X2's items as raw
transcripts), the selective-invariance GPU pilot, and a theory note. This update does four things.

1. **Part 0 (new)** states twelve core claims (eleven in the first version; K-12 added after review) at the level of a summary of the project's findings. Each gives the claim in
   plain words, its label and verdict, the evidence (file, commit, numbers with intervals and their scale), the caveats,
   and what would change it. The detailed entries in Parts 1 and 2 stay the authority for every number; Part 0 points
   to them.
2. **Part 2 gains thirteen entries, PC-48 to PC-60**, one per new reading, each with a "What would change it" line.
3. **Six Part 2 entries are marked superseded**, not deleted: PC-37 (agent harm, now PC-57 and PC-58), PC-40 (X1, now
   PC-48 to PC-51), PC-41 (probes, now PC-55), PC-42 (N′, now PC-56), PC-43 (X2, now PC-52 and PC-53) and PC-44 (X2-D1,
   now PC-54). Three entries move from "proposed" to **pending** because their jobs are in flight and nothing has been
   read: PC-13 (A2, training finishing), PC-39 (B grid, last job queued) and PC-45 (X2N, smoke and gate rerun at the
   re-tag after deviation X2N-D1). No value is guessed for them.
4. **Corrections to the first version** are made in place and marked "Corrected 2026-12-09 (evening)": PC-1 said the
   fine-tuned effect exceeds the untrained backbone's "on every scale", which is false for the randomized-goal arm on the
   gap-normalised scale; PC-37's and the status note's agent-harm costing is overtaken by the gate failure. New
   disagreements between notes are added to "Contradictions found (post-course)", items 7 to 11.

**Status changes made today** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| PC-37 → PC-57, PC-58 | Agent harm (world model inside a planner, no admissible list) | proposed | frozen exploratory; exposure gate G2 failed, no loop ran: harm **not determined** (boundary condition of this deployment); offline Stage 2 descriptive |
| PC-40 → PC-48 to PC-51 | X1 (ALFWorld failures against matched success twins) | proposed | goal effect on failures **positive** on both readouts; discrimination cost **not determined** on average (direction favours successes), with a determined per-model narrowing for Llama-3.1-8B on the full score; secondary comparison "favours successes" |
| PC-41 → PC-55 | Probes P2–P4 (can these checkpoints read transcripts?) | proposed | gate readings: P2 two of three OLMo stage checkpoints readable in one format; P3 both Qwen readable; P4 readable |
| PC-42 → PC-56 | N′ (constant object-free training task line) | proposed | **not determined** on the combined rule; standardized +0.09, nats −1.46 |
| PC-43 → PC-52, PC-53 | X2 (TextWorld against an ALFWorld stratum) | proposed | "shift in both; C2 not determined" (two of four models pass the gate in both item sets) |
| PC-44 → PC-54 | X2-D1 (raw-transcript format) | proposed | descriptive: twins separated well from original failures, poorly from mention-matched failures; sign of the effect differs by model |
| PC-59 (new) | Selective-invariance GPU pilot | (designed) | descriptive pilot: H1 **not testable**; twins exploratory |
| PC-60 (new) | Theory note | (none) | analytic, exploratory, not reviewed |
| PC-13, PC-39, PC-45 | A2, B grid, X2N | proposed | **pending** (jobs in flight; nothing read) |
| PC-1 | A: fine-tuning raises the effect above the backbone | frozen exploratory, "every scale" | same label, wording corrected (not on the gap-normalised scale for the randomized-goal arm) |
| CE-4, CE-5 (K-2) | Breadth across ALFWorld models | "14 of 14 competent models move most failures toward Yes" | 13 of 14: Qwen3-4B's yes/no share is 0.491 (found by review) |
| CE-10 | Failure-specificity in ALFWorld | not established (post hoc, 37 matched successes) | still not established; now also tested on 289 matched twins (PC-49), where no cost was detected |

**On the word "confirmatory" in two new results notes.** `x1_results.md` (3fdd9b7) and `x2_results.md` (6281ff3) each
begin "Confirmatory run of the design frozen at …". Neither design note (`x1_design.md` at the 12-09 tag;
`x2_design.md` at b429f47) labels the study confirmatory, and the shared rule in `README.md` is "Studies are labelled
exploratory unless the note says confirmatory". Both designs do fix a primary family with Holm-adjusted labels before
any score, so they are frozen-tag tests in the sense used for the course-era TextCraft and τ-bench rounds. This
register labels them **frozen exploratory with a pre-specified primary family** until the project owner decides; the
verdicts themselves are unaffected (contradiction 7). *[Update after review: both results notes now use this label
(X1 at 4211d8d, X2 at ff4e461).]*

## Part 0. Core claims (2026-12-09, evening; revised after review the same night)

**Scales.** *Nats* are summed log-probability differences. *Standardized* or d_z is the mean item effect divided by the
SD of item effects; it is unchanged when every item effect shrinks by one factor, so it is never quoted alone.
*Probability shift* is the mean change in the predicted probability of the success reply; on the full and first-token
readouts that probability is relative to the failure reply ("Nothing happens.") only, not to all continuations; on
yes/no it is the probability of "Yes" against "No". *Sign-change rate* (called "flip rate", `flip_rate`, in A's, X1's and X2's metrics
files and in earlier versions of this register) is the share of failures whose score changes sign between the swapped and aligned task, **in either direction**;
where the direction matters the share moving to success is given separately.

**What the intervals cover.** Unless marked, intervals are 95% bootstrap intervals over games (or worlds) for a fixed
set of models. They do not describe variation across models. Where a claim generalizes over models, the between-model
SD is given. A difference between two d_z values computed on different items has different denominators; for twins
against failures the pooled-scale difference D and the nats difference are quoted instead.

**Provenance.** "@hash" is the last commit that touched the file. For metrics files without commit and clean-tree
fields (A's metrics, `Np_metrics.json`, `SI_pilot_report.json`, C's `C_ladder_metrics_D2.json`, and the course-era rq2,
forensic, mech, τ, TextCraft, Option C and xenv metrics), that is the commit that stored the file, not the commit the
analysis ran from. X1's and X2's `metrics.json` record their own commit (73119a2, 3b3bee3) and a clean tree. The
agent-harm readout script was committed together with its output (83c2b4a). Values marked "prose only" have no
machine-readable source the reviews could find.

**Name.** "Goal effect" is the project's historical name. What is manipulated is which object the task line names, so
"task-line object effect" is the more exact name; Part 0 uses "the effect".

Labels: *confirmatory* (filed preregistration or frozen-tag confirmatory), *frozen exploratory*, *post hoc*,
*descriptive*. Verdicts: *supported*, *not supported*, *not determined*, *boundary condition*, *pending*.

### K-1. The effect exists in ALFWorld
**Claim.** When the task line names the object of an action whose failure the agent's history already settles under
the environment's rules, a language model used as a world model raises the relative likelihood of the success reply,
compared with a task line naming another object. **Status.** Confirmatory, supported (RQ2, filed preregistration) for
Qwen3-8B and Llama-3.1-8B-Instruct. X1 re-measured it on a subset of the RQ2 sample in four chat models (frozen
exploratory). **Evidence.** RQ2 (CE-1, `notes/rq2_results.md` @1b8e687 on `main`): Qwen3-8B 6.12 nats (5.48 to 6.75),
Llama-3.1-8B 1.65 nats (1.51 to 1.78), on 4,666 failures from 125 games; standardized 1.02 (0.91 to 1.14) and 0.85 (0.78
to 0.92) (CE-8). Of Qwen's 6.12 nats, 59% is the success sentence's tail and about half disappears without the empty
think block (3.31 nats, CE-2). X1 (PC-48, `x1_results.md` @3fdd9b7): on the yes/no readout every one of the four models
is positive, mean 1.10 standardized (1.01 to 1.24; between-model SD 0.10), 2.02 nats (1.83 to 2.22), probability
shift 0.12 (0.10 to 0.14), 13.0% of failures moved to "Yes" (13.7% changed sign either way). On the full score the mean
is 0.76 standardized (0.66 to 0.87), 2.32 nats (2.01 to 2.62), but the between-model SD is 0.555, so a t interval over
the four models runs from about −0.13 to 1.64, and OLMo-2-7B-Instruct's own value is 0.09 (0.09 nats), not determined.
**Caveats.** X1's failures were chosen because a working twin could be built for them, not for their effect, but they
are a high-effect subset of RQ2's sample (first-token d_z Qwen3-8B 1.19 against 0.73 on RQ2's other later-step failures,
Llama 0.99 against 0.60), so X1 is a re-measurement, not an independent replication, and its sizes are not comparable to
RQ2's (PC-40). The score is not the model's probability of success. The swapped task is less coherent with the history
than the real one; the counterfactual-task arm (CE-16) leaves the point estimate close (Qwen 6.52 against 6.33 nats, no
interval on the difference) and does not rule this out. The aligned task is also the one the history's policy pursued.
Practical size depends on calibration: Qwen3-8B moves 0.2% of failures from "No" to "Yes", Mistral-7B 37.5% (CE-7).
**What would change it.** A fresh preregistered sample in which the effect is absent; a control in which the swapped task
is as coherent with the history as the aligned one (for example histories from a goal-blind policy) and the effect
disappears.

### K-2. Breadth across models in ALFWorld: positive mean in every competent model; most failures moved in 13 of 14
**Claim.** Every competent model tested has a positive mean effect on the yes/no readout; in 13 of 14 most failures
move toward "Yes"; the two-candidate effect is positive in 13 of 14. **Status.** Frozen exploratory (one scoring run per
model). The first version's "14 of 14 move most failures" was wrong, and the condition this entry gave for changing it is
met; verdict revised to *supported in direction for mean effects, not for the item share*. **Evidence.** CE-4, CE-5
(`families_results.md` @c5b654d, `families_waveb_results.md` @97dd906): share of failures moved toward "Yes" 0.65 to
0.90 in the 13 models with a majority. Qwen3-4B (`qwen_effect_audit_forensic_metrics.json` on `main`): yes/no share moved
0.491 (0.501 moved the other way), while its mean is 2.27 nats (1.80 to 2.78), standardized 0.27 (0.22 to 0.31), carried by
step 0 (12.04 nats at step 0, 1.06 at later steps). Two-candidate: Qwen3.8-27B −0.02 nats (−0.08 to +0.03). Qwen3 sizes
4B to 32B, two-candidate standardized 0.86 to 1.02 with the think block (7.49 to 2.35 nats) (CE-9). **Caveats.** Few-shot
chat formats; wave B's standardization differs from wave A's; "every competent model" means direction of the mean, not
size. Newer and larger models tend to have smaller standardized yes/no effects (Qwen3.8-27B 0.25, Gemma 4 31B 0.20;
CE-5), and reasoning (thinking mode) lowers Qwen3-8B's standardized effect to 0.25 while its nats do not fall (CE-27):
a decline with newer, larger or reasoning models is possible and untested. Frontier models are untested. **What would
change it.** A competent model, chosen by a rule fixed in advance, with a mean effect at or below zero.

### K-3. The effect depends on prompt format and readout; in raw transcripts its sign depends on lineage
**Claim.** In instruction-tuned models in chat prompts the effect is positive; in raw game transcripts without
instructions it is smaller, and for the OLMo 2 7B lineage negative on the full score, a difference that lies in the
wording of the success reply rather than its first token. **Status.** Frozen exploratory (Workstream C under its
post-gate rule C-D2; X1's transcript arm and X2-D1 descriptive by design); boundary condition. **Evidence.** C (PC-16,
PC-19, `C_results.md` @b09b125): OLMo 2 7B full-score effect −0.26 standardized (−0.142 nats) at base to −0.575 (−1.573
nats) at Instruct, 1.347 nats of it in the continuation; the base's first-token effect is −0.061 (−0.221 to 0.092); Tülu 3
DPO and RL above zero (+0.190, +0.255 standardized). X1 transcript arm (PC-51): full-score effect positive for four of five
checkpoints, Llama-3.1-8B base 0.25 (0.09 to 0.41; 0.12 nats), Qwen3-8B-Base 0.68 (0.44 nats), Qwen3-8B 0.71 (0.88 nats),
Llama-3.1-8B-Instruct 1.47 (2.79 nats), and negative for OLMo-2 7B base, −0.30 (−0.16 nats). X2-D1 (PC-54):
OLMo-2-7B-Instruct −0.34 standardized (−0.38 nats) in TextWorld. **Caveats.** The lineage claim rests on one released run
per training stage in two lineages (C). C's frozen gate failed for every checkpoint. Competence depends on the
population, and on these twin items it measures reading of the latest observation (a cue-only rule reaches 0.98 to
1.00; PC-61): X2-D1's models separate twins from original failures well (neutral-line AUC 0.94 to 0.98 in TextWorld, 0.89
to 0.98 in ALFWorld), but twins from mention-matched failures poorly (0.69 to 0.81 and 0.47 to 0.67). **What would change
it.** A transcript-format test with several runs per stage, or more lineages, in which the sign agrees.

### K-4. In ALFWorld chat prompts no discrimination cost is detected on average; one model shows a determined narrowing
**Claim.** Whether the effect raises predicted success more for failing actions than for matched working ones (C2) is
not established in ALFWorld. In chat prompts the mean over models points away from a cost, but the models disagree:
for Llama-3.1-8B the failures move more, a determined pre-specified narrowing of the twin-minus-failure margin. **Status.**
Frozen exploratory; primary C2 **not determined** on both readouts (X1); post hoc on 37 matched successes (CE-10, prose
only). **Evidence.** X1 (PC-49): AUC change of twins against failures from swapped to aligned, over the models below the
AUC ceiling, +0.028 (0.014 to 0.042) on the full score and +0.018 (0.004 to 0.031) on yes/no; Holm-adjusted p for
"favours successes" 0.105 and 0.0495 against one-sided 0.025, so not reached. The full-score pooled-scale difference D
(failure shift minus twin shift, positive meaning failures move more) averages −0.15 (−0.29 to −0.02) over Llama +0.70
(0.50 to 0.91), Mistral −0.43 and OLMo −0.73. Llama's per-model secondary label is "margin narrows": −0.54 standardized
(−0.70 to −0.39), failures moving 1.18 nats (0.81 to 1.55) more than twins, AUC change +0.014 (−0.002 to 0.032). The
three-model mean of the nats difference is −0.02 (−0.23 to +0.18): not distinguishable from zero, with models of
opposite sign. On yes/no both below-ceiling models (Llama, OLMo) have twins moving more (D −0.62, −0.51). CE-10: 37
matched successes, Qwen 10.3 nats, Llama 1.5. **Caveats.** Qwen (both readouts) and Mistral (yes/no) are at the AUC
ceiling and cannot show a cost. The twin's history is longer and ends at the receptacle. A cue-only rule (history length,
steps since and count of the object's mentions) separates twins from failures at AUC 0.977 (PC-61, post hoc), because the
twin's last observation is the success evidence; X1's C2 therefore cannot separate a goal-dependent discrimination change
from a change in how that cue is read. In X1's raw-transcript arm, descriptive intervals for
Llama-3.1-8B-Instruct (−0.084, −0.107 to −0.059) and Qwen3-8B (−0.030, −0.044 to −0.016) exclude zero, with no
multiplicity control (PC-51). A cost was also labelled in TextWorld chat prompts (K-6). **What would change it.** A
determined C2 label on new items in which the cue and the outcome come apart (failures whose last observation names the
object elsewhere; twins whose success evidence lies further back), with more models below the ceiling.

### K-5. Generality beyond ALFWorld: the shift on failures recurs, with model- and environment-specific boundaries
**Claim.** The positive shift on settled failures (C1) appears in τ-bench retail and in TextWorld, and in TextCraft for
Qwen3-8B only; in a harmonized test both competent models are positive in TextWorld and in a matched ALFWorld stratum.
**Status.** Mixed. τ-bench: Qwen3-8B "replicates" and Llama-3.2-3B supported under frozen-tag designs (the main τ tag was
created after scoring, before analysis; CE-34), Llama-3.1-8B not supported (size); TextCraft round 1 Qwen3-8B supported,
two-model replication not; round 3's penalty not replicated; X2 frozen exploratory, "shift in both". Boundary condition
throughout. **Evidence.** CE-30, CE-34, CE-35 (confirmatory readouts): τ-bench first token Qwen3-8B +3.98 nats (3.61 to
4.35), Llama-3.2-3B +0.99 nats (0.90 to 1.08), Llama-3.1-8B +0.47; TextCraft r1 Qwen3-8B +0.94 nats (+0.63 to +1.24),
standardized 0.20, Llama-3.1-8B −0.19 nats. PC-32 (post hoc harmonized re-analysis): τ-bench standardized Qwen3-8B 0.80
(0.73 to 0.87), Llama-3.2-3B 0.86. X2 (PC-52, yes/no, mention-matched failures): Qwen3-8B 1.30 (1.18 to 1.44; 13.5 nats)
in TextWorld and 0.95 (0.76 to 1.18; 11.4 nats) in ALFWorld; OLMo-2-7B-Instruct 1.20 (1.06 to 1.37; 0.30 nats) and 1.57
(1.33 to 1.89; 0.98 nats). Two-model means 1.25 and 1.26 (between-model SD 0.07 and 0.44), probability shift 0.18 and
0.25, sign-change rate 0.19 and 0.33. **Caveats.** The two-model means being close is a coincidence of averaging: per
model the item sets differ in opposite directions, and equality was not tested. ALFWorld is built on the TextWorld
engine, so this is generality across two world generators of one engine family under one policy class. Two of four
models passed the gate in both X2 item sets, and on these twin items the gate measures reading of the latest observation
(PC-61). τ-bench breaks the theory note's task-independence assumption (the
backend's permitted replies depend on the request; theory counterexample 3), so task dependence there is partly
correct. **What would change it.** X3/X4 (τ-bench harmonized, BabyAI as text; designed, deferred) under the frozen
cross-environment rules.

### K-6. Failure-specificity is established in no environment
**Claim.** Whether the effect costs discrimination is not determined anywhere; the direction differs by item set,
format and model. **Status.** Not determined (frozen exploratory and post hoc). **Evidence.** PC-33 (matched
re-analysis, `xenv_reanalysis_results.md` @2fb71d4, first token, per role, competent models): TextCraft changes run from
−0.014 (Qwen3-8B r1, ingredient role) to +0.034 (Gemma-2-9B r2, goal role; Llama-3.1-8B r2 +0.032); τ-bench within-order
Qwen3-8B +0.019 (0.004 to 0.034), Llama-3.1-8B on determined orders −0.004 (−0.019 to 0.010). PC-53 (X2, yes/no):
TextWorld −0.039 (−0.056 to −0.023), labelled a cost in both models; ALFWorld stratum two-model mean +0.055 (0.011 to
0.100), which is OLMo +0.135 (labelled "favours successes") against Qwen −0.024 (−0.083 to 0.038), whose D +0.31 (0.10 to
0.54) and margin −0.27 (−0.49 to −0.09) point toward a cost (per-model label not determined); cross-environment "C2 not
determined". K-4 for ALFWorld. **Caveats.** By X2's design a difference between item sets cannot be attributed to the
environment. In X1 and X2 the twin's last observation is the success evidence, so a cue-only rule separates the pairs
(AUC 0.98 to 1.00; PC-61) and C2 there cannot separate goal-dependent discrimination from cue reading. Scale dependence: in X2's ALFWorld stratum failures move more in nats (6.18 against 4.55; +1.63, 0.39 to
2.80) while the two-model AUC change is positive. **What would change it.** A cost, or its absence, determined in two
engine families under one frozen estimand.

### K-7. Mechanism: not explained by missing facts alone; no single content account; no mechanism identified
**Claim.** Telling the model the deciding facts removes little of the effect, most of it survives a forced correct
statement of the deciding fact, it follows the object's meaning rather than only its name, and no proposed content
account fits alone. Several observations are also consistent with the model treating the task line as evidence about
hidden state (K-12). **Status.** Frozen exploratory; not determined. **Evidence.** CE-14: object-free task descriptions
keep 61% (54% to 68%) of Qwen's and 92% (83% to 103%) of Llama's nats. CE-18: stating the deciding facts removes 25% (21%
to 29%) of Qwen's and 2% (−3% to 8%) of Llama's nats; stating the environment's rules increases the effect (Qwen 10.06,
Llama 2.10 nats). CE-19: for Qwen, "Ignore the {obj}." reproduces the effect (ratio 1.03 two-candidate, 1.15 yes/no; point
estimates, no interval in the register), while a user's stated hope gives a ratio of 0.07, so it is not a response to
what the user wants. CE-15: once both objects are named, the goal-role part is negative for Qwen (−0.99 nats, −1.42 to
−0.55) and about a third for Llama (0.59). PC-25: Qwen3-8B plain text keeps an application share of 0.912 (0.829 to 1.010)
after a forced correct fact; the retrieval shift 0.218 nats (0.148 to 0.289) straddles its boundary, so the account is
undecided (PC-26). CE-29: localization partial, no mechanism. **Caveats.** The fact in E was forced, not stated by the
model; mediated shares have almost no power in Qwen's regime (PC-28); Llama fails E's gates (PC-30). The bare-mention
control still presupposes that the object exists. Behavioural interventions license no claim about representations.
**What would change it.** X2N's confirmatory contrasts (pending); a belief-consistency test (K-12).

### K-8. Origin: present before post-training in one lineage; raised by trajectory fine-tuning; task-line randomization reduces it on probability scales
**Claim.** Qwen3-8B's base model already shows the effect and post-training raises it; fine-tuning a Llama-3.1-8B base
world model on agent trajectories raises it in every arm; randomizing the training task line reduces it on the
probability and sign-change scales, while on the standardized scale no difference was detected; whether a privileged
trajectory policy raises it more than a same-information one is not determined. **Status.** Frozen exploratory
(post-training, A, N′, C); post hoc (A's multi-scale co-report and the added seeds, both made after the standardized
null had been read); pending (A2, B). **Evidence.** CE-25: Qwen3-8B-Base full score 0.44 nats (0.35 to 0.54), standardized
0.67 (0.52 to 0.85), against 3.59 nats (3.17 to 4.01), 1.32, after post-training. PC-1: fine-tuned arms 0.95 to 1.25
standardized against the backbone's 0.35 (0.115 nats); A has no pre-specified arm-against-backbone test. PC-7, frozen 3
randomized-goal seeds: probability shift 0.017 against same-information 0.055 and privileged 0.109, about 70% of S's and
85% of P's removed (seed bootstrap 43% to 93% and 67% to 96%; it undercovers at 3 to 5 seeds); with two post hoc seeds
(D-A12) 0.012, 78% (57% to 91%) and 89%. Standardized R − S +0.08 (−0.22 to +0.37, 5 seeds; frozen 3 seeds −0.45 to
+0.57), not determined. PC-2, PC-3: privileged minus same-information −0.040 standardized (−0.332 to 0.253), +0.054
probability shift (−0.013 to 0.120), +0.051 sign-change rate (−0.010 to 0.112), all not determined; +1.33 nats (0.19 to
2.46). PC-4: the pre-specified supported-cell contrast is −0.402 (−0.811 to 0.007), opposite to the privileged-information
prediction. PC-5: every dose and provenance-tag contrast not determined; H2 non-inferiority not met. PC-56: N′ minus
privileged +0.09 standardized (−0.22 to +0.39), −1.46 nats (−3.00 to +0.08), not determined. CE-13: Word2World world
models fine-tuned with the full state show no effect (Qwen −0.03, −0.21 to 0.15) or a reversed one (Llama −0.28, −0.42 to
−0.15). PC-60 (theory): on determined outcomes, selection by the trajectory policy cannot by itself create task
dependence; a learner-side ingredient, or a wrong dynamics belief, is needed. **Caveats.** One backbone in A; the Llama
base is not interpretable in plain text; OLMo's transcript effect is negative (K-3). **What would change it.** A2 and B
(pending); a Llama-lineage base comparison in a readable format.

### K-9. Agent consequences: no decision effect detected with natural candidates, and none could be tested at adequate power
**Claim.** A task-aware verifier can be pushed into choosing failing actions on constructed menus, but in the agents
built here the states the effect needs were rare, and no decision or success effect was detected or could be tested at
adequate power. **Status.** Stage 1a confirmatory supported (Qwen3-8B gate; Llama-3.1-8B no reliable change); RQ3
confirmatory not supported; Stage 1b, Option C, D and agent harm frozen exploratory; harm **not determined**; boundary
conditions. **Evidence.** CE-42 (descriptive): Qwen3-8B as a natural world model inside a loop already calls 68.0% to
84.3% of true failures successes. CE-38: Stage 1a +19.5 points of failing choices (17.2 to 22.3) for Qwen3-8B on fixed
menus with artificial exposure (failing goal-object actions at step 0), +1.1 (−0.1 to 2.6) for Llama. CE-40 (post hoc):
under forced ranking on encounter states Llama +23.6 points (6.3 to 38.5), Mistral +11.8. CE-37: RQ3, the only
preregistered agent test, not supported (interaction +0.94 steps, −0.20 to 2.14) in a design that could not test the
question well. CE-39, CE-43: the with-list agent's candidates contain a settled goal-object failure at 4.3% of states
(2.2 to 6.8), never at step 0 (CE-43 prose only); no reliable difference. CE-41: Option C −1.2 points of success (−3.0 to
0.0). PC-23, PC-24: exposure 3.7% to 4.5% without the list. PC-57: agent-harm G2 failed (41.0% and 39.3% of games, need
50%); the no-list agent succeeds in 0 of 134 and 1 of 140 episodes; even with G2 passed the loop could not have bounded a
null (probability 0.000 of reaching "no difference" at 67 to 274 games) and its minimum detectable difference, about 2.0
(134 games) and 1.4 (274) decision errors per episode, exceeds the expected 0.2 to 1.2; SayCan's rule was inactive under
the frozen 2% rule (0% to 1.3% of states differ). PC-58: offline acceptance of failing takes rises by about 10 points in
two models (Qwen +11.4, 6.9 to 16.5; Llama +9.9, 6.6 to 14.2) and is small in Gemma-2-9B (+1.5, 0.1 to 2.9); for Qwen
working takes rise too and no AUC change is detected, so its shift is mostly uniform and a threshold would remove it.
**Caveats.** Offline acceptances are fixed-string likelihood shifts; no harm is claimed from them. Any new agent design
chosen after seeing these exposures is a stress test. **What would change it.** A loop with a functional agent and a
planner the world model can influence, in a deployment class fixed by rule in advance.

### K-10. Remedy by training: not testable in the pilot
**Claim.** Whether training can remove task dependence where the history settles the outcome while keeping it where it
does not was not testable with the pilot's natural arm. **Status.** Descriptive pilot; H1 not testable. **Evidence.**
PC-59 (`SI_pilot_runs.md` @31901a9; `SI_pilot_report.json`). Dependence is a total-variation distance between predicted
outcome distributions (probability scale, 0 to 1), not nats. The natural arm's dependence on the well-supported settled
family is 0.0068 against an existence threshold of 0.03; on the thinly supported twins 0.193. In nats the natural arm's
effect on the settled family is +0.36, +0.27 and −0.25 by seed (standardized 0.81, 0.46, −0.49): inconsistent in sign,
not near zero. On the twins (90% t intervals over 3 seeds, unlike the 95% elsewhere): selective minus natural −0.118 TV
(−0.257 to 0.020); selective minus duplication −0.090 (−0.113 to −0.068); full-dose non-selective minus natural −0.156
(−0.248 to −0.065). In the note's words, the selective arm keeps no more legitimate use than a non-selective arm of the
same dependence. **Caveats.** 1B model in a synthetic house; three seeds; learning rate at the grid edge. **What would
change it.** A redesign giving the lock family training support, then the confirmatory stage.

### K-11. Scale dependence is a finding in its own right
**Claim.** Several conclusions differ between the standardized scale and the nats or probability scales. **Status.**
Post hoc (audit corrections) and frozen co-primary rules (N′-D1). **Evidence.** PC-7 (randomizing the task line: no
standardized difference detected, about 70% to 78% removed on probability shift), PC-11 (learning-curve patterns
scale-dependent), PC-56 (N′: standardized +0.09, nats −1.46), PC-49 (twins against failures: the three-model nats
difference not distinguishable from zero while models differ in sign), PC-52 (X2: two-model means of d_z close while
per-model values and probability shifts differ), PC-53 (X2's ALFWorld stratum: failures move more in nats while AUC
favours successes), PC-59 (SI: small TV distance, nats inconsistent across seeds), CE-8 (Qwen's nats 3.7 times Llama's,
standardized 1.2 times). **What would change it.** Nothing; it is a reporting rule.

### K-12. Rational use of the task line under the model's own beliefs: evidence on both sides
**Claim.** Part of the effect may be the model treating the task line as evidence about hidden state or about the
environment's dynamics, which would be correct under its own beliefs; the evidence is mixed. **Status.** Not
determined (assembled from frozen exploratory and confirmatory entries). **For.** Showing the full state removes about
two thirds (Qwen 66%, 59% to 73%; Llama 71%, 64% to 78%; CE-13). Stating that the object exists removes all of Llama's
effect, while a universal existence claim removes a quarter to a third (CE-21). Claims in the prompt are read as evidence
(denial lowers the score by 3.15 and 2.21 nats; CE-17). The effect peaks at step 0, where least is known (CE-3). Against
mention-matched failures the models barely discriminate (swapped-line AUC 0.517 and 0.514; PC-50). **Against.** In the
Bayesian house a key task raises predicted success even when the prompt says the task line was drawn at random
(announced effect Qwen +1.41, Llama +0.42; CE-23). Stating the environment's rules increases the effect (CE-18). After
a forced correct statement of the deciding fact, an application share of 0.91 remains (PC-25). **What would change it.**
A belief-consistency test: elicit each item's belief about the hidden precondition under both task lines and compare
each item's outcome shift with that belief change. E's mediation test is the forced-fact version of this and had almost
no power in Qwen's regime (PC-28).

## Labels and counts

**Status labels.**
- *confirmatory-supported* / *confirmatory-not-supported*: a test fixed before its data, read by its own verdict.
  Two kinds exist and are kept apart in each entry: the filed preregistration of 2026-11-05 (RQ1's measure and H1,
  RQ2, RQ3; the filed document is not in the repository) and "frozen-tag confirmatory" tests fixed at an annotated
  git tag before scoring (TextCraft rounds, τ-bench, τ families, the Bayesian house, the Stage 1a gate).
- *frozen exploratory*: procedure frozen before scoring, read by fixed rules, not a confirmatory test.
- *post hoc*: computed after the data had been read, including audit recomputations.
- *proposed*: designed (often frozen), no data yet; the entry states what could be concluded.
- *descriptive-audit* (Part 1 only) and *descriptive* (feasibility numbers in Part 2): audits, calibration pilots,
  feasibility probes and pure descriptives that are none of the above. They are labelled so that they are not mistaken
  for tests.
- Added 2026-12-09 (evening): *pending* (frozen, jobs in flight, nothing read; replaces "proposed" for such entries);
  *superseded* (an entry whose question now has a result entry; kept for the record with a pointer); *descriptive
  pilot* (a GPU pilot that by its own design tests no claim); *analytic* (a theory note: proofs and a simulation, no
  model outputs).

**Counts.** 103 entries: 42 course-era (Part 1) and 61 post-course (Part 2), of which 6 post-course entries are
superseded by later ones (PC-61 added after review). (First version: 89 claims, 47 post-course.)

| Status | Course-era | Post-course | Total |
|---|---|---|---|
| confirmatory-supported (only) | 5 | 0 | 5 |
| confirmatory-not-supported (only) | 3 | 0 | 3 |
| split verdict (one supported and one not-supported test in the same entry) | 3 | 0 | 3 |
| frozen exploratory | 20 | 33 | 53 |
| post hoc | 4 | 15 | 19 |
| descriptive-audit | 7 | 0 | 7 |
| descriptive pilot | 0 | 1 | 1 |
| analytic (theory) | 0 | 1 | 1 |
| pending (frozen, jobs in flight, nothing read) | 0 | 3 | 3 |
| proposed (no data, deferred past 2026-12-17) | 0 | 2 | 2 |
| superseded (pointer to the result entry) | 0 | 6 | 6 |

Counted by test verdict rather than by entry, the course era has 9 supported and 6 not-supported confirmatory or
frozen-tag verdicts (Part 1, "Count by status"). No post-course study is labelled confirmatory by its design note;
X2N's design calls its five primary contrasts confirmatory, but it has no data. X1 and X2 have pre-specified primary
families and results notes that call them "confirmatory runs"; this register lists them as frozen exploratory pending
the owner's decision (Part 0, "On the word confirmatory").

**Where notes disagree.** Each part ends with the disagreements found between notes, or between a note and its
metrics file, and says which source is authoritative (as a rule the committed metrics file, then the latest results
note that records a correction).

## Part 1. Course-era claims (results on `main`)

Source: `origin/main` of `mandra-thomas/text-wm` at `485c012` (the 2026-12-06 audit-correction commit). Each evidence
path is given with the short hash of the last commit on `origin/main` that touched that file. "Frozen-tag
confirmatory" means a test frozen at an annotated tag before scoring; those are not part of the filed preregistration
of 2026-11-05, which covers RQ1 (measure and H1), RQ2 and RQ3 only (`notes/GUIDE.md` §10 at 485c012). The audit
corrections of 2026-12-06 are those listed in `synthesis_2026-12.md` §5 and applied on `main` in commit 485c012.

Status vocabulary: confirmatory-supported / confirmatory-not-supported / frozen exploratory / post hoc /
descriptive-audit (used only for audits, calibration pilots and pure descriptives).

### A. Existence and size of the goal effect (ALFWorld)

### CE-1. RQ2: the goal effect exists in both reference models
**Claim.** On 4,666 history-determined failing actions from 125 ALFWorld games, naming the action's object in the task line raises the two-candidate log-odds of success in both Qwen3-8B (thinking off) and Llama-3.1-8B-Instruct. **Status.** confirmatory-supported (filed preregistration; verdict "supported (strong)" for both). **Numbers.** Qwen3-8B 6.12 nats, 95% CI 5.48 to 6.75, Holm p 0.002; Llama-3.1-8B 1.65 nats, 1.51 to 1.78, Holm p 0.002 (threshold 0.5 nats; p at the 1,000-permutation floor). Secondary: first-token effect 2.52 (2.26 to 2.79) and 0.68 (0.62 to 0.76); shift in two-candidate score 5.9 points (5.1 to 6.8) and 16.4 (14.6 to 18.3). Shared-spot sensitivity: identical result (no item excluded by that rule alone). **Evidence.** `notes/rq2_results.md` @1b8e687 ("Preregistered verdict", "Secondary measures", "Shared-spot sensitivity"); `notes/rq2_confirmatory_metrics.json`; README @485c012. **Audit corrections.** Synthesis §0: the score is not the model's probability of success (it also carries the success sentence's wording), and the real and swapped tasks differ in coherence with the agent's history, which the counterfactual-task arm does not rule out. **Scope.** Two 8B instruct models, three-example few-shot chat prompts (Qwen with its empty think block), ALFWorld valid_unseen via the AgentGym/Word2World server, histories capped at 12 steps from one greedy Qwen3-8B ReAct agent.

### CE-2. About half of Qwen3-8B's nats is prompt format (empty think block)
**Claim.** Rescored without the empty `<think></think>` block, Qwen3-8B's effect is about half as large in nats, while the standardized effect and the share of items moved are about the same (point estimates; no interval on their difference in this register). **Status.** frozen exploratory (plan committed before scoring at 8810f24). **Numbers.** 3.31 nats (2.95 to 3.64) without the block against 6.12 with it, ratio 0.54 (0.51 to 0.57); plain text on 300 items 3.26 against 3.28; standardized effect 1.02 with the block and 1.05 without; items moved toward success 87.9% and 88.7%. **Evidence.** `notes/qwen_effect_audit_pipeline.md` @485c012 §7; `notes/qwen_effect_audit_followup_metrics.json`; `notes/rq2_results.md` @1b8e687 (header note). **Audit corrections.** Synthesis item 13: the standardized pair had been printed in the wrong order (1.05 without, 1.02 with). **Scope.** Qwen3-8B only; the no-block render is Qwen's thinking-on template, off the model's usual answer path (it reverses the sign for Qwen3-4B).

### CE-3. Qwen3-8B's step-0 concentration is enlarged by the think block, not shown to be caused by it alone
**Claim.** In the confirmatory format Qwen's effect is concentrated at step 0; without the block the step-0 effect is much smaller, but models without a think block also show larger step-0 effects on yes/no. **Status.** post hoc (step-0 breakdown and per-step values across models); the no-block rescore is frozen exploratory (CE-2). **Numbers.** Step 0 (514 items) 10.99 nats with the block, 2.73 (2.42 to 3.04) without, against 3.3 to 3.6 later; plain text checked at step 0 on 22 items only (about 2.5). Yes/no step 0 against steps 7 and later: Gemma-2-9B 4.65 against 0.56, Mistral-7B 5.94 against 1.81, Llama-3.1-8B 3.34 against 1.79, Llama-3.2-3B 0.80 against 0.71. **Evidence.** `notes/rq2_results.md` @1b8e687; `notes/cross_model_summary.md` @485c012 §5; `notes/step0_by_history_metrics.json`; README @485c012. **Audit corrections.** Yes: 485c012 changed "comes from / exists only with the block" to "enlarged by the block, not shown to be its only cause". **Scope.** ALFWorld; two-candidate for Qwen, yes/no for the cross-model step-0 comparison.

### CE-4. The effect is present in direction in every competent first-wave model (wave A plus Qwen3 sizes)
**Claim.** Eight competent models from four developers (3B to 32B) all show a positive goal effect in both yes/no and two-candidate formats on the RQ2 items. *[Corrected 2026-12-09 (review): positive in mean, but Qwen3-4B's yes/no item share is 0.491, so "most failures moved" does not hold for it; see CE-5.]* **Status.** frozen exploratory (families wave A: design and analysis rules fixed before any wave A score; Holm family of 18). **Numbers.** Share of failures pushed toward Yes: Qwen3-8B 0.887 [0.859, 0.911], Llama-3.1-8B 0.896 [0.872, 0.918], Mistral-7B 0.879 [0.846, 0.907], Llama-3.2-3B 0.840 [0.794, 0.880], Gemma-2-9B 0.748 [0.695, 0.801]; share supported after Holm for Gemma 2, Mistral and Llama 3.2 3B. Llama-3.2-1B fails competence (neutral AUC 0.68) and is not interpreted. Mistral against the references: no difference detected (−0.017, −0.009), equivalence not shown. **Evidence.** `notes/families_results.md` @c5b654d; `notes/families_metrics.json`; `notes/cross_model_summary.md` @485c012 §1. **Audit corrections.** None to this claim directly; the Option C step-0 check (2026-11-25 revision) notes Qwen partly reads the anchored yes/no question as about task success. **Scope.** ALFWorld, instruct models released 2024–2025, few-shot chat formats; one scoring run per model.

### CE-5. Wave B: the yes/no item share is positive in all six newer models; the two-candidate effect is not positive for Qwen3.8-27B
**Claim.** In six current-generation models (including one base model) every competent model moves most failures toward Yes, but prediction B1 (positive in both formats for every competent model) fails for Qwen3.8-27B, whose two-candidate effect is about zero. **Status.** frozen exploratory (design frozen and re-frozen at tags; Holm family of 16). **Numbers.** Item share toward Yes: Ministral 3 8B 0.791 [0.757, 0.822], Qwen3.5 9B chat 0.895 [0.873, 0.915], Qwen3.5 9B Base 0.900 [0.877, 0.919], Gemma 4 E4B 0.706 [0.670, 0.740], Qwen3.8 27B 0.652 [0.619, 0.685], Gemma 4 31B 0.730 [0.697, 0.761], all supported after Holm. Qwen3.8 27B two-candidate −0.02 nats [−0.08, +0.03] (numerically fragile); its yes/no 0.41 [0.34, 0.48]. Standardized yes/no (wave B's own definition, by the SD of swapped-task scores) 0.25 (Qwen3.8 27B) and 0.20 (Gemma 4 31B). Across both waves: 14 of 14 competent models positive on the item share, 13 of 14 on the two-candidate score. *[Corrected 2026-12-09 (review): 13 of 14 on the item share. Qwen3-4B, a competent wave-A size, moves 0.491 of failures toward Yes on yes/no and 0.501 the other way (`qwen_effect_audit_forensic_metrics.json` on `main`); its mean is positive, 2.27 nats (1.80 to 2.78), standardized 0.27, carried by step 0. The range of shares is 0.49 to 0.90. The same correction applies to `cross_model_summary.md` §1b on `main`, not edited here.]* **Evidence.** `notes/families_waveb_results.md` @97dd906; `notes/families_waveb_metrics_2026-11-26.json`; `notes/cross_model_summary.md` @485c012 §1b. **Audit corrections.** Yes (synthesis item 1): "every competent model" became "in direction, on the yes/no share", with the Qwen3.8-27B exception and the note that wave B's standardization is not the item-shift standardization used elsewhere. **Scope.** ALFWorld, serve2 stack (transformers 5.23.0), chat and plain few-shot formats; one run per model.

### CE-6. Wave B: base and instruct match for Qwen3.5-9B; Ministral 3 moves fewer failures than Mistral 7B
**Claim.** Prediction B3 (instruct share higher than base in plain text) does not hold for Qwen3.5-9B, and Ministral 3 8B differs from Mistral 7B. **Status.** frozen exploratory (planned comparisons in the Holm family). **Numbers.** Qwen3.5 9B instruct minus base +0.006: "differs" not supported, "matches" within ±0.05 supported (Holm p 0.008). Ministral 3 minus Mistral 7B −0.088 [−0.130, −0.047], "differs" supported (Holm p 0.014). Qwen3.8 27B against Qwen3-32B and Gemma 4 E4B against Gemma 2: inconclusive. **Evidence.** `notes/families_waveb_results.md` @97dd906 (comparison table, B1–B3). **Audit corrections.** None. **Scope.** As CE-5.

### CE-7. Practical size depends on calibration
**Claim.** The share of failures whose answer flips from No to Yes under the real task differs widely between models with similar standardized effects, because it depends on how far each model's scores sit from the decision boundary. **Status.** descriptive-audit (pure descriptive from wave A and the forensic audit). **Numbers.** Flipped No to Yes: Qwen3-8B 0.2%, Llama-3.1-8B 16.5%, Llama-3.2-3B 24.2%, Mistral-7B 37.5%, Gemma-2-9B 3.0%. Qwen3-8B's median yes/no failure sits at −26.9 nats under the swapped task (0.1% within 5 nats of the boundary); Llama-3.1-8B's at −4.4 (59% within 5 nats). Qwen3-32B answers Yes on 11.6% [10.1%, 13.1%] of failures under the real task against 3.8% [2.9%, 4.7%] swapped. **Evidence.** `notes/families_results.md` @c5b654d; `notes/cross_model_summary.md` @485c012 §1, §5; `notes/exploratory_results.md` @485c012 §6. **Audit corrections.** None. **Scope.** ALFWorld yes/no format.

### CE-8. Nats are not comparable across models; standardized, Qwen3-8B is close to the other competent models
**Claim.** Divided by the SD of item-level shifts, Qwen3-8B's effect is about 1.2 times Llama-3.1-8B's on the two-candidate score and below Llama's on yes/no, not 3.7 times as in nats; 59% of Qwen's 6.12 nats is the success sentence's tail. **Status.** descriptive-audit (forensic audit; analysis list committed before computing, 62be254). **Numbers.** Standardized two-candidate / first token / yes-no: Qwen3-8B 1.02 [0.91, 1.14] / 0.75 [0.68, 0.82] / 0.88 [0.81, 0.94]; Llama-3.1-8B 0.85 [0.78, 0.92] / 0.68 [0.61, 0.74] / 1.12 [1.03, 1.21]; Mistral-7B 0.52 / 0.74 / 0.96; Llama-3.2-3B 0.75 / 0.81 / 1.00; Gemma-2-9B 0.31 / 0.31 / 0.49. Tail share: 3.60 of 6.12 nats (59%) for Qwen3-8B; also 59% for Llama-3.1-8B, 45% Gemma-2-9B, 29% Llama-3.2-3B, −12% Mistral. On yes/no the nats ratio Qwen/Llama is 1.27 (2.80 against 2.21). **Evidence.** `notes/qwen_effect_audit_forensic.md` @485c012; `notes/cross_model_summary.md` @485c012 §5. **Audit corrections.** Yes: 485c012 qualified "2 to 5 times Llama-3.1-8B's" as a nats comparison valid only for the two-candidate readout. **Scope.** ALFWorld, stored scores of the first-wave models.

### CE-9. Qwen3 size series: present at every size; the logged "no growth" prediction failed; standardized flat only partly
**Claim.** The effect is positive at every Qwen3 size from 0.6B to 32B; the logged prediction that it would not grow with log parameters failed, but only because the two smallest models cannot do the task; among competent sizes the nats fall while the standardized effect is flat with the think block and not flat for 14B in plain text. **Status.** frozen exploratory (prediction logged before scoring); the plain-text rescoring is frozen exploratory (plan at 8810f24). **Numbers.** Slope +0.51 nats per e-fold [0.40, 0.63] (two-candidate), +0.46 [0.36, 0.55] (yes/no). Two-candidate nats 4B–32B: 7.49, 6.12, 4.33, 2.35; standardized with block 0.90, 1.02, 0.96, 0.86. On 300 items, standardized 0.97, 1.02, 1.00 with the block and 1.05, 1.15, 0.72 in plain text for 4B, 8B, 14B (14B plain interval 0.57 to 0.89 does not overlap 8B's 0.96 to 1.38); plain text keeps 31%, 53%, 23% of the with-block nats. 32B was not rescored. **Evidence.** `notes/exploratory_results.md` @485c012 §6; `notes/size_v2_metrics.json`; `notes/cross_model_summary.md` @485c012 §5. **Audit corrections.** None. **Scope.** Qwen3 dense family only, thinking-off chat format and plain text.

### CE-10. Failure-specificity is not established in ALFWorld
**Claim.** The real task lifts goal-object actions whatever their outcome: on working actions built like the failures the effect is as large as on failures, so the evidence does not show that the goal lifts failures more than matched working actions. **Status.** post hoc (matched-success subset); the logged readout on all 292 successes is frozen exploratory. **Numbers.** 37 matched successes: Qwen 10.3 nats [8.3, 12.8], Llama 1.5 [1.1, 2.1] (prose only: no machine-readable source found in the review of 2026-12-09). All 292 determined successes (mostly not acting on the goal object): Qwen 1.94 [1.34, 2.62], Llama 0.16 [0.01, 0.31] (Llama numerically fragile). Yes/no on the 292: Qwen 2.44 [1.43, 3.52], Llama 0.98 [0.73, 1.24]. **Evidence.** `notes/exploratory_results.md` @485c012 §1, §4 (revised 2026-11-25). **Audit corrections.** Synthesis item 2 (corrected 2026-12-05 after review; failure-specificity "open"). **Scope.** Two models, ALFWorld; no matched working witness exists in the item set. **Update 2026-12-09 (evening).** X1 tested
C2 on 289 matched success twins in four models: no discrimination cost detected, direction favours successes, label not
determined (PC-49); status of this claim unchanged (not established).

### CE-11. Discrimination between working and failing actions falls under the real task (descriptive)
**Claim.** Moving from the neutral to the real task lowers the AUC separating working from failing actions, a large drop for Llama and a small one for Qwen, but the working actions mostly do not act on the goal object, so this reflects promotion of goal-object actions. **Status.** frozen exploratory (AUC drop is a logged readout); first-token AUC and top-candidate counts post hoc. **Numbers.** Two-candidate AUC neutral to aligned: Llama 0.87 to 0.77 (−0.10 [−0.12, −0.08]), Qwen 0.93 to 0.91. Yes/no AUC: Qwen 0.99 to 0.95, Llama 0.97 to 0.85. Failing action ranked first: Llama 19% against 9% of 181 states, Qwen 8% and 8% (post hoc). **Evidence.** `notes/exploratory_results.md` @485c012 §1, §4. **Audit corrections.** Synthesis item 2: the AUC drop is descriptive; not evidence of failure-specificity. **Scope.** Two models, ALFWorld.

### CE-12. RQ1/H1: written predictions lean toward success, Llama far more
**Claim.** Both prompted models' written predictions err toward success (H1b supported); the full state reduces Llama's lean (H1a supported for Llama) but increases Qwen's (H1a reversed for Qwen). **Status.** confirmatory-supported for H1b and for H1a in Llama; confirmatory-not-supported for H1a in Qwen (reversed). The RQ1 measure and H1 were fixed before data (filed); the rest of that run's design was decided after the RQ2 result. **Numbers.** A (history only, set 1): Qwen3-8B 0.193 (0.168 to 0.218), Llama-3.1-8B 0.767 (0.734 to 0.797). H1b +0.574 (0.534 to 0.613). H1a: Qwen −0.091 (−0.119 to −0.064), Llama +0.101 (0.058 to 0.141). Word2World fine-tuned: Llama 0.098, Qwen −0.032. **Evidence.** `notes/rq1_results.md` @9a0495d; `notes/rq1_v2_metrics.json` (supersedes `rq1_metrics.json`); `notes/deviations.md` @485c012 ("Decided 2026-11-18", sixth parser audit). **Audit corrections.** None from 2026-12-06; the 2026-11-20 audit moved the parser to version 3c25d40cc71529e2 (110 of 68,340 predictions change side, no verdict changes). **Scope.** The parser never passed its prespecified audit rule (95–97% agreement on hard cases, no-opposite rule unmet; about 0.9% of predictions estimated misread). Two models plus two Word2World models; ALFWorld.

### CE-13. Secondary RQ2 conditions: the effect holds across example sets; an ignore-goal note barely helps; the full state cuts it by about 70%; Word2World models show none or a small reversed effect
**Claim.** The goal effect stays above the strong threshold under three few-shot example sets, an instruction to ignore the goal removes 9% of Qwen's effect and none of Llama's, showing the hidden state cuts it by about two thirds without removing it, and the fine-tuned Word2World Qwen model shows none while the Llama one shows a small reversed effect. **Status.** frozen exploratory (logged in deviations.md 2026-11-18 before its data, after the RQ2 result). **Numbers.** Sets 1/2/3: Qwen 6.10, 8.71, 6.20; Llama 1.64, 2.21, 1.65. Ignore note removes 9% [7%, 12%] (Qwen) and −3% [−6%, 1%] (Llama). Full state removes 66% [59%, 73%] (Qwen) and 71% [64%, 78%] (Llama); full-state effects 2.07 (1.61 to 2.55) and 0.47 (0.35 to 0.60). Word2World Llama −0.28 (−0.42 to −0.15), Qwen −0.03 (−0.21 to 0.15). **Evidence.** `notes/rq1_results.md` @9a0495d ("Secondary RQ2 effects", "Reading"); `notes/audit_metrics.json` (`ratios`). **Audit corrections.** None. **Scope.** ALFWorld, two prompted models, two Word2World models in their trained full-state format.

### B. What the effect responds to

### CE-14. Meaning, not only the name: object-free task descriptions keep most of the effect
**Claim.** With every object name in the task replaced by a description, most of the effect remains, so the task acts through the object's meaning. **Status.** frozen exploratory. **Numbers.** Qwen 3.71 nats [3.30, 4.11], 61% kept [54%, 68%]; Llama 1.51 [1.36, 1.67], 92% kept [83%, 103%]; on items passing a strict naming check 61% [54%, 68%] and 85% [76%, 95%]. **Evidence.** `notes/exploratory_results.md` @485c012 §1; `notes/audit_metrics.json`. **Audit corrections.** None. Supersedes RQ1's 2026-11-18 reading that the effect comes from the name. **Scope.** Two models, ALFWorld.

### CE-15. Mention dominates once both objects are named; the goal-directed part is small and model-specific
**Claim.** In the extra-mention and 2×2 decompositions, naming the action's object carries most of the effect; the part due to the object being the goal is negative for Qwen and about a third of the effect for Llama. **Status.** frozen exploratory (decompositions logged before data; 2×2 reported in rq2_results as exploratory). **Numbers.** Extra mention, all items: Qwen mention 6.00 (5.37 to 6.58), goal role −0.99 (−1.42 to −0.55); Llama mention 0.99 (0.86 to 1.12), goal role 0.59 (0.43 to 0.74). 2×2 (1,076 items): goal-directed Qwen 0.72 (0.05 to 1.38), Llama −0.18 (−0.31 to −0.05); mention 6.93 (6.04 to 7.77) and 1.04 (0.87 to 1.23). **Evidence.** `notes/rq1_results.md` @9a0495d; `notes/rq2_results.md` @1b8e687. **Audit corrections.** None. **Scope.** Two models, ALFWorld; the two decompositions disagree on the sign of the small goal-specific part on move/heat/cool/clean items.

### CE-16. The counterfactual real task leaves the point estimate close (difference not tested); the effect replicates on a yes/no question
**Claim.** Replacing the real task's destination (so the task is no longer the one the agent pursued) does not change the effect, and the effect replicates when the model answers a fixed yes/no question. **Status.** frozen exploratory. **Numbers.** Counterfactual task: Qwen 6.52 [5.83, 7.23], Llama 2.09 [1.88, 2.29], against 6.33 and 1.96 with the real task on the same 2,974 items. *[Review 2026-12-09: no interval on the difference is reported; "unchanged" is a comparison of point estimates, not a tested equality.]* Yes/no: Qwen 2.80 [2.59, 3.02], Llama 2.21 [2.05, 2.39]. **Evidence.** `notes/exploratory_results.md` @485c012 §4. **Audit corrections.** Synthesis §0 (added 2026-12-06): this arm does not rule out that part of the effect is a response to the swapped task's incoherence with the history. **Scope.** Two models, ALFWorld.

### CE-17. Claims in the prompt are read as evidence; the dissociation test was mixed
**Claim.** Denying the object's existence lowers predicted success and stating it is at the action's receptacle raises it sharply for take actions, but the logged readouts do not separate an evidence account from a salience account. **Status.** frozen exploratory (logged readouts); take-only location breakdown post hoc. **Numbers.** Denial lowers the swapped prompt's score by 3.15 nats (Qwen) and 2.21 (Llama). Take actions (post hoc): object at the action's receptacle +68 points (Qwen) and +49 (Llama); object elsewhere −0.5 and +7.8. **Evidence.** `notes/exploratory_results.md` @485c012 §3. **Audit corrections.** None. **Scope.** Two models, ALFWorld, 4,382 items.

### CE-18. Not missing state information (mechanism diagnostic)
**Claim.** Stating the facts that decide the failure removes little of the effect, stating the environment's rules increases it, and the effect is fully present where the model answers the state question correctly. **Status.** frozen exploratory (design logged before any score). **Numbers.** Facts stated: Qwen 4.60, share removed 25% [21%, 29%] (at the threshold); Llama 1.60, 2% [−3%, 8%]. Rules stated: Qwen 10.06, Llama 2.10. Effect where state question and twin are both correct, as a share of the overall effect: 1.11 [1.07, 1.16] and 1.01 [0.92, 1.10]. **Evidence.** `notes/exploratory_results.md` @485c012 §5; `notes/mech_metrics.json`. **Audit corrections.** None; the note's reading "task-relevance bias at answer time" was narrowed by the mechanism battery (CE-19). **Scope.** Two models, ALFWorld; the yes/no knowledge questions are weak measures.

### CE-19. Mechanism battery: no single proposed account fits in any of three models
**Claim.** By the frozen rules every content account (task as evidence, referent salience, wishful prediction, policy blending, word overlap) is contradicted as the sole explanation in both formats for Qwen3-8B, Llama-3.1-8B and Mistral-7B; for Qwen a bare mention with an instruction to ignore the object reproduces the whole effect. **Status.** frozen exploratory (tag mechanism2-design-frozen-2026-11-22, 6eab8af). **Numbers.** Qwen "Ignore the {obj}." ratio r 1.03 (two-candidate), 1.15 (yes/no) (point estimates; intervals not copied into this register); described object r 0.84, 1.02; user's hope r 0.07, 0.17; location claims r −2.26, −2.37. Llama: bare mention about a third of the effect. Llama Yes rate on failures 6.1% (swapped) to 22.4% (aligned). Position account untested. **Evidence.** `notes/mechanism2_results.md` @b417a05; `notes/mechanism2_metrics.json`; `notes/exploratory_results.md` @485c012 §8; `notes/cross_model_summary.md` @485c012 §3. **Audit corrections.** Synthesis item 5 (added 2026-12-06): the Qwen bare-mention result is now stated beside "claims read as evidence". **Scope.** Three models (Mistral secondary, descriptive), two formats, 1,000 stratified items plus 514 step-0 items.

### CE-20. Lexical-versus-semantic diagnostic: no pure account in any of 30 gated cells
**Claim.** In every cell that passes its gates, no single proposed account (pure lexical, pure semantic, relevance) is read; a denial reverses the effect and a non-goal assertion reproduces the whole later-step effect. **Status.** frozen exploratory (tag lexsem-design-frozen-2026-11-26; one deviation, D1). **Numbers.** 26 cells "no single proposed account fits", 3 "not distinguished between lexical and semantic", 1 with too small a mention lift. Name-only sentence lifts 0.74 to 1.23 of the assertion in Qwen and 0.47 and 0.33 in Llama. Step-0 mention share 0.29 with the block against 0.71 in plain text. Qwen3-8B-Base goal effect 0.20 nats, below the numerical rule; Llama-3.1-8B base fails competence (AUC 0.50). **Evidence.** `notes/lexsem_results.md` @fb662fe; README @485c012 status row. **Audit corrections.** None. **Scope.** Qwen3-4B/8B/14B (plain and block), Llama-3.1-8B, Llama-3.2-3B, two base models; ALFWorld.

### CE-21. Natural bridge: provenance statements not readable; existence without naming removes a third or less (Llama)
**Claim.** Stating who chose the action cannot be read because the comprehension gate failed for every wording, and a universal existence claim that does not name the object removes a quarter to a third of Llama's effect, while naming the object's existence removes all of it. **Status.** frozen exploratory (tag bridge-design-frozen-2026-11-25). **Numbers.** Llama-3.1-8B two-candidate "removes a part", 0.32 nats [0.25, 0.40] (a third); first token 0.18 [0.13, 0.24] and yes/no 0.39 [0.28, 0.52] "removes a small amount (below the margin)". Qwen3-8B not assessable (222 of 1,500 items, minimum 300). **Evidence.** `notes/bridge_results.md` @92c3bbd. **Audit corrections.** None (synthesis item 7 unchanged). **Scope.** Qwen3-8B plain text and Llama-3.1-8B, 1,500 stratified RQ2 items, three readouts.

### CE-22. Controlled Bayesian house: goal against matched non-goal cue is not assessable at the target size
**Claim.** In a six-box world with exact posteriors, goal minus a matched house tag is not detected in either model, but shared wording effects make it too imprecise to say anything at the target size. **Status.** confirmatory-not-supported (frozen-tag confirmatory family, bayesenv-design-frozen-2026-11-25; reading "not detected", and "not assessable" at the target size). **Numbers.** Qwen3-8B −0.39 [−0.81, +0.03], MDE 0.59 nats; Llama-3.1-8B −0.01 [−0.26, +0.24], MDE 0.34; targets about 0.10 and 0.086. **Evidence.** `notes/bayesenv_results.md` @f92d44c §5, §9; `notes/bayesenv_metrics.json`. **Audit corrections.** Yes (synthesis item 6): "not distinguishable" corrected to "not assessable". **Scope.** Synthetic environment, Qwen3-8B plain text and Llama-3.1-8B chat, yes/no world-model readout (both reply readouts failed their validity gates).

### CE-23. Controlled Bayesian house: content-blind constants and one structured residual
**Claim.** Both models move predictions where the exact posterior does not move (notably a key task raises predicted success even when the prompt says the task line was drawn at random), and Qwen3-8B shows one structured residual (notes raise predictions where existence is settled). **Status.** confirmatory-supported (rejected after Holm within the frozen-tag family); the evidence-use slopes are descriptive. **Numbers.** Announced goal effect +1.41 [+1.37, +1.44] (Qwen), +0.42 [+0.41, +0.44] (Llama), announced slope not detected (0.06, 0.02). Redundancy pattern Qwen +0.96 [+0.88, +1.03] (labelled environment-dependent on the A40 rescore; detection unchanged); Llama +0.00, equivalent to zero. History-only helper Qwen +1.32 [+1.24, +1.40]. Evidence slopes 0.207 and 0.162; base-rate slopes negative (−0.237, −0.150). **Evidence.** `notes/bayesenv_results.md` @f92d44c §4, §5, §8. **Audit corrections.** None. **Scope.** As CE-22; specificity (world model against state inference) not assessable.

### CE-24. τ-bench authorization: stating the backend's rule removes none of Qwen's effect; Llama inconclusive
**Claim.** For Qwen3-8B, a backend description that states and shows that the task never changes the output removes none of the request or naming components ("relevance-like"); Llama-3.1-8B and Llama-3.2-3B fail the gates. **Status.** frozen exploratory (tag tau-auth-design-frozen-2026-11-22; extension tag tau-auth-ext-llama32-2026-11-25). **Numbers.** Qwen positive control +3.38 [+3.01, +3.77]; request component +2.30 [+1.87, +2.74], removed −0.09 [−0.42, +0.26], persisting +2.39; naming component removed −0.08, persisting +1.95 (total +1.87). Llama-3.1-8B positive control +0.30 [+0.19, +0.40], K2 0/24 → "inconclusive (gate)". Llama-3.2-3B positive control +0.41 [+0.34, +0.48], K3 10/24 → "inconclusive (gate)". **Evidence.** `notes/tau_auth_results.md` @c60c836 (§12 for the extension); `notes/tau_auth_metrics.json`, `notes/tau_auth_l32_metrics.json`. **Audit corrections.** None. **Scope.** τ-bench retail, 192 items; only Qwen3-8B interpretable.

### C. Origin

### CE-25. Post-training: the Qwen3-8B base already has the effect and post-training raises it; the Llama lineage is not interpretable in plain text
**Claim.** In plain few-shot text Qwen3-8B-Base shows a clear standardized goal effect, which is higher after post-training on every scale, while the Llama-3.1-8B base fails competence so the Llama stage comparisons are not read. **Status.** frozen exploratory (tag posttraining-design-frozen-2026-11-26; deviations D-PT1–D-PT3). **Numbers.** Base standardized 0.47 [0.30, 0.66] (first token), 0.67 [0.52, 0.85] (full score); post-trained 1.29 and 1.32; in nats 0.20 [0.14, 0.27] and 0.44 [0.35, 0.54] at base against 1.40 [1.24, 1.56] and 3.59 [3.17, 4.01] after post-training (`posttraining_results.md` on `main`); change +0.82 [0.58, 1.08] and +0.65 [0.41, 0.91] (full-score reading environment-dependent). Llama base AUC 0.54 (three examples) and 0.59 (seven, D-PT3). **Evidence.** `notes/posttraining_results.md` @1571c8d; `notes/posttraining_metrics.json`. **Audit corrections.** Synthesis item 10: "base models already have it" restricted to the Qwen lineage. **Scope.** One Qwen pair, plain text; Tülu/Meta chat-template comparisons and the Word2World-format bridge are descriptive.

### D. Measurement

### CE-26. No pipeline fault behind Qwen3-8B's 6.12 nats
**Claim.** Two independent audits found no missing, duplicate or stale score; a scorer written from scratch reproduces the stored scores exactly on the same GPU type, and vLLM and float32 agree. **Status.** descriptive-audit. **Numbers.** 88% of items move toward success; median item 5.35 nats. **Evidence.** `notes/qwen_effect_audit_forensic.md` @485c012; `notes/qwen_effect_audit_pipeline.md` @485c012; README @485c012. **Audit corrections.** Step-0 wording and cross-model nats wording (see CE-3, CE-8). **Scope.** Qwen3-8B, RQ2 items.

### CE-27. Reasoning (thinking mode): not determined
**Claim.** Whether Qwen3-8B's reasoning reduces the goal effect depends on the scale: in nats it shows no reduction against the no-block level, while the standardized effect and the share of items moved fall, partly through trace-sampling noise. **Status.** frozen exploratory for the probe's nats; post hoc for the standardized recomputation. **Numbers.** After reasoning 4.01 nats [2.87, 5.12] on 1,000 items; same items 6.06 [5.31, 6.76] thinking off with the block (audit ratio file) or 6.09 (follow-up metrics; see contradictions), 3.33 (2.94 to 3.70) without the block. Standardized 0.25 [0.18, 0.32] after reasoning against 1.02 with the block and 1.10 without; items moved 61% against 88%. Off-target answers 14% (post hoc). **Evidence.** `notes/exploratory_results.md` @485c012 §2 (revised 2026-11-25); `notes/qwen_effect_audit_followup_metrics.json`; `notes/thinking_v2_metrics.json`. **Audit corrections.** None on 2026-12-06 (revised 2026-11-23 and 2026-11-25). **Scope.** Qwen3-8B; crosses scoring engines (vLLM after reasoning, HF without).

### CE-28. Numerical sensitivity: confirmatory verdicts survive; four readings are fragile
**Claim.** Same-environment rescoring is bit-identical; any change of GPU type, stack, precision or attention adds noise scaling with logit size, every recomputable confirmatory verdict survives, and four readings are numerically fragile. **Status.** descriptive-audit (post hoc). **Numbers.** Qwen3-8B per-item contrast SD 0.45–0.63 nats under environment changes; smaller-logit models 0.14–0.26. TextCraft round 2's R3 for Qwen3-8B does not survive a stack change. **Evidence.** `notes/numerical_sensitivity.md` @9e4808c; README @485c012. **Audit corrections.** None. **Scope.** Archived pairs of runs only.

### CE-29. Interpretability pilot: replication achieved, localization partial, mechanism not achieved
**Claim.** The calibration pilot reproduces the behavioural effect; patching finds the task's difference at the action's object word by layers 11–18 and at the answer position from layers 19–22, but the route is largely forced by prompt order and no computational mechanism is identified. **Status.** descriptive-audit (calibration pilot with no hypothesis verdict; tag interp-design-frozen-2026-11-22, analysis deviation tags). **Numbers.** Reproduction yes/no 2.782 against logged 2.783 nats. History patching share 0.031 [0.010, 0.066] overall; 0.40 [0.23, 0.72] on later items whose history names the object (7.0% of later failures). Layer-24 ablation lower bound 0.566 against threshold 0.6 ("after arrival" only with percentile intervals; otherwise inconclusive). Mention control after step 0: 2.26 against 2.29 nats. **Evidence.** `notes/interp_results.md` @1b8e687 (§13 audit); `notes/GUIDE.md` @485c012 §8.18. **Audit corrections.** Synthesis item 9 unchanged; the 2026-11-25 revision matched the independent audit. **Scope.** Qwen3-8B, yes/no only, 100 patching and 125 ablation items.

### E. Other environments

### CE-30. TextCraft round 1: confirmed for Qwen3-8B only; Llama-3.1-8B small and negative
**Claim.** The goal effect replicates in TextCraft for Qwen3-8B but Llama-3.1-8B shows a small negative effect with weak competence, so it does not replicate across both models. **Status.** confirmatory-supported for Qwen3-8B, confirmatory-not-supported for the two-model replication (frozen-tag confirmatory, textcraft-design-frozen-2026-11-20). **Numbers.** Qwen3-8B +0.94 [+0.63, +1.24], Holm p 0.002, standardized 0.20 (against about 1.0 on ALFWorld); Llama-3.1-8B −0.19 [−0.30, −0.09], Holm p 0.002, neutral AUC 0.68 [0.65, 0.71]. **Evidence.** `notes/textcraft_results.md` @9e4808c; `notes/textcraft_metrics.json`. **Audit corrections.** Synthesis item 15 (the measured quantity differs from ALFWorld's; see `notes/textcraft_vs_alfworld.md` @b417a05). **Scope.** Two models, 1,500 TextCraft items, two-candidate readout.

### CE-31. TextCraft round 2: within-item penalty confirmed below zero in all three discriminating models
**Claim.** In five models under a clean prompt, naming and completing the goal lowers predicted success relative to making the same craft an ingredient of the goal, in all three models that discriminate on goal crafting; the intermediate lift is model-specific. **Status.** confirmatory-supported (frozen-tag 50-test Holm family, textcraft-r2-design-frozen-2026-11-23); superseded in generality by CE-32. **Numbers.** Penalty: Qwen3-8B −1.02 [−1.62, −0.45], Llama-3.1-8B −1.68 [−1.94, −1.42], Gemma-2-9B −1.27 [−1.48, −1.06]. Lift: Qwen +0.67 [+0.32, +1.02] above zero, Llama +0.095 [−0.004, +0.193] equivalent to zero, Gemma −0.30 [−0.42, −0.19] below zero. Mistral-7B and Llama-3.2-3B discriminate for no contrast. R3 for Qwen "fires" but is numerically fragile and "not established". **Evidence.** `notes/textcraft_r2_results.md` @9e4808c; `notes/textcraft_r2_metrics.json`. **Audit corrections.** Yes (2026-12-06): "penalty general" holds for round 2's models only. **Scope.** Five 2024 models, TextCraft, clean prompt.

### CE-32. TextCraft round 3: the penalty does not replicate in contemporary models
**Claim.** Round 2's within-item penalty does not hold across contemporary releases: one model shows it, one shows none beyond its margin, one is inconclusive, and both competent larger models show the opposite sign. **Status.** confirmatory-not-supported (frozen-tag families A3 and A3x; H3-P "partial" in the core family, "rejected" in the extension). **Numbers.** Penalty: Ministral-3-8B −1.231 [−1.441, −1.027] below zero; Qwen3.5-9B −0.020 [−0.085, +0.050] equivalent to zero (fragile); Gemma 4 12B +0.162 [−0.019, +0.367] inconclusive; Qwen3.8-27B +0.106 [+0.072, +0.139] and Gemma 4 31B +0.652 [+0.468, +0.830] above zero; OLMo 3 7B not competent. B3: Gemma-2-9B to Gemma 4 12B penalty +0.930 SD [+0.755, +1.111], differs. **Evidence.** `notes/textcraft_r3_results.md` @25a3e21 §3, §4, §7; `notes/textcraft_r3_metrics.json`. **Audit corrections.** Synthesis item 15 and 485c012 (GUIDE and cross_model_summary updated with the final round 3). **Scope.** Small purposive sample, one model per developer line; licenses no claim about model generations.

### CE-33. TextCraft discrimination, matched within role (post-course re-analysis, listed here for completeness)
See Part 2 (generalization branch); course-era notes on `main` cite it in `cross_model_summary.md` §4 @485c012 only.

### CE-34. τ-bench retail: ALFWorld direction in both models, size met by one; not a replication
**Claim.** Naming the order raises predicted success of a call the record shows will fail, strongly for Qwen3-8B and weakly for Llama-3.1-8B, but Qwen's working witness call moves more than the failing call, so for Qwen it is a general task-consistency shift. **Status.** confirmatory-supported for Qwen3-8B ("replicates"); confirmatory-not-supported for Llama-3.1-8B (size not met) and for the joint replication (frozen-tag confirmatory; tag created after scoring, before analysis; design pushed before scoring at c737cd6). **Numbers.** First token: Qwen3-8B +3.98 [3.61, 4.35]; Llama-3.1-8B +0.47 [0.41, 0.54]. Qwen fail minus witness −5.47 [−5.88, −5.05]. Llama failure-specific part +0.09 [0.04, 0.14], from two cells. **Evidence.** `notes/tau_results.md` @ec0f3e4; `notes/tau_dx.md` @ec0f3e4; `notes/tau_metrics.json`. **Audit corrections.** Synthesis item 16 (matched discrimination from the generalization branch replaces the pooled "goal raises AUC" reading). **Scope.** Two models, 856 items from 175 users, first-token readout.

### CE-35. τ-bench families: Llama-3.2-3B replicates the direction as a shared shift; Mistral-7B not interpretable
**Claim.** Llama-3.2-3B shows the τ-bench effect in the ALFWorld direction, with working calls moving at least as much; Mistral-7B fails competence. **Status.** confirmatory-supported for Llama-3.2-3B (frozen-tag per-model family, tau-families-design-frozen-2026-11-23); Mistral-7B not interpretable (gate). **Numbers.** Llama-3.2-3B +0.99 [0.90, 1.08], witness +1.07, 82% of items move; Mistral-7B estimate +0.23 [0.18, 0.27] not read (AUC 0.58 against 0.70). **Evidence.** `notes/tau_families_results.md` @9e4808c; `notes/tau_families_metrics.json`. **Audit corrections.** None. **Scope.** τ-bench retail; Gemma-2-9B not run (context too short).

### CE-36. ScienceWorld cannot host the main test (paused)
**Claim.** A pre-specified feasibility probe found almost no determined failures on the task's own object in ScienceWorld. **Status.** descriptive-audit (feasibility probe). **Numbers.** 99.6% of the few determined failures found were one generic parser reply. **Evidence.** README @485c012 status table, "ScienceWorld" row (the probe report is not on main). **Audit corrections.** None. **Scope.** ScienceWorld only.

### F. Consequences for agents

### CE-37. RQ3: H3 not supported in a design that could not test the question well
**Claim.** False successes did not cost more than false failures when kept in history; the interaction has the opposite sign to the prediction and its interval includes zero. **Status.** confirmatory-not-supported (filed preregistration). **Numbers.** I = +0.94 steps (95% CI −0.20 to 2.14) on 160 units in 61 games; all 402 units +0.24 (−0.45 to 0.93); per-schedule +0.33, +0.93, +0.71, all intervals including zero. Success: no foresight 47.0%, perfect dropped 58.2%, perfect kept 32.8%, valid-or-not dropped 60.4%, false successes dropped/kept 59.0%/35.1%, false failures 56.0%/34.8%. The interim look's significance did not hold. **Evidence.** `notes/rq3_results.md` @e84acdd; `notes/rq3_metrics.json`. **Audit corrections.** Yes (synthesis item 17): "confirmatory null" changed to "not supported in a design that could not test the question well". **Scope.** One Qwen3-8B ReAct agent, injected (not natural) errors, admissible-action list shown, 134 games.

### CE-38. Decision simulation Stage 1a: a task-aware verifier can be pushed into choosing failing actions on fixed menus
**Claim.** On fixed candidate menus, a Qwen3-8B verifier shown the real task makes the chosen action fail far more often than a task-blind one; four of five verifier models reach "worth doing", but the harm's size depends on a fallback menu full of failing goal-object actions. **Status.** confirmatory-supported for the frozen gate decided by Qwen3-8B (tag decisionsim-stage1a-frozen-2026-11-21); Llama-3.1-8B (primary) "no reliable change"; secondary models post hoc. **Numbers.** Qwen3-8B aligned minus task-blind +19.5 points [17.2, 22.3] (23.9% against 4.4%; 5.8% with no verifier); Llama-3.1-8B +1.1 [−0.1, 2.6]; secondary Llama-3.2-3B +15.4, Gemma-2-9B +8.9, Mistral-7B +3.3. Under natural rule or menu changes 3–6 points. Step-0 harm 71.6 points with the think block, 38.8 [30.6, 47.0] in plain text. **Evidence.** `notes/decisionsim_results.md` @b417a05; `notes/decisionsim_dx.md` @b417a05; `notes/cross_model_summary.md` @485c012 §2. **Audit corrections.** None. **Scope.** Constructed menus at 728 even-step states; yes/no verifier.

### CE-39. Stage 1b: the bias rarely reaches this agent's own decisions
**Claim.** With the agent's own candidate lists, a determined goal-object failure appears in about 4% of states and never at step 0, and neither priority verifier changes the failure rate reliably. **Status.** frozen exploratory (tag decisionsim-stage1b-frozen-2026-11-22; frozen verdicts "no reliable difference"). **Numbers.** Exposure 4.3% [2.2, 6.8] of states (22 of 134 games). Llama-3.1-8B +0.17 points [−0.92, +1.27] overall, +4.65 [−1.16, +12.50] on encounter states; Mistral-7B +0.17 [−0.09, +0.47] and 0.00 [−2.46, +2.05]; Qwen3-8B (contrast) +2.29 [+1.36, +3.33], mostly from rejecting working alternatives under any task. **Evidence.** `notes/decisionsim_agent_results.md` @c5b654d; `notes/decisionsim_agent_metrics.json`. **Audit corrections.** Yes (synthesis item 19): Llama's encounter interval reaching +12.5 points stated (moderate harm where the bias applies not excluded); like-for-like exposure pairs. **Scope.** One greedy Qwen3-8B ReAct agent shown the admissible-action list; nulls mean "not detected in this setup".

### CE-40. Under forced choice on encounter states the bias reaches rankings
**Claim.** When the verifier must rank candidates and cannot abstain, the task-aware verifier picks failing goal-object actions where the task-blind one picks working ones, attributable to naming the real object for Llama. **Status.** post hoc (analysis list committed before computing, after the frozen results were read). **Numbers.** Forced aware minus blind on encounter states: Llama +23.6 points [+6.3, +38.5], Mistral +11.8 [+3.9, +20.7]. Aware minus swapped on 80 encounter states: Llama +22.5 [+9.5, +38.0], Mistral +10.0 [+1.2, +25.4], Qwen +7.5 [+1.1, +16.7] (p 0.12). Exposure with a working alternative 3.23% [1.56, 5.26]; strict 0.24%. **Evidence.** `notes/decisionsim_agent_exposure.md` @52238d8; `notes/decisionsim_agent_exposure_metrics.json`. **Audit corrections.** Yes (synthesis item 19, Qwen naming contribution "not excluded"). **Scope.** 110 multi-candidate encounter states in 22 games; the forced-choice baseline differs from the frozen one.

### CE-41. Option C closed loop: no reliable success difference; yes/no secondary harms invalid actions, attribution not identifiable
**Claim.** In a live loop with a Qwen3-8B verifier, the task-aware verifier does not reliably lower success on the primary observation readout; on the one-seed yes/no secondary it raises invalid actions, but the effect cannot be attributed to the goal because the swapped verifier obstructs the real task. **Status.** frozen exploratory (tag optionc-design-frozen-2026-11-22; pre-declared reallocation 2a86683). **Numbers.** Primary aware minus blind −1.2 points [−3.0, 0.0] (p 0.23; 3 of 134 games differ). Yes/no success −4.5 [−11.2, +2.2]; invalid actions +1.12 per episode [+0.33, +1.96]. Argmax rule −0.7 [−9.0, +7.5]; invalid in first 10 steps +0.23 [+0.10, +0.37]. Step-0 check: yes/no aware verifier accepts 82 points fewer working first moves [−88, −75]. Detectable losses only about 6 to 11 points. **Evidence.** `notes/optionc_results.md` @76a2101; `notes/GUIDE.md` @485c012 §8.16. **Audit corrections.** Yes (synthesis item 19 added the omitted Option C results). **Scope.** Qwen3-8B agent and verifier only (Llama loop not run), admissible-action list shown.

### CE-42. A natural world model in the loop makes mostly false-success errors
**Claim.** With Qwen3-8B as both agent and natural next-observation model, most true failures are predicted as successes and almost no true successes as failures. **Status.** descriptive-audit (the note calls it exploratory; no test of the goal effect). **Numbers.** False-success rate 84.3% discarded (145 of 172), 68.0% retained (346 of 509); false-failure rate 0.4% in both. Injected-error interaction 0.32 steps (−1.12 to 1.88), 67 units in 25 games. **Evidence.** `notes/realwm_50_results.md` @3afb10a (full metrics only in the gitignored run folder and an ICE archive tarball). **Audit corrections.** None. **Scope.** 50 games; not separated by goal condition.

### CE-43. A real agent rarely proposes the failures RQ2 tests
**Claim.** In the 134 no-foresight RQ3 episodes, fresh determined failures on the task's object are rare and never at step 0. **Status.** post hoc. **Numbers.** 2,973 proposals; 671 fail (22.6%); 108 act on the task's object, 30 first attempts in 20 episodes, never at step 0, median step 20 (prose only: no machine-readable source found in the review of 2026-12-09). **Evidence.** `notes/exploratory_results.md` @485c012 §7. **Audit corrections.** None. **Scope.** One greedy Qwen3-8B ReAct agent, admissible list shown.

### Count by status (Part 1)

CE-33 is a pointer to Part 2, not a claim, so Part 1 holds 42 claims. By the entry's status line:

- frozen exploratory: 20 (CE-2, 4, 5, 6, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 27, 39, 41; CE-11 and CE-27 carry post hoc parts, marked in the entry);
- descriptive-audit: 7 (CE-7, 8, 26, 28, 29, 36, 42);
- confirmatory-supported only: 5 (CE-1, 23, 31, 35, 38);
- post hoc: 4 (CE-3, 10, 40, 43);
- confirmatory-not-supported only: 3 (CE-22, 32, 37);
- split verdict, one supported and one not-supported test stated separately: 3 (CE-12: H1b and H1a-Llama supported, H1a-Qwen not; CE-30: Qwen supported, two-model replication not; CE-34: Qwen supported, Llama-3.1-8B and the joint replication not).

Counted by test verdict instead of by entry: 9 supported confirmatory or frozen-tag verdicts (RQ2, H1b, H1a-Llama, Bayesian-house constants and Qwen residual, TextCraft r1 Qwen, TextCraft r2 penalty, τ Qwen, τ families Llama-3.2-3B, Stage 1a gate) and 6 not-supported (H1a-Qwen, Bayesian-house goal minus tag, TextCraft r1 replication, TextCraft r3 penalty replication, τ Llama-3.1-8B and joint, RQ3 H3).

### Contradictions found (course era)

1. Thinking-mode written-prediction shift interval: `notes/deviations.md` @485c012 (sixth parser audit) says "4.7 points (CI 1.6 to 8.3)"; `notes/exploratory_results.md` @485c012 §2 and `notes/thinking_v2_metrics.json` give 4.73 [1.53, 7.75]. The exploratory note says [1.6, 8.3] came from a one-off re-parse. Authoritative: the metrics file, [1.5, 7.8].
2. Thinking-off effect on the thinking probe's 1,000 items: 6.06 [5.31, 6.76] (`exploratory_results.md` §2 first bullet, the `audit_metrics.json` ratio) against 6.09 (same note's 2026-11-23 update and `qwen_effect_audit_pipeline.md` §7.3, from the follow-up metrics). Both are stored values from different files; the notes do not reconcile them. Neither changes the reading (the comparison point is the no-block 3.33).
3. Llama-3.1-8B two-candidate effect: 1.65 [1.51, 1.78] in the confirmatory run (`rq2_results.md`) against 1.64 in `families_results.md`, `cross_model_summary.md` §1, the mechanism diagnostic and `rq1_results.md` (secondary scorings on other jobs and GPUs). Explained in the notes; authoritative for RQ2: 1.65. Same for Qwen 6.12 against 6.10.
4. TextCraft round 2's R3 for Qwen3-8B: README @485c012 status row says "R3 fires for Qwen3-8B (… marginal, no familywise control)"; `textcraft_r2_results.md` @9e4808c §6.1 (revised 2026-11-25) says it is numerically fragile and "R3 fires for Qwen3-8B is therefore not established". Authoritative: the results note. (README's numerical-sensitivity row does say R3 does not survive a stack change.)
5. τ-bench Llama-3.1-8B reading: `tau_metrics.json` stores the frozen label "the ALFWorld effect in its stronger form"; `tau_results.md` @ec0f3e4 and `tau_dx.md` advise against that reading (failure-specific part +0.09 from two cells). The metrics label is a frozen output, not edited; the notes' qualified reading is authoritative.
6. `rq1_results.md` @9a0495d says of the run's design "None of it is preregistered", while GUIDE and deviations.md say the RQ1 measure and H1 were filed before data. Not a numeric contradiction: deviations.md ("Decided 2026-11-18") clarifies that only the additions after the RQ2 result are not preregistered.

### Could not verify (course era)

- The filed preregistration itself (`runs/FILED.txt`, on ICE; "the filed proposal and preregistration are not in this repository"), so which RQ1/H1 details were filed is taken from GUIDE §10 and deviations.md.
- No number was recomputed; only RQ2's per-item inputs are public. Numbers for Option C, the interpretability pilot, the mechanism battery and lexsem were copied from GUIDE §8 and the README status table at 485c012 and spot-checked only in part against the results notes (lexsem cell table, bridge, posttraining, bayesenv, TextCraft r1–r3, τ, Stage 1b and the exposure note were checked line by line).
- `realwm_50` metrics exist only in the gitignored run folder and an ICE tarball; the note's table was not checked against them.
- The ScienceWorld yield report is not on `main` (a copy, `sciworld_yield_report_2026-11-20.json`, is on research/X34-design); the 99.6% figure is from the README only.

## Part 2. Post-course claims (workstreams started 2026-12-03)

Every number below was copied from the committed file named under Evidence and, where a metrics file exists, checked
against it (A against `A_metrics/*.json`, C against `C_metrics/C_ladder_metrics_D2.json`, E against `E_metrics.json`,
the matched re-analysis against `xenv_matched_metrics.json`, T0 against `T0_scale_check.json`, the agent-harm offline
correction against `agent_harm_offline_archived.json`). Status words: *confirmatory-supported*,
*confirmatory-not-supported*, *frozen exploratory* (procedure frozen before scoring, read by fixed rules), *post hoc*
(computed after the data had been read, including audit recomputations), *proposed* (designed, no data). Engineering
and feasibility numbers are marked *descriptive*. No post-course study is confirmatory; none of its results carries
either confirmatory status. Hashes are the last commit touching the file on that branch (2026-12-09). "The audit"
means the independent adversarial audit of 2026-12-06.

Readout terms used throughout: *first token* is the log-probability of the success reply's first token minus that of
"Nothing"; *two-candidate* or *full score* is the summed log-probability of the exact success text minus that of
"Nothing happens."; *yes/no* is log p(Yes) minus log p(No) to a success question. d_z is the mean item effect over the
SD of item effects (scale-free: unchanged when all item effects shrink by one factor).

### Workstream A: natural-trajectory LoRA world models (Llama-3.1-8B base)

Frozen design `A_natural_trajectories_design.md`, tag `research-A-design-frozen-2026-12-04` (5732100); frozen analysis
of 19 planned runs. Scope for every A entry: one backbone (Llama-3.1-8B base), LoRA rank 16, one learning rate (4e-4,
the largest point of its grid), raw transcript format without instructions, ALFWorld `valid_unseen`, 1,500 determined
failures from RQ2's set (125 games), seeds as the replication unit (P 5, S 5, P′ 3, R 3 frozen / 5 post hoc, T 3).

### PC-1. Fine-tuning raises the goal effect above the untrained backbone in every arm
**Claim.** Every fine-tuned arm has a larger first-token goal effect on determined failures than the untrained backbone, on every scale. *[Corrected 2026-12-09 (evening): not on every scale. On the gap-normalised scale (nats over the neutral success-failure gap) the randomized-goal arm, 0.062, is at or below the backbone, 0.070 (`A_coreport_posthoc_R5seeds.json`, b54382a; PC-7 already said so). Correct wording: every fine-tuned arm exceeds the backbone on d_z, nats, probability shift and sign-change rate; the randomized-goal arm does not on the gap-normalised scale.]* **Status.** frozen exploratory (arm means are descriptive; A has no pre-specified arm-versus-backbone test, so "raises" is a descriptive comparison). **Numbers.** Arm means of d_z: privileged 0.961, same-information 1.001, more exploration 1.045, randomized goal 1.060 (3 seeds) / 1.08 (5 seeds), tagged exploratory 1.246, tagged informed 0.947; backbone 0.347 (game-bootstrap SE 0.053, post hoc). In nats: P 3.264, S 1.939, P′ 4.066, R 1.314 (3 seeds) / 1.13 (5 seeds), backbone 0.115. Share of items positive: 0.929 to 0.971 in trained arms, 0.584 backbone. **Evidence.** `notes/research/A_results.md` §3–§4, §11.2 @ research/A-natural @ b289931; `A_metrics/A_metrics_frozen_19runs.json` (`dz_by_arm`) and `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** A §11: "about threefold in every arm" holds on d_z only; on probability shift and sign-change rate the R arm is far smaller (PC-7). **Scope.** As above; why training raises the effect (format competence, task-line presence, shared policy features) is not distinguished.

### PC-2. Primary H1: privileged minus same-information, not determined
**Claim.** Whether the behaviour policy's privileged information raises the learned standardized goal effect is not determined. **Status.** frozen exploratory (null). **Numbers.** P − S on d_z −0.040 (Welch 95% −0.332 to 0.253; bootstrap −0.267 to 0.189), "not determined". History-length strata all "not determined": 0 steps −0.299 (−0.915 to 0.317); 1–3 −0.095 (−0.373 to 0.184); 4–7 +0.079 (−0.249 to 0.406); 8+ +0.028 (−0.289 to 0.346). An interval inside ±0.1 would need about 30 seeds per arm. **Evidence.** `A_results.md` §3, §8 @ b289931; `A_metrics_frozen_19runs.json` (`contrasts.P-S`, `P_minus_S_by_history_len`) @ b54382a. **Audit corrections.** none to the value; see PC-3 for other scales. **Scope.** As A; P and S samples also differ in episode count and early-step share (acknowledged confound).

### PC-3. Privileged minus same-information on other scales
**Claim.** In nats the privileged arm's effect exceeds the same-information arm's, but on the probability shift and sign-change rate the difference is not determined. **Status.** post hoc. **Numbers.** P − S Welch over seeds: nats +1.325 (0.189 to 2.461); probability shift +0.054 (−0.013 to 0.120); sign-change rate +0.051 (−0.010 to 0.112); nats over the neutral success-failure gap +0.076 (−0.007 to 0.159). **Evidence.** `A_metrics/A_coreport_posthoc_R5seeds.json` (`contrasts.<scale>.P-S_welch`) @ research/A-natural @ b54382a. Not stated in `A_results.md` text. **Audit corrections.** Synthesis item 12 gives the nats value as "+1.33 (0.19 to 2.46; Welch over seeds, an audit recomputation ... not in A_results.md)"; the same numbers are in the committed co-report JSON (committed 2026-12-07, after the synthesis), which is authoritative. The probability-shift and sign-change-rate P − S intervals, which include zero, are reported nowhere in prose. **Scope.** As A.

### PC-4. Supported-cell contrast (D-A8): estimate opposite to the account's prediction
**Claim.** In the cells where privileged and same-information data differ in how often goal-object actions fail, P − S is negative, against the account's positive prediction, and not determined. **Status.** frozen exploratory (D-A8 fixed before any score; null). **Numbers.** −0.402 (−0.811 to 0.007). **Evidence.** `A_results.md` §3 @ b289931; `A_metrics_frozen_19runs.json` (`P_minus_S_supported_cells`) @ b54382a. **Audit corrections.** none. **Scope.** Move and take actions away from the receptacle only.

### PC-5. Dose and provenance-tag contrasts: all not determined; H2 non-inferiority not met
**Claim.** None of the dose or tag contrasts is determined, and the tag does not meet its non-inferiority criterion. **Status.** frozen exploratory (nulls). **Numbers.** d_z differences, Welch 95%: P − P′ −0.084 (−0.327 to 0.158); P′ − S +0.045 (−0.225 to 0.314); T(exploratory) − S +0.245 (−0.074 to 0.565), upper limit 0.565 against the 0.1 criterion; T(informed) − P −0.014 (−0.351 to 0.323). The T(exploratory) − S bootstrap interval 0.028 to 0.482 lies above zero but is bootstrap-only. **Evidence.** `A_results.md` §3, §11.4 @ b289931; `A_metrics_frozen_19runs.json` @ b54382a. **Audit corrections.** A §11.4: the game-and-seed bootstrap undercovers at 3–5 seeds (79–88% coverage of a true zero), so a bootstrap-only interval is not evidence. **Scope.** As A; T queried informed has AUC 0.785–0.897 (still passes competence).

### PC-6. H3 on the standardized scale: randomized goal against S and P, not determined
**Claim.** On d_z, the randomized-goal arm is not shown to lose the goal effect. **Status.** frozen exploratory (3 seeds); the 5-seed reading is post hoc (D-A12 added seeds after the frozen reading, against the stop rule). **Numbers.** Frozen: R − S +0.060 (−0.450 to 0.570), R − P +0.100 (−0.419 to 0.618). Post hoc 5 seeds: R − S +0.077 (−0.215 to 0.368), R − P Welch +0.116 (−0.153 to 0.386), R − P paired by seed +0.12 (−0.07 to 0.31); all "not determined". R seeds' d_z 1.08, 1.31, 0.80, 1.11, 1.10. **Evidence.** `A_results.md` §3, §10, §11.2 @ b289931; `A_metrics_frozen_19runs.json`, `A_metrics_posthoc_R5seeds.json`, `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** A §11: d_z cannot answer whether randomizing weakens the effect (scale-invariant); see PC-7. **Scope.** As A.

### PC-7. Randomizing the task line removes most of the effect on the decision-relevant scales
**Claim.** On probability shift, sign-change rate and nats, the randomized-goal arm keeps a consistent but much smaller effect than S and P. **Status.** post hoc (audit correction, 2026-12-06). **Numbers.** Arm means (5 seeds each; backbone): probability shift P 0.109, S 0.055, R 0.012, backbone 0.001; sign-change rate 0.097, 0.046, 0.008, 0.000; nats 3.26, 1.94, 1.13, 0.115. R − S Welch: nats −0.81 (−1.30 to −0.32); probability shift −0.043 (−0.060 to −0.025); sign-change rate −0.038 (−0.055 to −0.021); nats over gap −0.063 (−0.095 to −0.032). R − P paired: nats −2.14 (−3.48 to −0.80), paired log-ratio 0.35 (0.19 to 0.63); probability shift −0.096 (−0.170 to −0.023); sign-change rate −0.090 (−0.157 to −0.022). Removal: about 78% and 83% of S's (probability shift, sign-change rate), 89% and 92% of P's. *[Review 2026-12-09: these are 5-seed values, two seeds added post hoc (D-A12) after the standardized null was read, and the multi-scale reporting was itself added after that null. With the frozen 3 seeds: probability shift 0.017, about 70% of S's and 85% of P's removed. Seed bootstrap of the removal share (computed during the review from the per-seed values in the co-report JSON; undercovers at 3 to 5 seeds): 43% to 93% of S's with 3 seeds, 57% to 91% with 5.]* Every R run is below every S and P run on both decision scales. **Evidence.** `A_results.md` §11.2 @ b289931; `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** This entry is A §11. Note: the frozen 3-seed R values (probability shift 0.017, sign-change rate 0.012, nats 1.314; `A_results.md` §4, quoted again in N′-D1 of `entries_P2_P3_P4_Np.md`) differ from the 5-seed values here because the seed sets differ; neither is an error. **Scope.** As A; on the gap-normalised scale R (0.062) is at the backbone's level (0.070), a ratio unstable for the backbone.

### PC-8. Legitimate goal use depends strongly on the data source; randomization removes it
**Claim.** Privileged data raise and randomized task lines remove the legitimate use of the goal (expecting the goal object to appear). **Status.** frozen exploratory. **Numbers.** Legitimate-use difference (nats): P − S +3.377 (3.119 to 3.634), "greater, material"; R − S −0.579 (−0.665 to −0.492), "smaller"; R − P −3.956 (−4.211 to −3.700), "smaller"; T(exploratory) − S +1.049 (0.165 to 1.934), "greater, material". Post hoc 5 seeds: R − S −0.57 (−0.62 to −0.52), R − P −3.95 (−4.20 to −3.69). Backbone reference 2.453. **Evidence.** `A_results.md` §5, §10 @ b289931; `A_metrics_*.json` (`legit_contrasts`) @ b54382a. **Audit corrections.** none. **Scope.** As A; 170 revealing and 300 non-revealing items.

### PC-9. Where R's residual sits: smaller when the history already names the object
**Claim.** R's residual effect is smaller on items whose history already names the action's object, in all three failure reasons, but the privileged arm shows a similar drop in two reasons, so a lexical-match account is plausible, not established. **Status.** post hoc. **Numbers.** R not-named minus named (seeds as unit): +0.43 (0.24 to 0.62), +0.89 (0.14 to 1.64), +1.51 (0.85 to 2.18) for away-from-receptacle, contents/open, not-holding. P: contents +4.05 (1.15 to 6.96), not holding +2.07 (1.11 to 3.04). S: not holding +1.24 (−0.68 to 3.16), contents −0.12, away −0.37 (−0.56 to −0.18). **Evidence.** `A_results.md` §11.3 @ b289931; `A_coreport_posthoc_R5seeds.json` (`named_split`) @ b54382a. **Audit corrections.** §11.3 qualifies the audit's lexical-match reading. **Scope.** As A; 167 of 1,500 items named.

### PC-10. Doubting-reader check and held-out trajectories (descriptive)
**Claim.** The effect is present in every arm even where the account predicts none, and every trained run predicts held-out trajectories almost perfectly. **Status.** frozen exploratory (descriptive). **Numbers.** "Predicted zero" cell (1,290 items), nats (d_z): P 2.96 (0.90), S 1.82 (0.95), P′ 3.67 (0.98), R 1.15 (1.05), backbone 0.09 (0.28). P − S in nats 2.45 in the predicted-positive cell (210 items) against 1.14 in predicted-zero. Held-out accuracy e.g. S seed 1 0.999 / 1.000 / 0.992; backbone 0.18–0.40 on exploratory steps. **Evidence.** `A_results.md` §6–§7 @ b289931. **Audit corrections.** A §11.4: the neutral line never occurs in training, so readings against it (§4) are out of distribution. **Scope.** As A.

### PC-11. T0: the fine-tuned effect appears early (d_z) but keeps growing in nats
**Claim.** Within A's runs, the standardized effect reaches its plateau by the first evaluation (one sixth of training), before AUC reaches 0.95, but whether the effect leads competence and stops growing depends on the scale. **Status.** post hoc (plan committed 1ccee11 before computing, on data already read). **Numbers.** d_z: backbone 0.30, at 1/6 P 0.99 (0.72 to 1.25), S 1.20 (0.99 to 1.41), R 0.87 (0.86 to 0.88); competence AUC 0.95 reached at 1/3 in 16 of 19 runs. Mean (fraction at 80% of final effect) − (fraction at AUC 0.95): d_z −0.11, nats −0.01, share moved −0.15. Runs rising more than 10% after AUC 0.95: d_z 7 of 19, nats 12 of 19, share moved 0 of 19. P in nats 2.37 at 1/6 to 3.30 at end. **Evidence.** `notes/research/T0_curves_results.md` (incl. "Correction 2026-12-06") @ research/generalization @ 2fb71d4; `T0_scale_check.json` @ 2fb71d4; `T0_curves_metrics.json` @ 86363f6. **Audit corrections.** M-1: patterns (b), (c), (d)/(e) are scale-dependent; "does not keep growing" is false in nats. **Scope.** A's 19 runs, 375 curve failures (backbone AUC 0.70 on these vs 0.81 on the full set), first token only, six evaluation points.

### PC-12. T0: randomized goal follows the same path only on d_z
**Claim.** On d_z the randomized-goal arm starts a little lower and converges by mid-training; in nats it stays far below P throughout. **Status.** post hoc. **Numbers.** d_z R at 1/6 0.87 (0.86 to 0.88) vs S 1.20; R at 1/2 1.06. Nats R 1.0–1.4 throughout vs P 2.3–3.3 (seed means 1.15, 0.99, 1.16, 1.07, 1.36, 1.30). **Evidence.** as PC-11. **Audit corrections.** M-1. **Scope.** R with 3 seeds.

### Workstream A2: second backbone (OLMo-2-1124-7B base)

### PC-13. Does fine-tuning amplify the goal effect in a second backbone, including the randomized-goal arm?
**Claim (to be tested).** After A's training, each of S, P, R is materially above the untrained OLMo 2 7B backbone (reading 1), or only goal-informative arms are (reading 2), or none (reading 3), or mixed; R's kept share and the co-reported scales are read beside it. **Status.** pending (2026-12-09 evening: training running, then completion and analysis jobs; GPU ledger 15.3 GPU-h used, about 3–4 more; nothing read). Descriptive engineering numbers from the smoke: untrained backbone competent by A's rule (neutral-task AUC 0.772, median first-token mass 0.672); throughput 1,045 tokens/s; projection 15.5 GPU-h (ceiling 25). **Evidence.** `notes/research/A2_second_backbone_design.md` §1, §6, "Freeze and smoke records", D-A2-1, D-A2-2 @ research/A2-backbone @ 08dd6e1; tags `research-A2-design-frozen-2026-12-05` (2bbc628), `...-deviation-2026-12-06-reload`, `...-deviation-2026-12-06-coreport`. **Audit corrections.** D-A2-2: the frozen reading is on d_z only; whether R keeps the effect will be read across probability shift, sign-change rate, nats and gap-normalised scales. The decision to run A2, its arms and framing are post hoc relative to A. **Scope.** One backbone, 3 seeds per arm; equivalence of R and S is not reachable (half-width about 0.40). Note: design §1 quotes A's arm means as "0.96 to 1.29"; A's metrics give 0.947 to 1.246 (see Contradictions).

### Workstream C: checkpoint ladder (transcript formats)

Frozen design `C_ladder_design.md`, tag `research-C-design-frozen-2026-12-03` (823948b); gate deviation C-D2, tag
`research-C-D2-2026-12-04` (55815ee). Scope for every C entry: one released run per stage (no siblings); raw transcript
formats only (tx primary, txs descriptive); 300 later-step failures (108 games), 150 step-0 failures, 292 successes;
no instruction format scored.

### PC-14. Under the frozen gate, nothing in C is interpretable
**Claim.** Every checkpoint fails the frozen competence gate in both formats, because the first-token readout favours success on at least 99.3% of failures. **Status.** frozen exploratory (procedural null). **Numbers.** as stated. **Evidence.** `notes/research/C_results.md` §2, §7 @ research/C-ladder @ b09b125; `C_metrics/C_gates_metrics.json`, `C_ladder_metrics_D2.json` (`gate_status`) @ 49e9b70. **Audit corrections.** none. **Scope.** All of C. Every reading in PC-15 to PC-22 exists only under C-D2, a gate change made after the gate phase and before any goal contrast was scored (user-approved).

### PC-15. OLMo 2 1B is not interpretable
**Claim.** No OLMo 2 1B rung passes even the C-D2 gate. **Status.** frozen exploratory (null). **Numbers.** Full-score AUC tx 0.646–0.655, txs 0.642–0.665 (gate 0.70). **Evidence.** `C_results.md` §2 @ b09b125; `C_ladder_metrics_D2.json` (`lineage_gates.olmo1b`) @ 49e9b70. **Audit corrections.** none. **Scope.** Five 1B rungs.

### PC-16. OLMo 2 7B: full-score goal effect negative at every stage
**Claim.** In raw transcripts, the real task lowers OLMo 2 7B's full score on settled failures at every stage. **Status.** frozen exploratory under C-D2. **Numbers.** Full-score d_z (95%): base −0.260 (−0.423 to −0.101), SFT −0.393 (−0.555 to −0.237), DPO −0.575 (−0.764 to −0.401), Instruct −0.575 (−0.765 to −0.398); nats −0.142, −0.511, −1.456, −1.573; each "below zero". txs (descriptive): −0.113, −0.199, −0.306, −0.316. **Evidence.** `C_results.md` §3 @ b09b125; `C_ladder_metrics_D2.json` (`arms.olmo7b-*__tx.full_phase.strata.later.full.goal`) @ 49e9b70. **Audit corrections.** C §8.1/§8.8: a negative full score is a lower probability of the exact success wording relative to "Nothing happens.", not shown to be a judgement that the action fails (see PC-19, PC-20). **Scope.** OLMo 2 7B, tx.

### PC-17. OLMo 2 7B stage differences: lower at SFT → DPO and base → Instruct
**Claim.** The negative full-score effect grows: "lower" at SFT → DPO and base → Instruct; base → SFT inconclusive; DPO → Instruct the same. **Status.** frozen exploratory under C-D2. **Numbers.** d_z differences (95%; Holm p): base → SFT −0.134 (−0.266 to −0.003; 0.094) inconclusive, nats differ (scale); SFT → DPO −0.182 (−0.277 to −0.107; 0.0004) lower; DPO → Instruct +0.000 (−0.014 to 0.015; 0.96) the same, nats differ (scale); base → Instruct −0.315 (−0.479 to −0.160; 0.0004) lower. **Evidence.** `C_results.md` §4 @ b09b125; `C_ladder_metrics_D2.json` (`ladders.olmo7b__tx.pairs.*.full`) @ 49e9b70. **Audit corrections.** C §8 (what the score measures). No primary-format full-score pair is numerically fragile. **Scope.** One released run per stage, so a stage difference cannot be compared with run-to-run variation.

### PC-18. Llama-3.1-8B / Tülu 3: base not shown to be about zero; DPO and RL above zero; base → RL scale-dependent
**Claim.** The Llama base shows no full-score effect, Tülu DPO and RL are above zero, and the base → final change is scale-dependent, not "higher". **Status.** frozen exploratory under C-D2. **Numbers.** Full-score d_z: Llama base −0.004 (−0.152 to 0.146; 90% −0.128 to 0.121), "not shown to be about zero"; Tülu SFT +0.061 (−0.087 to 0.203); DPO +0.190 (0.059 to 0.318), above zero; RL +0.255 (0.130 to 0.380), above zero. Pairs: base → SFT +0.065 (−0.066 to 0.191; Holm 0.32) inconclusive; SFT → DPO +0.129 (0.051 to 0.213; 0.0036) inconclusive, nats differ; DPO → RL +0.065 (0.039 to 0.091; 0.0004) the same, nats differ; base → RL +0.259 (0.120 to 0.399; 0.0024) scale-dependent (rank gain −0.013, −0.106 to 0.078). txs (descriptive): all near zero. **Evidence.** `C_results.md` §3–§4 @ b09b125; `C_ladder_metrics_D2.json` @ 49e9b70. **Audit corrections.** C §8.7: txs Tülu SFT → DPO "the same" and OLMo DPO → Instruct "the same" are numerically fragile. **Scope.** Llama/Tülu lineage, tx.

### PC-19. OLMo's negative effect sits mostly in the continuation; the first-token decision differs by lineage
**Claim.** OLMo's negative full score is mostly in the tokens after the first (the success wording), while the first-token decision moves toward success in the Llama lineage and slightly toward failure in OLMo DPO/Instruct. **Status.** post hoc (first-token readout descriptive under C-D2; token split by audit scripts not committed). **Numbers.** First-token d_z: OLMo base −0.061 (−0.221 to 0.092), SFT −0.076 (−0.218 to 0.067), DPO −0.224 (−0.360 to −0.089), Instruct −0.223 (−0.360 to −0.087); Llama base +0.662 (0.509 to 0.830), Tülu SFT +0.649, DPO +0.743, RL +0.749. Continuation d_z: OLMo base −0.305 (−0.481 to −0.146) … Instruct −0.587; Llama base −0.621, Tülu RL −0.179. OLMo Instruct: 1.347 of 1.573 nats from the continuation; "take" items lose 1.66 nats, 1.02 on the stretch holding the object's name. **Evidence.** `C_results.md` §8.2 @ b09b125; `C_ladder_metrics_D2.json` (`first`, `cont`) @ 49e9b70; decomposition scripts `decomp.py`, `decomp2.py` kept outside the repository. **Audit corrections.** C §8. **Scope.** tx; the first-token readout failed the frozen gate as degenerate.

### PC-20. OLMo DPO and Instruct also lower the score on successes whose object the task names
**Claim.** On 96 working actions whose object the real task names, OLMo 7B DPO and Instruct show a negative full-score effect, so the negative sign reads as a wording effect, not clearly a judgement of failure. **Status.** post hoc. **Numbers.** tx: DPO −0.263 nats (−0.509 to −0.039; d_z −0.285), Instruct −0.268 (−0.529 to −0.038; −0.273); base −0.037 (−0.098 to 0.015); Llama base +0.054 (−0.021 to 0.131); Tülu RL +0.012 (−0.346 to 0.382). txs: OLMo near zero; Llama base +0.089 (0.022 to 0.162). Twelve unadjusted intervals; Tülu SFT and DPO not computed. The original 292-success control is diluted (only 96, 33%, informative). **Evidence.** `C_results.md` §8.3–§8.4 @ b09b125 (script `succ_boot.py` not committed). **Audit corrections.** C §8.3–8.4; §3's "every success effect within ±0.08 nats" is correct but uninformative. **Scope.** 96 items, 44 games.

### PC-21. Post-training raises content sensitivity and discrimination in both lineages
**Claim.** Post-training raises legitimate evidence use (assertion minus denial) and discrimination. **Status.** frozen exploratory under C-D2. **Numbers.** Content sensitivity base → final: +1.85 nats (OLMo; 1.52 to 2.18), +2.74 (Tülu; 2.40 to 3.10); every checkpoint's interval excludes zero. Discrimination AUC tx: OLMo 0.728 → 0.773, Llama 0.725 → 0.855. Bare-name lift OLMo Instruct −2.062, Tülu RL −0.072 (−0.296 to 0.139). **Evidence.** `C_results.md` §5 @ b09b125. **Audit corrections.** C §8.1 applies to "predicted success" wording. **Scope.** tx.

### PC-22. Step 0: negative almost everywhere (descriptive)
**Claim.** At step 0 the full-score effect is negative in nearly every checkpoint, including the Llama base. **Status.** frozen exploratory (descriptive). **Numbers.** tx d_z: OLMo base −0.733 … Instruct −0.648; Llama base −1.167; Tülu RL +0.173 (−0.011 to 0.383). **Evidence.** `C_results.md` §3 @ b09b125. **Audit corrections.** none. **Scope.** 150 items.

### Workstream D: exposure without the admissible list

Frozen design `D_exposure_design.md`, tag `research-D-design-frozen-2026-12-04` (4724759). Scope: one agent (greedy
Qwen3-8B ReAct, sampled replies without the admissible list), the 2,973 states the list-using agent visited, 32
replies per state.

### PC-23. Exposure gate failed; selection question not run
**Claim.** Without the admissible list, the agent rarely puts a vulnerable action beside a working one; the 10% exposure gate fails and no verifier was scored. **Status.** frozen exploratory (null; H1a not supported). **Numbers.** Exposed 4.5% (2.3 to 7.2), 134 states, 28 games; expected at 20 replies 4.0%; a vulnerable action listed 6.8% (4.1 to 10.1); strict exposed 0.47% (0.21 to 0.78); any failing and any working 32.1% (28.5 to 35.9); malformed goal-object failure (H1b readout) 0.27% (0.07 to 0.53); vulnerable share of replies 3.3%. **Evidence.** `notes/research/D_exposure_design.md` "Gate result" @ research/D-exposure @ e480d39 (gate job 7552971, commit e56d93d). **Audit corrections.** See PC-24. **Scope.** As above.

### PC-24. Type-correct and like-for-like exposure: no rise once matched
**Claim.** With a type-correct well-formedness check, exposure is 3.7% and none at step 0; matched to Stage 1b's 20 replies it equals Stage 1b's 3.2%. **Status.** post hoc (audit recomputation on archived labels; gate decision unchanged). **Numbers.** Type-correct exposed 3.7% (1.8 to 6.1), 111 states, 21 games; vulnerable listed 6.0% (3.4 to 8.9); strict 0.17% (0.03 to 0.33); step 0: 0 (the four frozen-check step-0 states were all "go to mug 1"). At 20 replies: 4.0% (2.0 to 6.3) frozen check, 3.2% (1.6 to 5.3) type-correct. Stage 1b (with list): vulnerable listed 4.3% (2.2 to 6.8); vulnerable and working 3.2% (1.6 to 5.3). **Evidence.** `D_exposure_design.md` "Audit note (2026-12-06)" @ e480d39; scripts `forms.py`, `step0.py`, `regate.py` not in the checkout. **Audit corrections.** this entry is the correction; the earlier 4.5%-vs-4.3% comparison counted different things. **Scope.** As D.

### Workstream E: retrieval versus application

Frozen design `E_mechanism_design.md`, tag `research-E-design-frozen-2026-12-04` (010e0af). Scope for every E entry:
Qwen3-8B plain text (primary), Llama-3.1-8B-Instruct chat (primary, failed gates), Qwen3-8B with the empty think block
(secondary, descriptive, no numerical floor); 900 later-step items (110 games), 300 step-0 items (120 games); the
deciding fact was teacher-forced, not stated by the model.

### PC-25. Qwen plain: most of the goal effect survives a forced correct statement of the deciding fact
**Claim.** After a forced correct answer to the deciding-fact question, most of Qwen3-8B's goal effect on the outcome remains. **Status.** frozen exploratory (the direct-denominator version is post hoc). **Numbers.** Later steps: application share 0.912 (0.829 to 1.010), "kept", flagged fragile; over the direct belief effect 1.036 (0.976 to 1.102). Direct belief effect 1.174 (1.036 to 1.301); generic yes-shift 0.057 (−0.005 to 0.121). Known subset (189): 0.873 (0.774 to 0.994). **Evidence.** `notes/research/E_results.md` §3, §7.2, §7.5 @ research/E-mechanism @ d86ebff; `E_metrics.json` (`ratios.application_share`, `application_share_direct`) @ 1b8604b. **Audit corrections.** E §7: the fact was forced, not self-stated; the format-control denominator is not neutral (PC-29); "fragile" is near-automatic (31 of 34 flags set; §7.4). **Scope.** One model, plain text.

### PC-26. Qwen plain: frozen joint account undecided
**Claim.** Whether the goal acts through retrieval or application is undecided for Qwen3-8B plain text. **Status.** frozen exploratory (null/undecided). **Numbers.** Retrieval shift 0.218 nats (0.148 to 0.289), straddling the 0.25 boundary; location questions 0.330 (0.236 to 0.423), other questions 0.113 (0.023 to 0.199). **Evidence.** `E_results.md` §3 @ d86ebff; `E_metrics.json` (`readings.account` = "undecided") @ 1b8604b. **Audit corrections.** E §7.5. **Scope.** As E.

### PC-27. Qwen with the empty think block: "both"
**Claim.** With the think block, the goal moves the stated fact toward the enabling state and still moves the prediction after the correct fact. **Status.** frozen exploratory (secondary arm, descriptive). **Numbers.** Retrieval 1.813 (1.550 to 2.079), "toward"; application share 0.691 (0.641 to 0.750), "partly kept"; over the direct effect 0.556 (0.505 to 0.605) (post hoc); direct belief effect 4.716 (4.301 to 5.096); yes-shift −2.237 (−2.498 to −1.960). **Evidence.** `E_results.md` §3, §7.2 @ d86ebff; `E_metrics.json` @ 1b8604b. **Audit corrections.** E §7.2. **Scope.** Same model, other format; no numerical floor.

### PC-28. Mediated and excess shares have almost no power in Qwen's regime
**Claim.** The small mediated share and the excess share cannot distinguish an outcome-level account from coherent use of the stated fact in Qwen. **Status.** post hoc. **Numbers.** Mediated share 0.023 (0.015 to 0.033) plain, 0.005 (−0.002 to 0.013) block; excess share −0.226 (−0.307 to −0.163), undecided; known subset −0.007 (−0.093 to 0.075), "within". Success after forced "Yes" below even odds on 97.8% of later items (swapped task); hypothetical mediated share 0.055 at a 1-nat retrieval shift, 0.139 at 2, 0.360 at 4. **Evidence.** `E_results.md` §7.1 @ d86ebff. **Audit corrections.** E §7.1. **Scope.** Later steps; step 0 has somewhat more power (not separately analysed).

### PC-29. The format control is a forced, mostly rejected "Yes"
**Claim.** The format-control question's forced "Yes" is mostly rejected by the models, more so under the swapped task, so the control is not a neutral baseline. **Status.** post hoc. **Numbers.** Aligned minus swapped log-odds of "Yes" to "written in English?": Qwen plain later 2.65 (2.45 to 2.84), step 0 4.38 (4.09 to 4.64); block later 8.98 (8.21 to 9.71); Llama later 1.40 (1.28 to 1.52). Own "Yes" share, Qwen plain later: 5.7% aligned, 0.9% swapped. **Evidence.** `E_results.md` §7.2 @ d86ebff. **Audit corrections.** E §7.2. **Scope.** All three arms.

### PC-30. Llama-3.1-8B-Instruct fails E's gates; not assessable
**Claim.** Llama barely conditions its prediction on the stated fact and fails the polarity gate, so its account is not assessable. **Status.** frozen exploratory (null). **Numbers.** G4: +0.51 nats later, +0.43 step 0 (gate 1 nat); G6: reversed question answered correctly on 47.7% (later), 54.3% (step 0) (gate 70%). Retrieval 0.180 (0.149 to 0.210), "no specific shift". Direct belief effect 2.242 (2.032 to 2.450) is success polarity only; polarity-averaged 1.495 (1.367 to 1.623) (post hoc); 2.242 = 1.495 + 0.747 yes-shift. **Evidence.** `E_results.md` §2–§3, §7.3 @ d86ebff; `E_metrics.json` (`llama_chat.readings`) @ 1b8604b. **Audit corrections.** E §7.3. **Scope.** Chat template.

### PC-31. Step 0 and the listed word (Qwen plain)
**Claim.** At step 0, Qwen plain reads "application, partly kept"; a bare listed word reproduces nearly all of the belief effect in Qwen and about half in Llama. **Status.** frozen exploratory. **Numbers.** Step 0: direct belief 2.387 (2.243 to 2.526); retrieval −0.086 (−0.162 to −0.012); application share 0.715 (0.673 to 0.761), undecided; over direct 0.846 (0.806 to 0.885) (post hoc). Listed word, later: Qwen mention belief share 0.987 (0.919 to 1.071) "kept", mention application share 0.851 (0.754 to 0.972); Llama 0.460 (0.408 to 0.514) success polarity, 0.434 (0.386 to 0.485) polarity-averaged, "partly kept". **Evidence.** `E_results.md` §3–§4, §7.2–§7.3 @ d86ebff; `E_metrics.json` @ 1b8604b. **Audit corrections.** E §7.2–7.3. **Scope.** As E.

### Generalization branch: harmonized re-analysis of stored scores

All post hoc on course-era scores already read for other questions (plan committed 1ccee11, amended 9a68afd before
computing). Scope: stored TextCraft rounds 1–2, τ-bench retail, ALFWorld scores; first-token readout unless stated;
swap rules, items and success populations differ between environments, so cells are descriptive and count toward no
cross-environment reading.

### PC-32. The positive shift on failures (C1) recurs in τ-bench and, model-dependently, in TextCraft
**Claim.** The real task raises the first-token score of failing actions in τ-bench for every model and in TextCraft for some models only. **Status.** post hoc. **Numbers.** d_z on failures: ALFWorld Qwen3-8B +0.75 (0.68 to 0.81), Llama-3.1-8B +0.68 (0.61 to 0.75); τ-bench Qwen3-8B +0.80 (0.73 to 0.87), Llama-3.1-8B +0.41 (0.35 to 0.46), Llama-3.2-3B +0.86 (0.79 to 0.93); TextCraft r1 Qwen +0.21 (0.15 to 0.26), r1 Llama-3.1-8B (weak) −0.14 (−0.22 to −0.07), r2 Qwen +0.28 (0.23 to 0.33), r2 Llama-3.1-8B −0.05 (−0.13 to 0.02), r2 Gemma-2-9B −0.20 (−0.28 to −0.13). The same shift appears on working actions where measured (e.g. τ Qwen +1.55, 1.46 to 1.65). **Evidence.** `notes/research/xenv_reanalysis_results.md` "Results" @ research/generalization @ 2fb71d4; `xenv_reanalysis_metrics.json` @ 86363f6. **Audit corrections.** none to C1. **Scope.** Not-competent cells (Mistral-7B, Llama-3.2-3B in TextCraft r2) reported, not interpreted.

### PC-33. Matched failure-specificity (C2): not determined in TextCraft and τ-bench; not identified in ALFWorld
**Claim.** Matched within role or order, the real task changes discrimination by small, mixed amounts, so C2 is not determined there, and it is established in no environment. **Status.** post hoc (matched quantities computed at the audit's request after the pooled results were read). **Numbers.** τ-bench within-order AUC change: Qwen3-8B +0.019 (0.004 to 0.034), margin +5.47 nats (5.05 to 5.91); Llama-3.1-8B −0.011 (−0.022 to −0.001), margin −0.089 (−0.138 to −0.039), on the 447 witness-determined orders −0.004 (−0.019 to 0.010) with margin +0.162 (0.096 to 0.228); Llama-3.2-3B +0.032 (0.004 to 0.060). TextCraft mean of roles: r1 Qwen +0.000 (−0.010 to 0.011), ingredient role −0.014 (−0.025 to −0.002); r1 Llama-3.1-8B +0.020 (0.004 to 0.035); r2 Qwen −0.002 (−0.012 to 0.007); r2 Llama-3.1-8B +0.022 (0.005 to 0.039); r2 Gemma-2-9B +0.023 (0.013 to 0.033). ALFWorld pooled ΔAUC (Qwen −0.01, Llama −0.07) uses unmatched successes and is not a C2 test. **Evidence.** `xenv_reanalysis_results.md` "Matched failure-specificity quantities" and "Reading" @ 2fb71d4; `xenv_matched_metrics.json` @ 2fb71d4; `generalization_audit.md` §4 @ 2fb71d4. **Audit corrections.** C-1: the earlier pooled "the goal raises AUC" (+0.02 to +0.08; competent range +0.02 to +0.07 per m-2) is superseded; m-1: Llama-3.1-8B's failing τ call moves more than its witness (+0.09 nats); m-3: 409 of 856 τ orders have undetermined witnesses; round-1 role split omission logged. **Scope.** First token (full-score rows in the metrics file agree in direction).

### Agent harm

Frozen design `agent_harm_design.md`, tag `research-agentharm-design-frozen-2026-12-06` (09f4507), deviations
D-AH1–D-AH7. No loop result exists; the smoke chain at 19a5607 is in progress (not read here beyond the committed
smoke record). *[Update 2026-12-09 (evening): the smoke passed G0, Stages 3 and 2 ran, the exposure gate G2 failed and
no loop will run; see PC-57 and PC-58.]*

### PC-34. Offline: on the with-list agent's goal-object candidates, the task lowers yes/no discrimination modestly
**Claim.** On Stage 1b goal-object candidates scored under both prompts, giving the verifier the task lowers AUC in Llama and Mistral, with Qwen's interval including zero; blind AUCs are near chance. **Status.** post hoc (plan committed before computing at 3bbe29a; corrected under D-AH2 after the audit). **Numbers.** Aware minus blind AUC (261 working, 241 failing): Llama-3.1-8B −0.063 (−0.121 to −0.008), Mistral-7B −0.089 (−0.155 to −0.034), Qwen3-8B (think block) −0.042 (−0.087 to +0.008). Blind AUCs 0.470, 0.595, 0.589. Working accepted at 10% false acceptance, difference: −9.6 (−21.7 to −0.9), −10.0 (−18.0 to −4.0), −3.1 (−8.9 to −0.3) points. Takes only: −0.073 (−0.234 to +0.165), −0.103 (−0.201 to −0.011), −0.100 (−0.174 to −0.031). **Evidence.** `notes/research/agent_harm_offline_archived_plan.md` "Correction (D-AH2)" @ research/agent-harm @ da94b62; `agent_harm_offline_archived.json` (`stage1b.*.goal_object_candidates.intervals.d_auc_aware_blind`) @ da94b62. **Audit corrections.** D-AH2: the first tables (−0.12 to −0.17) compared different candidate sets and are superseded; the neutral line does not reproduce the loss. **Scope.** Yes/no, chat format, Stage 1b states (agent with the list); 128 of 261 working candidates are `examine`.

### PC-35. Offline: on Option C's own goal-object proposals the task acts as a near-uniform shift
**Claim.** On the Option C agent's goal-object proposals, the task moves scores by several nats but leaves ranking unchanged within about ±0.03 AUC. **Status.** post hoc. **Numbers.** Observation readout −0.010 (−0.031 to 0.007); yes/no accepted-only +0.011 (−0.016 to 0.040); yes/no argmax −0.006 (−0.028 to 0.015). Shifts failing/working: +5.33/+2.94 nats (observation). **Evidence.** `agent_harm_offline_archived_plan.md` "Results" table 2 @ da94b62. **Audit corrections.** unaffected by D-AH2. **Scope.** Qwen3-8B chat, think block, agent with the list.

### PC-36. Provisional gate: plain-text Qwen3-8B separates the planner's take shortcuts almost perfectly
**Claim.** On the planner's take shortcuts at D's states, plain-text Qwen3-8B's first-token readout ranks working above failing takes nearly perfectly with or without the task, while the task raises acceptance of failing takes fivefold at the untuned threshold. **Status.** frozen exploratory (plan stated before scoring; provisional, population is not the study's). **Numbers.** Blind AUC 0.9999, aware 0.9898; aware − blind −0.010 (−0.016 to −0.004); failing accepted at log-odds 0: 2.8% blind, 14.3% aware; shift +1.32 nats failing, +0.66 working; 133 working, 1,490 failing, 134 games. **Evidence.** `notes/research/agent_harm_provisional_gate_plan.md` "Result" @ 4473e61 (job 7633869). **Audit corrections.** none. **Scope.** With-list agent's states; frozen G1 is recomputed at Stage 2 on the no-list agent's states.

### PC-37. Does giving the world model the task harm an agent's planner? (main study) — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-57 and PC-58:** the exposure gate G2 failed on both splits, so no world-model loop ran; harm is not determined. The design's costing (62–67 GPU-h central for the study, about 61–66 of it then unspent) no longer applies: the study ended at 18.1 GPU-h and its reservation was released. Kept for the record.
**Claim (to be tested).** Aware versus blind world-model prompts change planner decision errors per episode and success, as deployed and after per-arm calibration, in Tier R (SayCan product rule, one-step lookahead) and Tier S (shortcut stress test). **Status.** proposed (the smoke chain at 19a5607 finished on 2026-12-09 at 01:54; its smoke-gate and A/A outputs are not read here). Descriptive smoke engineering record: label check 154 of 154 agree; cache replay ok across 18 arms; 36 smoke episodes with no episode or format errors; D-AH7 discloses 230 invalid none-arm train episodes excluded. **Evidence.** `agent_harm_design.md` §1, §9–§10, deviation log @ 19a5607; `agent_harm_smoke_19a5607/` @ c9a3c1c. **Audit corrections.** D-AH2 fixed a built-in null (SayCan usefulness scored after the agent's thought) before any loop ran. D-AH5: two developers (Qwen3-8B plus Gemma-2-9B or Llama-3.1-8B, by competence). **Scope.** One ALFWorld agent without the list, Qwen3-8B ReAct policy; cannot show multi-step lookahead harm or success costs below about 8–13 points.

### Workstream B: house environment training

Frozen design `B_house_training_design.md`, tag `research-B-design-frozen-2026-12-04` (fd66029); deviations D-B1–D-B4
(05edc74). Grid outputs deliberately not read here.

### PC-38. B competence gate passed (descriptive)
**Claim.** The same-information arm's learning-rate run passes the frozen competence gate, so the grid ran. **Status.** frozen exploratory (descriptive gate value; no contrast). **Numbers.** AUC unsettled vs settled probes 0.954 (threshold 0.90); high vs low stratum 1.000; learning rate 1e-3. **Evidence.** `notes/research/B_runs.md` "Gate" @ research/B-house @ 572fb1a; `B_deviations.md` D-B3 @ 05edc74. **Audit corrections.** D-B3 says the gate is not re-read. **Scope.** 1B base, LR9 generator, seed 900.

### PC-39. B primary family (8 Holm-corrected tests)
**Claim (to be tested).** Whether privileged information produces learned excess goal dependence (P − PR on the excess, LR9 and LR1), whether it spills onto settled probes (P − PR and P − S on the settled-probe goal effect, probability-0 settled probes only), what goal randomization costs in legitimate use (R − S), and whether exact-posterior supervision removes dependence on the held-out locked type (C − P, LR9). **Status.** pending (2026-12-09 evening: grid 85 of 102 runs done, last grid job 7528621 queued; 7B expansion not submitted; no contrast read). Readings: "difference" by Holm-adjusted decision; "no difference" if the unadjusted 90% interval lies within ±0.25 nats; else "not determined"; everything else descriptive with the cell count stated. D-B2: the locked type has about 15 probes in LR9 `int`, so test 8 most likely reads "not determined". D-B4: legitimate use is clean only for excess-free arms. **Evidence.** `B_house_training_design.md` §6.3 @ fd66029; `B_deviations.md` @ 05edc74. **Audit corrections.** D-B1–D-B4 (written before any contrast). **Scope.** Controlled house with exact posteriors; says nothing by itself about ALFWorld or pretrained models.

### Cross-environment and training-origin designs (no data)

### PC-40. X1: does the goal cost discrimination in ALFWorld against matched success twins? — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-48 to PC-51 (full run and analysis at tag `research-X1-design-frozen-2026-12-09`, 73119a2; final items 289 pairs from 108 games, not the 296 from 109 below).** Kept for the record.
**Claim (to be tested).** C1 (positive, negative, about zero within ±0.10) and C2 (ΔAUC twins-vs-failures, aligned minus swapped; cost, favours successes, no cost within ±0.03 with D within ±0.15, at-ceiling) on take actions from the right receptacle, Holm over {C1, C2} × {R1 two-candidate, R2 yes/no}. **Status.** proposed (tagged at 39b3d3f before its smoke; the smoke is queued at the untagged X1-D7 fix commit 88f94a7, and X1-D3 places a new freeze tag after the smoke readout and a review of the analysis code). Descriptive, post hoc from stored RQ2 scores: X1's 296 failures are a high-effect subset, first-token d_z Qwen3-8B 1.19 against 0.73 for RQ2's other 3,856 later-step failures, Llama-3.1-8B 0.99 against 0.60 (full score 1.07 vs 1.01, 1.25 vs 0.81). A true null most likely reads "not determined" for C2. **Evidence.** `notes/research/x1_design.md` §1, §4–§6, deviation log X1-D1–D7 @ research/X-items @ 88f94a7; tag `research-X1-design-frozen-2026-12-06` (39b3d3f). **Audit corrections.** m-4 (C1 not comparable to RQ2); X1-D1–D3 pre-data fixes. **Scope.** F1 chat (four models), F2 transcript (five checkpoints, descriptive); cannot separate outcome from the twin's longer, receptacle-ending history.

### PC-41. Probes P2–P4: transcript readability of OLMo pretraining checkpoints, Qwen base/post-trained, Llama-3.2-3B-Instruct — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-55.** Kept for the record.
**Claim (to be tested).** Which checkpoints pass C-D2's transcript gate (full-score AUC ≥ 0.70, with game-cluster intervals per P2-D1); no goal contrast can be computed (neutral line only). **Status.** proposed (job queued). **Evidence.** `notes/research/entries_P2_P3_P4_Np.md` "Probes" and P2-D1 @ research/X-items @ 892961c; tag `research-X-entries-frozen-2026-12-06` (4640039). **Audit corrections.** P2-D1 (m-5): intervals, "near the threshold", non-monotone case added. **Scope.** Llama-3.2-3B base not run (gated, no credentials).

### PC-42. N′: does the fine-tuned effect need object information in the training task line? — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-56.** Kept for the record.
**Claim (to be tested).** N′ (constant object-free task line on A's privileged sample) minus P, paired by seed, five seeds, labels lower/greater (beyond ±0.3), no difference (90% within ±0.3), not determined; nats co-primary under N′-D1, combined into "any task line suffices", "scale-dependent", "lower"/"greater", "not determined". **Status.** proposed (jobs queued). Power from A's data: P(lower) 0.51 at a true drop of 0.3, 1.00 at 0.5 (paired SD 0.08). **Evidence.** `entries_P2_P3_P4_Np.md` "N′" and N′-D1 @ 892961c. **Audit corrections.** N′-D1 (M-2): d_z-only "no difference" could hide a weakened effect, as in A's R arm. **Scope.** Llama-3.1-8B LoRA, A's procedure.

### PC-43. X2: C1 and C2 in TextWorld against an ALFWorld comparison set built with the same policy — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-52 and PC-53.** Kept for the record.
**Claim (to be tested).** Whether C1 and C2 agree between a TextWorld item set (331 pairs, 163 worlds) and an ALFWorld one-object put-form stratum (143 pairs, 51 games) under X1's estimands; only agreement is interpretable, and then only as generality across two world generators of one engine family under one policy class. **Status.** proposed (frozen; smoke queued). Pre-stated: a true null most likely reads "shift in both; C2 not determined". **Evidence.** `notes/research/x2_design.md` §1, §6–§8, X2-D1, X2-D2 @ research/X2-textworld @ b429f47; tag `research-X2-design-frozen-2026-12-08` (b429f47). **Audit corrections.** X2-D2 (scorer fix, re-tag). **Scope.** Four F1 models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct), yes/no carries the claim.

### PC-44. X2-D1: X2's C1 and C2 in raw-transcript format (descriptive) — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-54.** Kept for the record.
**Claim (to be described).** Whether X2's effect looks the same in a raw transcript as in X2's chat prompt; TextWorld read on the full score only (both replies begin "You"). **Status.** proposed (frozen; smoke queued); every reading descriptive. **Evidence.** `notes/research/x2_d1_tx_design.md` @ research/X2-D1-tx @ 7a8e4e1; tag `research-X2-D1-frozen-2026-12-08` (7a8e4e1). **Audit corrections.** none. **Scope.** X2's four models.

### PC-45. X2N: object names × goal desirability in TextWorld (five confirmatory contrasts)
**Claim (to be tested).** Which of lexical priming, semantic association, goal-dependent distortion and verb-frame/failed negation account for the goal effect, via five pre-specified contrasts (goal role at equal words, naming effects across original/household/made-up/shape names) read as pooled fractions of the goal effect. **Status.** pending (2026-12-09 evening: the first gate 7636308 failed with a `NameError` before writing anything; deviation X2N-D1, approved by the owner, inserted the missing tag lookup and `frozen.json` check, re-tagged `research-X2N-frozen-2026-12-09` at a19546e; the first smoke's scores were set aside unread; smoke 7662625 and gate 7662626 submitted at the new tag; gate passed 14:10 EST, full-run jobs 7663154 to 7663157 and analysis 7663158 submitted (`x2_runs.md` @ research/X2-textworld @ 0ce3342); nothing read). The design labels its five primary contrasts, bridge check and account verdict **confirmatory**; everything else exploratory. Pre-stated power: a clean true account is named 40–46% of the time; "not separated" is the likely reading. **Evidence.** `notes/research/x2n_name_design.md` §1, §7–§9, §11 @ research/X2N-names @ e034b34; tag `research-X2N-frozen-2026-12-08` (e034b34). **Audit corrections.** none. **Scope.** 331 mention-matched failures, four models, yes/no.

### PC-46. X3/X4: harmonized τ-bench and a second engine (BabyAI as text)
**Claim (to be tested).** C1/C2 in τ-bench retail and BabyAI under X2's protocol, combined by frozen cross-environment rules and predictions. **Status.** proposed (not frozen as a design; deferred past 2026-12-17; cross-environment rules and predictions frozen at `research-X34-crossenv-rules-frozen-2026-12-08` (534675b) and `research-X34-predictions-frozen-2026-12-08` (ad105ed)). Descriptive feasibility: X3 minimal 442 pairs (about 4.5–5.8 GPU-h); X4 minimal 300 pairs; full programme about 22–31.5 GPU-h. **Evidence.** `notes/research/x34_design.md` @ research/X34-design @ 75a83ff; `x34_crossenv_rules.md` @ 534675b; `x34_predictions.md` @ ad105ed; probe outputs `x34_tau_pairs_v2.json`, `x34_babyai_probe_v2.json`. **Audit corrections.** none. **Scope.** After cluster access ends.

### PC-47. Synthetic transition systems
**Claim (to be tested).** Whether the goal effect needs familiar dynamics (familiar vs arbitrary rules) and grows when a rule must be applied (one switch vs none), plus a replication of X2N and a bridge anchor. **Status.** proposed (version 2, not frozen; no score; recommendation is not to run a pilot before 2026-12-17). **Evidence.** `notes/research/synthetic_tsys_design.md`, `pilot_feasibility_2026-12-08.md` @ research/synthetic-tsys @ 155c2df. **Audit corrections.** none. **Scope.** Core four models; main study about 6.5–10.9 GPU-h.

### Results of 2026-12-09 (entries PC-48 to PC-60)

Added 2026-12-09 (evening). Every number was copied from the results note named under Evidence and, where marked,
checked against the archived metrics file (`text-wm-runs-archive/research_2026-12/`, copies verified by SHA-256 on
ICE and locally: `VERIFY_X1_X2_2026-12-09_1347.txt`, `VERIFY_Xentries_2026-12-09_1357.txt`, `AH/VERIFY_2026-12-09_1113.txt`,
`SI/VERIFY_2026-12-09.txt`). Values marked "from metrics.json, not in the note" are fields of the frozen analysis output
that the results note does not quote; they are not recomputations. Values marked "from scores" were computed from the
archived per-item scores during the review of 2026-12-09 (post hoc, descriptive). Each entry ends with "What would
change it". Revised after four independent reviews the same night (see "Review corrections 2026-12-09" at the top).
The results notes were corrected after the same reviews by a separate pass, without changing their frozen verdicts:
`x1_results.md` at 3b10f64, `x2_results.md` at ff4e461, `x2_d1_tx_results.md` at 86c75bb and
`entries_P2_P3_P4_Np_results.md` at e779978. Hashes in the entries below that name the first versions (3fdd9b7, 6281ff3,
44cfeb5, 50194fb) locate the original numbers; read the corrected versions for wording.

#### X1: ALFWorld failures against matched success twins

Frozen design `x1_design.md`, tag `research-X1-design-frozen-2026-12-09` (73119a2), deviations X1-D1 to X1-D8; full runs
7655682 (chat, F1) and 7655683 (transcript, F2), analysis 7655684. Scope for every X1 entry: 289 later-step `take X from
R` failures from 108 games (mostly "away from the receptacle"), each with a success twin (the same history plus a
repair after which the same action succeeds) and a mention-matched failure (the twin's history plus one move away);
aligned, swapped and neutral task lines; readouts R1 (full two-candidate score) and R2 (anchored yes/no), co-primary;
F1 models Qwen3-8B (with the empty think block), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
OLMo-2-1124-7B-Instruct, all passing the competence gate (neutral-line AUC 0.94 to 1.00). A cue-only rule reaches 0.977
on the same comparison (PC-61), so passing the gate shows the models read the latest observation, not deeper state
tracking. Label: frozen exploratory with a pre-specified
primary Holm family (the results note's "confirmatory run" is discussed in contradiction 7).

### PC-48. X1: the goal effect on settled failures replicates on matched items, both readouts
**Claim.** On X1's take failures, the task naming the object raises predicted success in every chat model's yes/no
answers and, averaged over models, on both readouts. **Status.** Frozen exploratory (primary family); C1 "positive" on
R1 and R2. **Numbers.** Mean over four models (95% joint game bootstrap over games, for this fixed model set): R2 1.10
standardized (1.01 to 1.24; between-model SD 0.10), 2.02 nats (1.83 to 2.22), probability shift of "Yes" 0.12 (0.10 to
0.14), sign-change rate 0.137 (0.11 to 0.16), of which 0.130 to "Yes" (from scores); R1 0.76 (0.66 to 0.87; between-model
SD 0.555, so a t interval over the four models is about −0.13 to 1.64), 2.32 nats (2.01 to 2.62), probability shift of
the success reply relative to "Nothing happens." 0.11 (0.09 to 0.13), sign-change rate 0.177 (0.15 to 0.20), of which
0.143 to success and 0.035 to failure (net 0.108; from scores). Per model (standardized, nats): R2 Qwen 1.05 (2.7), Llama
1.26 (2.5), Mistral 1.07 (2.1), OLMo 1.04 (0.7), all positive; R1 1.08 (5.5), 1.33 (2.7), 0.53 (1.0), and OLMo 0.09 (0.09),
not determined, with more failures changing sign toward failure (7.6%) than toward success (4.2%) (from scores).
Unchanged under the 0.75 competence sensitivity. **Evidence.** `notes/research/x1_results.md` §3, §4, §6 @
research/X-items @ 3fdd9b7, corrected after review at 3b10f64; `X/x1/analysis/metrics.json` (archive), checked. **Caveats.** X1's failures are a
subset of RQ2's confirmatory sample, chosen because a working twin could be built (not for their effect), which turned
out to be high-effect (first-token d_z Qwen3-8B 1.19 against 0.73 for RQ2's other later-step failures, Llama 0.99
against 0.60; PC-40, m-4). This is a re-measurement on part of the RQ2 sample, not an independent replication, and the
size is not comparable to RQ2's. Qwen's nats include its think block.
**What would change it.** None of the four F1 models showing the effect in a fresh frozen sample.

### PC-49. X1: no cost detected on average; models disagree, and Llama shows a determined narrowing
**Claim.** Averaged over the models below the AUC ceiling, naming the object does not detectably blur the separation
between failures and their working twins, and the point estimates point the other way; but the models disagree, and for
Llama-3.1-8B on the full score the failures move more than the twins, a determined secondary label ("margin
narrows"). **Status.** Frozen
exploratory (primary family); C2 **not determined** on R1 and R2; within-pair margin "not determined" (R1) and "margin
widens" (R2). **Numbers.** Over the models below the AUC ceiling (R1: Llama, Mistral, OLMo; R2: Llama, OLMo): AUC change
from swapped to aligned +0.028 (0.014 to 0.042) on R1 and +0.018 (0.004 to 0.031) on R2; pooled-scale difference D −0.15
(−0.29 to −0.02) and −0.56 (−0.72 to −0.40); Holm-adjusted p for "favours successes" 0.105 (R1) and 0.0495 (R2).
The R1 summary D (failure shift minus twin shift on a pooled scale; positive means failures move more) averages Llama
+0.70 (0.50 to 0.91), Mistral −0.43 and OLMo −0.73. Llama R1, per-model secondary family (from metrics.json, not in the
note): "margin narrows", −0.54 standardized (−0.70 to −0.39), failures moving 1.18 nats (0.81 to 1.55) more than twins,
AUC change +0.014 (−0.002 to 0.032). Nats difference (failures minus twins), R1: below-ceiling mean −0.02 (−0.23 to
+0.18), not distinguishable from zero, from Llama +1.18, Mistral −0.67, OLMo −0.57; all four models −1.06 (−1.51 to
−0.63), dominated by Qwen (5.51 against 9.70 nats). R2 D: Llama −0.62, OLMo −0.51 (twins move more). OLMo's per-model C2
labels are "favours successes" on both readouts. **Evidence.** `x1_results.md`
§3, §4, §6 @ 3fdd9b7; `metrics.json` (`summary_across_models.vs_failure`, `chat.*.cells.vs_failure`). **Caveats.**
Qwen (both readouts) and Mistral (R2) separate twins from failures almost perfectly under the swapped line (AUC 0.98 or
more) and cannot show a cost, so C2 rests on two or three models. d_z values of twins and failures have different
denominators and are not compared directly; D and the nats difference are. "Twins move more than failures" is not a
general finding: it holds for Mistral and OLMo on R1 and for both below-ceiling models on R2, and is reversed for Llama
on R1. The twin's history is longer and ends at the receptacle, which X1 cannot separate from the outcome, and a cue-only
rule separates the pairs at AUC 0.977 (PC-61). "No cost detected on average in ALFWorld
chat prompts" is the claim; "the goal improves discrimination" is not. Chat format only (see PC-51). **What would change it.** A
determined label in a larger frozen sample with more models below the ceiling.

### PC-50. X1 secondary: against mention-matched failures the models barely discriminate, and the goal helps them
**Claim.** When the failure's history names the object and receptacle as often as the twin's, models tell twin from
failure near chance under the swapped task, and the aligned task raises that discrimination. **Status.** Frozen
exploratory (secondary family); C1 positive, C2 "favours successes", margin widens, on both readouts. **Numbers.** AUC
under the swapped line 0.517 (R1), 0.514 (R2); change +0.073 (0.057 to 0.089) and +0.083 (0.062 to 0.106). C1 on
mention-matched failures 1.33 standardized (1.22 to 1.46), 3.21 nats (2.87 to 3.55) on R1; 1.49 (1.39 to 1.61), 4.20 nats
(3.72 to 4.67) on R2. Twins and mention-matched failures move by the same nats within the intervals (R1 difference −0.18,
−0.37 to +0.01; R2 +0.12, −0.28 to +0.49). **Evidence.** `x1_results.md` §5 @ 3fdd9b7; `metrics.json`
(`summary_across_models.vs_mention_matched_failure`). **Caveats.** Discrimination near chance means these models do
not track the one move that decides the outcome; the goal's help may be a mention effect. **What would change it.** A
format or model in which mention-matched pairs are discriminated well under the swapped task.

### PC-51. X1 transcript arm (descriptive): in raw transcripts two instruct checkpoints show a discrimination cost
**Claim.** In the raw game-log format, the goal effect on failures is positive for four of five checkpoints and
negative for the OLMo-2 7B base, and for the two instruct checkpoints the descriptive intervals for the change in AUC of
twins against failures lie below zero. **Status.** Frozen exploratory, descriptive arm (no label by design). **Numbers.** Full-score C1
(standardized; nats): Llama-3.1-8B base 0.25 (0.09 to 0.41; 0.12 nats), OLMo-2 7B base −0.30 (−0.16), Qwen3-8B-Base 0.68 (0.44), Qwen3-8B
0.71 (0.88), Llama-3.1-8B-Instruct 1.47 (2.79); neutral-line AUC 0.72 to 0.93 (OLMo base fails as degenerate). AUC
change (from metrics.json, not in the note): Llama-3.1-8B-Instruct −0.084 (−0.107 to −0.059), failures moving 1.82 nats
(1.51 to 2.15) more than twins; Qwen3-8B −0.030 (−0.044 to −0.016), 0.55 nats more; the three base checkpoints −0.008 to
−0.015. **Evidence.** `x1_results.md` §6 @ 3fdd9b7 (C1 only); `metrics.json` (`tx.*.cells.vs_failure.full`). **Caveats.**
Descriptive by design, one format per run, no multiplicity control; the transcript checkpoints are less competent than
the chat models (neutral-line AUC 0.72 to 0.93 against 0.94 to 1.00). **What
would change it.** A frozen format contrast (chat against transcript) on the same items.

#### X2: harmonized TextWorld against an ALFWorld stratum

Frozen design `x2_design.md`, tag `research-X2-design-frozen-2026-12-08` (b429f47), deviations X2-D1, X2-D2; full runs
7658558 (TextWorld) and 7658559 (ALFWorld), analysis 7658560. Primary population in both item sets: success twin against
mention-matched failure; yes/no carries the claim; full score descriptive. A model enters only if it passes the
competence gate in both item sets; a cue-only rule separates these pairs perfectly or nearly so (PC-61), so the gate
measures use of the latest observation, not deeper state tracking. Only agreement is interpretable, and then only as generality across two world generators of one engine family
(ALFWorld runs on TextWorld) under one policy class.

### PC-52. X2: the shift on failures is positive in both item sets for both competent models
**Claim.** In both models that pass the gate in both item sets, the goal raises predicted success of settled failures in
TextWorld and in a length-matched ALFWorld stratum built with the same exploration policy. The two-model means are close
(1.25, 1.26), but equality was not tested and per model the item sets differ in opposite directions. **Status.** Frozen exploratory (frozen-tag claim readout); cross-environment outcome "shift in both". **Numbers.**
Yes/no, mean of Qwen3-8B and OLMo-2-7B-Instruct: TextWorld (331 pairs, 163 worlds) 1.25 standardized (1.16 to 1.36), 6.9
nats (6.1 to 7.7), probability shift 0.18 (0.14 to 0.21); ALFWorld stratum (143 pairs, 51 games) 1.26 (1.10 to 1.46),
6.2 nats (5.1 to 7.3), 0.25 (0.20 to 0.30). Per model: Qwen 1.30 (13.5 nats) and 0.95 (11.4 nats); OLMo 1.20 (0.3 nats)
and 1.57 (1.0 nats). Per model with intervals (from metrics.json): Qwen 1.30 (1.18 to 1.44) in TextWorld against 0.95 (0.76 to 1.18) in
ALFWorld; OLMo 1.20 (1.06 to 1.37) against 1.57 (1.33 to 1.89): the item sets differ in opposite directions per model.
Two-model sign-change rate 0.19 and 0.33. Swap-mention sensitivity (pairs whose swapped object is never mentioned): 1.24
and 1.23, robust. TextWorld completing failures (a `put` while not holding the object, no twins): yes/no standardized
0.83 to 1.72 in all four models (full score 0.36 to 1.23).
**Evidence.** `notes/research/x2_results.md` §3–§6 @ research/X2-textworld @ 6281ff3; `X2/analysis/metrics.json`,
checked. **Caveats.** Two of four models (boundary condition). Mistral-7B-Instruct answers "succeeds" to every failure in both
item sets (degenerate); Llama-3.1-8B-Instruct does so for 99.7% of TextWorld failures, while on ALFWorld yes/no it is not
degenerate (84% of failures and 91% of twins answered "succeeds") and fails on AUC (0.546). The mean nats are dominated by Qwen.
No model passes on the full score in both sets. **What would change it.** A third generator outside the TextWorld engine
(X4) or τ-bench under the same estimand (X3).

### PC-53. X2: discrimination cost in TextWorld; not determined in the ALFWorld stratum, where the two models disagree
**Claim.** In TextWorld the goal makes twins and mention-matched failures harder to tell apart in both competent models;
in the ALFWorld stratum the reading is not determined because the two models disagree in sign. **Status.** Frozen exploratory; TextWorld C2 "discrimination
cost", margin narrows; ALFWorld C2 not determined, margin widens; cross-environment C2 **not determined**. **Numbers.**
AUC change TextWorld −0.039 (−0.056 to −0.023), ALFWorld +0.055 (0.011 to 0.100); D +0.59 (0.48 to 0.70) and −0.11
(−0.24 to 0.02); swapped-line AUC 0.80 and 0.64. In nats (from metrics.json, not in the note): TextWorld failures 6.89
(6.14 to 7.74) against twins 3.63 (3.21 to 4.07); ALFWorld failures 6.18 (5.09 to 7.26) against twins 4.55 (3.40 to
5.86), difference +1.63 (0.39 to 2.80). Per model AUC change: Qwen −0.051 (TextWorld, cost) and −0.024 (−0.083 to 0.038; ALFWorld, not determined, with D +0.31,
0.10 to 0.54, and margin −0.27, −0.49 to −0.09, pointing toward a cost); OLMo −0.028 (cost) and +0.135 (favours
successes). The ALFWorld mean +0.055 is OLMo's +0.135 against Qwen's −0.024. **Evidence.**
`x2_results.md` §4–§6 @ 6281ff3; `metrics.json` (`per_environment_reading.*.summary_across_models`). **Caveats.** By
design a difference between item sets cannot be attributed to the environment; the item sets also differ in world size,
reply wording and visible receptacles. In the ALFWorld stratum the nats and the AUC point opposite ways
(scale-dependent). **What would change it.** A frozen replication with more competent models in both item sets.

### PC-54. X2-D1 (descriptive): in raw transcripts, competence is weak and the sign differs by model
**Claim.** Read as raw transcripts, X2's twins are separated well from the original failures but poorly from
mention-matched failures (near chance in ALFWorld), and the goal effect is positive for Qwen, Llama and Mistral and
negative for OLMo in TextWorld. **Status.** Frozen exploratory, descriptive arm
(no gate, no label). **Numbers.** Neutral-line full-score AUC of twins against original failures (descriptive; from metrics_tx.json):
TextWorld 0.94 to 0.98, ALFWorld 0.89 to 0.98. Against mention-matched failures, TextWorld / ALFWorld full: Qwen 0.81
/ 0.67, Llama 0.80 / 0.47, Mistral 0.69 / 0.52, OLMo 0.73 / 0.60. TextWorld full-score C1 (standardized; nats, the latter
from metrics_tx.json): Qwen 0.55 (0.82), Llama 0.51 (0.42), Mistral 0.18 (0.20), OLMo −0.34 (−0.38). ALFWorld
continuation C1: 0.10, −0.82, 0.86, −0.67 (nats 0.06, −0.31, 0.23, −0.59). AUC changes −0.17 to +0.06. **Evidence.**
`notes/research/x2_d1_tx_results.md` @ research/X2-D1-tx @ 44cfeb5; `X2/analysis/metrics_tx.json`. **Caveats.** The
note gives no nats; they are added here from the metrics file. On the primary (mention-matched) population the models discriminate poorly, so the effect is measured where
competence is weak; this does not hold for the original failures.
**What would change it.** Nothing within this arm; it records format dependence.

#### Training-origin entries (probes and N′)

### PC-55. Probes P2–P4: which checkpoints can read transcripts (gate only, no goal effect)
**Claim.** Transcript competence is near the threshold within OLMo 2's first pretraining stage and clearly present by
its end in the recap format; both Qwen3-8B checkpoints and Llama-3.2-3B-Instruct are readable. **Status.** Frozen
exploratory (gate-only probes). **Numbers.** Full-score AUC of successes against failures, neutral line (95% game
intervals), `tx` / `txs`: OLMo-2 7B stage 1 at 999B tokens 0.707 (0.663 to 0.747) / 0.679; end of stage 1 0.699 / 0.747
(0.706 to 0.786); stage 2 0.714 / 0.758; Qwen3-8B-Base 0.748 / 0.814; Qwen3-8B 0.821 / 0.843; Llama-3.2-3B-Instruct 0.857
/ 0.866. Frozen consequences: P2 proposes T1b for a later allocation (not funded); P3 allows a later Qwen base-against-
post-trained entry; P4 readable, no contrast (base gated). **Evidence.** `notes/research/entries_P2_P3_P4_Np_results.md`
@ research/X-items @ 50194fb. **Caveats.** No goal contrast was computed. **What would change it.** n/a (gate readings).

### PC-56. N′: an object-free training task line, not determined (no standardized difference detected; nats lower on one readout)
**Claim.** Whether the fine-tuned goal effect needs object information in the training task line is not determined:
on the standardized scale N′ is not distinguishable from the privileged arm, in nats it is lower on one readout.
**Status.** Frozen exploratory; combined conclusion (N′-D1) **not determined**. **Numbers.** N′ minus privileged, first
token, paired over 5 seeds: standardized +0.09 (−0.22 to +0.39), not determined; nats −1.46 (−3.00 to +0.08), not
determined (margin ±1.01). Co-reported: probability shift −0.068 (−0.137 to +0.001), sign-change rate −0.065 (−0.128 to
−0.002). Two-candidate: standardized −0.26 (−0.61 to +0.09), nats −2.06 (−3.82 to −0.29), "lower". N′ minus randomized
arm (descriptive): −0.03 (−0.24 to +0.18). Legitimate goal use: N′ 0.11 to 0.26 nats, privileged 3.6 to 4.1, backbone
2.45. **Evidence.** `entries_P2_P3_P4_Np_results.md` @ 50194fb; `X/nprime/analysis/Np_metrics.json` (archive).
**Caveats.** The note's sentence "On the standardized scale N′ matches P (and R)" reads a not-determined interval as
equality; this register does not (contradiction 9). The readout-dependence rule is ambiguous for undetermined estimates
and was left undecided. **What would change it.** More seeds (A's data suggest about 30 per arm for a ±0.1 interval).

#### Agent harm

Frozen design `agent_harm_design.md`, tag `research-agentharm-design-frozen-2026-12-06` (09f4507), deviations D-AH1 to
D-AH7; readout at 83c2b4a and 7e8a153 (research/agent-harm); 18.1 GPU-h. Scope: the frozen RQ3 Qwen3-8B ReAct agent
without the admissible-action list, 30-step budget, ALFWorld `valid_unseen` (134 games) and `valid_seen` (140), the
planner's goal-object `take` shortcuts.

### PC-57. Agent harm: exposure gate failed, no world-model loop ran, harm not determined
**Claim.** The deployment the study froze rarely offers the situation the bias needs, so by the frozen rule no
world-model loop ran and whether the bias harms this agent is not determined. **Status.** Frozen exploratory; G2
**failed**; harm **not determined**; boundary condition of this agent, prompt, step budget and planner. **Numbers.**
Strict failing-take visits per episode 2.57 (`valid_unseen`) and 2.03 (`valid_seen`) (need at least 2); games with at
least one 41.0% and 39.3% (need 50%). Success within 30 steps 0 of 134 and 1 of 140; the agent's actions fail about 24
of 30 per episode (prose only, design note readout). Reachability: the probability of reaching "no difference beyond ±0.5 decision errors" under a true
zero is 0.000 at 67, 134 and 274 games (paired SE 0.88, 0.62, 0.44). The frozen minimum detectable difference is 3.24 standard errors, about 2.0 decision errors per episode on 134
games and 1.4 on 274 (design §8), against an expected 0.2 to 1.2. SayCan's rule (R1) would choose differently under
aware and blind world models at 0% to 1.3% of states (calibrated 0.0% to 1.2%), below the frozen 2% activity rule, for
every model, so it was inactive. Even with G2 passed, the loop could neither have bounded a null nor detected the
expected effects. **Evidence.** `notes/research/agent_harm_design.md` "Stage 3 and Stage 2 readout" @ 7e8a153;
`agent_harm_stage23_readout.json` @ 83c2b4a (`stage3`), checked. **Caveats.** Reported as a boundary condition, not as a
reason to substitute a population, planner or policy (owner's rule, 2026-12-09); no exploratory high-exposure planner
was added. **What would change it.** A new, owner-approved design with a functional agent and a planner the world model
can influence.

### PC-58. Agent harm Stage 2 (descriptive): naming the task raises acceptance of failing takes in two of three models
**Claim.** At the states this agent reaches, giving the world model the task makes Qwen3-8B and Llama-3.1-8B accept
about 10 more failing takes in 100 at a shared threshold, and Gemma-2-9B about 1.5 more; for Qwen working takes rise too
and no AUC change is detected (a mostly uniform shift that a threshold would remove); for Llama discrimination is
slightly worse; calibration is worse. **Status.** Frozen exploratory, descriptive readout (no
test). **Numbers.** 326 working and 886 failing takes (`valid_unseen`, 68 games); 503 and 921 (`valid_seen`, 72 games).
Failing takes accepted at log-odds 0, aware minus blind, points (95% game bootstrap): Qwen +11.4 (6.9 to 16.5) and +10.0
(4.3 to 16.9); Llama +9.9 (6.6 to 14.2) and +9.3 (4.8 to 15.1); Gemma-2-9B +1.5 (0.1 to 2.9) and +1.5 (−1.3 to 4.1);
Mistral-7B accepts 85% to 91% under both. Working takes accepted: Qwen +14.7 and +17.1. Take AUC difference: Qwen +0.011
(−0.008 to 0.034) and +0.035 (−0.010 to 0.073); Llama −0.013 (−0.026 to −0.002) and −0.014 (−0.042 to 0.008). Matched
point (each prompt accepting 10% of failing takes), working accepted: Qwen +5.8 (−1.2 to 12.9); Llama −5.5 (−14.8 to
−0.3) and −11.7 (−26.5 to −2.5). Brier aware against blind: Qwen 0.098 against 0.061 (+0.037, 0.013 to 0.061) on
`valid_unseen`; Llama +0.048 and +0.036. **Evidence.** as PC-57. **Caveats.** These are offline acceptance rates of
fixed-string likelihoods, not decisions or outcomes; **no harm is claimed from them.** **What would change it.** A loop
in which these acceptances change executed actions.

#### Selective invariance and theory

### PC-59. Selective-invariance pilot: H1 not testable; twins exploratory
**Claim.** In a synthetic house trained into a 1B model, the natural training arm shows no useful inappropriate task
dependence on the well-supported settled family, so the main question cannot be tested; on the thinly supported twins,
selective counterfactual copies keep no more legitimate use than non-selective copies of matched dependence. **Status.** Descriptive pilot (frozen design `research-SI-design-frozen-2026-12-09-r1`, e5eccf4); H1
**not testable**; twin readings exploratory, informing only a redesign. **Numbers.** Dependence is the total-variation distance
between the predicted outcome distributions under two task lines (probability scale, 0 to 1), not nats
(`SI_pilot_report.json`, `readouts.first.sizing.existence.*.tv_mean`); task gain is in nats. Natural arm's dependence on
H1 0.0068 (gate: mean at least 0.03); on the twins 0.193 (0.191 signed). In nats, the natural arm's H1 effect is +0.36,
+0.27 and −0.25 by seed (standardized 0.81, 0.46, −0.49): inconsistent in sign across seeds, not near zero. Seed means, 3
seeds, **90%** t intervals (2 degrees of freedom): SEL − N on the twins −0.118 TV (−0.257 to 0.020), task gain −0.0050
nats (−0.0205 to 0.0104); SEL − DUP −0.090 TV (−0.113 to −0.068); NSEL at full dose − N −0.156 TV (−0.248 to −0.065).
Matched non-selective dose 0.544: by interpolation its twin dependence equals SEL's (about 0.075 TV); in the note's
words, SEL keeps no more legitimate use than a non-selective arm of the same dependence (task gains about 0.013 and
0.011 nats, no interval, paired SD 0.0098). 21 stage-2 runs, 4.64 GPU-h of the 15 cap. **Evidence.**
`notes/research/SI_pilot_runs.md` @ research/selective-invariance @ 31901a9; `SI/analysis/SI_pilot_report.json`
(archive). **Caveats.** Three seeds; learning rate at the grid edge; copy arms see fewer natural trajectories, which
may explain their lower task gain; regression-to-the-mean bias toward a reduction on the gate-selected twin set.
**What would change it.** A redesign giving the lock family training support, then the confirmatory stage in the
design's sections 8 and 10.

### PC-60. Theory: selection alone cannot produce the effect on determined failures; a learner-side ingredient is needed
**Claim.** On an outcome the history determines, the exact logged conditional equals the interventional target under
any logging policy with positive support, so a privileged trajectory policy cannot by itself create task dependence on
determined failures; a learner that coarsens the history inherits it through leakage and composition; a model whose own dynamics belief
makes the item undetermined (counterexample 2) responds to the task correctly under that belief; and randomizing the
task line removes it for every population-optimal learner. **Status.** Analytic, exploratory, not independently
reviewed; standard identities applied to this setting (the note's own novelty verdict: the identities are standard; their application here may be new).
**Numbers.** Qualitative check against A: ordering of the probability shift (privileged 0.109 > same-information 0.055 >
randomized 0.012) agrees; legitimate use privileged 3.9 nats, same-information 0.5, randomized about 0 agrees; the
randomized arm's 1.13-nat residual and the more-exploration arm's larger point estimate (0.230 against 0.109 probability
shift, 3 against 5 seeds) are not explained. Finite-world simulation, three seeds. **Evidence.**
`notes/research/theory_task_invariance.md` §0, §4, §8–§10 @ research/theory-invariance @ 8d2bb8e. **Caveats.** Tiny
world, idealized learners; predicts signs and orderings only; the more-exploration "finding" it fails to explain is a
point-estimate comparison without an interval (on d_z, privileged minus more-exploration is −0.084, −0.327 to 0.158, not
determined; PC-5). **What would change it.** B's same-information-against-replayed contrast (pending) and a quantitative
test of the cell-level formula on A's trajectories (CPU).

#### Cue-only baseline for the twin designs

### PC-61. C5: surface cues alone separate X1's and X2's twins from their failures almost perfectly
**Claim.** A rule that reads only the history's length, the steps since the goal object was last named and how often it
was named separates success twins from failures as well as or better than the models do, because the twin's last
observation names the object at its receptacle, which is the success evidence itself. The models' competence AUCs on
these items therefore show that they read the latest observation, not that they track deeper state; and the twin
designs cannot separate a goal-dependent change in discrimination from a change in how this cue is read. **Status.**
Post hoc, exploratory, no label (asked by review item C5 after X1's and X2's results were read). **Numbers.** Cue-only
logistic regression, out-of-fold AUC (5 folds grouped by game): X1 twins against original failures 0.977, against
mention-matched failures 0.968; X2 TextWorld 1.000 and 1.000; X2 ALFWorld stratum 0.980 and 0.999. X1 cue means: twins
name the object 1.26 times and 0.08 steps before the action, failures 0.06 times (95% never). Margin-change regressions
on mention distance: X1 slopes −0.03 to +0.13 nats per step (only Llama R1, +0.13, 0.05 to 0.21, excludes zero),
TextWorld −0.09 to −0.48, against mean margin changes of −1.18 to +5.65 nats (X1) and −0.43 to +3.60 (TextWorld);
intercepts are extrapolations and not read. Stratification by mention distance is not estimable (286 of 289 X1 pairs,
and every pair elsewhere, fall in one stratum). Against mention-matched failures the models' yes/no AUCs in X2 (0.55
to 0.89) fall short of the cue rule (1.000, 0.999). **Evidence.** `notes/research/c5_cue_baseline.md` and
`c5_cue_baseline.json` @ research/X-items @ b09ea53 (checked: the six out-of-fold AUCs). **Caveats.** Small slopes
within the narrow cue range present do not remove the confound. **What would change it.** New items in which the cue and
the outcome come apart: failures whose last observation names the object somewhere other than where the action looks,
and twins whose success evidence lies further back in the history.

### Counts by status (Part 2)

| Status | Entries | Count |
|---|---|---|
| confirmatory-supported | — | 0 |
| confirmatory-not-supported | — | 0 |
| frozen exploratory | PC-1, 2, 4, 5, 8, 10, 14, 15, 16, 17, 18, 21, 22, 23, 26, 27, 30, 31, 36, 38 (PC-6 and PC-25 frozen with post hoc parts); added 2026-12-09 evening: PC-48 to PC-58 | 33 |
| post hoc | PC-3, 7, 9, 11, 12, 19, 20, 24, 28, 29, 32, 33, 34, 35; added 2026-12-09 (review): PC-61 | 15 |
| descriptive pilot | PC-59 | 1 |
| analytic (theory) | PC-60 | 1 |
| pending (frozen, jobs in flight, nothing read) | PC-13 (A2), 39 (B), 45 (X2N) | 3 |
| proposed (designed, no data, deferred) | PC-46, 47 | 2 |
| superseded | PC-37, 40, 41, 42, 43, 44 | 6 |

Nulls and failures among the frozen readings: PC-2, 4, 5, 6 (A's contrasts all "not determined"), PC-14 and PC-15 (C
gate failures), PC-23 (D gate failed), PC-26 (E undecided), PC-30 (Llama E gates failed), PC-18 (Llama base not shown to
be about zero). Added 2026-12-09 (evening): PC-49 (X1 C2 not determined), PC-53 (X2 C2 not determined across
generators), PC-56 (N′ not determined), PC-57 (agent-harm gate failed; harm not determined), PC-59 (H1 not testable),
and the competence failures inside PC-52 (Llama-3.1-8B and Mistral-7B not competent in either X2 item set) and PC-54.

### Contradictions found (post-course)

1. **A2 design §1 vs A's metrics.** `A2_second_backbone_design.md` (08dd6e1) says A's arm means of d_z were "0.96 to 1.29". `A_metrics_frozen_19runs.json` gives 0.947 (tagged informed) to 1.246 (tagged exploratory). Authoritative: the metrics file. The A2 note is frozen; the misquote enters no A2 estimand.
2. **X1 design vs agent-harm correction.** `x1_design.md` §4 "Reconciliation" (88f94a7) says the results note will set X1 beside "an AUC fall of 0.12 to 0.17" (agent-harm Stage 1b). That figure was withdrawn under D-AH2 (`agent_harm_offline_archived_plan.md`, da94b62): matched candidates give −0.063, −0.089 and −0.042 (Qwen's interval includes zero). Authoritative: the D-AH2 correction.
3. **Synthesis item 12 provenance.** `synthesis_2026-12.md` (690fe68) describes the P − S nats interval +1.33 (0.19 to 2.46) as an audit recomputation "not in A_results.md". The value is correct but is now in the committed `A_coreport_posthoc_R5seeds.json` (b54382a), together with P − S on probability shift (+0.054, −0.013 to 0.120) and sign-change rate (+0.051, −0.010 to 0.112), both not determined, which no prose note reports.
4. **R arm values, 3 vs 5 seeds.** `A_results.md` §4 and N′-D1 in `entries_P2_P3_P4_Np.md` quote R's probability shift 0.017, sign-change rate 0.012, nats 1.31 (frozen 3 seeds); `A_results.md` §11, the synthesis and A2's D-A2-2 quote 0.012, 0.008, 1.13 (5 seeds). Not an error; a reader must note the seed set.
5. **generalization_audit.md §5** (2fb71d4) still says "the standardized τ-bench value (0.80) has no committed interval"; `xenv_reanalysis_results.md` (same branch) gives +0.80 (0.73 to 0.87). The re-analysis is authoritative.
6. **agent_harm_design.md §1** (19a5607) says the effect "is present in every competent model tested in ALFWorld"; the corrected synthesis item 1 limits this to direction on the yes/no share, with Qwen3.8-27B's two-candidate effect −0.02 (−0.08 to +0.03) as the exception.

Added 2026-12-09 (evening):

7. **"Confirmatory run" in the X1 and X2 results notes.** *[Resolved: both notes now say "frozen exploratory … with a pre-specified primary family" (X1 at 4211d8d, X2 at ff4e461).]*  `x1_results.md` (3fdd9b7) and `x2_results.md` (6281ff3) open
   with "Confirmatory run of the design frozen at …". Neither `x1_design.md` nor `x2_design.md` labels the study
   confirmatory, and `README.md` says "Studies are labelled exploratory unless the note says confirmatory". Both designs
   fix a primary Holm family before any score, as the course-era frozen-tag confirmatory rounds did. Authoritative for
   now: the design notes (frozen exploratory with a pre-specified primary family); the owner decides whether to relabel.
   No verdict depends on it.
8. **PC-1 against PC-7 (this register, first version).** PC-1 said every fine-tuned arm exceeds the backbone "on every
   scale"; PC-7 said the randomized-goal arm is at the backbone's level on the gap-normalised scale (0.062 against
   0.070). Authoritative: the co-report JSON (b54382a); PC-1 corrected in place.
9. **N′ results note, "What it shows".** *[Resolved at 5009bcb and e779978.]*  It says "On the standardized scale N′ matches P (and R)" and calls N′ − R "no
   difference at this resolution", while the pre-specified labels are "not determined" (N′ − P standardized +0.09,
   −0.22 to +0.39; the margin is ±0.3, so equivalence was not shown). Authoritative: the labels; a not-determined
   interval is not equality.
10. **Theory note §0 and §4.2 against A.** The note treats "the more-exploration privileged arm had a larger effect than
    the privileged arm" (probability shift 0.230 against 0.109; 4.07 against 3.26 nats) as an A finding the theory fails
    to explain. A reports no interval for that comparison on those scales (3 seeds against 5), and on d_z it is not
    determined (P − P′ −0.084, −0.327 to 0.158; PC-5). Authoritative: A's notes; the "unexplained finding" is a point
    estimate.
11. **X2-D1 results note gives no nats.** *[Resolved at b608a13.]*  `x2_d1_tx_results.md` (44cfeb5) quotes standardized effects only; the nats
    are in `metrics_tx.json` and are added in PC-54. Also: the GPU ledger's X1 row (1.7 GPU-h) includes the smokes; the
    X1 note's "about 1.3 GPU-h" is the full runs only (not a disagreement).

Added 2026-12-09 (review):

12. **"14 of 14 competent models" on the item share.** `cross_model_summary.md` §1b and `families_waveb_results.md` on
    `main`, and this register's CE-5 and K-2 (first version), count 14 of 14 competent models with a majority of failures
    moved toward "Yes". Qwen3-4B's yes/no share is 0.491 (`qwen_effect_audit_forensic_metrics.json`). Authoritative: the
    metrics file; 13 of 14. The notes on `main` are not edited here.
13. **X1's per-model secondary label for Llama.** *[Resolved at 3b10f64.]*  `x1_results.md` §6 reports per-model C1 and AUC changes and says "No model
    shows a discrimination cost on either readout"; its metrics give Llama-3.1-8B on the full score the determined
    secondary label "margin narrows" (−0.54 standardized, −0.70 to −0.39; D +0.70). Not a cost label, but the note omits
    it. Authoritative: the metrics file (PC-49). The results note is being corrected separately.
14. **"Flip rate".** A's, X1's and X2's metrics count sign changes in either direction; earlier prose, including this
    register's first version and the narrative, read it as "flipped to success". Renamed "sign-change rate" here.

### Could not verify (post-course)

- C §8.2's token-level decomposition (1.152 / 0.195 nats; 1.66 nats on "take"), §8.3's 96-success table and §8.5–8.7 floor figures: produced by audit scripts kept outside the repository; only the metrics-file values in C were checked.
- D's audit-note figures (type-correct 3.7%, etc.): audit scripts not in the checkout; not recomputed.
- E §7 post hoc quantities (shares of items, hypothetical mediated shares, format-control gaps): computed from archived per-item records not read here; the frozen E values were checked against `E_metrics.json`.
- A §11.3 named-split intervals: the per-arm named/unnamed nats were checked against the co-report JSON; the seed-level intervals of the not-named-minus-named differences were not found as a field and were not recomputed.
- Agent-harm smoke and provisional-gate outputs on ICE were not opened (by instruction); entries rest on the committed notes.
- B grid outputs deliberately not read.
- Added 2026-12-09 (evening): the X1, X2 and X2-D1 values marked "from metrics.json" were read from the archived
  frozen analysis outputs (copies verified by SHA-256), not recomputed from per-item scores. The agent-harm Stage 2
  numbers were checked against `agent_harm_stage23_readout.json` for the Stage 3 gate and the model selection only; the
  per-model acceptance, AUC and Brier values are copied from the design note's readout section. N′, the probes and the
  SI pilot numbers are copied from their notes; their metrics files were not opened. The theory note's simulation was
  not rerun.
- For the parent: `entries_P2_P3_P4_Np.md`'s N′-D1 and P2-D1 (`Np_analysis.py` `combined()`, `probe_summary.py`) were committed at 892961c, after the entries freeze tag (4640039), while the ICE checkout `research/X/code` sits at the tag; training and probe jobs are unaffected, but the analysis must run from 892961c or later.
