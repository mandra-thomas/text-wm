# Workstream 7 triage: which inexpensive experiments could separate the six candidate explanations? (2026-12-14)

**Status.** Planning note, not a result. Written on `research/targeted-2026-12` from the claims register (sixth update,
8239ef4), the status note of 2026-12-13 and the coverage audit of 2026-12-14. Nothing here is approved. Scope was
narrowed by the coordinator on 2026-12-14: evidence retrieval against application as an off-the-shelf study, goal-role
and semantic contrasts in off-the-shelf models, and any ALFWorld replication belong to the Paper A agents
(`research/paperA-state-belief`, `research/paperA-legit-semantic`, `research/paperA-alfworld-validity`); this note
keeps the separations that need trained house-world models. GPU priority now goes to Paper A; the designs implemented
here are built and smoke-ready but expect lower priority.

## 1. How the candidates were ranked

The owner asked for experiments that could *materially change a central scientific conclusion*, not repeats with
slightly different parameters. For each separation the note states what the register already establishes, which
conclusion is at stake, the cheapest design that could move it, and what it would cost on ICE. "Information gain per
GPU-hour" is judged, not computed: a design scores high when (a) its plausible outcomes lead to *different* written
conclusions (not one outcome that confirms and one that is "not determined"), (b) it reuses existing runs, probes and
exact references so that most of its arms cost nothing, and (c) its power at the minimal plan is adequate by the
seed SDs already measured. Cost is in GPU-hours from committed run records (DR3: 219 s a Qwen3-1.7B-Base LoRA run on
an H200, job 7711143; W2s2: 1.747 GPU-h for six OLMo-2-1B pairs plus calibration; DR's scratch platform: 150 runs in 28
minutes on 24 CPU cores, job 7702898).

## 2. The six separations

**(1) Learned statistical shortcut against (2) pretrained semantic association.** *Established:* from-scratch models
with no pretraining learn most of the privileged or coupled excess (W6, DR: slope 0.86); in Qwen3-1.7B-Base the coupling
is learned to about 0.83 of a perfect learner (DR3); without object names the no-task-line arm's effect is still
present (W2s2, 1.03 nats). *Open:* whether a pretrained prior adds to or shapes what is learned, and how much of the
coded effect the take–listing contingency carries (W2s2's kept fraction, "not determined", R5). *At stake:* K-8 and
K-14's reading that the fine-tuned effect is a learned shortcut of the logging data. *Cheapest decisive design:* couple
a goal-*irrelevant* action at the same strength (TG Q1, below): a learner that only picks up associations learns both
couplings equally, a prior of the pretrained backbone makes the goal-relevant one easier (in Qwen, goal role and
repetition of the object word are not separated); the same contrast from scratch (CPU) is a symmetry and pipeline check,
because there the two couplings are exchangeable by construction. On each platform two of the three arms Q1 uses are
reused runs. A W2s2 follow-up on fresh pairs would
answer the contingency share in the coded world, but at about 3.5 GPU-h for twelve pairs and with a result that, either
way, leaves the shortcut account standing (it separates two routes of one learned shortcut); ranked lower.

**(3) Goal-role effects.** Off-the-shelf contrasts are owned by Paper A. In trained models the open question is the
same as (2): does the goal role of the task line make a coupling easier to learn? TG Q1 answers it for one backbone,
with goal role and repetition of the object word not separated.

**(4) Evidence retrieval failure against (5) failure to apply retrieved evidence.** In off-the-shelf models this is
Paper A's (state tracking and belief consistency). In trained house models the matching question is registration
against suppression of the goal term (XA, ESp "not testable"), which ES-v2 owns. Nothing is added here; the gap table
lists the owners.

**(6) Generalization of learned coupling to settled outcomes.** *Established:* privileged training spreads to failed
retries against both comparators in OLMo-1B, OLMo-7B and Qwen-1.7B (B2, B7Bt, FAM); in DR3's coupling arms the
informed side's retry effect is positive (rp1 +0.46, rph +0.64 nats) while the anti-informed side does not reverse
(T5 "no difference: no reversal"); from scratch both directions spread (DR). *Open:* why pessimism does not spread in
Qwen when optimism does. *At stake:* K-14's "carries over to settled outcomes". *Cheapest designs:* (a) the secondary
retry readouts of TG (does a goal-irrelevant coupling spread to the other object's settled retries; does inverse-
propensity weighting remove settled spread along with the open-take excess), at no extra cost; (b) a CPU re-analysis of
DR3's stored per-item retry scores by registration strength and arm (exploratory, zero GPU; not implemented here,
recommended to the ES-v2 or theory owners, who hold the registration question). A dedicated GPU design (for example
retry exposure varied at fixed coupling) was withdrawn once already after review (DR3x) and is not proposed.

**Two uncovered factors (workstream 2).** *Causal relevance against statistical association of action and goal:* TG Q1
manipulates whether the coupled action involves the object the goal names, at equal statistical strength (in Qwen,
goal role and repetition of the object word are not separated). *Evaluation policy against logging policy:* TG scores
the naive and the weighted model against both evaluation references (an actor who chooses as the logging player, which
requires knowing the hidden layout, or one without layout knowledge). That each model is closer to the reference it was
trained toward is near-certain once the weighting works, so that crossover is descriptive; the primary question (TG
Q3) is whether the weighted model is as accurate as an uncoupled model for the actor without layout knowledge. ES-v2's
design does neither (checked, `ESv2_design.md` at c9e6eb8).

## 3. Ranking

| Rank | Design | Separates | New runs | GPU-h (minimal / full) | Conclusions it can move | Status |
|---|---|---|---|---|---|---|
| 1 | **TG Q2 + Q3**: rp1 coupling under LR9 trained as logged and with exact inverse-propensity weights, against DR3's r0_LR9; scored against interventional and on-policy references | net excess against the uncoupled model; evaluation against logging policy | 16 / 32 Qwen | shares the TG budget | first remedy that could bring the net task dependence of coupled data to the uncoupled model's without removing the task line (earlier ones stopped at gates or removed legitimate use too); whether the weighting's variance cost matters off-policy | implemented, tests pass, smoke-ready; revision 2 after review |
| 2 | **TG Q1**: goal-irrelevant coupling (xp1) at rp1's strength, Qwen, with a from-scratch symmetry check | learned association against an asymmetry of the pretrained backbone (goal role or word repetition) | 8 / 16 Qwen + 30 scratch (CPU) | shares the TG budget | K-14's "learned shortcut"; whether the named object's coupling is learned more in a trained model | implemented, tests pass, smoke-ready; revision 2 after review |
| — | TG as one chain | both | 25 / 49 Qwen (with one anchor rerun) | about 1.8 / 3.3 expected (2.68 / 4.59 reserved) | | `TG_design.md` |
| 3 | DR3 per-item retry re-analysis by registration | settled generalization | 0 | 0 (CPU) | K-14's settled clause, descriptively | recommended, not implemented (owner: ES-v2 or theory) |
| 4 | W2s2 follow-up on 12 fresh pairs | contingency share of the coded effect | 24 OLMo-1B | about 3.5 | PC-110's kept fraction | not designed; low gain per GPU-hour |
| — | retrieval against application; goal role in off-the-shelf models; ALFWorld replication | | | | | Paper A agents |

TG Q1 and Q2/Q3 are one study with one chain, because they share the platform, the probe file, the reused DR3 runs and
the job pipeline; their readings are separate, with Holm over the three primary tests (Q1, P2, Q3) together, which
costs a little power and keeps the error rate honest.

## 4. Why not more

The remaining 7.3 unallocated GPU-hours (coverage audit) are wanted first by Paper A's studies, X34-v2 and ES-v2, and
ICE closes on December 17 (jobs end by 2026-12-16 21:00 EST). TG's minimal plan fits in about 1.8 GPU-hours. Nothing
else in this triage reaches a comparable gain for its cost.
