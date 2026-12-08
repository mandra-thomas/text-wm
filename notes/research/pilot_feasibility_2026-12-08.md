# Can a small synthetic-world or BabyAI pilot run before cluster access ends? (feasibility note, 2026-12-08)

**Status.** Planning note, CPU only. No model was scored and no job was submitted. It answers one question: given
the compute and the calendar that remain before cluster access ends on 2026-12-17, is a small pilot of either new
item source worth running, and if so which one? The full synthetic design is in `synthetic_tsys_design.md` (same
folder); the BabyAI stage (X4) is in `x34_design.md` and its review `review_x34_2026-12-07.md` on branch
`research/X34-design`.

**Terms.**
- A **pilot** here is a small scoring run whose purpose is to decide whether, and in what form, a larger study is
  worth building. It is exploratory by definition; nothing it shows is a confirmatory reading.
- A **synthetic world** is a text world produced by the project's own generator (`wf/research/syn/`), with rules
  printed in the prompt. Its **rule families** are familiar rules (a box must be open to take from it), arbitrary but
  consistent rules (a box must be, for example, blue), and rules that contradict common sense (a box must be closed).
- **Competence** is whether a model can tell a success twin from its mention-matched failure at all, read under the
  neutral task line, before any goal is involved. The project's gate is an area under the ROC curve (AUC) of at least
  0.70 on the two-candidate score.
- **GPU-h** is GPU-hours on the cluster's L40S-class GPUs.

## 1. The constraints

**Calendar.** Today is Tuesday 2026-12-08. Cluster access ends Thursday 2026-12-17, and every output must be copied
off the cluster and checksummed before then. Working back, results should exist by about Tuesday 2026-12-15, so the
copy, the checksum and a margin for a failed transfer fit into 15–16 December.

**Queue.** The GPU queue is saturated. None of the project's jobs has started for about a day.

**Priority order** (fixed by the project owner; a pilot would sit below all of it):
1. the agent-harm experiments;
2. the frozen X1 and X2 runs;
3. the X2 raw-transcript format arm and the object-name test (combined cap 9 GPU-h, which must freeze by
   2026-12-11).

Any pilot would be submitted at the lowest priority (`#SBATCH --nice=1000` or higher), so the scheduler starts it
only when no higher-priority job of the project is waiting.

**Budget.** The post-course ceiling is about 175 GPU-h, with about 172 committed centrally, so the uncommitted
headroom is about 3 GPU-h. (The coordinator's ledger on `research/post-course-2026-12` was updated the same day to a
ceiling of about 200 with about 192 committed centrally and about 229 if every study reached its cap; either way the
headroom at the central estimates is a few GPU-h and is negative at the caps.) That headroom is also the only margin
for overruns of the studies above. Every one of them has a cap above its central estimate.

## 2. The options

### (a) The smallest synthetic pilot that is scientifically meaningful

**What it would ask.** Only one question: *do 7–8B instruction models follow rules printed in the prompt when the
rules are arbitrary or contradict common sense?* The full synthetic design rests on this. Its rule-family factor, and
with it the test of the plausibility account (the goal effect appears only when the world's rules are familiar),
can be read only in families where models pass the competence gate. If models fail the arbitrary or counter-intuitive
family, the full design must change (rules taught by examples, a different arbitrary rule, or larger models) before
any goal effect is scored.

There is a specific reason to doubt competence. In the project's earlier stated-rules study (`notes/bayesenv_results.md`),
Qwen3-8B and Llama-3.1-8B used the stated evidence only weakly (slopes of their yes/no log-odds on the exact
log-odds of 0.16 to 0.27), used a stated base rate in the wrong direction, and both models' reply readouts failed
their gates. That world was probabilistic and harder than this one, which is deterministic, so it does not predict
failure here, but it shows that competence on printed rules cannot be assumed.

**Smaller questions are not worth asking.** A goal-effect pilot at this size cannot reach any reading. With 45
skeletons (one rendering of each skeleton per cell), one cell's C1 has a standard error of about 0.15 to 0.18
(`syn_sizing.json`), so a per-cell "positive" needs an effect of about 0.4 or more, and every mechanism contrast is
far wider than the zones it would be read in. Scoring goal lines would also create exactly the temptation the owner
has ruled out: picking the confirmatory conditions from the exploratory pilot's largest effects. **The pilot therefore
scores the neutral line only.** It is blind to the goal effect by construction.

**Design** (the `competence` version of `wf/research/syn/items.py`; dry run in `syn_dryrun_report.json`).
- 45 skeletons, each rendered under the three rule families, two namings (real nouns and made-up words) and two
  depths: shallow (the box's flag is shown just before the action) and one rule application (one switch of the flag
  after it was shown). Each rendering gives a success twin and its mention-matched failure: 24 items per skeleton,
  1,080 items in all.
- Arms: the neutral task line only, read with the two-candidate score (2 passes) and the yes/no question (1 pass):
  3 passes per item, 3,240 per model.
- Models: the four core models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct),
  chosen because they are the models every harmonized stage scores, not because of any effect size. A three-model
  version drops the last in that fixed order.

**Readings** (exploratory; all pre-specified here before any score).
- For each model and rule family: the neutral-line two-candidate AUC at each depth with its 95% interval (95%
  half-width about 0.06 to 0.11 at 90 pairs per family and depth, `syn_sizing.json`), the yes/no validity gate (mass at least
  0.5, not degenerate), and the **parity check**: at one rule application, an AUC below 0.5 means the model reads the
  shown flag and ignores the switch.
- **Viability rule for the full design** (fixed now): a rule family is *viable* if at least half of the scored models
  have an AUC of at least 0.70 in it at both depths. Then:
  - all three families viable: the full design goes ahead as written;
  - familiar and arbitrary viable, counter-intuitive not: the counter-intuitive family becomes a descriptive stratum,
    and the plausibility account is tested with familiar against arbitrary only;
  - arbitrary not viable: the family contrast, and with it the plausibility test, cannot be read; the design is
    revised (rules shown by examples as well as stated, or a simpler arbitrary rule) and the pilot is repeated before
    anything else;
  - familiar not viable: the rendering or the prompt is at fault; the design is reworked before anything else;
  - one rule application fails while the shallow depth passes: the depth factor is restricted to distance (steps
    back) and the rule-application level is dropped from the confirmatory family.
- Nothing about the goal is read, because nothing about the goal is scored.

**GPU-h.** Scoring 3,240 passes per model at the measured 0.15–0.26 s per pass is 0.14–0.23 GPU-h per model. With
four models in one job and the project's start-up of about 0.3 GPU-h per job, the total is about **1.1–1.5 GPU-h**
(1.7–2.1 if each model ran in its own job; three models in one job about 0.9–1.2). The per-pass rate was measured on
ALFWorld-length prompts; the synthetic prompts are at most about 800 tokens under every tokenizer checked
(`syn_dryrun_report.json`), no longer than X2's TextWorld prompts and shorter than ALFWorld's. At batch size 1 a pass
at these lengths is latency-bound, so the same rate is used; the smoke would measure it.

**Engineering.** The generator, the second oracle, the prompts and the dry run exist (this branch). Still needed:
- a scoring adapter: X2's `score.py` with the synthetic items file, `prompts.messages` and the three neutral arms,
  plus the run records and resume rules (0.5 day);
- a small analysis script: the per-family, per-depth AUCs with the skeleton-clustered bootstrap, the parity check,
  the yes/no gate and the viability rule (0.5 day);
- one independent review of the generator, prompts, scorer adapter and this rule, with fixes (1 to 1.5 days; the
  project's rule for an exploratory study is one review);
- freeze tag, smoke (a few items per model, which also measures the real per-pass rate), smoke readout committed (0.5
  day).

That is **2.5 to 3 working days**. The earliest freeze is Friday 2026-12-11 if work starts on Wednesday morning, and
the reviewers would then be needed at the same time as the X2 format arm and object-name test, which must freeze by
the same day and rank above it. Placing the pilot's review after those freezes gives a **freeze on Saturday
2026-12-12**.

**Latest start.** At the lowest priority the job starts only when the project's higher-priority jobs are not waiting.
The run itself takes about an hour of wall time. To have results by Tuesday 2026-12-15, the job must start by about
Monday 2026-12-14 at noon, leaving a day for a restart and for the copy. Whether a nice-1000 job starts at all in that
window depends on how fast the higher-priority work drains, which nobody can predict in a queue where nothing has
started for a day.

**Risk to higher-priority work.**
- Scheduling: at nice 1000 it does not overtake the project's own jobs. But on a shared cluster its GPU time counts
  against the project's fair-share standing, which lowers the priority of every later job the project submits; any
  agent-harm or X2 job still waiting when it runs would start later.
- Budget: 1.1–1.5 GPU-h is a third to a half of the uncommitted headroom, which is also the overrun margin of the
  higher-priority studies.
- People: one more review between 9 and 12 December competes with the X2 freeze.

### (b) The smallest BabyAI pilot (X4 with the review's B3, S7 and S8 fixes)

**What it would ask.** Whether C1 and C2 appear in a second engine family (a grid simulator rendered as text) under
X2's protocol.

**The fixes it needs** (`review_x34_2026-12-07.md`):
- B3: MiniGrid's pickup acts only on the cell directly in front, a rule the prompt never shows. The action semantics
  must be stated in the system text, or an example must show a different action failing on a side-adjacent object,
  and competence must then be measured.
- S7: the history-length bands cannot be filled from 150 worlds per level; two to three times as many worlds are
  needed, and the policy artefact (facing X, "going forward" into it, walking away) must be removed.
- S8: the swapped object must share neither colour nor type with X.

**Readings at minimal size.** X4's minimal version (300 pairs) can read C1 "positive" when the effect is above about
0.2 and C2 "no cost" only when the AUC change is within about 0.01 of zero (`x34_design.md` §9). Alone it gives one
environment's reading; the cross-environment criterion of X34 needs X3 as well, which is deferred.

**GPU-h.** About 2.4–3.6 for the minimal version with four models (`x34_design.md` §10), most or all of the
uncommitted headroom. A cut-down version (two models, 150 pairs) would be about 1–1.5 GPU-h and would read C1 at a
resolution of about ±0.3, which is not enough to say anything new.

**Engineering.** X34's own estimate for the minimal X4 is 8 to 9 working days (builder, pinned renderer, examples,
validation, two review rounds, freeze). Even halved by skipping a review round, which the project's rule for a new
benchmark does not allow (full measurement validation before scoring any new benchmark), it cannot freeze before about
2026-12-15. **It cannot finish before access ends.** The owner has also already deferred X3 and X4 past 2026-12-17.

### (c) Neither

**What it would mean.** No new GPU job before 2026-12-17. CPU work continues: the competence pilot (a) is brought to
a frozen, runnable state (scoring adapter, analysis script, review), so that it can run as the first job whenever
compute next exists. The full synthetic design stays a proposal.

**What is lost.** The competence answer arrives later. Nothing else: the synthetic items are generated from code
and seeds, so, unlike X2's items, they do not depend on anything stored on the cluster, and a run in January is as
good as a run this week. Without new compute after 2026-12-17, the full design cannot run anyway, so the decision the
pilot informs has no deadline before then.

## 3. Comparison

| | (a) synthetic competence pilot | (b) BabyAI minimal | (c) neither |
|---|---|---|---|
| Question answered | do models follow printed arbitrary and counter-intuitive rules (decides whether the full synthetic design is viable) | do C1 and C2 appear in a grid-simulator engine | none now |
| Readings reachable | per-family AUC within about ±0.06 to ±0.11; the viability rule; the parity check | C1 "positive" if above about 0.2; C2 rarely determined; one environment alone | — |
| GPU-h | about 1.1–1.5 (four models, one job); 0.9–1.2 with three | about 2.4–3.6 | 0 |
| Engineering days | 2.5–3 | 8–9 | about 1.5 (adapter, analysis, review) for a later run |
| Review and freeze | one review 2026-12-11/12; freeze 2026-12-12 | not before about 2026-12-15 | review when convenient |
| Latest start for results by 2026-12-15 | Monday 2026-12-14, noon | not reachable | — |
| Risk to higher-priority work | low through the queue (nice 1000), real through fair-share and through using a third to a half of the overrun margin; one more review during the X2 freeze | high: uses most of the margin, cannot finish | none |

## 4. Recommendation: (c), with the competence pilot made ready to run

**Do not plan a GPU pilot before access ends.** Spend the remaining CPU time making option (a) runnable (scoring
adapter, analysis script, one review, freeze tag), and run it as the first job when compute next exists.

The reasons, in order:

1. **The queue makes the run itself unlikely.** A job at the lowest priority starts only after the project's
   higher-priority jobs, and none of those has started for a day. If they do not drain before about 2026-12-14, the
   pilot never starts, after costing a review and a freeze in the busiest week.
2. **The headroom is the overrun margin of the priority work.** About 3 GPU-h are uncommitted, and every
   higher-priority study has a cap above its central estimate. Spending a third to a half of that margin on a study
   of lower priority shifts risk onto the agent-harm and X2 results, which the owner ranks first.
3. **Nothing is lost by waiting.** The pilot needs no stored data and no environment that disappears on 2026-12-17.
   Its answer matters only for a full design that cannot run before new compute exists either.
4. **BabyAI is out of reach regardless**: 8 to 9 working days of engineering against 6 working days left, and most of
   the headroom.

**The one exception, stated now so it is not decided on the day.** If by Friday 2026-12-11 at 18:00 all of the
following hold, option (a) may be frozen and submitted:
- every agent-harm, X1, X2, X2-format and object-name job has *started* (not merely been submitted);
- those studies' smoke projections leave at least 2 GPU-h of uncommitted headroom at their caps;
- the pilot's review is complete with no must-fix finding open.

Then submit by Saturday 2026-12-12 at 12:00 with `--nice=1000`, four models in one job, a wall time of 2 h and a hard
cap of 1.5 GPU-h; cancel it if it has not started by Monday 2026-12-14 at 12:00. Otherwise, (c) stands and nothing
is submitted.

## 5. What the competence pilot would and would not tell us

It would tell us, per model and rule family, whether printed rules are followed at the two simplest depths, and
whether models read the shown flag but ignore a later switch. It would fix the viability of the rule-family and
rule-application factors before any goal effect is scored.

It would not tell us anything about the goal effect, its mechanism, or the cost of scoring the full design (the smoke
of the full design measures that). A pass is also not a guarantee: competence at depths of zero and one rule
application says little about the distance factor, and the four core models are not the scale and training-stage
ladders of the full design.
