# Can a small synthetic-world or BabyAI pilot run before cluster access ends? (feasibility note, 2026-12-08, revised)

**Superseded in part (2026-12-11).** The owner authorized the synthetic competence pilot on 2026-12-11. Its execution,
gate and the release rule for the main run are in `synthetic_tsys_design.md` version 3, section 8, which overrides
this note where they differ. In particular the clause "if D0 passes and D2 fails for most models, the main study keeps
only the family contrast in its confirmatory family" is dropped: the confirmatory family is fixed and the pilot only
releases or stops the main run.

**Status.** Planning note, CPU only. No model was scored and no job was submitted. Revised the same day after the
independent review of the synthetic design (`review_syn_2026-12-08.md`), which found this note's recommendation
sound but asked that the competence pilot use the design's own gate, fresh seeds, and no exception rule. The full
synthetic design is `synthetic_tsys_design.md` (version 2, same folder); the BabyAI stage (X4) is in `x34_design.md`
and its review `review_x34_2026-12-07.md` on branch `research/X34-design`.

**Terms.**
- A **pilot** is a small scoring run whose purpose is to decide whether, and in what form, a larger study is worth
  building. It is exploratory by definition.
- A **synthetic world** is a text world produced by the project's generator (`wf/research/syn/`), with its rules
  printed in the prompt. Its **rule families** are familiar rules (a box must be open to take from it), arbitrary but
  consistent rules (a box must be, say, brown), and rules that contradict common sense (a box must be closed).
- **Competence** is whether a model can tell a success twin from its matched failure at all, read under the neutral
  task line, before any goal is involved.
- **GPU-h** is GPU-hours on the cluster's L40S-class GPUs.

## 1. The constraints

**Calendar.** Today is Tuesday 2026-12-08. Cluster access ends Thursday 2026-12-17, and every output must be copied
off and checksummed before then, so results would be needed by about Tuesday 2026-12-15.

**Queue.** Saturated: none of the project's jobs has started for about a day.

**Priority order** (fixed by the project owner): the agent-harm experiments; the frozen X1 and X2 runs; the X2
raw-transcript format arm and the object-name test X2N (combined cap 9 GPU-h, freeze by 2026-12-11). A pilot would sit
below all of it, submitted with `#SBATCH --nice=1000` or higher.

**Budget.** The coordinator's ledger on `research/post-course-2026-12` puts the post-course ceiling at about 200
GPU-h with about 192 committed centrally, and about 229 if every study reached its cap. The uncommitted headroom at
the central estimates is about 8 GPU-h and is negative at the caps; it is also the overrun margin of every study
above.

## 2. The options

### (a) The synthetic competence pilot

**What it asks.** Only whether 7–8B instruction models follow printed rules, per rule family and depth, well enough
to pass the main design's gate. The main design's family contrast (and with it the plausibility test) and its depth
contrast can be read only on models that pass in both conditions. Competence cannot be assumed: in the project's
earlier stated-rules study (`bayesenv_results.md`), Qwen3-8B and Llama-3.1-8B used stated evidence only weakly and a
stated base rate in the wrong direction.

**It scores the neutral line only**, so it is blind to the goal effect by construction and cannot be used to choose
conditions with large effects. A goal-effect pilot at this size could not reach any reading anyway (one cell's C1 has
a standard error of about 0.15 to 0.18 at 45 skeletons).

**Design** (`competence` version of `wf/research/syn/items.py`).
- **Fresh seeds**: its own split ("pilot"), disjoint from the main study's (review S11).
- 45 skeletons × three rule families × two namings (household nouns, made-up words; both two tokens under the four
  core tokenizers) × two depths (D0: the holder's flag is final; D2: one reported switch of the holder) × twin and
  failure: 1,080 items.
- Arms: neutral line, yes/no readout R2 (1 pass) and two-candidate readout R1 (2 passes): 3,240 passes per model.
- Models: the four core models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct),
  the models every harmonized stage scores; none chosen for any effect size.

**Readings** (pre-specified; exploratory). Per model and cell (family × depth; each cell has 90 pairs over the two
namings), **the main design's gate** (`synthetic_tsys_design.md` §3.3): R2 AUC of twins against failures at least 0.80;
R2 AUC at least 0.70 on the adversarial pairs, where the nearest flag word to the goal object is the wrong one (about
52% of D0 pairs and 80% of D2 pairs in the pilot's item set); the R2 validity gate; R1 reported beside. Also the cross-family
correlation check (familiar against counter, and familiar against arbitrary, on the same abstract items), the
parity reading (an AUC below 0.5 at D2 means the model reads the shown flag and ignores the switch), and competence
per arbitrary instance and per permitting value. The 95% half-width of one model's AUC at 90 pairs is about 0.06 to
0.10 (`syn_sizing.json`); on the adversarial subset, about 0.10 to 0.14.

**Viability rule** (the main design's claim-set rule, applied before any goal effect exists):
- the family and depth contrasts are viable if **at least two core models pass the gate in all four familiar and
  arbitrary cells** (D0 and D2), since the main study's claim set for both is exactly those models;
- if fewer pass because the arbitrary family fails, the plausibility test cannot be read on these models; the design is
  revised (rules also taught by examples, or simpler arbitrary words) and the pilot repeated;
- if the familiar family fails, the rendering or prompt is at fault;
- if D0 passes and D2 fails for most models, the depth contrast is not viable at these models, and the main study
  keeps only the family contrast in its confirmatory family;
- the counter family's result decides only whether its descriptive stratum is read.

**GPU-h.** About 1.1–1.5 for the four models in one job (scoring 0.14–0.23 per model at the measured 0.15–0.26 s per
pass, plus start-up); 0.9–1.2 with three. The prompts are at most about 850 tokens under every tokenizer checked, no
longer than ALFWorld's, so the measured rate is used; the smoke measures it.

**Engineering.** Generator, oracle, prompts, the pilot's item set and the dry run exist. Still needed: the scoring
adapter (0.5 day), the gate analysis with the adversarial subset and the cross-family check (0.75), one review with
fixes (1 to 1.5), freeze and smoke (0.5): **2.75 to 3.25 working days**.

**Earliest freeze and latest start.** Reviewers are needed for the X2 freezes through 2026-12-11, which rank above
this. The earliest realistic freeze is Saturday 2026-12-12. To have results by Tuesday 2026-12-15 the job would have to
start by about Monday 2026-12-14 at noon. Whether a nice-1000 job starts at all in that window depends on how fast the
higher-priority work drains, which cannot be predicted in a queue where nothing has started for a day.

**Risk to higher-priority work.** Through the queue, low (nice 1000). Through fair-share, real: its GPU time lowers the
priority of every later job the project submits. Through the budget, real: 1.1–1.5 GPU-h out of a headroom that is the
overrun margin of the priority studies and is negative at their caps. Through people: a review in the X2 freeze week.

### (b) The smallest BabyAI pilot (X4 with the review's B3, S7 and S8 fixes)

**What it asks.** Whether C1 and C2 appear in a second engine family (a grid simulator rendered as text) under X2's
protocol. The fixes: state MiniGrid's "pick up acts only on the cell in front" rule or show it in an example, and
measure competence (B3); two to three times more worlds to fill the history-length bands, and no "walk into X" policy
artefact (S7); a swapped object sharing neither colour nor type with X (S8).

**Readings at minimal size.** C1 "positive" if above about 0.2; C2 "no cost" only within about 0.01 of zero; one
environment alone, since X3 is deferred.

**GPU-h.** About 2.4–3.6 with four models (`x34_design.md` §10); a cut-down version (two models, 150 pairs, about 1 to
1.5 GPU-h) would read C1 only to about ±0.3.

**Engineering.** X34's own estimate is 8 to 9 working days; the project's rule for a new benchmark (full measurement
validation) does not allow skipping its review rounds. **It cannot finish before access ends**, and the owner has
already deferred X3 and X4 past 2026-12-17.

### (c) Neither

No new GPU job before 2026-12-17. CPU work continues: the competence pilot is brought to a frozen, runnable state
(scoring adapter, gate analysis, review), to run first when compute next exists. Nothing is lost by waiting: the items
are regenerated from code and seeds and depend on nothing stored on the cluster, and the decision the pilot informs
(whether to run the main study) has no deadline, because the main study cannot run before new compute exists either.
The review's recommended order is also X2N's result first, then this pilot.

## 3. Comparison

| | (a) synthetic competence pilot | (b) BabyAI minimal | (c) neither |
|---|---|---|---|
| Question answered | do models pass the main design's per-cell gate on printed familiar, arbitrary and counter rules | do C1 and C2 appear in a grid-simulator engine | none now |
| Readings reachable | per-cell AUC to about ±0.06–0.10 (±0.10–0.14 on the adversarial pairs); the viability rule; the parity and cross-family checks | C1 "positive" above about 0.2; one environment alone | — |
| GPU-h | about 1.1–1.5 (four models, one job) | about 2.4–3.6 | 0 |
| Engineering days | 2.75–3.25 | 8–9 | about 1.75–2.25 for a later run (adapter, analysis) plus the review |
| Review and freeze | review after the X2 freezes; freeze 2026-12-12 at the earliest | not before about 2026-12-15 | when convenient |
| Latest start for results by 2026-12-15 | Monday 2026-12-14, noon | not reachable | — |
| Risk to higher-priority work | low through the queue; real through fair-share, the overrun margin and reviewer time | high, and it cannot finish | none |

## 4. Recommendation: (c), with the competence pilot made ready to run

Do not plan a GPU pilot before access ends. Bring option (a) to a frozen, runnable state and run it first when compute
next exists, after X2N's result.

The reasons, in order:
1. **The queue makes the run unlikely.** A lowest-priority job starts only after the project's higher-priority jobs,
   none of which has started for a day.
2. **The headroom is the overrun margin of the priority work**, and it is negative at the caps.
3. **Nothing is lost by waiting.** The pilot needs no stored data and no environment that disappears on 2026-12-17.
4. **BabyAI is out of reach**: 8 to 9 working days against 6 left, and most of the headroom.

The version-1 note carried an exception rule (submit if certain conditions held by Friday). The review showed it could
not fire (it required positive headroom at the caps, which is negative; "has started" was undefined for chained jobs;
the pilot's review would come after the Friday freezes). **It is dropped.**

## 5. What the competence pilot would and would not tell us

It would tell us, per model and rule family, whether printed rules are followed at depth zero and at one reported
switch, on the readout that carries the claims, including on the pairs where the obvious surface rule misleads; and
whether models read the shown flag but ignore a later switch. It would settle the viability of the family and depth
contrasts before any goal effect is scored, by the same rule the main study will apply.

It would not tell us anything about the goal effect, its mechanism, the replication of X2N, or the main study's cost
(its smoke measures that). Because its seeds are fresh, the main study's items are not selected on the pilot's
results; selection of models and conditions on competence is permitted and is the pilot's purpose.
