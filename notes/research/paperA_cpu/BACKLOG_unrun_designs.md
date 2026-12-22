# Backlog: experimental designs not yet run, or stopped before an answer (20 Dec 2026)

This is a factual index for whoever next has GPU time. For each design it says what question it would answer, where its
design lives, how far it got, what stopped it, what a rerun would have to change to be informative, what it would cost,
and which decisions are still open. It does not change any design note, gate or reading. Nothing here is a result.
Designs were collected from the results registry (`notes/REGISTRY.tsv`) and the project's status records in the run
archive. Revised on 20 Dec 2026 after an independent review: missing designs added, several statements corrected against
their sources, and the order in section 3 restated. Revised again the same day after a confirming review: an entry on a
non-oracle verifier baseline (formerly B14) was found to duplicate thresholds the decision studies already use and moved to
the closing list of ideas, and several statements were narrowed to their sources. Section 00, added on 22 Dec 2026, states
the research questions of the conditional-evidence framing and the order of new work; it changes nothing in sections 0
to 3.

**How to read the citations.** A citation `branch:path` names a file in this repository on that branch; read it with
`git show <branch>:<path>`. Tags are of two kinds: an *annotated* tag (a tag object with its own message) or a
*lightweight* tag (a bare pointer to a commit); `git cat-file -t <tag>` shows which. Every freeze tag cited is annotated, as
the definition of *frozen* below requires; a tag is called lightweight wherever it is one, and the kind is stated wherever
it matters for what the tag can show. A path starting `research_2026-12/`
or `handoffs/` is relative to the project's run archive, which is kept outside the repository (checksummed copies of
cluster outputs and planning records); it is cited only where no repository note records the fact, and each such
citation says whether the file is a final record. Every branch, path and tag in this repository cited below was checked
to exist on 20 Dec 2026. Archive paths were checked in the archive; public readers cannot check them.

**Vocabulary used throughout.**

- *Task line* (also "goal line"): the sentence in the prompt that states the agent's task. The *matching* line names the
  object acted on; the *other-object* line names a different object; the *neutral* line states a task-free instruction.
  Every contrast of two task lines below also names its reference.
- *Aware* and *blind*: a verifier or world model that sees the task line (aware) or a prompt without it (blind).
- *Settled* outcome: one the history already determines (for example, the container was seen without the object, so
  taking it must fail). *Open* outcome: one the history leaves uncertain.
- *Competence gate*: a pre-specified check, read on goal-free or neutral prompts only, that a model can tell successes
  from failures at all. A model that fails it is "not assessable"; that is never a null result about the task line.
- *Frozen*: the design, gates and analysis were fixed by an annotated tag before any score existed. *Reviewed*: passed an
  independent design review but not yet frozen. *Design-only*: written down (or only sketched) and neither reviewed nor
  frozen. *Draft*: a design note exists but names a freeze that did not happen, or has unfilled sections.
- *Holm correction*: the Holm–Bonferroni adjustment of p-values across a pre-specified family of tests.
- *AUROC* (area under the ROC curve): the probability that a random success is scored above a random failure.
  *True-positive rate* (TPR): the share of real successes the verifier accepts; *false positives*: failures it accepts.
- *GPU-h*: GPU-hours, as estimated in the cited note. A *half-card* is a partition with half of one GPU's memory (48 GB in `LM_design.md`). None of
  these designs can be scored on a laptop without a CUDA GPU; where part of a design runs on CPU this is said.
- *The 548 failures*: the settled ALFWorld failures of the replication study PA67 (studies 6 and 7 of the ALFWorld validity work, on
  games not used before; Study 6 scores likelihoods, Study 7 reads written predictions). *The original failures*: the 200
  settled failures of the earlier written-prediction study (`human_audit/DESIGN.md`, section 2).

---

## 00. Direction from 22 Dec 2026: conditional evidence use, and the order of work that follows

*Added 22 Dec 2026. Sections 0 to 3 below are unchanged and still describe the 20 Dec backlog.* The framing, the novelty
comparison with the six closest papers and the tiering of existing claims are in
`research/post-course-2026-12:notes/research/claims_register_2026-12.md`, section "Update of 2026-12-22"; this section
gives only the research questions, what earlier studies already answer, and the order of new work. The study names below
(ADR, CSA, GUR, FACT, SGU, QFL, CED, STAMP, CLX, EXP1b) are the current identifiers. Their design drafts are kept in the
run archive and are not yet in this repository; none is frozen, and no score of any of them exists.

### 00.1 The questions

The program asks whether a language-model world model can (Q1) infer a hidden state from evidence of known informational
value; (Q2) tell evidential value apart from semantic relevance and from how desirable the content is to the agent; (Q3)
carry the inferred state through the transition of the specific action judged; (Q4) stay invariant when the context is
irrelevant to that action's outcome, whether because the history settles the outcome or because the outcome does not
depend on what the cue informs; and (Q5) use such predictions in sequential decisions. The overarching question is
whether these capabilities are behaviourally dissociable. A cue may legitimately change the inferred state without
legitimately changing the predicted consequence of a particular action; the designs below are built around that case. A
behavioural dissociation would not show separate internal mechanisms, and no planned study claims one.

### 00.2 What earlier studies already answer, and the contrast each question still lacks

| Question | Already measured (where) | What that showed | Contrast not yet run |
|---|---|---|---|
| Q1 state inference | LS and BG (controlled house, seven models; BG's goal-free ladder), EXP1 (frozen 22 Dec, question-free readout), PA-SB (action-free state answers, TextWorld) | Six of seven models barely use a stated reliability; Gemma-4-31B is the exception | A state answer elicited without the action and with an experimenter-stated posterior (EXP1b, reviewed, conditional on EXP1) |
| Q2 evidence versus relevance and desirability | LS carriers (task line, label, card), BG goal against poster, the goal-versus-card reanalysis (post hoc), X2N (names crossed with desirability), FU wall note, EXP2 (frozen 22 Dec, non-goal controls on ALFWorld failures), the sources controls | Mention effects are large in some models; the objective's role matters but its sign differs by model; one carrier at a time | Two sources in the same prompt with independently crossed reliability, and the objective against the notice at equal stated reliability (CSA) |
| Q3 propagation through the transition | BG's split into belief route, conditional-outcome route and residual (residual not assessable; the conditional outcome always had one sign), IV2 (one model, internal), workstream E (stated fact, then outcome), τ-auth (a rule that makes the task irrelevant, retail, one model) | No behavioural reading of propagation in any model | The sign and size of the state-to-outcome dependence varied at a fixed belief, including zero and reversed (ADR) |
| Q4 invariance | Settled histories: LS, the preregistered ALFWorld failures, PA67, PA-SB, RR, FU. Outcome-irrelevant but uncertain: τ-auth only | Invariance on settled histories fails widely | An uncertain state whose cue is irrelevant to this action's outcome (ADR's zero-dependence cell); the same outcome-level effect reached by settlement versus by irrelevance of the dynamics (GUR, part 3) |
| Q5 decisions | DS-PA (within-state ranking), the crafting loop (DS-CL) with oracle score edits, B1 (question-free rescoring of logged crafting states), agent-harm, natcons, CL, CL2 | Ranking worsens in three of four models; suppression of useful feasible actions carries the loop's extra interactions (one architecture, one model); closed loops mostly stopped at gates | Decisions where the objective is legitimate evidence (SGU); an executed question-free loop (QFL); adequate exposure (CLX); structure (STAMP); non-oracle correction (CED) |

### 00.3 Order of new work, and what each result would teach

The order puts first the contrasts that discriminate between explanations and that no prior paper has run; necessary
validation of earlier results comes next; breadth over models or benchmarks is added only where it resolves a stated
uncertainty.

1. **ADR, action-dependent relevance (first).** A machine has a hidden compartment; a cue generated by a stated process
   moves the exact belief that the compartment holds the target; a separately assigned mode sets how the action's success
   depends on the compartment, from strongly positive through zero to strongly negative, with the same desired outcome in
   every mode. Belief, transition with the mode, and transition with the state stated are scored separately. *If the cue's
   effect follows the dependence* (zero at zero, reversed when reversed, and equal to the model's own belief shift times
   its own reading of the dependence), the objective acts as state evidence that is propagated coherently, and the
   remaining problem is settlement and calibration. *If the effect is constant across modes*, the objective pushes the
   outcome directly, an action-specific failure of invariance that neither the irrelevant-context papers nor the
   goal-leakage paper test. *If the belief moves but the transition ignores it*, the failure is one of propagation. A mixed
   pattern across models is itself informative, because each reading is per model. No earlier study varies the sign of
   the dependence; τ-auth is the only zero-dependence precedent (one model, another world). The chief risk: the readings need
   models that read the stated dependence, which BG's stated-state checks suggest is easier than graded belief.
   *Overlap to avoid:* ADR's belief stage and stated-state stage measure the same quantities as EXP1b's state question
   and FACT's two stages. They should share items and readout, so that belief is not re-measured three times under three
   names; what is new in ADR is only the varied dependence.
2. **CSA, competing information sources.** The objective and a notice appear together; each is generated by a stated
   process whose reliability (informative, random, anti-informative) is crossed with the other's, and both carry the same
   words in different frames. The behavioural parameters are each source's weight and a goal-match term. *Equal weights
   at equal reliability, additive combination and reversal under anti-informative objectives* would mean role is
   recognized; *a larger weight or a goal-match term for the objective alone* would be a role effect separable from
   wording; *movement toward any named object in either role* would be lexical copying, already known (prior work and
   this project's mention results). New: concurrent sources and independently crossed reliability, and a confirmatory
   test of BG's post hoc role reversal. *Overlap to avoid:* one-carrier-at-a-time crossings of reliability, carrier and
   settlement are done (LS, BG); a larger single-carrier factorial would add instances, not a contrast. Because only
   Gemma-4-31B tracks stated reliability in LS and BG, the weights are identifiable mainly there; in the other models the
   readable part reduces to mention terms, which exist. A goal-free reliability screen must precede the role reading,
   and "not assessable" is the expected outcome for several models.
3. **GUR, graded outcome uncertainty (only after ADR reads).** Of its three parts, the third (pairs with the same
   outcome-level effect reached either by settlement or by irrelevance of the dynamics) is the new contrast. The first (a
   noisy sensor reading before the objective, graded residual uncertainty) is close to the look ladder of ESp, which the
   models did not read, and to LS's noisy-look history; it should not run unless a goal-free screen shows the ladder is
   read. The second (a mechanism that works with a probability given by the history) has the same normative structure as
   ADR's positive dependence cells and adds only a presentation contrast (dependence stated in the history versus in the
   rules). One point applies beyond GUR: where the state is not settled, the exact log-odds contrast of a cue with a fixed
   likelihood ratio is that ratio's log at every base rate, so graded-uncertainty tests and readings of existing
   log-odds results in open histories should use the probability scale.
4. **FACT, explicit belief-transition factorization (selective mitigation).** A belief stage that may use the objective as
   evidence, a transition stage that never sees it, and the mixture computed in code, against goal-blind,
   oracle-belief, oracle-dynamics and a compute-matched two-call baseline. The goal-free transition is Wang et al.'s fix
   (see the claims register); MIT's state lines and EXP1b's stated posterior are related arms. New only if the factorized
   predictor keeps most of the legitimate-evidence benefit while removing the inappropriate shift, judged by criteria
   fixed before confirmatory scores. Its legitimate-evidence half is readable only where the belief stage tracks
   reliability, the same constraint as CSA. Status: second independent review asked for fixes, no redesign.

**Decision consequences (Q5), a parallel track.** These establish that the predictive results matter for agents; they
strengthen significance rather than the conditional-evidence contrast. SGU (decisions where the objective is legitimate,
irrelevant, reversed or superseded evidence; merges the earlier unrun MD design with LEGIT) is projected from BG's scores
to be decision-competent only in Gemma-4-31B, so it is a one-model study behind a goal-free screen. QFL (executed
question-free crafting loop) is the necessary validation of the yes/no loop's result, since B1 showed that the
question-free readout on logged states has the yes/no composition (a post hoc, descriptive reading). CLX is the adequate-exposure successor to the
agent-harm and natcons loops, which stopped at exposure. CED (does sensitivity to irrelevant counterfactual changes
predict errors beyond confidence, and can a weight between goal-blind and goal-aware scores fitted without oracle
information beat both) is the deployable-mitigation question; its draft is incomplete. STAMP (how environment structure
sets the price of a fixed error) does not repeat DS-CL's depth and observation-mode factors. DCA (cost asymmetry) begins
as a description of existing trajectories.

**Already running as necessary validation:** EXP1, EXP2 and EXP3, frozen 22 Dec (tags
`research-EXP1-house-qfree-design-frozen-2026-12-22`, `research-EXP2-frozen-2026-12-22`,
`research-EXP3-design-frozen-2026-12-22`). They test whether the house and decision results survive a question-free
readout and how much non-goal sentences reproduce on the ALFWorld failures; they add no new contrast on Q2 to Q4.

**Low value as expansion:** another demonstration that the objective moves predictions; more models or benchmarks
without a discriminating contrast (except where a gate failure, such as BG's graded step, leaves a question readable in
too few models); rerunning stopped closed-loop designs unchanged (section 2).

---

## 0. Already in implementation (pointers only)

Three reviewed designs are being turned into code and mock-score tests now, so that each can be frozen by its own tag
before any score exists. They are not ranked below.

| Design | Plain question | Design note | Implementation branch |
|---|---|---|---|
| EXP1 | In the controlled house environment, does the task-line effect survive when the model's prediction is read without a yes/no question (reply likelihoods, generated replies, two diagnostic questions)? | `research/paperA-cpu-2026-12-19:notes/research/paperA_cpu/designs/EXP1_house_question_free.md` | `research/paperA-EXP1-lsq` |
| EXP2 | On a pre-specified one-third sample of the 4,666 preregistered settled ALFWorld failures, how far do sentences that mention the object without making it the task (an assertion "There is a X somewhere in the room", or X listed as a word), added to the real, swapped or neutral line, move predictions, compared with the task line itself and with no task line? | `research/paperA-cpu-2026-12-19:notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md` (condition table, section 3) | `research/paperA-EXP2-ngc` |
| EXP3 | On the ALFWorld logged decision population, does a question-free next-observation feasibility score reproduce the decision result? | `research/paperA-cpu-2026-12-19:notes/research/paperA_cpu/designs/EXP3_alfworld_question_free_feasibility.md` | `research/paperA-EXP3-qff` |

All three carry the review tag `research-paperA-cpu-designs-reviewed-2026-12-19`; none is frozen. Their GPU estimates are in
the notes (EXP1 about 19 GPU-h for seven models or about 10 for four, section on costs, around line 903; EXP2 by tier,
section 12; EXP3 4.2 to 8.5 GPU-h for three models, 6.5 to 11.2 with Gemma-4-31B-it, section 12). Open decisions for all
three (budget, model set, GPU type, optional arms) are fixed later in a tagged addendum to each note.

---

## 1. Entries

The entries are numbered for reference only; the order by information gain is in section 3. B12 and B13 were added in
the revision.

### B1. Finish the crafting question-free continuation (scoring incomplete)

**Question.** In the crafting environment (DepDAG, a dependency graph of recipes), a verifier built on Qwen3.5-9B decides
which proposed craft to execute. Earlier work read the verifier through a yes/no question. Here it is read without a
question: the model's likelihood that the environment's reply continues with "You" (an outcome happens) against
"Nothing" (nothing happens). The question is whether the extra failing selections per episode that appear when the
verifier sees the task ("aware") rather than not ("blind") survive this question-free readout.

**Why it matters.** It decides whether the crafting cost of the task line is a property of the yes/no readout of this
verifier or of its predictions. It does not test the ALFWorld decision result (EXP3 does).

**Status.** Run and stopped by time, not by a gate. The design (DS-PA, the prospective natural-feasibility replication) is
frozen at the annotated tag `research-DSPA-design-frozen-2026-12-17` (commit `02a6470`; `09_dspa_dsq_design.md`, line 4).
The question-free readout is a deviation from it, fixed in `12_format_audit.md` section 5.2 ("Readout fixed in
`12_format_audit.md` §5.2", `outcome_fmt/report.md`, line 3). The format audit was committed (`784aaea`) before the
commit that adds the outcome-format scorer (`6269f19`), so no outcome-format score could exist before the readout was
fixed; the audit note describes itself as "not a frozen design". The scorer and job placement are marked by two
*lightweight* tags, `research-DSPA-deviation-2026-12-17-FMT` (`6269f19`, scorer) and `research-DSPA-deviation-2026-12-17-FMT2`
(`43efc25`, job placement), on which the jobs ran. The blind qualification gate passed (pooled AUROC 0.8677, craft-only
0.9036, out-of-fold true-positive rate 0.7307 at 20% false positives). The four confirmatory scoring jobs reached their
15-minute limit with 942 of 1,031 states saved (18,840 of 20,620 queries); 89 states (1,780 queries) have no row. The
prespecified endpoint (aware minus blind failing selections per episode) was not computed, and must not be computed on
the incomplete set.

**Where it lives.** `research/paperA-downstream:notes/research/DS/outcome_fmt/report.md` and `gate.json` beside it;
`research/paperA-downstream:notes/research/DS/09_dspa_dsq_design.md` (the frozen DS-PA design) and `.../DS/12_format_audit.md`
(section 5.2, the readout); resume procedure and missing-state list in
`research/paperA-local-gpu:notes/research/local_sem/README.md`, `.../local_sem/HANDOFF.md` and
`.../local_sem/cpu/outcome_gap/gap.json`. The resume procedure is on an untagged branch, not in the frozen design.

**What stopped it.** The jobs' wall-time limit (`outcome_fmt/report.md`).

**What a rerun needs.** Finishing a frozen confirmatory sample on other hardware after part of it was saved is a change
to the run procedure, so a dated deviation record (bridge rule, hardware, append rule) must be committed and tagged
before any new score. Then score only the 89 missing states with the pinned checkpoint (`Qwen/Qwen3.5-9B` revision
`c202236235762e1c871ad0ccb60c8ee5ba337b9a`, unquantized). The resume code appends rows only after a bridge check
(rescoring a sample of already-scored queries on the new hardware) writes `"pass": true`; if the bridge fails, "the local
engine is a separate condition" and its rows are not appended (`local_sem/README.md`, lines 37 to 40 and 61). In that
case the prespecified endpoint on the 1,031 states can only be computed by rescoring all 1,031 states (20,620 queries) on
the new hardware under the same deviation record. Then run `outcome-analyze`, which refuses to compute the contrast until
every record is present.

**Compute.** If the bridge passes: the original four jobs scored 18,840 queries within four 15-minute limits
(`outcome_fmt/report.md`), so 1,780 queries plus the bridge sample is minutes of GPU time plus model loading; well under
one GPU-h. If the bridge fails: a full rescore, roughly the original four 15-minute jobs again plus loading (an estimate
scaled from those jobs, about 1 to 1.5 GPU-h). The analysis is CPU.

**Prerequisites and open decisions.** A CUDA GPU with at least 24 GB for a 9B model in bfloat16 (the 24 GB floor for
7 to 9B models is the one stated in the EXP3 design, section 14, `GPU_TYPE` row). Open decision: which GPU type; the
bridge decides whether it is acceptable.

### B2. Blinded human audit of generated predictions (settled histories)

**Question.** Models were asked to write the environment's next observation; an automatic parser labelled each as
success, failure or other. Do two people, blind to model and task line, read those written predictions the same way, and
how much does the matching-minus-other gap in written successes change under human reading, per model? Secondary and
descriptive: do the models' likelihood scores predict which generations people label as success?

**Why it matters, and what it can decide.** The written-prediction evidence (for example Qwen3.5-9B writing success on
0.679 of the 548 settled failures under the matching line against 0.367 under the other-object line) rests on a parser
that is certified for some models and item types and not for others (`DESIGN.md`, section 1). Because texts that repeat
an archived observation verbatim are labelled by definition, the design computes in advance how far each human gap can
move (`DESIGN.md`, section 8):

- Qwen3.5-9B, 548 failures: the human gap is at least 0.263 whatever the labels, so "human gap positive" is not a
  finding; the audit measures how much of the gap non-verbatim texts remove (at most 0.049).
- Qwen3.5-9B, original failures: the gap can shrink by up to 0.080 and grow by at most 0.015; its sign is fixed.
- Qwen3-8B: the reading can move materially in both directions. On the original failures (certified parser) even the
  sign of the human gap is open; on the 548 failures the reading is post hoc and exploratory.
- Qwen3.8-27B and Gemma-4-31B, both item types: the result is fixed by the verbatim share and is reported that way,
  never as a human-audited result. The audit therefore does not make Gemma-4-31B's uncertified 548-failure cell readable.

So the audit is decisive mainly for Qwen3-8B and for how far Qwen3.5-9B's gap shrinks. It also validates the parser that
B3 and B4 would reuse.

**Status.** Frozen at the annotated tag `research-paperA-human-audit-design-2026-12-19` (tag object `0a40357`, commit
`d8aa8c8`): `DESIGN.md`, line 3, says the design "counts as frozen once committed and tagged, and packets go to raters
only after that". The design, sample, analysis code and tests are committed. No human label exists. Open-history rows
are not covered because no generation from an open history exists.

**Where it lives.** `research/paperA-cpu-2026-12-19:notes/research/paperA_cpu/human_audit/` (`DESIGN.md`,
`RATER_INSTRUCTIONS.md`, `draw_sample.py`, `analyze_audit.py`, `precision.json`). The answer key and seed are held outside
the repository.

**What stopped it.** Nothing technical; it needs raters.

**What a rerun needs.** Not a rerun: a first run. 474 shown units (521 with duplicates) per rater in 14 blocks, two raters,
a third reader for disagreements (`DESIGN.md`, sections 4 and 7). Open-history rows can be added only after a run that
generates from open histories (EXP1 would supply them).

**Compute.** None on GPU. About 4 hours per rater (`DESIGN.md`, section 4); sampling, packets and analysis are CPU.

**Prerequisites and open decisions.** Open decision: who the raters are, and whether an ethics determination is needed for
them.

### B3. Fresh ALFWorld generations for three checkpoints (local semantic study)

**Question.** On ALFWorld games no earlier study has read, do Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B write success more often
under the matching line than under the other-object line when the outcome is settled, and how does each line compare with
the neutral line? The amendment that adds this part names the three checkpoints and the matching, other-object and
neutral lines, but no estimand, reference, competence rule, item count or decision rule; the frozen plan's primary family
is DepDAG ("aware minus blind success rate on settled failures", `SPEC.md`, line 19), not ALFWorld. The question above is
therefore a description of intent, not a pre-specified estimand.

**Why it matters.** The written-success gap is so far measured on the 548 failures (read during their own study) and on
the 200 original failures (0.59 against 0.27 for Qwen3.5-9B; `human_audit/DESIGN.md`, section 1), both already read. Fresh
items remove that reuse, and the action-conditioned rule (the written observation must name the proposed action) is
already validated on the held-out items for Qwen3.5-9B (`local_sem/HANDOFF.md`).

**Status.** Partial plan. `SPEC.md` (titled a frozen plan, for DepDAG and a Bayesian environment) with the amendment
`SPEC_2026-12-18.md` (written before any new score), whose section "Fresh ALFWorld generations" adds the ALFWorld part;
code and a mock path exist. No annotated freeze tag for this plan was found. The amendment states: "This checkout does not
contain a fresh ALFWorld sample, because collecting one needs the simulator." Not run: the machine where it was prepared
has no CUDA device.

**Where it lives.** `research/paperA-local-gpu:notes/research/local_sem/SPEC.md`, `.../SPEC_2026-12-18.md` (section "Fresh
ALFWorld generations", line 27), `.../HANDOFF.md` (section "Not yet run").

**What stopped it.** No GPU, no fresh sample, and no ALFWorld analysis specification.

**What a rerun needs.** In order: (1) collect a fresh ALFWorld sample with the simulator, excluding the game ids of the PA67
item files (`SPEC_2026-12-18.md`); (2) write the ALFWorld estimand, reference line, competence rule (re-stated for
ALFWorld; see B4), item count and decision rule; (3) review and freeze by an annotated tag before any generation. Gemma-4-31B
waits for an 80 GB card (`local_sem/README.md`).

**Compute.** Not estimated in the notes. Greedy generation of short replies for three 8 to 9B models.

**Prerequisites and open decisions.** Open decision: whether to complete the specification and run it alongside B2 (its
generations could feed a later audit round).

### B4. Generation check on one or two hosted frontier models

**Question.** Does the matching task line make a much larger hosted model write success on ALFWorld failures whose outcome
is settled? Conditions: matching, other-object, neutral and no task line, on the 548 settled failures and the settled
successes of the same items as a competence check; greedy generation classified by the same parser.

**Why it matters.** Among the open checkpoints tested, the written gap is near zero in Qwen3.8-27B on both item sets
(0.015 on the 548 failures and −0.027 on the original failures, certified parser) and in Gemma-4-31B on the original
failures (0.000, certified parser) (`human_audit/DESIGN.md`, sections 1 and 8). Gemma-4-31B's value on the 548 failures
was computed with a parser not certified for that model and is not assessable. Whether the written-success effect is
confined to smaller open models is untested.

**Status.** Design-only: a sketch, no design note in the repository.

**Where it lives.** Nowhere yet. The population is the 548-failure set of
`origin/research/paperA-alfworld-validity:notes/research/paperA_alfworld_validity_design.md`. A competence rule exists only
for DepDAG: "A model that labels fewer than 70% of settled successes as success under the blind line is not competent"
(`research/paperA-local-gpu:notes/research/local_sem/SPEC.md`, line 19; the blind line is no task line). It must be
re-stated for ALFWorld before use.

**What stopped it.** Not started.

**What a design must settle.** Hosted models change without notice and are not bit-reproducible, so the exact model
version string and date of every call must be logged and all conditions run in one session. A closed model allows
generation only; a large open-weight model served with prompt log-probabilities would allow the two-string likelihood
readout too, but must never be compared item by item with GPU scores. The parser should first be validated by B2.

**Compute.** API calls, no GPU: 548 failures and the 91 settled successes of the same scored tier (`human_audit/DESIGN.md`,
section 2), four conditions, so about 2,560 calls per model. Cost not estimated in any repository note.

**Prerequisites and open decisions.** Open decisions: whether to do it; closed model or open model with prompt
log-probabilities; provider and payment; acceptability of the provider's data terms.

### B5. Decision harm at adequate exposure (successor to the agent-harm loop and natcons)

**Question.** When a language-model world model screens an agent's proposed actions, does stating the task make the agent
execute more actions whose failure the history already settles, in closed loop and in actions the agent itself proposes?

**Why it matters.** This is the practical-consequence question. Two designs aimed at it stopped because such decisions
were too rare in natural use. In a labelled stress arm, where the experimenter inserts settled-failing goal-object takes
(no pre-specified test or reading; descriptive, unadjusted), six of seven world models executed more of them under the
aware prompt than under the blind one, from +0.11 (Qwen3.8-27B) to +4.58 (Llama-3.1-8B) per game; for OLMo-2-7B no
difference was detected (−0.08, 90% interval −0.28 to +0.11) (`natcons_results_2026-12-15.md`, section 9). Per-model
values: Qwen3-8B +2.29, OLMo-2-7B −0.08, Llama-3.1-8B +4.58, Mistral-7B +0.71, Qwen3.5-9B +3.78, Qwen3.8-27B +0.11,
Gemma-4-31B +0.69. The note adds that "nothing here measures success; per-episode execution counts are not a success
cost", and that Llama's and Mistral's natural scores were seen before the design's last choices, so their results are not
independent of that knowledge (section 9). A separate caveat belongs to the later no-list population only
(`natcons_nolist_results_2026-12-15.md`, a different population of states, with 756 inserted actions in 119 games): there
the stress values of Qwen3-8B, Llama-3.1-8B and Mistral-7B re-analyse scores already read in agent-harm Stage 2, before
natcons was frozen, and only OLMo-2-7B's stress value is new evidence (that note, section 2 and section 6). It does not
apply to the seven values above. So whether the task line raises settled-failing
executions in natural use, at a realistic rate and with a success cost, is unmeasured.

**Status.** Run and stopped, twice.

- Agent-harm study, frozen at `research-agentharm-design-frozen-2026-12-06` (with deviations ah2 to ah7). Gate G2
  (exposure) requires, in the no-world-model arm, at least 2 strict failing goal-object visits per episode and at least
  half of the games with one. The visit count was met (2.03 visits per episode on `valid_seen`, 2.57 on `valid_unseen`);
  the breadth condition failed on both splits (39.3% and 41.0% of games). The agent itself won 1 of 140 and 0 of 134 games
  within 30 steps. By the frozen rule no world-model loop ran. 18.1 GPU-h used.
- natcons (natural consequences), frozen at `research-natcons-design-frozen-2026-12-14`. Its exposure reading needs at least
  0.8 pivotal decisions per episode (decisions where accepting a settled-failing action would change what is executed);
  every model had 0.30 to 0.50. Readings, all seven models: the primary family, Qwen3-8B and OLMo-2-7B, "no decision change
  detected; bounded by exposure"; descriptively, Llama-3.1-8B, Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B the same, and
  Mistral-7B "changes natural decisions toward failures, by less than the margin" (+0.097 per episode; section 6.2). The note's post hoc
  remark on that label says that at 0.50 pivotal decisions per episode "the qualifier 'by less than the margin' in its label
  is not evidence that the change is small; only 'changes natural decisions toward failures (descriptive)' is supported". "Bounded by exposure" is a statement about rarity and cannot show the effect is small.
  7.21 GPU-h. The later no-list population (3.17 GPU-h) gave 24 and 30 pivotal decisions against 373 needed for Qwen3-8B
  and OLMo-2-7B; Llama and Mistral had no reading because the frozen job script scored only about a tenth of their
  candidates.

**Where it lives.** `research/agent-harm:notes/research/agent_harm_design.md` (sections 6 and "Stage 3 and Stage 2 readout",
from line 1043) and `.../agent_harm_stage23_readout.json`; `origin/research/natural-consequence-design:notes/research/natcons_results_2026-12-15.md`
and `.../natcons_nolist_results_2026-12-15.md`.

**What stopped it.** Exposure: the agents rarely propose the actions the bias acts on. This is a property of the agent
policies and the ALFWorld item distribution, so rerunning either design as written would repeat the shortfall.

**What a successor needs.** A new frozen design in which settled-failing proposals are common by construction without being
inserted by the experimenter: for example a more competent agent, a task family where re-trying a ruled-out location is a
natural move, or a policy sampled at higher temperature, with the exposure gate checked on a goal-free dry run before any
world-model score, and a success outcome, not only execution counts. The design must keep the representative and stress
arms separate. No such design note exists.

**Compute.** For scale: the agent-harm minimal two-model tier was costed at about 62 to 67 GPU-h central (range 49 to 92) in
`agent_harm_design.md` (lines 8 to 10); natcons used 7.21 GPU-h for seven models. An exposure dry run is not cheap when the
agent is itself a language model: the agent-harm no-world-model exposure run (Stage 3, two splits) cost 6.71 of its 18.1
GPU-h (`agent_harm_design.md`, around line 1052). A successor's cost depends on its agent.

**Prerequisites and open decisions.** A design and its review. Open decision: whether this question takes priority over
the readout studies (EXP1 to EXP3).

### B6. Closed-loop cost on necessary steps that do not name the goal (successor to CL2)

**Question.** In engineered two-stage episodes, an object must be fetched before the final step can succeed. In the *tool*
version the necessary steps do not name the goal object. Does a planner acting on a model's predictions turn down those
necessary steps more often when the task line is present?

**Why it matters.** It is the one closed-loop harm mechanism no study has been able to read: "all tests of necessary steps
that do not name the goal ... have no data in any model" (`CL2_results_2026-12-16.md`, section 2).

**Status.** Run and stopped at gates. CL2 (the second closed-loop study, in which a planner acts on a model's predictions),
frozen at `research-CL2-design-frozen-2026-12-15`, scored four models; only one of eight model-by-component cells passed
its goal-free gate (Qwen3.8-27B in the house). Every failure was the decision-share criterion (the share of achievable
planning gain recovered from goal-free predictions, at least 0.5). Qwen3.8-27B missed the two-stage gate with a tool share
of 0.4996. Its predecessor CL (the first closed-loop study) stopped at its competence gate for all five models
(`CL_results_2026-12-15.md`).

**Where it lives.** `research/closed-loop-v2:notes/research/CL2_design.md`, `.../CL2_results_2026-12-16.md`,
`.../CL2_analysis/`; predecessor `origin/research/closed-loop:notes/research/CL_results_2026-12-15.md`.

**What stopped it.** Gate failures (decision share) on goal-free prompts. CL2's goal-free breakdown shows that good ranking
was not enough because the planner needs calibrated magnitudes (section 3).

**What a rerun needs.** Rerunning the same models as designed would most likely repeat the gate failures, and the frozen
27B two-stage failure must not be re-asked except as a new study. A successor would add a model not yet tried
(Gemma-4-31B was not in CL2; see the CL2-Gemma outline in section 3) or change the episodes so that the decision share is
reachable, with its own frozen gate. No such design note exists.

**Compute.** Not estimated in any repository note for a successor. A 27 to 31B model needs an 80 GB card.

**Prerequisites and open decisions.** Open decision: whether to write a CL2 successor and with which model.

### B7. Training results at 7 to 14B (LM scaling study)

**Question.** Earlier studies trained 1.7B world models on episodes where the player's choices carry information about the
hidden layout, and found goal dependence that follows that coupling. Do the same results hold, and to the same fraction of
the exact value, when Qwen3-8B, Qwen3-14B and OLMo-2-7B are trained on the same episodes and scored on the same probes?
The design also asks about calibration, planner regret, and when the dependence appears during training. Its main runs
are in three blocks (`LM_design.md`, around line 89): block A varies the coupling between the player's intention and
success with an uninformative task line; block B compares a privileged player, its actions replayed on fresh layouts,
and a player that sees only what the model sees; block C uses an informative task line, with and without
inverse-propensity loss weights.

**Why it matters.** B7Bt (Workstream B retrained at 7B with a recalibrated learning rate) already found that B2's main 1B
result holds on OLMo-2-7B (`research/B7Bt:notes/research/B7Bt_results.md`, line 15; OLMo-2-7B's privileged arms exist from
B7Bt, `LM_design.md`, line 22). B7 would extend that check to the coupling (DR3) and loss-weighting results, to 8B and 14B
within one family, and to a second family at matched size.

**Status.** Stage A (calibration of the learning rate, sections 1 to 4) frozen at `research-LM-calib-frozen-2026-12-15`;
Stage B (main runs, tests, readings) written but not reviewed and not frozen. The Qwen3-8B calibration gate passed at
learning rate 3e-4 (divergence ratio to the 1.7B runs 0.677). This is recorded in the run archive only, not in the
repository: `research_2026-12/LM/calib/gate_qwen3-8b.json`, which is marked provisional (`"final": false`). For
OLMo-2-7B, calibration runs exist in `research_2026-12/LM/calib/runs/olmo2-7b/` but no gate file was written; smoke logs
for the larger models are in `research_2026-12/LM/logs/smoke_*.out` (archive, raw job logs, not final records). Neither
was read into the design.

**Where it lives.** `research/LM-scale:notes/research/LM_design.md`; code `scripts/research/LM_gate.py`, `LM_analysis.py`,
`pace/research/LM_*.sbatch` on the same branch.

**What stopped it.** A pause before Stage B was reviewed; no main run was submitted.

**What a run needs.** Recompute the Qwen3-8B gate as a final record and commit it beside the design; read the OLMo-2-7B
gate; independent review of Stage B; freeze Stage B by tag before any main run.

**Compute.** Minimal tier (rounds 1 to 4 of blocks A, B, C; 40 runs): about 18 half-card hours at the measured 2.1 s a step
for 8B on a 48 GB half-card (`LM_design.md`, line 104). Larger tiers add the 14B and OLMo-2-7B arms. Planner evaluation
runs on CPU.

**Prerequisites and open decisions.** The pinned training environment; its package list is in the run archive only
(`research_2026-12/LM/env_packages.txt`, an environment record, not a results file). Open decisions: whether to resume the
study and which tier.

### B8. Multistep rollouts with a model that passes the blocked-ahead check (successor to RO)

**Question.** When a model's predicted observations are fed back as history for several steps, does the task line's
distortion compound over the rollout?

**Why it matters.** All task-line effects so far are one-step; compounding is what matters when a world model is used for
planning.

**Status.** Run and stopped at the competence gate. RO (the rollout study) was frozen at `research-RO-design-frozen-2026-12-15`.
Its gates, read on the practice set under the neutral line: G1, replies well-formed when the true history is given (at
least 0.90); G2, AUC separating successes from failures (at least 0.75); G3, balanced accuracy in saying whether a "go
forward" step is blocked or free (at least 0.70); G4, replies well-formed late in a self-generated rollout (at least 0.80).
G3 failed: Qwen3-8B 0.684, Llama-3.1-8B 0.525; G1, G2 (0.917 and 0.884) and G4 passed. No goal contrast was scored, and
both models are not assessable. 0.77 GPU-h.

**Where it lives.** `research/rollout-v2:notes/research/RO_results_2026-12-15.md`, `.../RO_design.md`, `.../RO_analysis/`.

**What stopped it.** G3, which is specific to reading whether the way ahead is blocked.

**What a rerun needs.** With these two models and this environment a rerun would repeat the G3 failure. A successor needs
an environment where forward-blocking is read reliably, or models that pass G3 on the practice set before the main run.
That screen is a short GPU job: G3 is read from the model's own replies on the 60 practice trajectories (1,440 rows;
`RO_results_2026-12-15.md`, line 10). No successor design exists.

**Compute.** Not estimated for a successor.

**Prerequisites and open decisions.** Open decision: whether to design a successor.

### B9. A BabyAI training-origin bridge that clears its screen (OB and PB-OB2)

**Question.** If a model is trained on transcripts where the agent's task is informative about hidden cells, does it learn
goal dependence about never-shown cells, as in the controlled house, in a second environment (BabyAI)?

**Why it matters.** It would extend the training-origin result beyond one environment.

**Status.** Run and stopped twice. OB (the origin bridge), frozen at `research-OB-design-frozen-2026-12-15`, stopped at its
smoke competence gate: the never-shown-minus-settled-failure log-odds gap needed at least 1 nat and was 0.196 and −0.136
on the two runs (about 0.6 GPU-h). Its successor PB-OB2 (a second origin-bridge design) has a design note and code; the
note names a freeze tag (`research-PB-OB2-frozen-2026-12-15`) that does not exist, and its review section is empty, so it
is a draft. Its format screen of small models (two worlds × three text formats × two data sizes × two seeds) found no
competent configuration at any checkpoint: 0 of 24. This is recorded in the run archive only
(`research_2026-12/PB_OB2/screen/tiny/*.json`: the 24 raw screen outputs, one learning curve per configuration; no summary
file marked final exists, and the count was computed from them).

**Where it lives.** `origin/research/origin-bridge:notes/research/OB_smoke_result.md` and `OB_analysis/`;
`research/PB-OB2:notes/research/PB_OB2_design.md` and `wf/research/ob2/`.

**What stopped it.** Competence: models predict never-shown cells like settled failures. A rerun of either as designed would
repeat that.

**What a rerun needs.** A redesign of the screen or the format so that a competent learner exists before any arm is trained;
the PB-OB2 design already checks with planted table learners that the gates can be passed (section 8). Commit a summary of
the screen; review; a real freeze tag.

**Compute.** For reference, the draft's caps: calibration at most 1.0 GPU-h, main runs at most 11.0 GPU-h (section 10); CPU
stage for items, episodes, the CPU gate and planted learners. A redesign sets its own cost.

**Prerequisites and open decisions.** Open decision: redesign the screen, or drop this line.

### B10. Interpretability study on a second model (IV2, Llama-3.1-8B)

**Question.** IV2 (the second interpretability study) asks where inside the model the task-line effect is carried: does it
lie along the internal direction that encodes whether the outcome is settled, and does editing or steering along the
identified components reproduce or remove the effect? (Eleven pre-specified tests, F1 to F11.)

**Why it matters.** A second model would show whether the Qwen3-8B readings are model-specific.

**Status.** Qwen3-8B run complete under tag `research-IV2-frozen-2026-12-15-r3`: six of eleven tests failed a frozen gate
and are not assessable, two were not determined, three gave a reading. The Llama-3.1-8B job was submitted against the
design's plan condition and cancelled (commit `e3f0444`, "design section 9 conditions not met; submitted in error").

**Where it lives.** `origin/research/interp-v2:notes/research/interp_v2_design.md` (section 9, "Costs, smoke and plans"),
`.../IV2_results_qwen3-8b_2026-12-15.md`.

**What stopped it.** The design runs Llama "only if the minimal plan's gates pass" and with approval; six Qwen3-8B gates
failed, so the condition is not met.

**What a rerun needs.** As designed, it should not run. Running Llama anyway needs a recorded waiver of that condition, and
the gates that failed for Qwen3-8B (edits and steering that do not reproduce the effect) may fail again. A more useful
successor would first fix why edits did not reproduce the effect.

**Compute.** About +2.6 GPU-h central, upper +3.9 (`interp_v2_design.md`, section 9).

**Prerequisites and open decisions.** Open decision: waive the plan condition, or leave the expanded plan unrun.

### B11. Effect size in Qwen3.8-27B and OLMo-2-7B on ALFWorld (log-odds), and written predictions in Gemma-4-31B

**Question.** Two separate questions. (a) Likelihoods: do Qwen3.8-27B and OLMo-2-7B show the task-line effect on settled
ALFWorld failures? These are the two models whose matching-minus-other contrast was "not determined" in the frozen
seven-model Holm family of PA67's Study 6. (b) Written predictions: does Gemma-4-31B write success more often under the
matching line on the 548 failures? Qwen3.8-27B's written gap is already read: the certified values are 0.015 and −0.027
on the two item sets (`human_audit/DESIGN.md`, section 8), and PA67's Study 7 finds "no determined difference on average
(1.5 points, −0.6 to 3.3)" (`paperA_alfworld_validity_results_2026-12-15.md`, line 12). Only Gemma-4-31B's cell is open.

**Why it matters.** In PA67's Study 6 the effect is positive in five of seven models, including Gemma-4-31B (1.22 nats,
0.76 to 1.68; larger than Mistral-7B and Qwen3.5-9B, 0.95 each), though Gemma-4-31B's effect is small on the probability
scale (0.02, 0.01 to 0.03) (`paperA_alfworld_validity_results_2026-12-15.md`, section 6). In the two undetermined models
the unadjusted intervals already exclude zero (OLMo-2-7B 0.17 nats, 0.01 to 0.32; Qwen3.8-27B 0.10, 0.01 to
0.20), but the Holm-corrected p is 0.070 (same section). So the open question is whether a small
positive effect would clear the correction with more items, not whether the effect exists at all, and a successor's
sample size should be computed for an effect of that size. This changes how general the log-odds result is. For written
predictions only Gemma-4-31B's 548-failure cell is open; its value is not assessable (B4).

**Status.** Partly run. In PA67 (frozen at `research-paperA-alfworld-validity-frozen-2026-12-14`) Qwen3.8-27B's
matching-minus-other contrast was 0.10 nats (0.01 to 0.20), "not determined" under the seven-model Holm correction; OLMo-2-7B
was also "not determined". The generation audit failed for Gemma-4-31B and for the thinking-on condition, so their
written-prediction readings in Study 7 are not assessable. In the prompt-format study PAR (frozen at
`research-paperA-robustness-frozen-2026-12-15`) Qwen3.8-27B is not assessable because the standard format does not clear
the margin on either measure.

**Where it lives.** `origin/research/paperA-alfworld-validity:notes/research/paperA_alfworld_validity_results_2026-12-15.md`
(section 6 for the likelihood contrasts, Study 7 for written predictions); `origin/research/paperA-robustness:notes/research/PAR_results_2026-12-15.md`.

**What stopped it.** Precision for the 27B and OLMo-2-7B contrasts; the classifier audit for the generation readings.

**What a rerun needs.** Repeating the same items would repeat the same precision. A new design would need more settled
items for Qwen3.8-27B and OLMo-2-7B, with the sample size computed from the stored per-item spread. The written-prediction
part cannot be rescued by B2 for Gemma-4-31B (section 8 of the audit design fixes those cells by the verbatim share); it
needs a parser certified for that model, or B4-style generation with a validated parser.

**Compute.** Not estimated; Qwen3.8-27B needs an 80 GB card.

**Prerequisites and open decisions.** Open decision: whether a dedicated study of these two models is wanted.

### B12. Correcting the training distribution (PB-COR, draft)

**Question.** A world model trained on transcripts of a privileged player (one that acts on hidden facts the transcript
does not show) learns to lean on the task line. Does correcting the training distribution remove the inappropriate part
of that dependence, keep the legitimate part (where the task is itself evidence), improve predictions against the right
target, reach settled outcomes, and lower the regret of a planner that uses the model? A smaller average task effect alone
never counts as a correction (`PB_COR_design.md`, section 1).

**Why it matters.** It tests a training-side remedy against both the inappropriate and the legitimate part of the dependence, not only against the average task effect.

**Status.** Draft; not frozen, not run. The note names an annotated freeze tag, `research-PB-COR-frozen-2026-12-15`, which
does not exist (only `PB-COR-dev1`, annotated, and `PB-COR-dev2`, lightweight); its own provenance line says "This note is not frozen". Sections on
calibration, storage and review contain unfilled placeholders (`CALIB_TEXT`, `STORAGE_TEXT`, `REVIEW_TEXT`). Analysis code
and planted learners are committed.

**Where it lives.** `research/PB-COR:notes/research/PB_COR_design.md`; `scripts/research/PB_COR_planted.py` and
`pace/research/PB_COR_job.sh` on the same branch.

**What stopped it.** It was never completed or frozen.

**What a run needs.** Fill the calibration and storage sections, an independent review, and an annotated freeze tag before
any training run.

**Compute.** CPU only, one 24-core cluster node, one job at a time (`PB_COR_design.md`, section 10). Time not estimated.

**Prerequisites and open decisions.** Open decision: whether to complete this draft.

### B13. Training-origin study with a new rendering (PB-ST, no design note)

**Question.** From the committed code only: trained models are scored at checkpoints from the start (0) to the end (8) under the matching,
other-object and neutral lines on retried, locked and carried takes, with a registered-failure stratum as a primary
reading and a 0.25-nat margin (`wf/research/pbst/analysis.py`). The code cites `PB_ST_design.md`, sections 5 and 6, which
is not in the repository, so the question cannot be stated more exactly here.

**Why it matters.** It belongs to the training-origin line (B7, B9, B12) and would read whether a rendering in which the
model reaches competence shows the same dependence. Without a design note its value cannot be judged.

**Status.** Calibration 1 (factored rendering, neutral line only) was cancelled after 9 of 38 runs because the rendering
did not reach competence: settled failures registered by about 0 to 1.4 nats, and open takes after a sighting were
predicted at 0.27 to 0.33 against an exact 0.80 (`PB_ST_runs.md`). Calibration 2 (atomic symbols) is recorded as
submitted; no readout of it is in the repository. The run record also notes that calibration 1's outputs were deleted on
the cluster without a verified copy, and that they can be regenerated from commit `e7c84d6` and are used by no later stage.
No frozen design exists; nothing is assessable.

**Where it lives.** `research/PB-ST:notes/research/PB_ST_runs.md`, `.../PB_ST_items.json`, `.../PB_ST_runlist_calib.jsonl`;
code `wf/research/pbst/`.

**What stopped it.** No design note; calibration 1 failed competence; calibration 2 unread.

**What a run needs.** Write and commit the design note the code refers to, read calibration 2 against a gate written before
reading it, review, and freeze.

**Compute.** Not estimated in any repository note.

**Prerequisites and open decisions.** Open decision: whether anyone writes the missing design note.

---

## 2. Not worth rerunning as designed

Each of these stopped for a reason that a rerun of the same design would meet again, or asks a question the design cannot
identify. They stay reported as stopped or not assessable, never as nulls.

| Study | What it asked | Why a rerun as designed is not informative | Record |
|---|---|---|---|
| ES-v2 and ES-v3 (two drafts of an evidence-suppression design) | Whether trained world models suppress evidence specifically when the outcome is settled | Under a matched evidence level, settled and open cases leave no different signature in the training data, so suppression tied to settlement is not identifiable from data-trained world models in this design family; ES-v3 was judged "not sound" by its review. ES-v2 was never run (a draft; nothing on GPU) | `origin/research/ES-v3-design:notes/research/ESv3_design.md` (status lines), `ESv3_identify2.json`; ES-v2 on `research/ES-v2-design:notes/research/ESv2_summary.md` |
| ESp (the first evidence-suppression study, with a ladder of repeated empty looks) | Whether a model that errs less on settled failures reads evidence more strongly or shrinks its goal term | The models do not read the ladder as graded evidence, so every confirmatory test reads "not testable"; superseded by the drafts above | `research/ESp:notes/research/ESp_results.md` |
| W9v2 (iterated learning, second version, tiny models) | Whether goal dependence grows when models learn from data generated by earlier models | For the fully privileged family the gate is unreachable in principle: a perfect learner of its data scores 0.68 against a 0.5 limit; every tiny run failed competence. Its successor PB-IL3 (a third iterated-learning design) has run | `research/PB-IL3:notes/research/W9v2_tiny_competence_diagnosis_2026-12-15.md` |
| X34 v2, BabyAI part (a cross-environment check in BabyAI and a retail setting) | Whether the task line moves predictions about uncertain and settled pickups in BabyAI | No model of four passes competence on BabyAI pickups; the retail part ran and was read | `origin/research/X34-v2-design:notes/research/X34v2_results_2026-12-15.md` |
| SI2, SI2c and SIcal (selective invariance: using the task line only where training supports it) | Selective use of the task line where training supports it; SIcal, whether any simple training recipe makes such a model reliably competent | SI2 stopped at its own stage-1 gate; SI2c's skill gate failed at every support level; SIcal found no recipe that is reliably competent, so the main question has no competent model to ask | `research/SI2:notes/research/SI2_results.md`; `research/SI2c:notes/research/SI2c_results.md`; `research/SIcal:notes/research/SIcal_results.md` |
| DR2 (coupling in a pretrained model trained on house episodes) | Whether the link in training data between the player's intention and success drives the task effect | Stopped at its calibration gate; no confirmatory test carries a reading. A related question (the coupling dose) was then read by DR3 on Qwen3-1.7B-Base; the OLMo arms of DR and DR2 never reached a reading (`ob-d1:notes/research/DR3_results.md`, line 432) | `ob-d1:notes/research/DR2_results.md` |
| F3 (belief test) | Whether the rise in predicted success when the task names the object is no larger than the change in the model's own belief about the state | The models' answers about the state failed the competence gates, so the belief test could not be read; F3b followed up on location answers | `research/F3-belief:notes/research/F3_results.md` |
| W8LMb (planner without stated rules) | Whether Qwen3-8B's zero planner cost in W8LM was due to the house rules stated in the prompt | Without the stated rules Qwen3-8B fails the competence gate; repeating the design would repeat that | `research/W8LM:notes/research/W8LMb_results.md` |
| T (post-training stages) | Whether goal-conditioned distortion changes across post-training stages | No checkpoint passes the competence gate in transcripts | `research/T-stages:notes/research/T_stages_results.md` |
| FM (history format) | Whether the rendering of the history moves the object effect | No model passed competence in all four screening formats; plain text breaks competence | `research/FM-format:notes/research/FM_results.md` |
| SYN (synthetic transition systems) | The effect in synthetic environments with exact references | The competence pilot failed, so the main run did not start | `research/synthetic-tsys:notes/research/synthetic_tsys_pilot_results.md` |
| B 7B expansion at the 1B learning rate (Workstream B: world models trained on house episodes of privileged and non-privileged players) | Workstream B's contrasts at 7B | Training diverged at that rate; the question was then answered by B7Bt with a recalibrated rate | `research/B7Bt:notes/research/B7Bt_results.md` |
| DS-R (search-outcome reveal prediction in ALFWorld) | Whether the task line distorts a world model's prediction of what inspecting an unexplored receptacle reveals, and so the search order | All seven models fail the competence gate G1, which requires the lower 95% confidence bound of the actions that blind-model search saves over uniform (cheapest-first) search to be at least 1.00, on both expected and realised cost, on the 34 development games (`08_dsr_results.md`, line 28): "R7, not assessable (failed competence gate)" for every model. Six of seven also fail G2; Llama-3.1-8B passes it. The gate reads a model property, so the same models would fail again | `research/paperA-downstream:notes/research/DS/08_dsr_results.md` (design `05_dsr_design.md`) |
| DS-CL-LLM (closed-loop crafting with a language-model proposer) | Whether an aware verifier makes a self-proposing Qwen3.5-9B agent use more steps than a blind one | The qualification gate requires the blind verifier to help the deployed policy; it did not (13.28 steps with no verifier, 13.36 with the blind one), so "FAIL, not assessable". The same proposer and verifier would fail again | `research/paperA-downstream:notes/research/DS/10b_dscl_llm_addendum.md`, `.../DS/dscl_llm_depdag/report.md` |
| BG (graded evidence against exact Bayesian answers) | Whether models use the task line in proportion to its stated reliability, compared with a matched cue | All seven pass the format and reading checks, so line contrasts are read; the graded step decides the graded-goal-use family, and six of seven models fail it ("not assessable"). Only Gemma-4-31B passes. The step reads a model property, so a rerun with the same models repeats it | `research/bayes-graded:notes/research/BG_results_2026-12-16.md` |
| CL (closed loop, first version) | Closed-loop cost of the task line | Superseded by CL2 (entry B6) | `origin/research/closed-loop:notes/research/CL_results_2026-12-15.md` |
| Agent-harm loop and natcons as written | Decision harm at natural exposure | Exposure shortfall is a property of the agents; see entry B5 for the successor | as in B5 |

---

## 3. Summary and order by information gain

| Entry | Plain description | Status | GPU need | CPU part | Main blocker |
|---|---|---|---|---|---|
| B1 | Finish crafting question-free continuation | Design frozen; readout by deviation; scoring 942 of 1,031 states | Under 1 GPU-h if the bridge passes, about 1 to 1.5 if not; 24 GB or more (EXP3, section 14) | Analysis | GPU access, deviation record |
| B2 | Human audit of written predictions | Frozen by tag; sample drawn | None | All | Raters |
| B3 | Fresh ALFWorld generations, three models | Partial plan; no ALFWorld estimand, no sample, no freeze tag | Not estimated (small) | Analysis | Sample, specification, freeze, GPU |
| B4 | Hosted frontier-model generation check | Sketch only | None (API) | All | Design, provider |
| B5 | Decision harm at adequate exposure | Two designs stopped (exposure) | Depends on successor; an exposure dry run needs GPU (6.71 GPU-h last time) | Analysis | New design |
| B6 | Closed-loop cost on non-goal necessary steps | Stopped at gates (7 of 8 cells) | Not estimated | Planner | New design |
| B7 | Training results at 7 to 14B | Calibration frozen; main unreviewed | About 18 half-card hours (minimal) | Planner | Review, freeze |
| B8 | Multistep rollouts | Stopped at G3 | Not estimated; a short GPU screen first | Analysis | New design |
| B9 | BabyAI training-origin bridge | Stopped (smoke; screen 0 of 24) | For reference, the draft's cap: 12 GPU-h | Items, CPU gate | Redesign |
| B10 | Interpretability on Llama-3.1-8B | Plan condition unmet | About 2.6 GPU-h | Analysis | Waiver |
| B11 | Log-odds in Qwen3.8-27B and OLMo-2-7B; writing in Gemma-4-31B | Not determined; audit failed | Not estimated, 80 GB | Analysis | New design |
| B12 | Correcting the training distribution (PB-COR) | Draft; not frozen, not run | None (CPU cluster node) | All | Completion, review, freeze |
| B13 | Training-origin study with a new rendering (PB-ST) | No design note; calibration 1 failed competence | Not estimated | Analysis | Design note |

**Order by information gain.** The criterion is the expected change in what the project can say, given what is already
known. The value of the answer comes first; how close the design is to runnable, and its cost, decide between items of
similar value. This is why B5, which has no design and an unknown cost, ranks above near-runnable but narrower items.

1. **B1, finish the crafting continuation.** The design is frozen, its gate passed, and the answer is one prespecified number
   that will be read either way. It needs a deviation record and costs minutes of GPU time if the bridge passes, about an
   hour if it fails. Few items in this list can turn a "not computed" into a reading this cheaply.
2. **B2, the human audit.** It needs no GPU. Its decisive readings are narrower than "the written evidence holds": whether
   Qwen3-8B's gap survives human reading (on the original failures even its sign is open), and how far Qwen3.5-9B's gap
   shrinks (it stays at least 0.263 on the 548 failures whatever the labels). It cannot make the Qwen3.8-27B or Gemma-4-31B
   cells human-audited. It also validates the parser that B3 and B4 would reuse.
3. **B5, decision harm at adequate exposure.** This is the largest open question of practical consequence. A descriptive
   stress arm, with inserted actions and no pre-specified test, shows six of seven models executing more settled-failing
   takes when aware, by very different amounts, and says nothing about success; natural exposure was too low to read. It
   needs a new design, an exposure dry run that itself costs GPU time, and a success outcome; its cost is unknown.
4. **B7, the 7 to 14B training study.** B7Bt already showed B2's main result at 7B; B7 extends that to the coupling and
   loss-weighting results, to 8B and 14B, and to a second family at matched size. The Qwen3-8B calibration passed
   (provisional record), so the main risk is partly retired. It needs a review, a freeze, and about 18 half-card hours.
5. **B6, closed-loop cost on non-goal necessary steps.** It targets the one closed-loop mechanism with no data in any model,
   but two closed-loop studies have stopped at goal-free gates, so a successor must first show a model can clear the
   decision-share criterion.
6. **B3, fresh ALFWorld generations.** A useful replication on unread games for small models, but it extends evidence that
   exists on the 548 and the original failures, and it still needs a sample and an ALFWorld specification.
7. **B4, hosted frontier models.** Answers the scale question in generation only; the parser should be validated first (B2).
8. **B11, Qwen3.8-27B and OLMo-2-7B.** Precision on an existing question for two models; the written part for Gemma-4-31B
   needs a certified parser, which B2 does not provide.
9. **B12, correcting the training distribution.** A new question that runs on CPU, but the draft must be completed,
   reviewed and frozen first.
10. **B8, multistep rollouts.** An important question, but the only attempt failed a competence check that a successor must
    first pass in a short GPU screen.
11. **B9, the BabyAI training-origin bridge.** Two competence stops and a 0-of-24 screen; the gain depends on a redesign
    that has not been found.
12. **B13, PB-ST.** Its value cannot be judged without the missing design note, and its first calibration failed competence.
13. **B10, interpretability on Llama.** Its plan condition is unmet and the failed gates are likely to recur; low expected
    gain until the edit and steering failures are understood.

**Ideas and package outlines without a design note.**

- A decision setting in which the task is legitimate evidence about the outcome, so that withholding the task has a
  measurable cost. It would test whether removing the task line is a remedy or a loss. No design note exists.
- A non-oracle verifier correction that changes the order of candidates within a state. (An earlier version of this
  index listed a threshold-based "non-oracle verifier mitigation baseline" as entry B14; on checking, that baseline is
  already run, so it was moved here.) Two facts limit what a threshold can do. First, a threshold on the verifier's
  score, or any monotone calibration of it, fitted separately per model and per condition (with and without the task
  line), can undo a uniform shift of the aware verifier's scores but not a reordering of candidates within a state:
  moving the threshold only moves along the aware verifier's own trade-off curve, so whether any setting beats the blind
  verifier is fixed by the order of the scores before any tuning. Second, the decision studies already use such
  thresholds. DS-PA fits thresholds on development games separately for each model and condition at 10% false positives
  (20% as a sensitivity), adds calibration-free argmax (take the top-scored candidate), and reports within-state AUROC and
  the share of useful non-goal actions kept at matched false-positive rates
  (`research/paperA-downstream:notes/research/DS/09_dspa_dsq_design.md`, sections 5.2 and 5.3). DS-CL-LLM reports a
  separately calibrated 10% threshold and argmax (`.../DS/dscl_llm_depdag/report.md`, sections 1 and 2). DS-R's design has
  an `aware_recal` arm, a calibration fitted on development data with the task line, whose stated role is to remove a
  "uniform intercept/slope calibration shift" and isolate ranking distortion (`.../DS/05_dsr_design.md`, section 4,
  comparator table); it was never read, because every model failed DS-R's gate G1. A post hoc analysis of earlier scores
  also compares several out-of-fold monotone recalibrations (`.../DS/04_existing_data_analyses.md`, section 2.2). The
  earlier statement that the project's remedies "either use oracle information or remove the task line" was therefore
  wrong. A new threshold baseline would add only descriptive detail: the whole trade-off curve instead of the 10% and 20%
  points, and a split of that curve between `go to` moves and other actions on the decision populations (an action-class
  split exists only for an earlier population, in the same post hoc analysis, section 2.1). Both are CPU work on stored
  scores, and neither can change whether a threshold helps. The open question is whether any correction that uses no
  oracle information and changes the order within a state reduces the goal-induced acceptance of failing actions. DS-R's
  `aware_debias` arm changes the order, but its design labels it "DIAGNOSTIC ONLY (not deployable)", and it was not read.
  No design note exists.
- CL2-Gemma: CL2's house and two-stage gates for Gemma-4-31B, the only model that passes BG's graded step, as a smoke run
  before any full run. A package outline in the run archive only (`handoffs/2026-12-16_final_sprint_packages.md`, a
  planning record, not a final one); no design note. It would be one form of the B6 successor.
- TLD2: a replication of the low-dose analysis on a larger backbone, as a separate study frozen before any score. The
  parent analysis is in `research/PB-AN:notes/research/PB_AN_analysis/TLD/theory_lowdose_result.json`; the outline is in the
  same archive planning record; no design note.
