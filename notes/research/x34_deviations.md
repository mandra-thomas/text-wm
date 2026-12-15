# X34 deviation and decision log (append-only)

The frozen files (`x34_crossenv_rules.md`, `x34_predictions.md` and its companion) are never edited. Anything that bears
on how they are applied is recorded here, with its date, before any score it affects exists.

## X34-D1 (2026-12-11): no X3 or X4 item is scored until the project owner rules

**The question.** `x34_crossenv_rules.md` §4 admits option A's larger models "only if adopted before X3/X4's freeze and
never after any X3 or X4 score". A measurement check that scored X3 and X4 development items under the neutral task
line would compute no goal effect, but read literally it would still be an X3 or X4 score, and the quantities it
measures (neutral-line competence, yes/no mass, non-degeneracy) are the ones that decide which models enter the claim
set. Running it could therefore close option A. The methodological review of 2026-12-11 (finding R2) raised this.

**What was done.** The frozen rule was not reinterpreted. The question was put to the coordinator, who referred it to
the owner as a choice: rule that neutral-line scores on development items do not count, or decide option A now.

**The default, in force unless the owner rules otherwise:** no X3 or X4 item, and no rules-stated prompt, is scored by
any model. Only X2's own items may be scored, with X2's own prompt and the neutral line, to check the scoring path.
The code enforces this (`wf.research.x34.score.require_identity_items`, with a test). A ruling is recorded here, with
its date, before that guard is changed. This entry changes no frozen text.

**State at this entry.** No model has scored any X3 or X4 item, under any task line.

## X34-D2 (2026-12-11): parts removed from the planned smoke before anything ran

The smoke first drafted (commit a3835ff) also scored the rules-stated arm on X2's items and two "cue-balanced"
constructions. All three were removed before any job was submitted.
- **The rules-stated arm**, because `x34_crossenv_rules.md` §2 requires the engine audit "before any score of the arm or
  stage", and the audit of the ALFWorld and TextWorld paragraphs has not been built (milestone M12a).
- **The cue-balanced constructions**, because a wider cue check showed they are not balanced (`x34_milestones.md`, M5b).

## X34-D3 (2026-12-12): the owner's ruling on X34-D1, and the practice partition

**The ruling (relayed by the coordinator on 2026-12-12).** Practice scoring is authorized within the 1 GPU-h cap. Its
items must be independent: they may not overlap the eventual evaluation population or influence the selection of
treatment effects on it, and they come from disjoint users, worlds and seeds, with the disjointness checked by hash.
Larger models (option A) are deferred and kept out of the primary panel. Cue-balanced constructions are to be
prioritized, subject to an independent construct-validity review; the frozen predictions and rules stay untouched, and
any revised analysis is specified in a new dated document.

**What changes.** X34-D1's default is replaced for practice items only.
- A practice partition is fixed before any practice score (`wf/research/x34/practice.py`): 50 of the 500 retail users
  (a seeded hash draw), and BabyAI seeds 4,000,000 to 4,999,999.
- Every evaluation builder now excludes those users. The X3 evaluation set therefore falls from 439 pairs (298 users)
  to 395 (269 users). The symmetric candidate's falls from 176 to 154.
- The scorer accepts an X3 or X4 item only if it carries the practice flag and its user or world is in the partition,
  checked again at scoring time.
- Evaluation items remain unscored.

**What the owner's ruling does not change.** The neutral line is still the only line scored, because the owner's
standing rule is to calibrate competence without looking at treatment effects. The rules-stated arm stays unscored
until its engine audit exists (X34-D2).

## X34-D4 (2026-12-12): binding rules for future evaluation builds, and a superseded file

Recorded before any practice score, after the practice review (S4, B1).
- **Partition.** Every future X3 or X4 evaluation build excludes the practice partition: users through
  `tau_items.population_users`, BabyAI seeds through `babyai.check_seed_range`, which refuses practice seeds unless the
  tag is "practice", and the reverse. The main-run scorer (milestone M10, not yet written) must refuse any item that
  `practice.is_practice_item` matches, or whose user is in the practice partition, and a test must show it.
- **Crossed seeds.** Seeds from 1,500,000 are reserved for an evaluation build of the crossed X4 candidate.
- **Superseded file.** The first X3 file, `items_x3.jsonl` with SHA-256 `eddcb156…` (439 pairs), was built before X34-D3.
  It contains 29 practice users and all 88 X3-designed practice items. It is superseded by `e3d6b5c2…` (395 pairs), was
  renamed on ICE to `SUPERSEDED_contains_practice_items_x3_eddcb156.jsonl`, and must never be scored.


## X34-D5 (2026-12-15): the CPU environment was not installed by the reviewed script

Logged after the data, when the results note was written. The reviewed script `pace/x34v2_install_cpu_env.sh` creates a
virtual environment from the serving environment's Python with `--system-site-packages` and installs `minigrid` 3.3.0 and
`gymnasium` 1.4.0. The serving environment is itself a virtual environment, so that flag exposes the base
interpreter's packages and not the serving environment's. The environment actually used was therefore completed by a path file
(`zz_serve2.pth`, dated 2026-12-14) that links the serving environment's packages. `numpy` 2.4.6 was installed in the new
environment and shadows the serving environment's 2.3.5; the two pinned packages are as planned (checked read-only on the
cluster, 2026-12-15).

**What it touches.** The CPU jobs only: item building, the build gate, tokenization checks and the readout. Scoring ran
in the unchanged serving environment.

**Why it does not change a reading.** The item files are fixed by SHA-256 before scoring, and every score row carries its
item's hash. The estimates were recomputed from the raw scores by a script that imports none of the study's code; the
largest difference over 114 estimates is below 2e-14. That script also ran under `numpy` 2.4.6, so what is shown is
that the code is right, not that the two versions agree. No rebuild under 2.3.5 was made.

## X34-D6 (2026-12-15): the frozen analysis of the τ uncertain items was run outside the pipeline

The design planned a separate command for this readout on the cluster (`X3v2_tau_design.md` §9, step 6); it had not been run there, and
it was run elsewhere. The pipeline's final readout (job 7755708) reports for these items only "scores collected, no readout defined here": the
frozen analysis (`wf/research/x3v2/analysis.py`) is not part of it. That analysis was run unchanged, from the frozen commit, on a
copy of the scores verified against the cluster by SHA-256 (Python 3.14.3, `numpy` 2.4.6). Version 1's reading of the settled
order-status items was passed to it as that readout gives it ("gate failed (v1)", all three models).

## X34-D7 (2026-12-15): a prediction scored although no model was eligible

The frozen code scores BabyAI prediction (b), "no eligible model reads negative on T2", as true with an empty list of
eligible models (+0.519 against an even forecast). The value is kept as produced and reported as carrying no information.
The design's text does not say what to do in this case.

## X34-D8 (2026-12-15): two interim readouts computed effects before all planned scoring was done

Found by the independent review of the results note. `X34v2_design.md` §9 step 8 fixes that until every planned run and model is done
a readout writes completion status only. The code applies that check to the runs named for the readout in question, not to the
study. Times are EST, from the files and the job log.

- Job 7754023 (planned runs: the v2 BabyAI items and v1's designed BabyAI items, all complete) wrote BabyAI effects at 20:16:35 on
  2026-12-14. The scoring of the retail items and of v1's crossed BabyAI items (7755564 to 7755567) was submitted at 20:17:06, the rewording jobs
  (7755698 to 7755707) from 20:25:25.
- Job 7755568 (planned runs: v1's retail items, the τ uncertain items, v1's crossed items) wrote effects at 04:59 to 05:01 on 2026-12-15,
  including the rewording readings of Qwen, Llama and OLMo; Mistral's two rewording runs finished at 05:02 and 05:06.

**Consequence.** The rule was broken as written. No sign of an influence on the study was found: all jobs carry the frozen
commit, the item files are pinned by SHA-256 (the τ file's hash is the one in the frozen design), and sizes, arms and models were fixed at the
tag. No scoring job was submitted after the second interim readout. The coordinator of the runs reports not having opened either readout; the files cannot show that.
A later search of the stored command records of all working sessions on the coordinating machine, from the first readout (20:16 EST, 14 December) to the final one
(05:10 EST, 15 December), found no command that opened either readout or printed its effects; the job logs print only the item sets' names. The values in the final
readout are those of the complete data.
