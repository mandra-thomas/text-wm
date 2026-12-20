# EXP1 implementation report (2026-12-20)

Design: `EXP1_house_question_free.md` (this folder), reviewed and not frozen. This report states what was built for
section 11, how it was tested, where it departs from or clarifies the design, and what must be decided or checked before
the freeze tag. No model was loaded and no score of this study exists. Nothing is committed, tagged or pushed.

## What was built

- Package `wf/research/lsq/` on branch `research/paperA-EXP1-lsq` (cut from `9121191`, the LS freeze), importing the
  frozen LS modules unchanged: `params.py` (addendum parser, refusals, SHA-256, the `MARGIN_R` design constant, status
  markers including "not assessable (refused: <check>)"),
  `build.py` (reduced condition set, card at announced random, question-free framings F1/F2, TPQ and DQ questions;
  every question-mode prompt byte-identical to LS), `encode.py` (multi-token reply tails, tokenization gate,
  period-free members), `parse.py` with `annotate.py` copied unchanged from `af8ec4c`, `gen.py` (own decoding loop),
  `score.py` (smoke, practice, evaluation; resumable per-item writer; device check; shared-prefix cache with full-pass
  fallback), `gate.py` (RG0-RG7, RG3o, CS, GC, GG1-GG2, margins under both definitions, framing rule with the F2 path,
  bridge summary, power record of 6.6), `analysis.py` (estimands, Holm, readings, both retention versions and the
  combined reading, parts and monitors, the decision function of 9.2-9.4, rule 9.5, summary sentences, the
  descriptive outputs; writes `metrics.json`, `report.md`, `SHA256SUMS`), `mock.py` (planted-truth scorer, tests only).
- Tests `tests/test_lsq.py` (the ten tests of section 11 plus the review-fix tests) and the fixture
  `tests/fixtures/EXP1_parameters_FIXTURE.md` (refused outside tests).
- Job scripts `pace/EXP1_gpu.sbatch` (one model per job: smoke, or practice then evaluation), `pace/EXP1_submit.sh`
  (smoke, project, chain, next, resubmit, analysis; sequential budget-capped chain, clarification 18), `pace/EXP1_analysis.sbatch` (runs once). Every cluster path, account and
  partition comes from environment variables; no username or absolute path is written. One GPU type per model by
  explicit constraint: L40S for the 7-9B models, H100 for Qwen3.8-27B and Gemma-4-31B, with `--expect-gpu`.
- `EXP1_RUNBOOK.md` (addendum, smoke and gates, tags, submission with the GPU-hour estimates of section 10, copy-off
  and SHA256SUMS, analysis, what to commit, cluster-only checks).
- Design note: "Implementation clarifications (2026-12-20)" items 1-20 and "Owner decisions before freeze
  (2026-12-20)".

## Tests and outcomes

Run from the worktree root with the CPU test environment (Python 3.12, torch 2.2.2 CPU, transformers 4.51.3):

- After the confirming-review fixes (2026-12-20, ninth session): `HF_HUB_OFFLINE=1 <venv-torchcpu>/bin/python -m pytest
  -q tests/test_lsq.py tests/test_ls.py`: **179 passed, 1 skipped** (302 s; 92 + 1 skipped in test_lsq.py, 87 in
  test_ls.py). New tests: R1 sampled estimand by value (classifiable denominator, context and item exclusion); R2 a
  USR1 during the weight download marks the model and submits the next step before the download ends, no scoring after;
  R5 smoke, chain and resubmit refuse when `squeue` fails; R4 smoke refused when used plus smoke limits exceed the
  budget. The last three run the real job scripts in a scratch git clone with fake python/sbatch/squeue/sacct. Each
  reverted once in a scratch copy and caught: M6 denominator back to all samples (R1 test fails); foreground download
  (R2 test fails: no marker during the download); squeue failure ignored (R5 test fails); smoke budget check removed
  (R4 test fails).
- After the review fixes (2026-12-20, eighth session): `pytest -q tests/test_lsq.py tests/test_ls.py`: **175 passed,
  1 skipped** (316 s; 88 + 1 skipped in test_lsq.py, 87 in test_ls.py). New tests: leakage threshold of 9.3(b), parser
  takes from another box (3 cases), RG7a t bound only, `MARGIN_R` refusals, refused markers (tokenization, GC,
  evaluation tails) with status and analysis entry, candidate template dropped by the token gate. Mutations applied once
  each in a scratch copy and caught: 9.3(b) threshold 0.5x -> 2.0x; box-3 lines of `parse.py` disabled; the LS
  10-of-12 rule restored in RG7a.
- Before the review fixes: `pytest -q tests/test_lsq.py`: **81 passed, 1 skipped** (253 s). The
  skip is `test_t2_reply_tokenization_seven_models` (needs `EXP1_TOKDIR` with the seven roster tokenizers; cluster
  check). Test 9's shipped-configuration part also runs only with `EXP1_TOKDIR`; here it runs on the local proxy.
- `HF_HUB_OFFLINE=1 <venv-torchcpu>/bin/python -m pytest -q tests/test_ls.py`: **87 passed** (9 s); the frozen LS code
  is unchanged.
- What the tests show, by value: LS byte identity and the defining-line differences of every prompt pair (test 1);
  reply tokenization on a local proxy tokenizer with the Llama-3.1 spec (test 2); 25 parser cases including the bayesenv
  traps (test 3); twelve planted scenarios each giving its intended category with the intended reason (test 4); each
  gate failing on its planted failure and passing on the default mock (test 5); all 1,679,616 input combinations of the
  decision function, against an independent restatement of the C condition (test 6); the yes/no path reproducing the
  frozen LS estimands and the 7.2 normalizer table for all seven models from the stored LS scores (test 7); four
  interruptions resumed with output identical to an uninterrupted run, another device refused (test 8); the decoding
  loop's effective configuration, no inheritance of the shipped configuration, and untruncated sampling on a tiny random
  Llama (test 9); addendum refusals, SHA-256, the analysis refusing incomplete unmarked models, identical per-model output
  under four and seven models, and "the models" withheld when a four-model run has a model not run (test 10).
- Chain dry run after the review fixes: fake `sbatch`/`sacct`/`squeue` on a scratch git clone tagged
  `research-EXP1-house-qfree-params-x` (fixture addendum, budget 100 GPU-h, fabricated smoke records of 10 h, one model
  refused at smoke): start; next after a completed model (dependency afterany on the caller); stop after an incomplete
  unmarked model; resubmit refused while a job is queued; resubmit; a ceiling-bound job (used 87 h, limit 780 min,
  `EXP1_CEILING_BOUND=1`); after its budget marker the remaining three models marked "not run (budget)" with detail, the
  refused model skipped, the analysis submitted once (a further step does nothing). The USR1/exit trap and background
  wait pattern of `EXP1_gpu.sbatch` was checked in a local shell (signal handled, exit code kept, next step run once).
- Job scripts (first session): `bash -n` on all three; a dry run of `EXP1_submit.sh` with fake `sbatch`/`squeue` on a scratch clone with
  scratch tags (smoke submission and skipping, projection table, chain with a failed smoke, a missing smoke and a budget
  cut, refusal of a second chain, resubmit of unfinished models, LS items written and checked). The GPU and analysis
  job scripts were not executed (no Slurm, no CUDA).

## Departures from the design text and clarifications

All are listed in the note's clarification list; after the code review, items marked "(change)" there alter the design
text (5 period required, 11, 17, 18), 3 was corrected (no provenance prompts in practice), 4 rewritten (`MARGIN_R` is a
design constant fixed before the freeze, not an addendum value), 14 amended (classifiable denominator for the sampled
estimand), and 19 (sampling batches) and 20 (tokenization rule for reply tails) added. The original list:
own decoding loop instead of `generate` (1); one GPU type per model, H100 rather than the LS specs' A100-80GB (2);
practice yes/no on the LS practice arms (3); `MARGIN_R` (4, owner); reply-set rule and RG3/RG2 details (5, 6, accepted);
evaluation always scored once the gates exist (7); smoke consequences including the full-pass fallback for generation
(8, accepted); disclaimer-retention interval (9); cluster-robust variants (10); yes/no Q4 "about 1" requires LS
calibration (11); descriptive choices for probability-scale retention, item regression, calibration, the power record
and the sensitivity versions (12-16). After the confirming review, clarification 21 (operational, job scripts only)
records R2 and R4-R8: the weight download runs in the background so a budget signal is handled during it and the job
then starts no further stage; smoke refuses unless the smoke limits fit the budget; a failed `squeue` refuses;
ceiling-bound limits keep a 5-minute margin and the chain step runs before the weight removal; a step keeps the
program's own exit status; `EXP1_USED_GPUH` is now the hours OUTSIDE `jobs.txt`, added to the sacct sum (was a
maximum). The sampled estimand's per-item computation moved unchanged into `analysis.sampled_item_diff` so it can be
tested by value.

Operational choices in the job scripts (listed for review): the chain is sequential in `QUEUE_ORDER`, budget-capped,
and writes "not run (budget)" markers itself (clarification 18; replaces the first-session parallel chain, review
M1-M3). Deviation from the review plan, accepted by the main session: the analysis takes `--ls-root` (the LS run root)
rather than `--ls-scores`, because the practice bridge also reads `LS/practice/`. Smoke runs as its own short job per model on the model's own GPU type, so large models download
their weights twice (smoke and main). Proposed tag names: `research-EXP1-house-qfree-params-<date>` for the addendum and
`research-EXP1-house-qfree-deviation-<date>` for deviations; the jobs require one of them on HEAD and a
`research-EXP1-house-qfree-design-frozen-*` ancestor.

## Owner decisions before the freeze

Taken by the owner on 2026-12-20 and applied (design note, "Revision record (2026-12-20)"): (1) `MARGIN_R` =
`level2_contrast` for both readouts; (2) 7.2 and test 6 corrected to agree with 9.2, which is unchanged; (3) both
eligibility filters before the cut to three, ineligible candidates replaced in share order, fewer than three eligible
recorded and not refused; (4) the remaining clarifications accepted; (6) addendum values recorded in the untracked
draft `EXP1_parameters.md` (proposed; allocation not verified). (5) Tag names remain as proposed. The list below is the
original statement of the decisions.

1. **Margin response R** (`MARGIN_R`, clarification 4): 6.2 defines R as the label's +2 contrast; 6.4 says "the LS
   formula" (half the difference between the +2 and -2 contrasts). It must be fixed in the note and in the design
   constant before the freeze tag (section 14 forbids the addendum to set a margin); practice and the analysis refuse
   while it is None. Review evidence (information): 7.5 already uses the level +2 definition for Qwen3.8-27B
   (0.2 x 0.59 = 0.118), whose half-difference margin would sit at the 0.10 floor; the text points to `level2_contrast`.
2. **Section 7.2 against section 9.2** (unchanged): with a reply reading "vanishes" and one retention version "about 0",
   the other version "kept" gives E, while "not determined" gives a C-candidate; 7.2's sentence is false there. Correct
   7.2 (and test 6's clause) or change 9.2. The code follows 9.2 as written.
3. **Replacement of a dropped candidate template, for both filters** (review M7, confirming review R3): 4.2 does not say
   whether a dropped candidate is replaced by the next one in share order. The code has two filters with two rules: the
   period filter (clarification 5, a candidate must end with a period) runs before the cut to three, so a candidate
   without a period is skipped and the next one is admitted; the tokenization filter runs after the cut, so a dropped
   candidate is not replaced and the set can have fewer than three added strings. Decide whether to keep this or make
   the two consistent (both before the cut with replacement, or both after without).
4. **Acceptance of the clarifications** now marked "(change)" (5, 11, 17, 18), the m9 tokenization rule (20), and of 1,
   2 and the descriptive choices 9-16, 19.
5. **Tag names** for the freeze, the addendum and deviations.
6. The addendum values (`CARD_80GB`, `MODELS`, `ITEMS`, `AUDIT_FEED`, `BUDGET_GPUH`, `QUEUE_ORDER`), fixed after the
   freeze tag.

## Open points and cluster-only checks (before the freeze tag)

- Test 2 and the shipped-configuration part of test 9 with the seven roster tokenizers (`EXP1_TOKDIR`).
- The pinned production stack (torch 2.14.1, transformers 5.23.0) differs from the test stack: `dtype=` against
  `torch_dtype=`, `DynamicCache.crop` and `logits_to_keep` are proven only by running the tests there and by the smoke.
- Slurm feature names `gpu-l40s` and `gpu-h100`, and that the H100 feature names exactly one card type.
- Weight manifests and the shared cache at the pinned revisions.
- Not checked on any GPU: timing, the cache-equality checks and GC run in the smoke only.
- Not run under Slurm: the USR1 signal (`--signal=B:USR1@120`), sacct inside a compute job, and the exit-trap chain
  step; check on the first main job (the chain stops safely if sacct fails).
- No dedicated by-value test yet for m1 (undefined projection) or m2 (ratio number in the 9.5 sentence); M6 now has one
  (R1).
- The R2 trap timing and the R4/R5 refusals are proven in a local shell simulation only (bash 3.2, fake Slurm tools);
  check the first ceiling-bound main job's log under Slurm.
