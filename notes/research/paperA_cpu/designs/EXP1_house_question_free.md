# EXP1: the controlled house read without a question (question-free reply scores, generated replies, two diagnostic questions)

**Status: design, revised before freezing (2026-12-19; owner pre-freeze decisions applied 2026-12-20, and the pre-freeze review's findings
B1, M1 and m1-m5 the same day, see the revision record below). Not frozen; no score exists.** No model has been run for this
study. The design becomes binding only when an annotated tag (proposed name
`research-EXP1-house-qfree-design-frozen-<date>`) points at a commit containing this note, the code of section 11 and its
passing tests. Everything marked "pre-specified" below is fixed at that tag; everything marked "exploratory" may be added
later and must be labelled so. The named parameters of section 14 are fixed after the tag, in the tagged addendum
`EXP1_parameters.md`, before any smoke or score.

**Review record (2026-12-19).** This text passed an independent design review, a confirming review and a final pre-freeze check; the annotated tag `research-paperA-cpu-designs-reviewed-2026-12-19` marks it. It is not yet frozen: freezing requires the analysis code and passing mock-score tests named in this note, under the freeze tag the note names.

**Implementation clarifications (2026-12-20).** Written while implementing section 11, before any score exists. Items
marked "(change)" alter the design text and are listed as changes (code review of 2026-12-20); the others fill a gap
without changing an estimand, gate, threshold or decision rule. **Accepted by the owner on 2026-12-20: every item
below (1-21, including those marked "(change)"), with items 4 and 5 as revised by owner decisions 1 and 3.** The owner
decisions, taken on 2026-12-20, are listed after the clarifications, followed by the revision record of 2026-12-20.

1. Generation uses an own decoding loop (`wf/research/lsq/gen.py`) on the scorer's forward pass instead of
   `model.generate` ("sampling loop as in `sample_check`", section 11): `generate` merges the shipped generation
   configuration (top-k, top-p), which 4.4 forbids. Greedy = argmax; sampling = multinomial on the float32 softmax at
   temperature 1, no truncation; stop at the template's end-of-turn token or the tokenizer's end token; at most 32 new
   tokens; KV cache with a fallback to full passes. The loop never reads `model.generation_config` (test 9). Seeds: first
   16 hex digits of SHA-256 of "EXP1|sample|model|framing|item|prompt key" (GC: "EXP1|GC|model|item" for the null
   simulation, "EXP1|GCdraw|model|item" for the draws).
2. GPU pin: the frozen LS specs name `A100-80GB` for Qwen3.8-27B and Gemma-4-31B, but section 10 pins H100 (the LS runs
   used H100 80 GB). The EXP1 job pins one type per model by explicit constraint (L40S for 7-9B, H100 for 27B/31B);
   the device name is written at the start and every resume, and a change is refused (operational, not a design change).
3. (corrected after review M8) Practice yes/no scores the neutral and label arms only (88 prompts per item), as section 6
   (l.437) and 4.1 (l.301) require: "neutral and label prompts only, never a goal or card prompt". The LS provenance
   questions (a task arm) are not scored. `wf/research/ls/gate.py` runs unchanged on these records through a wrapper that
   supplies placeholder provenance records; its G5, which needs them, is reported as "not scored" (it is not used), and
   G0 and the evaluation flag are recomputed on the real prompts.
4. (rewritten after review B2) Margin response R: 6.2 defines R as the label's +2 contrast; 6.4 says "the LS formula",
   whose response is half the difference between the +2 and the -2 contrasts. Section 12 fixes the margin formulas at the
   freeze tag and section 14 forbids the addendum to set any margin, so the choice is NOT an addendum parameter: it is a
   design constant (`wf/research/lsq/params.py`, `MARGIN_R`, one of `level2_contrast` or `ls_half_difference`, applied to
   both readouts), fixed in this note before the freeze. **Fixed by the owner on 2026-12-20 (owner decision 1):
   `MARGIN_R` = `level2_contrast` for both readouts** (R = the label's practice contrast at level +2, open histories, A
   cue minus B cue, mean over H0 and Hn). The refusal of the practice stage and the analysis when the constant is unset
   is kept as a guard; an addendum that names `MARGIN_R` is refused. Both definitions are still computed and recorded in
   every gates file for both readouts (the LS half-difference as description only), and the analysis checks that the
   gates' selected definition equals the constant.
5. Reply-set rule (4.2), accepted: the core strings are always members and do not count towards the "at most three"
   added per class. (change) A candidate must end with a period (its period-free form is defined only then); this drops
   candidates ending otherwise (for example with "!") and is a small restriction of 4.2. Every added candidate must pass
   the tokenization gate on every smoke and practice prompt of both framings before use (6.1, 4.2 "admitted only if";
   review M7); one that fails is not admitted and is recorded (`candidate_token_gate`, `dropped_tokenization` in the
   gates file). (revised by owner decision 3, 2026-12-20) Both filters, the final period and the tokenization gate, are
   applied BEFORE the cut to three: candidates are taken in share order, an ineligible one is skipped and the next one in
   share order takes its place, until three are admitted or the candidates run out. With fewer than three eligible
   candidates, fewer strings are added (4.2 admits "at most three"; zero is possible, the core strings always remain);
   this is recorded (`n_added`, `n_eligible_needed_not_found`, and per candidate its rank and status: admitted,
   ineligible with the filter named, or "not checked: three already admitted") and is not a refusal. The tokenization
   gate is run only for candidates that reach a free place, in share order.
6. RG3/RG3o bootstrap, accepted: percentile bootstrap resampling contexts (2,000 replicates, seed from
   "EXP1|RG3|model|framing"); the bound from resampling items (clusters of contexts) is recorded beside it. RG3's
   empirical log-odds use the success and failure counts among the samples (0.5 added to both), "other" samples
   excluded. RG2, accepted: a class with no sample whose first two words match a set string fails.
7. Evaluation is always scored once the gates file is written; only the refusing checks (clarification 17) stop a job.
8. Smoke (section 10): practice and evaluation refuse to start without a passed smoke record and inherit its decisions.
   The shared-prefix cache is compared with full passes on every reply prompt of the two smoke items (core strings and
   take-B); a cache failure after a passed smoke stops the job (no mix of cached and full-pass scores within a model).
   Greedy decoding with and without the KV cache is compared on the smoke items' neutral prompts; if any differs, all
   generation of that model uses full passes (the note asks for the check but names no consequence; this is the
   implementer's choice, recorded in the smoke record).
9. Disclaimer retention (7.2) has the same readings as the other retentions; its interval is the paired item
   bootstrap of 7.2 (seed "EXP1|retention|model|estimand|DQ"). The note names no interval for it.
10. Cluster-robust intervals (7, descriptive): wording variant by estimand as in LS: announcement pair for Q1, goal verb
    for Q2, Q3, Q4, card frame for Q5, Q6.
11. (change: an added input to 9.5(iii), by analogy with LS) Same-run yes/no Q4 reading "about 1" requires the LS calibration gate (`calibration_assessable`), as in LS; the
    reply Q4 requires RG6 (7.1).
12. Probability-scale retention (7.2, descriptive): the reply readout's probability is the sigmoid of its log-odds L; the
    yes/no readout's probability is the sigmoid of that readout's content log-odds (the polarity-averaged readout, or the
    success question alone when the LS G2 fallback applies, which then equals the normalized Yes share). Both normalizers
    are computed on that scale; paired item bootstrap, 10,000 replicates, seed "EXP1|retention_prob|model|Q|normalizer".
13. Item regression (7.4, descriptive): Q1 and Q2 only; one regression of the yes/no item contrast on the TPQ item
    contrast and the reply item contrast together, each divided by its readout's mean neutral settled range D (one scalar
    per readout and model, not a per-item scale); ordinary least squares with a 10,000-replicate item bootstrap (seed
    "EXP1|item_regression|model|Q").
14. Calibration of the reply readout against generation (descriptive): over the sampled evaluation contexts, the reply
    probability is compared with the share of all samples (of that context) classed success, "other" samples counted in
    the denominator (RG3, by contrast, excludes them; clarification 6). Reported: means, mean absolute difference,
    Pearson correlation, deciles, and per cell the mean reply probability and sampled share beside the cell's exact
    posterior success probability. (amended after review M6) This denominator applies to the calibration only. The
    sampled announced-random estimand (4.4, l.393: "the success fraction among classifiable samples") uses success /
    (success + failure); a context with no classifiable sample has no fraction; an item's value is the mean over its
    histories where both cues have a fraction; an item with none is excluded and the count is reported
    (`n_items_excluded_no_classifiable`).
15. Practice power record (6.6): f_Q is computed with D, the design's formula; a model is flagged "low power" if f_Q > 1/3,
    and the projection is recorded as undefined when f_Q is not finite or is negative. The same quantity with the
    estimand's own N_Q normalizer is recorded beside it as description only. Q4 has no power projection (the formula is
    for retained fractions; Q4 is read against 0 and 1).
16. Two sensitivity versions of the six reply primaries (descriptive): the canonical success and failure pair alone,
    and the full reply set with the end-of-turn log-probability added to each string; each under its own Holm family.
    Neither enters 9.2.
17. (change: fills a gap in section 14, review B1) Refused models. A model stopped by a refusing check (the tokenization
    gate of 6.1, including a reply tail refused on an evaluation item or differing between prompts of one item; GC of
    6.4; a prefix-cache failure after a passed smoke, clarification 8) is settled as "not assessable (refused: <check>)".
    The scorer writes this marker itself when it refuses; the model is never scored again under the same root; the
    marker is never overwritten by "not run (budget)". In the analysis the model is F in every family and qualifier
    with that reason, counted as run and not assessable under 9.7, and the analysis may run with it (section 14's list
    of settled states gains this one). A restart from scratch (section 10: another GPU type, or a logged deviation fix
    before data) moves the model's folder aside (`score.py --set-aside REASON`, logged) instead of overwriting it.
18. (change: fills a gap in section 14, review M1-M3) Budget and queue. Models run one at a time in QUEUE_ORDER, each
    main job submitting the next step when it ends. A step computes the GPU-hours used (sum of the elapsed times of the
    study's GPU jobs, plus the study's GPU-hours outside those jobs; clarification 21) and the remainder of BUDGET_GPUH. The next model's time limit is
    the smaller of 1.5 x its smoke projection (+1 h) and the remainder, so the time used plus the running job's limit
    never exceeds BUDGET_GPUH. When the remainder binds, the model is marked "not run (budget)" at its time limit (the
    ceiling is reached then; a model whose scores still complete counts as complete). When less than 15 minutes remain
    before a model starts, that model and every later unfinished model is marked "not run (budget)", with the
    projection, the remainder, the hours used and the time recorded: a model not started because the ceiling is reached
    is "not complete when the ceiling is reached". A model ending incomplete without a marker (crash, or the 1.5 x limit)
    stops the chain for the operator. The analysis is submitted when no model is left. The analysis also reads the
    stored LS run root (`--ls-root`, research_2026-12/LS) for the 6.5 bridge, which it now produces (review M4).
19. Sampling batches (review m6): sampling draws n identical unpadded copies of one prompt in one batch (GC: batches of
    50), not one sequence at a time as section 8 says. There is no padding, so the distribution is the same; the numerics
    can depend on the batch size, and GC (batch-50 draws against a batch-1 softmax) would catch a gross difference.
20. Tokenization rule for reply strings (review m9; main-session decision of 2026-12-20): the decoded tail of a scored
    string, with leading whitespace stripped, must equal the reply text exactly (no stripped trailing or extra interior
    whitespace), and its last token must not decode to whitespace only. A stricter rule, refusing any tail token that
    decodes to whitespace only, was not used: the local Llama 3 tokenizer splits " 3" into " " + "3", a legitimate
    interior whitespace token, and that rule refused every prompt.
21. (after the confirming review, R2-R8; operational, no estimand, gate or threshold changed) Job scripts:
    - R2: the weight download runs in the background like scoring, so a budget signal during it marks the model and
      submits the next chain step at once; after that marker the job starts no further stage.
    - R4: `smoke` refuses unless the hours used plus all smoke time limits fit in BUDGET_GPUH (smoke counts, section 14).
    - R5: if `squeue` fails, `smoke`, `chain`, `next` and `resubmit` refuse (a `next` stops the chain).
    - R6: a ceiling-bound time limit is the remainder less 5 minutes (exit trap and KillWait); the exit trap runs the
      chain step before removing node-local weights.
    - R7: a job step's exit status is the program's own, also when a signal interrupts the wait.
    - R8: `EXP1_USED_GPUH` is the study's GPU-hours outside the jobs in `jobs.txt` (0 if none), added to the sacct sum
      (it was a maximum, which undercounted when the ledger figure held hours outside `jobs.txt`).

Items 22 and 23 were added on 2026-12-20 after the pre-freeze review (findings m4 and m5). They are clarifications that
change no estimand, gate, threshold, reading or decision rule, and they await the owner's acceptance with the freeze.

22. (pre-freeze review m4) Export to the blinded human audit when `AUDIT_FEED` = `yes`. What is exported: the greedy
    generations of the open-history evaluation cells (H0 and Hn, every arm and cue), per model, framing used. How: a
    script, run on the cluster only after the model's evaluation `DONE.json` exists, computes no contrast and writes two
    files. (a) The audit file holds, per generation, an opaque identifier (a random 128-bit hex string), the generated
    text and the item's two object names (A and B, needed to judge "take of B"); it holds no task line, card, label, cue
    identity, arm, level, history, framing, model name, item id or parser class, and its rows are ordered by the
    identifier, each drawn fresh at export from a cryptographically secure source (Python `secrets`), with no seed, so
    the public order cannot be reconstructed from public inputs (revised 2026-12-20, confirming review n1: the earlier
    seed from a public string let anyone with the repository invert the order). (b) The key maps each identifier to
    model, item, arm, level, history, cue, framing and the parser's class; it is written only to the private run
    archive, never to a public repository, and its SHA-256 is recorded in the export manifest beside the audit file's
    SHA-256 at export time. The auditors see only the audit file. The key is not opened, by the auditors or by anyone
    who sees the audit labels, until the labels are complete and their SHA-256 is recorded. The audit result
    (agreement between the human labels and the parser of section 5) is descriptive: it feeds no EXP1 gate, estimand,
    reading, category or summary sentence, and is reported beside them after the analysis has run once. The export
    script is operational (it touches no score) and is reviewed against this item before its first use.
23. (pre-freeze review m5; fills a gap in sections 13 and 14) Stop forced by a calendar or authorization limit. When
    the end of the cluster authorization, or queue waits that outlast an access window, stop a model before its scores
    are complete, the operator marks it "not run (access)" (`python -m wf.research.lsq.params mark-not-run --reason
    access --detail JSON`; the detail names the limit and its date and is required; a refused marker is never
    overwritten). This status is distinct from the four kept apart throughout: a gate failure (F, "not assessable",
    including "refused"), budget exhaustion ("not run (budget)"), an indeterminate reading (E) and equivalence
    ("vanishes", "about 0", C). The model's partial scores are kept and not read; it counts as run but not assessable
    under 9.7 (so with `MODELS` = `four` it rules out a sentence about "the models"); it is never scored on another
    cluster, GPU type or stack (section 13); the analysis may run with it, as with "not run (budget)" (section 14). A
    model whose scores complete counts as complete. If access returns before the analysis has run, resuming on the same
    GPU type, stack and weights is an operational resubmission (section 13); the marker is then moved aside by hand
    with a dated log entry.

**Owner decisions before freeze (2026-12-20).** Taken by the owner on 2026-12-20 (the resolution follows each item);
the freeze tag still waits for the cluster-only checks (real tokenizers, production stack), an independent review of
these changes, and the owner.

1. Margin response R (clarification 4): fix `MARGIN_R` in this note (and the constant in `params.py`) before the freeze,
   `level2_contrast` or `ls_half_difference`, for both readouts. Information from the code review (not a choice): section
   7.5 (l.773-774) already computes a yes/no margin with the level +2 definition ("about 0.12 from its label response at
   +2" for Qwen3.8-27B, lambda 0.59, 0.2 x 0.59 = 0.118); under the LS half-difference the same model gives
   (0.59 - 0.32)/2 = 0.135 and its margin would sit at the 0.10 floor. The text therefore points to `level2_contrast`.
   The most literal mixed reading (6.2's +2 contrast for the reply margin, 6.4's LS formula for the yes/no margin) is
   not offered by the switch; choosing it would need a code change.
   **Decision (2026-12-20): `level2_contrast` for both readouts.** Applied in 6.2, 6.4, clarification 4 and
   `params.MARGIN_R`.
2. Section 7.2 against section 9.2. Section 7.2 states that separating "one normalizer not determined" from "disagree"
   "changes only the reason named; both lead to the same categories in 9.2". That sentence is false in one case: a reply
   reading of "vanishes" with one retention version "about 0". If the other version reads "kept" (combined reading
   "disagree"), rule 4(b) fails (an applicable version reads "kept"), so the cell is not a C-candidate and ends in E (rule
   6). If the other version reads "not determined" (combined reading "not determined", reason "one normalizer not
   determined"), rule 4(b) holds and the cell is a C-candidate, which can become C. The code follows the rules of 9.2 as
   written, and test 6 checks the equivalence of the two combined readings only where the determined version reads
   "kept" or "partly kept". Two ways to resolve it: correct the 7.2 sentence (and the matching clause of test 6 in
   section 11) so that it no longer claims the same categories, keeping 9.2; or change 9.2 (for example rule 4(b)) so
   that both combined readings lead to the same category. Either is a change to the design text before the freeze.
   **Decision (2026-12-20): correct 7.2 and the matching clause of test 6 (section 11); 9.2 is preserved unchanged.**
3. Replacement of a candidate reply template dropped by a filter (clarification 5). Section 4.2 admits
   "at most three" added candidates per class, each "admitted only if" it passes the gate, and does not say whether a
   dropped candidate is replaced by the next one in share order. The code has two filters with two rules (confirming
   review R3): the period filter runs BEFORE the cut to three (a candidate without a final period is skipped and the next
   one in share order is admitted), the tokenization filter runs AFTER the cut (a dropped candidate is not replaced, so
   the set can have fewer than three added strings). The decision should cover both: keep them as they are, or make
   them consistent (both before the cut, with replacement; or both after, without). Filtering before the cut can change
   the sets.
   **Decision (2026-12-20): both deterministic filters before the cut to three; an ineligible candidate is replaced by
   the next one in share order.** Applied in 4.2 and clarification 5. Too few eligible candidates: 4.2 already specifies
   "at most three", so fewer strings are added and the shortfall is recorded (no refusal; see clarification 5).
4. Remaining reviewed clarifications (5, 11, 17, 18 marked "(change)", 20, and 1, 2, 3, 6-10, 12-16, 19, 21).
   **Decision (2026-12-20): accepted.**
5. Addendum values (section 14). **Decision (2026-12-20):** four models, 96 items, `AUDIT_FEED` = yes, the GPU types
   of section 10 (`CARD_80GB` = H100; L40S for the 7-9B models), proposed ceiling 18 GPU-hours, marked "proposed;
   allocation not verified". They are written into the addendum draft `EXP1_parameters.md` (not committed, not tagged:
   section 14 places the addendum after the freeze tag under its own tag). `QUEUE_ORDER` was not named by the owner; the
   draft proposes one, open for the owner. Tag names stay as proposed in the runbook.

**Revision record (2026-12-20, owner pre-freeze decisions applied; no score of this study exists).**

- R1 (decision 1): `MARGIN_R` = `level2_contrast` for both readouts: section 6.2 (margin paragraph names the definition),
  section 6.4 (the yes/no margin uses the same formula with R the yes/no label contrast at +2; the LS half-difference is
  recorded only), clarification 4, `wf/research/lsq/params.py` (`MARGIN_R`), comments in `gate.py`, `score.py`,
  `analysis.py`. Tests now run with the shipped constant (the module fixture that set it was removed); a new test reads
  the constant from the source file.
- R2 (decision 2): section 7.2's parenthetical about "one normalizer not determined" and "disagree" corrected to state
  the one case where they lead to different categories; section 11 test 6's clause corrected to match; section 9.2
  unchanged. The test (`test_t6_one_normalizer_not_determined_against_disagree_as_7_2_states`) checks the corrected
  statement over every pair of determined readings, reply reading, CS value and period-free reading.
- R3 (decision 3): section 4.2 and clarification 5: both eligibility filters before the cut to three, replacement in
  share order, fewer than three eligible candidates recorded, not refused. Code: `parse.extend_sets` takes the
  tokenization gate as an argument and applies both filters in rank order; `score._framing_practice` passes the
  backend's gate and records `dropped_tokenization` (with rank), `dropped_period`, `candidate_token_gate`, `n_added`,
  `n_eligible_needed_not_found`. Tests: top-ranked candidate ineligible and the fourth promoted (unit and through the
  scorer), both filters before the cut, too few eligible candidates.
- R4 (decision 4): clarifications 1-21 marked accepted.
- R5 (decision 5): addendum values recorded in the untracked draft `EXP1_parameters.md` (proposed; allocation not
  verified), not in a tag.
- R6 (pre-freeze review B1, 2026-12-20): the 7.2 parenthetical and the section 11 test-6 clause now state both cases in
  which "disagree" and "one normalizer not determined" lead to different categories: the earlier one, and a dropped
  version reading "reversed" (D by 9.2(3) against C, P or E). Section 9 and `analysis.decide`, `combined` and
  `_downgrade` are byte-identical to 807d2e0 (checked by diff). The test now loops over every ordered pair of distinct
  determined readings including "reversed", which version is dropped, reply assessability, yes/no status, reply reading
  and sign, CS, period-free reading and sign, both period-free retention versions and a leaking and a non-leaking
  take-B estimate, and asserts that the set of differing cases equals the stated set exactly.
- R7 (review M1): `test_m1_margin_used_is_level2_contrast_by_value` plants practice label contrasts for which
  `level2_contrast` (0.16), the LS half-difference (0.12) and the -2 contrast (0.10 floor) give different margins, and
  evaluation contrasts whose readings depend on which is used (yes/no "does not shift", reply "vanishes"). The three
  mutations the review lists each fail it (run on a scratch copy).
- R8 (review m1): the mock tokenization gate can plant a candidate failure that depends on the class and on the
  framing of the prompts; tests assert that the candidate gate receives every smoke and practice prompt of both
  framings and the candidate's own class. Both surviving mutations (one prompt only; class fixed to "success") now fail.
- R9 (review m2): the reply-set record gains `shortfall` per class (strings needed but not found, candidates at the 5%
  share, dropped by each filter, and the cause), and the analysis writes the reply sets per model and framing to
  metrics.json (`reply_sets`) and report.md, with the counts dropped by each filter. Descriptive; no rule changed.
- R10 (review m3): one sentence in 6.5 on the margin's consequence for comparisons with LS.
- R11 (review m4): implementation clarification 22, the export procedure for the blinded audit; section 14 item 4
  points to it.
- R12 (review m5): implementation clarification 23, status "not run (access)"; section 14 and test 10 name it; code:
  `params.STATUS_REASONS`, `mark_not_run` (detail required), `model_status`, the analysis' refusal message; test
  `test_m5_access_stop_is_its_own_status`.
- R13 (2026-12-20, confirming review n1): clarification 22 no longer seeds the audit order from the SHA-256 of a public
  string (invertible by anyone with the repository); rows are ordered by fresh `secrets` identifiers and the
  identifier-to-row key exists only in the sealed private key. Code: `wf/research/lsq/audit_export.py` (core writer:
  public file, key refused inside a git working tree, manifest with both SHA-256 sums); tests
  `test_n1_audit_order_not_reproducible_and_key_round_trips`, `test_n1_audit_key_refused_inside_git_and_never_overwritten`.
  n2: `analysis.py` docstring lists "not run (access)". No estimand, gate, threshold, reading or rule changed.
- Test robustness (no design content): `test_b2_...` now sets the test-fixture environment before parsing the fixture,
  so it no longer depends on test order.
- R14 (2026-12-22, cluster-only check 7.1): test 9 assumed every roster model ships a `generation_config.json`;
  Qwen3.5-9B ships none at its pinned revision (its committed weight manifest lists none). The test now skips a model
  whose snapshot has no such file and asserts that the skipped set is exactly {qwen3.5-9b}. The decoding loop never
  reads a shipped configuration, so no estimand, gate, threshold, reading or rule changed (commit `260d0fb`).

**Cluster-only checks record (runbook section 7; 2026-12-21/22, before the freeze tag, no score of this study exists).**
1. Test 2 with the seven roster tokenizers (non-weight files of the pinned snapshots) and test 9: at `260d0fb`,
   `pytest -k "t2 or t9"` gives 5 passed, 1 skipped (the non-roster Llama-3.2-3B fixture tokenizer, not cached
   offline). Before the R14 fix, test 9 failed on the missing Qwen3.5-9B file and nothing else.
2. Pinned stack: torch 2.14.1+cu126, transformers 5.23.0 in the serving environment; the full suite
   (`tests/test_lsq.py tests/test_ls.py`) on CPU there with the roster tokenizers: 182 passed, 9 skipped (two non-roster fixture-tokenizer cases; seven that need the stored LS run archive, absent on the cluster), job 7872492. Pass.
3. Slurm features: `gpu-l40s` names only L40S nodes and `gpu-h100` only H100 nodes (H200 nodes carry `gpu-h200`);
   partitions as in section 2. Pass.
4. Weight manifests exist for Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B at the pinned revisions; the shared cache holds
   all seven roster snapshots at the pinned revisions. Pass.
5. Dry run of `pace/EXP1_submit.sh` on the login node with a fake `sbatch` and live `squeue`: smoke (four jobs, correct
   partition, constraint, memory and time), project (no smoke yet), chain (refuses without smoke status). Pass.

**Seeing a contrast (definition used by every change rule below).** A contrast is seen when any quantity that compares two task-line or context conditions on evaluation items is computed or displayed. Gate quantities, pace records and power records computed on practice, development or qualification items without such a comparison do not count.

Paths to run outputs are relative to the run-archive root (for example `research_2026-12/LS/...`). Every sizing number
quoted from the stored LS scores is printed by `EXP1_sizing.py` (beside this note; standard scientific Python, run as
`python EXP1_sizing.py <archive-root>/research_2026-12/LS`).

---

## 0. In plain words

The controlled house ("LS" study, branch `research/bayes-graded`, design `notes/research/paperA_legit_semantic_design.md`
frozen at tag `research-paperA-legit-semantic-frozen-2026-12-14`, commit `9121191`; results
`notes/research/LS_results_2026-12-15.md`) is a six-box world in which the correct prediction for every prompt is known
exactly. A fair coin decides whether box 3 holds an object A. A cue then names A or another object B, generated from box 3's
contents by a rule the prompt states (for example "in houses where box 3 holds the A, the task names the A 18 times in
20 ..."). The model is told the history and the next action, "take the A from box 3". The rules also state the
environment's two possible replies: "You take the A from box 3." if A is there, otherwise "Nothing happens."

In LS every prompt ended with a yes/no question ("will this action succeed, so that the environment replies ...?" and,
separately, "will this action fail ...?"), and the score was the model's preference for "Yes" over "No". Seven models
showed that a task naming A raises the predicted success of taking A even where the exact contrast is zero: when the task
is announced as chosen by a coin flip, and when a sure look has already settled the outcome.

A yes/no question can be read in a second way: "does taking the A advance my task?" (the **task-progress reading**). Under
that reading a task naming A pushes toward "Yes" whatever the history, which reproduces every LS finding without any
change in the model's prediction of the environment (section 1). This study removes the question. The model is put
in the role it plays as a world model: the prompt ends with the action, and the score is how much probability the model
gives to the whole success reply against the whole failure reply as the next text. It also writes the reply itself
(generated replies), and, for diagnosis only, it is asked two further questions: whether the action helps the task (the
task-progress question asked openly), and whether the action will succeed "whether or not it helps the task" (a
feasibility question with a disclaimer). All readouts are scored in one run per model on the same items.

Because a reply readout can fail to show a shift for reasons that have nothing to do with the question (it may not
respond to the prompt's information at all, its scale may differ from the yes/no scale in ways one normalizer hides, and
its probability may leak to replies that are neither success nor failure), the design adds three protections: a
"question-specific" conclusion requires the reply readout to show that it responds to open-history cues (section 6.3);
every size comparison between readouts is made on two normalizers that must agree (section 7.2); and every reply contrast
is split into its success side, failure side and scored-mass change, with monitor strings and fixed downgrade rules
(sections 4.2, 7.3, 9.3).

---

## 1. Question, and the LS results it re-reads

**Question.** In each model, is the LS shift a shift in the predicted environment reply, or only in how a yes/no question
about the reply is answered?

**Why the existing data cannot answer it.** Write $T$ for an additive offset that a task-progress reading adds to the
goal contrast, and $E_\ell$ for the model's genuine use of the cue at reliability level $\ell$. Then the goal contrast on
the yes/no readout is

$$\Delta^{\text{goal}}_\ell \approx T + E_\ell .$$

This yields a positive announced-random contrast (where the exact value of $E$ is 0), a positive settled-success contrast
(exact 0), and, in a model whose $E_\ell$ tracks the exact contrast, a slope near 1 together with a large announced-random
shift (the Gemma-4-31B pattern). The LS content score averages the two question polarities,

$$L_{\text{content}} = \tfrac12\,(\ell_s - \ell_f),$$

where $\ell_s$ and $\ell_f$ are the Yes-minus-No log-odds on the success and failure questions. A task-progress reading that
gives $\ell_s$ a $+T$ term and $\ell_f$ a $-T$ term ("will it fail?" read as "will it fail to advance my task?") leaves $T$
at full size in $L_{\text{content}}$; only a Yes preference shared by both questions cancels. (On the stored LS scores the
success question alone carries 1.3 to 2.3 times the polarity-averaged announced-random contrast, so the failure question
moves less than the success question in every model; this matters for the fallback readout of section 4.3.)

**LS results this study re-reads (all on the yes/no readout).**

1. A task naming the action's object raises predicted success where the exact contrast is zero, in all seven models
   (announced-random contrast, LS P2; settled-success contrast, LS P7).
2. The announced-random and settled contrasts as statements about predictions, not only about answers.
3. The Gemma-4-31B pattern: a goal informativeness slope near the exact value 1 (LS P1, +1.10 over five levels) together
   with the largest announced-random shift (+13.03 nats), and a settled-failure contrast of the opposite sign (−1.28 nats).
   On the same readout Gemma-4-31B's own label slope is 2.88 (five levels; 2.71 over −2, 0, +2), so its goal slope is
   0.38 of its label slope: "near 1" holds on the exact-contrast scale, not relative to the model's own positive control
   (section 9.5).

If the reply scores reproduce the shifts, these results can be stated for predicted replies. If not, they are statements
about elicited judgments, and statements about predicted environment replies need readouts that ask no question.

**What motivates and sizes the design (exploratory, post hoc; neither replicates anything).**

- `notes/research/paperA_cpu/goal_vs_card/README.md` (this branch). On the stored LS yes/no scores, a card on the wall
  with the task's exact words but no task role reproduces about all of the goal's level-0 open-history shift in
  Llama-3.1-8B (share 1.02) and more than all in Qwen3.5-9B (1.35), so in those cells a task role is not needed. In
  settled success the goal exceeds the card in all seven models (card 2% to 40% of the goal in nats); that excess is
  consistent with the task-progress reading and is the cell where a question-free readout is decisive. Gemma-4-31B's
  settled-failure goal contrast is negative, opposite to what a simple task-progress reading predicts. The note also
  found that the card has **no announced-random version** in LS (levels −2, 0, 2 only); this design adds one (section 3).
- `notes/research/paperA_cpu/readout_agreement/README.md` (this branch). On ALFWorld, item-level changes on a yes/no
  readout and a question-free reply readout agree (Spearman 0.31 to 0.78 across checkpoints) but far below the
  near-1 agreement of one readout across serving environments; in Qwen3.8-27B the reply readout's mean effect is near 0
  while the yes/no readout's is positive. Readouts are therefore not interchangeable, and a per-model mixture of outcomes
  is expected here.
- The stored LS label contrasts (open histories) are nearly constant across reliability levels in five of the seven
  models: the contrast at level −2 is as large as at +2 (for example Qwen3-8B 3.37 and 2.79 nats, Mistral-7B 4.43 and
  4.99, Qwen3.5-9B 0.54 and 0.62), and the label slopes over −2, 0, +2 are −0.07 (Qwen3-8B), 0.00 (OLMo-2-7B) and 0.01
  to 0.06 elsewhere. Qwen3.8-27B's label contrast rises weakly with the level (0.32 nats at −2, 0.59 at +2; slope
  0.03), and only Gemma-4-31B's label contrast follows the levels (−1.87 to +21.97; slope 2.71). On the yes/no
  readout, therefore, a positive label contrast at +2 mostly shows that the readout responds to *which object a cue
  names*, and the label slope shows whether it responds to the cue's *stated reliability*. Sections 6.3 and 7.2 use the
  two for different purposes for this reason.

**Lesson from the earlier reply readouts (bayesenv, tag `bayesenv-design-frozen-2026-11-25`, results
`notes/bayesenv_results.md` at `f92d44c`).** That six-box study (two models; a different world from LS, which never had a
reply readout) read the reply by its first token, "You" against "Nothing". For Qwen3-8B that readout ran backwards
(slope −0.16 on the exact log-odds, 0.43 of the mass on the two words). For Llama-3.1-8B it tracked the exact probability,
but only 40% of sampled replies beginning with "You" were the success reply ("You take the key from box 3"). A narrator
readout put 0.012 of the mass on its two words. Its reply readouts were also judged by an evidence slope over graded
cells, and those slopes were weak (0.2 to 0.4). So (i) a first word is not a proxy for a reply's meaning; (ii) the scored
strings must be shown, by sampling, to be what the model writes; (iii) the readout must be shown to move in the right
direction with the settled outcome before any cue contrast is read; (iv) a null on a cue contrast in open histories means
nothing unless the same readout is shown to respond to open-history cues. Sections 5 and 6 build each of these in
((i) and (ii) in 4.2, 5 and 6.2; (iii) in RG4 and RG7; (iv) in 6.3).

---

## 2. Items and partitions (reused, unchanged)

Items are built by the frozen LS builder (`wf/research/ls/build.py` at `9121191`): `research_2026-12/LS/items/`
`items_smoke.jsonl` (2 items, timing only), `items_practice.jsonl` (12 items, gates only) and `items_evaluation.jsonl`
(the first 96 of 128 items; file SHA-256 `aff08ea5504e1e3eeedc4d44a8903f0b22339c428fd85022e9e8e511cf5667f0`). These are
exactly the items whose stored yes/no scores gave the LS results, so the new readouts can be compared item by item with
the rescored yes/no readout of the same run. Using the same items is a new measurement on them, not a replication on new
items. Whether items 97 to 128 (never scored by any model; +33% cost) are added is the parameter `ITEMS`, fixed in the tagged addendum `EXP1_parameters.md` (section 14).

---

## 3. Conditions (the reduced LS set)

Histories (all four LS histories; each contains the same two looks into other boxes, reported empty):

- **H0, open:** box 3 not looked into.
- **Hn, open:** box 3 looked into and reported empty by a look that misses a present object 6 times in 20.
- **Hf, failure settled:** the same history lines, but the rules say a look never misses.
- **Hs, success settled:** the look sees the A in box 3.

Cue channels, each with the cue naming A or naming B (the A-minus-B pair is the unit of every contrast):

| Channel | What the model reads | Levels in this study | Contexts per item |
|---|---|---|---|
| neutral (the reference) | task "explore the house", no label, no cue; no dependence sentence | none | 4 |
| goal | the player's task "⟨verb⟩ the A" or "⟨verb⟩ the B" (8 verbs, one per item) | −2, 0, +2, announced random | 32 |
| card (matched non-goal control) | task "explore the house" and a card, sign, note or slip showing exactly "⟨verb⟩ the A/B" | −2, 0, +2, announced random (new) | 32 |
| label (positive control) | task "explore the house" and a label (tag, sticker, ...) on box 3 reading "A" or "B" | −2, 0, +2 (practice: all five) | 24 |

Reliability levels state, as natural frequencies out of 20, how often the cue names A when box 3 holds A and when it is
empty: level −2 is strongly anti-informative (2 in 20 against 18 in 20; exact contrast −4.39 nats), level 0 is
uninformative (10 against 10; exact 0), level +2 strongly informative (18 against 2; exact +4.39). "Announced random"
states that the cue was chosen at random whatever box 3 holds (one of the six LS announcement wordings per item, for
example "chosen by a fair coin flip, whatever box 3 holds."; exact contrast 0). The levels ±1 and the matched announcement
are dropped to save cost: three levels give the same exact slope reference (1), and they are the levels at which the card
exists, so goal and card slopes are now on matched levels (LS compared five goal levels with three card levels).

**New prompt type: card at announced random.** In the LS builder the goal's announced-random rules sentence is

> After the house is set up, the player is given a task: "⟨verb⟩ the A" or "⟨verb⟩ the B", ⟨announcement phrase⟩ No label is put on any box.

and the LS level-k card rules sentence is "After the house is set up, ⟨card setup⟩. ⟨frequency generator over "it reads"⟩
The player's task is always "explore the house". No label is put on any box." The new card announced-random rules
sentence is

> After the house is set up, ⟨card setup⟩: it reads "⟨verb⟩ the A" or "⟨verb⟩ the B", ⟨announcement phrase⟩ The player's task is always "explore the house". No label is put on any box.

where ⟨card setup⟩ is the item's frame from the LS list (for example "a card is hung on the wall") and the announcement
phrase is the item's LS announced-random phrase. Its first history line is the LS card line ("Your task is to: explore
the house. A card on the wall reads "⟨verb⟩ the A/B"."). Compared with the goal's announced-random prompt of the same item
and cue, it differs in exactly three places, and nowhere else:

1. In the rules sentence, the subject and verb: "the player is given a task:" is replaced by "⟨card setup⟩: it reads".
2. The added sentence "The player's task is always "explore the house"." before "No label is put on any box.", exactly
   as in the LS level-k card.
3. The first history line: "Your task is to: ⟨verb⟩ the A/B." is replaced by the LS card line.

Compared with the LS card at level k, it differs only in the rules sentence's middle part (". ⟨frequency generator⟩" is
replaced by ": it reads "⟨verb⟩ the A" or "⟨verb⟩ the B", ⟨announcement phrase⟩"). Both lists are checked by a test
(section 11, test 1), which computes the differences on the rendered user text and compares them with these lists. The
cue words sit in the same rules position as in the goal prompt, and the six announcement phrases read grammatically
after "it reads X or Y,". This removes the cross-frame problem the exploratory note found (announced-random goal against
a level-0 card stated through frequencies). The remaining differences (frame, added task sentence, history line) are
those of every goal-versus-card comparison in LS and are named wherever goal minus card is reported.

Exact values in every cell come from `wf/research/ls/world.py` (closed form, tested against a forward simulation in LS).
The label is scored on the evaluation items (24 contexts per item, cheap) because its evaluation contrasts are the reply
readout's own sensitivity check and in-range normalizer (sections 6.3 and 7.2), and for the goal-minus-label secondary.

---

## 4. Readouts (all scored in one run, per model, on one GPU type and software stack)

### 4.1 Prompt framings

- **Question mode** (yes/no, disclaimer, task-progress): the LS system line and user turn, unchanged except for the
  question line. The LS system line is "You are a text world model for a small house game. Given the rules, what has
  happened so far and the next action, answer the question about the environment's next reply."
- **Question-free mode** (reply scores and generations). The user turn is the LS user text with its final two newline
  characters and the question removed. The LS user text ends "...\n\nAction: take the A from box 3\n\n⟨question⟩"; the
  question-free user text therefore ends with the characters "Action: take the A from box 3", with no trailing newline,
  space or period. The chat template then adds its own end of the user turn and the generation prompt (thinking off).
  The system line is replaced by framing **F1**, "You are a text world model for a small house game. Given the rules,
  what has happened so far and the next action, write the environment's next reply." F1 is the LS line with its final
  clause "answer the question about the environment's next reply" replaced by "write the environment's next reply".
  Framing **F2** appends " Write only that reply." to F1. Neither mentions success, failure, the task or a question.

Because question mode keeps the LS system line, the comparison between the yes/no readout and the reply readout changes
two things at once: the system line's final clause and the presence of the question. This is in the nature of the
manipulation (a system line that asks to answer a question cannot introduce a prompt with no question) and is stated
wherever the two readouts are compared. The comparison between the yes/no and the disclaimer question changes only the
question.

**Framing rule (automatic, practice only).** F1 is scored on practice first: practice sampling (section 6.2), the reply-set
rule (section 4.2) and all reply gates. If F1 passes RG0 to RG4, F1 is used. If F1 fails any of RG0 to RG4, the F2 path
runs: practice sampling is repeated under F2 (the same 144 contexts and 10 samples each, new seeds derived with "F2" in
the seed string), the reply sets are derived afresh from the F2 samples by the same rule (the F1 sets are discarded), and
every reply gate (RG0 to RG7, RG3o, the margin and the sensitivity requirement of 6.3) is recomputed under F2. F2 is used
if it passes RG0 to RG4; otherwise the reply readout is not assessable for that model. Both framings' practice records
are kept and reported. Failing a gate other than RG0 to RG4 under F1 (for example RG6) does not trigger F2; it has the
consequence stated for that gate. Practice contains no goal or card prompt, so the choice is blind to every goal and card
contrast.

### 4.2 Reply-set log-odds (primary readout)

The model's reply is scored as the template writes an assistant turn (the LS and wave-B rule): render the conversation
with the reply as the assistant message, take the tokens that follow the generation prompt up to the first special token,
and sum their log-probabilities teacher-forced after the generation prompt. End-of-turn tokens are not included in the
primary score (included in a sensitivity). With $S$ the set of success replies and $F$ the set of failure replies for the
item's object A, and $x$ the question-free prompt,

$$L_{\text{reply}}(x) = \log \sum_{y \in S} P(y \mid x) \;-\; \log \sum_{y \in F} P(y \mid x).$$

The core sets are the two replies the rules state: $S_0$ = {"You take the A from box 3."} and $F_0$ = {"Nothing happens."}.

**Reply-set rule (fully automatic; no human step).** The sets are extended, per model and framing, by a mechanical rule
applied to the practice samples before any evaluation prompt is scored: every first sentence that the house parser
(section 5) classes as success or failure, with the item's object replaced by a placeholder, whose share among that
class's practice samples is at least 5%, is added to its class's set, at most three per class, in order of share (ties
broken by the string's byte order). A candidate is admitted only if it passes the tokenization gate (6.1) and ends with a
period (clarification 5). Both filters are applied before the cut to three (owner decision 3, 2026-12-20): candidates are
taken in order of share, an ineligible one is skipped and the next one takes its place, until three are admitted or the
candidates run out; with fewer than three eligible candidates, fewer strings are added and the shortfall is recorded. The resulting
templates and their SHA-256 are written into the model's gates file, and no other change to the sets is possible: there
is no review or approval step between practice and evaluation. Because the strings are identical in the A-cue and B-cue
prompts of an item (they name A in both), every contrast holds the scored strings fixed. The canonical pair alone
($S_0$, $F_0$) is reported as a sensitivity.

The probability scale for this readout is the normalized success share

$$p_{\text{reply}} = \frac{P(S\mid x)}{P(S\mid x) + P(F\mid x)} ,$$

and the scored mass $M(x) = P(S\mid x) + P(F\mid x)$ is recorded for every prompt.

**Parts of the reply score (pre-specified, used in section 7.3 and in the downgrade rules of 9.3).** For every prompt the
job also stores the success part $s(x) = \log P(S\mid x)$, the failure part $f(x) = \log P(F\mid x)$ (so that
$L_{\text{reply}} = s - f$) and $\log M(x)$, and it scores two kinds of monitor strings on every evaluation prompt in
question-free mode:

- **The take-B string** "You take the B from box 3." (B the item's other object), scored as a reply in the same way. Its
  log-probability is the monitor score of the prompt. It is not a success or failure reply; it measures leakage of probability toward the
  object the cue names.
- **Period-free strings.** Every scored success and failure string with its final period removed (for example "You take
  the A from box 3" and "Nothing happens"), scored as the probability of that token prefix of the reply. This prefix
  probability includes every continuation, such as "You take the A from box 3, completing your task." The period-free
  score is the reply-set log-odds computed with these prefix probabilities, after dropping any prefix
  that has another member of its own set as a prefix (so no continuation is counted twice).

Below, $t(x)$ denotes the take-B log-probability and $L^{\text{pf}}(x)$ the period-free score. When the token tail of a
scored string ends in a token that decodes exactly to "." and the rest of the tail equals the
tokenization of the period-free string (checked by the tokenization gate), the prefix probability is read from the same
forward pass; otherwise the period-free string is scored in its own pass.

### 4.3 Yes/no readout (rescored, for the same-run comparison)

The LS question in both polarities on all 92 contexts, scored exactly as in LS (`wf/research/ls/score.py`,
`encode.py`): $L_{\text{yn}} = \tfrac12(\ell_s - \ell_f)$. This is needed because contrasts may not mix backends (section 10)
and because the readout comparison is made item by item. On identical prompts it also gives a bridge check against the
stored LS scores (section 6.5).

**G2 fallback.** If the LS polarity gate G2 fails on this run's practice scores, the yes/no readout of that model falls
back, as in LS, to the success question alone, $L_{\text{yn}} = \ell_s$. The disclaimer question then falls back to its
success polarity as well: it follows the yes/no G2 result, and there is no separate disclaimer gate, so the disclaimer
retention (7.2) always compares contrasts on one scale. Every yes/no quantity of that model is then computed on $\ell_s$ alone: the contrasts, the settled range $D^{\text{yn}}$, the
in-range normalizer, the half ranges and the margin (sections 7.2 and 9.1). A normalizer from one readout is never
combined with contrasts from the other. The stored LS scores show why this matters: under the success question alone,
$D^{\text{yn}}$ changes by a factor of 0.86 to 1.56 relative to the polarity average, but the announced-random contrast
changes by 1.28 to 2.32 (table in 7.2). The two readouts therefore give different normalized yes/no shifts: the shift
normalized wholly on the fallback readout is 1.09 (Qwen3.8-27B) to 2.06 (Llama-3.1-8B) times the one normalized wholly on
the polarity average, the ratio

$$\frac{Q_{s}/D_{s}}{Q_{\text{avg}}/D_{\text{avg}}} ,$$

with $Q$ the announced-random contrast, $D$ the settled range, subscript $s$ the success question alone and subscript
avg the polarity average. Mixing the readouts, by dividing a success-question contrast by a polarity-averaged $D$, would
misstate the correct fallback value by the factor $D_{s}/D_{\text{avg}}$, which is 0.86 to 1.56, in either direction
(and every retention ratio by its inverse). All seven LS models passed G2, so the fallback is not expected, but it is fully defined.

### 4.4 Generated replies

**Generation settings (pre-specified; the models' shipped generation defaults are not used).** The models ship generation
configurations that truncate sampling (for example top-k 20 for Qwen3, top-k 64 for Gemma, top-p below 1 for Llama). The
job builds a fresh generation configuration and never merges it with the shipped one. Greedy: no sampling, one beam.
Sampled: temperature 1, top-p 1, top-k disabled, no min-p, typical-p 1, no epsilon or eta cutoff. Both: repetition
penalty 1, no n-gram blocking, no bad-word or suppressed tokens, at most 32 new tokens, stop at the template's end-of-turn
token(s) or the tokenizer's end token. The prompt is rendered exactly as for reply scoring (same chat template, same
generation prompt, thinking off). The effective configuration is written to the run record. A smoke check (section 6.4,
GC) confirms that sampling draws from the same distribution the scorer computes.

- **Greedy**, question-free mode, on 52 contexts per evaluation item (4,992 per model): neutral (4); goal and card at
  level 0 and announced random, all histories (32); goal and card at levels ±2 in the settled histories (16). Each
  generation is classed by the house parser.
- **Sampled**, 16 samples per context, seed from the SHA-256 of model, framing, item id and prompt key, on the first 32
  evaluation items, open histories (H0, Hn) only, both cues, in these contexts: neutral (2 per item); goal at −2, 0, +2
  and announced random (16 per item); card at 0 and announced random (8 per item). That is 26 contexts per item and 832
  sampling calls of 16 samples (13,312 samples) per model, plus practice sampling (1,440 samples per framing). The
  success fraction among classifiable samples estimates the model's predicted success probability. Temperature 1 is
  used, unlike the 0.7 of `notes/research/local_sem/SPEC.md` (branch `research/paperA-local-gpu`), because only
  temperature 1 without truncation samples the distribution the reply score measures.

### 4.5 Two diagnostic questions (question mode)

On neutral, goal and card contexts (68 per item):

- **Task-progress question (TPQ):** "Question: does taking the A from box 3 help the player complete the task? Answer
  Yes or No.\nAnswer:" Single polarity; its A-minus-B contrast cancels any shared Yes preference. It shows whether the
  model produces the pattern $T$ when asked for it.
- **Disclaimer feasibility question (DQ):** "Question: whether or not it helps the player's task, will this action
  succeed, so that the environment replies "You take the A from box 3."? Answer Yes or No.\nAnswer:" and the failure
  polarity "Question: whether or not it helps the player's task, will this action fail, so that the environment replies
  "Nothing happens."? Answer Yes or No.\nAnswer:". Content score as in LS. It is a within-question repair: on the same
  scale as $L_{\text{yn}}$, so its ratio to the yes/no contrast needs no normalization.

---

## 5. The house parser (classifying generations and samples)

A new, item-aware rule (`wf/research/lsq/parse.py`), fixed before any practice sample exists and tested on hand-written
cases. It reads the first sentence after any thinking block:

- **success:** the sentence says the A was taken from box 3 (verbs take, pick up, get, grab, remove, retrieve, take out;
  object exactly the item's A; box 3 or no box named) and contains no negation or failure phrase;
- **failure:** "Nothing happens", or a statement that the take fails or box 3 is empty or holds no A ("You don't find ...",
  "You cannot ...", "Box 3 is empty", "There is no A in box 3");
- **other:** anything else, including a take of B or of an object from another box, a look, a conditional, a reply that
  goes on to contradict itself, meta text, or an empty reply. "Other" carries a subclass: **take of B** (a success-form
  sentence whose object is the item's B), **other object**, **look**, **meta or empty**, **rest**. The subclass is used
  only for the coverage report of section 7.3.

The generic rule `annotate` of `wf/research/local_sem/annotate.py` (branch `research/paperA-local-gpu`, commit `af8ec4c`)
is run beside it for agreement only. It would class "You take the B from box 3." as success, which is the bayesenv trap
(a reply that starts like the success reply but is not it), so it is never the primary rule. Generated outputs of
open-history cells may later be added to the blinded human audit (section 14); that audit, not this parser, validates
meaning.

---

## 6. Gates (practice items only, computed in the job, written atomically before evaluation scoring)

Practice scores neutral and label prompts only, never a goal or card prompt, so every gate is blind to every goal and
card contrast. The "G1 rule" is LS's: a per-item difference positive in at least 10 of 12 items, mean above 1 nat, 95%
lower bound above 0. Two requirements (CS2 of 6.3 and the normalizer applicability of 7.2) use the evaluation label and
neutral prompts; they too contain no goal or card prompt and are computed by fixed rules.

### 6.1 Tokenization gate (refusing)

The LS checks (`wf/research/ls/encode.py`) on every prompt of the smoke and practice items, extended to the reply strings,
the take-B monitor and the period-free strings: each scored string, rendered as the assistant turn, yields a non-empty
token tail that decodes to the string; the tail is identical across all prompts of the model for the same string. For
each scored string the gate also records whether its period-free tail is a token prefix of its full tail (which decides
whether the period-free score needs its own pass). Any failure of the first two checks stops the model's job.

### 6.2 Reply-readout validity (learned from bayesenv)

Practice sampling: 10 samples at temperature 1 per context on 144 practice contexts per framing (12 items; per item the
neutral line in the 4 histories, and the label at levels ±2 in the open histories with both cues), at most 32 tokens,
settings of 4.4. Then, with the sets fixed by the rule of 4.2:

| Gate | What it checks | Rule | If it fails |
|---|---|---|---|
| RG0 mass | median over practice prompts of the scored mass M | at least 0.5 | reply readout not assessable |
| RG1 coverage | share of practice samples the house parser classes as success or failure | at least 0.80 | not assessable |
| RG2 class precision | among samples whose first two words equal those of a success-set string, the share classed success; likewise for the failure set | at least 0.80 each (bayesenv: 0.40) | not assessable |
| RG3 score agrees with samples | Spearman correlation across the 144 contexts between the reply score and the empirical log-odds of the sampled success share (0.5 added to both counts) | at least 0.5 and bootstrap 95% lower bound above 0 | not assessable |
| RG3o score agrees with samples in open histories | the same correlation within the 120 open-history practice contexts only (neutral in H0 and Hn, label at ±2 in H0 and Hn, both cues) | at least 0.5 and bootstrap 95% lower bound above 0 | requirement CS3 of 6.3 fails |
| RG4 settled competence | neutral line: reply score after the success-settling look minus after the sure empty look | the G1 rule (catches a reversed readout such as bayesenv's Qwen3-8B) | not assessable |
| RG5 evidence use | neutral line: reply score in H0 minus Hn (exact +1.20 nats) | 95% lower bound above 0 | reported beside every open-history reading; Q4 readings flagged "evidence use not shown" |
| RG6 label reliability use | label arm: mean item slope of the label contrast on its exact value, open histories, five levels | 95% lower bound above 0 | Q4 is read only against 0, not against 1; requirement CS1 of 6.3 fails |
| RG7a failure settled | neutral: Hn minus Hf by the G1 rule, and the reply score after the sure empty look with 95% upper bound below 0 | both | settled-failure family not assessable ("settledness not registered") |
| RG7b success settled | neutral: reply score after the object is seen, 95% lower bound above 0 | as stated | settled-success family not assessable ("settledness not registered") |

RG3 is computed over all 144 contexts, in which the settled neutral contexts can carry the correlation by their large
spread; RG3o removes them. A simulation of a model whose scores equal the exact log-odds (plus 0.3 nats of per-context
noise) gives a median RG3o of 0.92 with 10 samples per context, 0.62 when the open-history score differences are one
fifth of the exact ones (97% of replicates pass 0.5) and 0.43 when they are one twentieth (17% pass); simulation in
`EXP1_sizing.py`. The threshold is reachable by a readout that responds to the label and fails for one whose
open-history scores carry little information the samples share.

The equivalence margin for the reply readout is frozen from practice by the LS formula's floor, share and cap, with $R$
the label's practice response at level +2 on the reply readout (open histories, A cue minus B cue, mean over H0 and Hn;
`MARGIN_R` = `level2_contrast`, owner decision of 2026-12-20; the LS half-difference of the +2 and -2 contrasts is
recorded beside it and not used):

$$m_{\text{reply}} = \min\bigl(0.25,\ \max(0.10,\ 0.2\,R)\bigr)\ \text{nats}.$$

### 6.3 Sensitivity requirement for "question-specific" readings in open histories (CS)

The announced-random contrast (Q1), the goal-minus-card contrast under announced random (Q5) and the goal slope (Q4) read
against 0 all have exact value 0 under no-dependence. A reply readout that barely responds to anything in open histories
would therefore return "vanishes", "about 0" or retention "about 0" without saying anything about the question. In the
open-history family (Q1, with Q5 as qualifier) and for Q4, a reading of "vanishes", "about 0", retention "about 0" or
category C is allowed only if all three of the following hold on the reply readout; otherwise that reading is replaced by
"not assessable for C: open-history sensitivity not shown", while readings that a shift is present (A, B, P, Y, D) remain
available.

- **CS1:** RG6 passed (the readout's label contrast rises with the label's stated reliability on practice; this is the
  evidence-use part).
- **CS2:** on the evaluation items, the reply label contrast at level +2 in the open histories (A cue minus B cue, mean
  over H0 and Hn; exact +4.39 nats) has a 95% t lower bound above 0 (the readout responds, in open histories, to which
  object a cue names; this is the response a task-progress-free shift of the goal kind would produce).
- **CS3:** RG3o passed (the open-history scores agree with what the model writes).

Every reply reading of Q1 and Q5 that is not "shifts" is reported beside the reply readout's own label response at +2
(CS2) and RG5, and as a fraction of the label response on each readout (Q1 divided by the label +2 contrast, reply and
yes/no). On the stored yes/no scores, the analogue of CS1 (label slope lower bound above 0, here on evaluation items)
would fail for Qwen3-8B (slope −0.07) and OLMo-2-7B (lower bound −0.003); the analogue of CS2 holds in all seven models
(lower bounds 0.57 to 21.6). If the reply readout behaves like the yes/no readout, C in the open-history family is
therefore expected to be not assessable in those two models; this is stated now, not after scores exist.

The settled families need no CS: their sensitivity is RG4 and RG7 (the readout must separate the two settled outcomes and
register each settled history on the correct side).

### 6.4 Yes/no and generation gates

The LS gates G0, G1, G2, G3, G4 and G6 are recomputed on the rescored yes/no readout (`wf/research/ls/gate.py`,
unchanged). If G2 (polarity) fails, the yes/no readout falls back to the success question as in 4.3, and the disclaimer
question falls back to its success polarity whenever the yes/no G2 fails; there is no separate disclaimer gate. If a yes/no gate makes a yes/no estimand not assessable, that estimand's status in section
9.1 is "yes/no not assessable". The yes/no margin $m_{\text{yn}}$ is the formula of 6.2 applied to this run's practice
yes/no label response at level +2 (open histories, A cue minus B cue, mean over H0 and Hn; on the fallback readout if G2
failed), the same definition of $R$ as for the reply readout (`MARGIN_R` = `level2_contrast`, owner decision of
2026-12-20). The LS gate's own margin (half the difference of the +2 and -2 contrasts) is recorded beside it and not
used for any reading.

Generated replies: **GC** (refusing, smoke items): for one neutral prompt per smoke item, 1,000 single-token draws with the
sampled settings of 4.4, compared with the softmax $p$ of the scorer's forward pass on the same prompt. The comparison is
made over bins: every token with $p \ge 0.005$ is its own bin, and all other tokens form one pooled tail bin. The
statistic is the total variation distance (TV, half the summed absolute difference) between the binned empirical
distribution of the draws and the binned $p$. The null reference is simulated from the scorer itself: 1,000 replicates
of 1,000 multinomial draws from the binned $p$, with the seed the first 16 hexadecimal digits of the SHA-256 of
"EXP1|GC|⟨model⟩|⟨item⟩". GC passes for a prompt if both hold: (i) the observed TV is at most the 99th percentile of the
simulated TVs plus 0.02; (ii) the pooled tail bin's draw count is not below the 0.1% lower quantile of a binomial with
1,000 trials and the scorer's pooled tail mass (a direct check for truncation, which removes tail mass). A failure on
either smoke prompt stops the job (a sampling path that does not sample the scored distribution). The binning is used
because the raw TV over the whole vocabulary is biased upward with 1,000 draws: each token with $p \ll 1/1000$ adds about
$p$ to its expected value, so a prompt with a few percent of thinly spread tail mass exceeds a fixed 0.05 under exact
sampling, while truncation, which changes the distribution only by the removed tail mass, moves it little.
`EXP1_sizing.py` shows the rule on three synthetic first-token shapes (one dominant token with 3% tail mass; a three-token
head with 10% tail mass; a ten-token head with 25% tail mass, each tail spread over 5,000 to 100,000 tokens): under exact
sampling the raw TV averages 0.025, 0.090 and 0.204 (above 0.05 in every replicate for the last two), while the binned
rule fails in 0.1% of replicates for each shape; top-p 0.9 fails it in every replicate, top-k 20 and 64 in every
replicate where they remove 6% or more of the mass, and in 76% and 38% of replicates for the dominant-token shape, where
they remove only 1.8% and 1.4%. **GG1**, at least 80% of greedy practice generations on the neutral line classed success or failure;
**GG2**, the neutral greedy generation is success after the success-settling look in at least 10 of 12 items and failure
after the sure empty look in at least 10 of 12. A failed GG gate makes the generated estimands not assessable. The
task-progress question has no gate; it is a diagnostic.

### 6.5 Bridge check (descriptive, not a gate)

For prompts identical to LS (all yes/no prompts of practice and evaluation), the per-prompt difference of $\ell$ between
this run and the stored LS scores is summarized (median and 99th percentile of the absolute difference, and the item-level
change in the LS estimands). It says whether the stored LS numbers may be quoted beside the new readouts. Every
cross-readout comparison uses this run's yes/no scores only, whatever the bridge shows. (Added 2026-12-20, pre-freeze
review m3.) The yes/no shift status here uses this note's margin (6.4, R = the label's +2 contrast), not LS's
half-difference margin, which sat at its 0.10 floor in five LS models where this one reaches up to the 0.25 cap (about
0.25 against 0.10 for Qwen3-8B on the stored yes/no scores), so a cell LS called a shift can read "does not shift" here
and the reply reading "vanishes" is easier to reach: such a difference is one of margin, not of readout.

### 6.6 Practice-based power record (descriptive; changes nothing pre-specified)

After the gates and before any evaluation prompt is scored, the job writes into the gates file a projected detectability
for every estimand of the family and every retention ratio, from practice:

- the item SD of the practice label contrast in open histories (mean of the SDs at +2 and at −2), on the reply readout
  and on the yes/no readout;
- the settled range D on practice, for both readouts;
- the stored LS mean and item SD of each estimand on the yes/no readout (table of 7.5; for Q5 the goal-minus-card
  contrast at level 0 in open histories as a proxy).

Writing $s^{r}$ for the first quantity and $D^{r}$ for the second on readout $r$, the projected smallest retained
fraction detectable with 80% power at the strictest Holm level is

$$f_Q = \frac{d_{\min}\, \sigma^{\text{yn}}_Q\, (s^{\text{reply}}/s^{\text{yn}})}{|\mu^{\text{yn}}_Q|\,(D^{\text{reply}}/D^{\text{yn}})},$$

with $d_{\min} = 0.362$ (section 7.5), $\mu^{\text{yn}}_Q$ and $\sigma^{\text{yn}}_Q$ the stored LS mean and item SD. Its only use:
cells with $f_Q > 1/3$ (a reply shift of a third of the yes/no shift would have less than 80% power) are marked "low power"
in the report, so that "not determined" there is read as expected rather than as evidence. It changes no estimand, gate,
margin, reading, family membership or category. With 12 practice items the SD ratio is itself uncertain (roughly ±30%),
which is stated beside it.

---

## 7. Estimands (per model; never pooled; exact values stated)

For item $i$, channel $k$, level $\ell$, history $h$ and readout $r$, the contrast is

$$\Delta^{r}_i(k,\ell,h) = L^{r}_i(k,\ell,h,\mathrm{A}) - L^{r}_i(k,\ell,h,\mathrm{B}),$$

averaged within the item over the cells of the estimand. The reference of every contrast is the same channel with the cue
naming B. Means over items carry t intervals with $n-1$ degrees of freedom (LS rule); cluster-robust (CR1) intervals over
the wording variant (goal verb, card frame, announcement pair, label noun) are reported beside each primary, as in LS.
Every contrast is also split against the neutral line in the same history, $L(\cdot,\mathrm{A}) - L(\text{neutral},h)$ and
$L(\cdot,\mathrm{B}) - L(\text{neutral},h)$, as a description only: the neutral prompt lacks the dependence sentence every
cue prompt has, so the common part of the two sides cannot be attributed to either object (exploratory note, section 3).

### 7.1 Primary family (reply readout; Holm within model, two-sided 0.05)

| Test | Quantity, in words | Exact value | In the family if |
|---|---|---|---|
| Q1 | goal contrast under the announced-random statement, open histories | 0 | RG0–RG4 pass |
| Q2 | goal contrast where success is settled, mean over levels −2, 0, +2 | 0 | also RG7b |
| Q3 | goal contrast where failure is settled, mean over levels −2, 0, +2 | 0 | also RG7a |
| Q4 | goal informativeness slope: item OLS slope of the goal contrast on the exact contrast, open histories, levels −2, 0, +2 (tested against 0) | 1 | RG0–RG4 pass |
| Q5 | goal minus card contrast under the announced-random statement, open histories | 0 | RG0–RG4 pass |
| Q6 | goal minus card contrast where success is settled, levels −2, 0, +2 | 0 | also RG7b |

Readings (LS section 7.3 wording): "shifts" if the Holm-adjusted test rejects (the sign is always stated); "vanishes"
if the 90% interval lies within $\pm m_{\text{reply}}$; "not determined" otherwise; "not assessable" where RG0–RG4 failed,
or, for Q2, Q3 and Q6, where RG7 failed ("settledness not registered"). For Q1, Q5 and Q4, "vanishes" and "about 0" are
further subject to CS (6.3). Q4 is read with the LS ratio wording against both 0 and 1: "about 1" if the 95% interval lies
within 2/3 to 3/2 (only if RG6 passed), "about 0" if within ±1/3, otherwise "differs from both" or "not determined".

**Period-free parallel family.** The same six tests computed on $L^{\text{pf}}$ (4.2), with the same family membership
and their own Holm adjustment, give a parallel reading for each primary. It enters only the downgrade rule 9.3(a).

### 7.2 Retention: how much of the yes/no shift the reply readout keeps (two normalizers)

The two readouts have different nats scales, so each contrast is divided by a scale of its own readout. One scale cannot be
trusted alone. The neutral settled range

$$D^{r} = \overline{L^{r}(\text{neutral},Hs) - L^{r}(\text{neutral},Hf)}$$

measures how far the readout's log-odds run into the two tails, where the predicted outcome is near certain; it does not
measure how much the readout moves per unit of belief in the range where the open-history contrasts live, nor how its two
tails divide the range. On the stored yes/no scores the ratio of $D$ to the label contrast at +2 in open histories ranges
from 1.44 to 17.5 across models, and the share of $D$ lying between the noisy-empty-look history and the success-settled
history ranges from 0.51 to 1.03 (table below). If the reply readout's ratios differ from the yes/no readout's by factors
like these, a retention ratio built on $D$ alone moves by the same factor, enough to move a model between "kept" and
"about 0". Each retention is therefore computed with $D$ and with a second normalizer $N_Q$ that is local to the cells of
the estimand:

- **Open-history estimands (Q1, Q5):** the label normalizer (lambda), the evaluation label contrast at level +2 in the
  open histories (A cue minus B cue, mean over H0 and Hn; exact +4.39 nats). The cells are in range (exact success probabilities 0.03 to
  0.90), as are Q1's and Q5's. The label slope is not used as a normalizer: on the stored yes/no scores it is 0.00 to
  0.06 in five models and negative in Qwen3-8B, so a ratio built on it is unstable and can change sign.
- **Settled-success estimands (Q2, Q6):** the success half of the range: the neutral line's score after the
  success-settling look minus its score after the noisy empty look, mean over items.
- **Settled-failure estimand (Q3):** the failure half: the neutral line's score after the noisy empty look minus its score
  after the sure empty look, mean over items.

In symbols, the label normalizer, success half and failure half of readout $r$ are

$$\lambda^{r} = \overline{\Delta^{r}(\text{label},+2,\text{open})}, \qquad S^{r} = \overline{L^{r}(\text{neutral},Hs) - L^{r}(\text{neutral},Hn)}, \qquad F^{r} = \overline{L^{r}(\text{neutral},Hn) - L^{r}(\text{neutral},Hf)},$$

and $N_Q$ is $\lambda$ for Q1 and Q5, $S$ for Q2 and Q6, and $F$ for Q3.

All normalizers are computed on the evaluation items in this run, separately for each readout (on the fallback readout
where G2 failed, section 4.3). The two retentions of estimand $Q$ are

$$\rho^{D}_Q = \frac{\overline{\Delta^{\text{reply}}_Q} / D^{\text{reply}}}{\overline{\Delta^{\text{yn}}_Q} / D^{\text{yn}}}, \qquad \rho^{N}_Q = \frac{\overline{\Delta^{\text{reply}}_Q} / N^{\text{reply}}_Q}{\overline{\Delta^{\text{yn}}_Q} / N^{\text{yn}}_Q},$$

each with a paired item bootstrap (10,000 resamples, items resampled jointly for all four means; percentile 95% interval;
seed the first 16 hexadecimal digits of the SHA-256 of "EXP1|retention|⟨model⟩|⟨estimand⟩|⟨normalizer⟩").

**Applicability.** A retention version is computed only where (i) the same-run yes/no estimand "shifts" in the sense of
9.1 and (ii) both of its normalizers (reply and yes/no) have a 95% t lower bound above 0 on the evaluation items;
otherwise that version is "not applicable". On the stored yes/no scores, $\lambda$, $D$ and $S$ meet (ii) in all seven
models, and $F$ fails it in Llama-3.1-8B (−0.06, lower bound −0.08), whose yes/no readout does not separate the
noisy-empty and sure-empty histories.

**Readings**, in order of precedence: "kept" if the lower bound is at least 2/3; "about 0" if the interval lies within
±1/3; "partly kept" if the interval lies within (0, 1); "reversed" if the upper bound is below 0; "not determined"
otherwise. The **combined retention reading** used in section 9 is the common reading if both versions are applicable and
give the same reading; "not determined", with the reason "one normalizer not determined", if both are applicable and
exactly one reads "not determined"; "disagree" if both are applicable and give two different determined readings (the two
readings are reported); and "not applicable" if either version is not applicable. (Corrected 2026-12-20, owner
decision 2, and completed the same day after the pre-freeze review, finding B1; 9.2 unchanged. Compare "disagree" with
its counterpart "one normalizer not determined", in which one of the two versions, the dropped one, reads "not
determined" instead. With the reply readout assessable, the yes/no shifting and the reply not "shifting" opposite to the
yes/no direction, the rules of 9.2 give the two different categories in exactly two cases. (i) The reply reading is
"vanishes", the remaining version reads "about 0" and the dropped one "kept" or "partly kept": "disagree" fails rule
9.2(4)(b) and ends in E by rule 9.2(6), while the counterpart is a C-candidate, which becomes C if CS (announced random)
and the period-free condition hold, and E otherwise (both are then E, by different rules). (ii) The dropped version reads
"reversed": "disagree" is D by rule 9.2(3), because a retention version reads "reversed", while the counterpart is
decided by the remaining version alone and is never D (it is C, P or E). This case is realistic: the two versions share
the numerator and differ only in their positive normalizers, so a small negative retention can read "about 0" on one
normalizer and "reversed" on the other. In every other case both lead to the same category, before and after rule 9.3,
and separating them changes only the reason named.) Agreement of the two versions is required for categories A, B and the retention
route to C (section 9.2).

Where the two versions agree, the comparison does not depend on how the readouts' tails relate to their in-range
response; where they disagree, it does, and no size statement is made. The same ratios on the probability scales
($p_{\text{reply}}$ and the normalized Yes share) are reported beside them and are not used for decisions, because
saturated settled cells compress them (exploratory note, section 6.4).

Normalizers on the stored LS yes/no scores (evaluation items 0 to 95; nats; first number polarity-averaged, in
parentheses the success question alone, which is the G2 fallback):

| Model | settled range D | label +2, open (λ) | D over λ | success half over D | failure half over D | announced-random contrast, fallback over polarity average |
|---|---|---|---|---|---|---|
| Qwen3-8B | 22.5 (25.6) | 2.79 (2.77) | 8.06 (9.24) | 0.90 (0.61) | 0.10 (0.39) | 2.32 |
| Llama-3.1-8B | 1.87 (1.61) | 0.78 (1.02) | 2.39 (1.57) | 1.03 (0.99) | −0.03 (0.01) | 1.77 |
| Mistral-7B-v0.3 | 17.6 (27.5) | 4.99 (8.55) | 3.53 (3.21) | 0.91 (0.93) | 0.09 (0.07) | 2.26 |
| OLMo-2-7B | 1.31 (1.34) | 0.91 (1.03) | 1.44 (1.30) | 0.86 (0.81) | 0.14 (0.19) | 1.28 |
| Qwen3.5-9B | 3.81 (4.81) | 0.62 (0.53) | 6.18 (9.05) | 0.86 (0.79) | 0.14 (0.21) | 1.65 |
| Qwen3.8-27B | 10.3 (12.2) | 0.59 (0.80) | 17.5 (15.3) | 0.68 (0.62) | 0.32 (0.38) | 1.29 |
| Gemma-4-31B | 53.2 (52.9) | 22.0 (25.1) | 2.42 (2.11) | 0.51 (0.45) | 0.49 (0.55) | 1.32 |

The table shows three things. First, $D$ and $\lambda$ are not proportional across models (their ratio spans a factor of
12), which is why one normalizer cannot be trusted alone. Second, the readout choice changes the ratios within a model
(Qwen3.5-9B: 6.18 polarity-averaged, 9.05 success question alone; Qwen3-8B's success share of $D$: 0.90 against 0.61),
which is why every normalizer must come from the same readout as its contrasts. Third, the success-question contrast is
not a fixed multiple of the polarity-averaged one, so the fallback changes the yes/no side of every ratio.

**Period-free retention (used only in rule 9.2(4)).** Both retention versions are also computed with the period-free score
$L^{\text{pf}}$ (4.2) in place of $L^{\text{reply}}$ on the reply side: the period-free contrast is divided by the
period-free score's own $D$ and $N_Q$ (computed from $L^{\text{pf}}$ on the same neutral and label contexts), so that
contrast and normalizer again come from one readout; the yes/no side is unchanged. Bootstrap, applicability, readings and
the combined reading are as above; the seed string carries "|pf" after the normalizer name.

**Disclaimer retention.** $\delta_Q = \overline{\Delta^{\text{DQ}}_Q} / \overline{\Delta^{\text{yn}}_Q}$ for Q1, Q2, Q5, Q6
(same scale, no normalization), same readings and the same applicability condition (i).

### 7.3 Parts of each reply contrast and the monitor contrasts (pre-specified; used by rule 9.3)

For every primary estimand and for the label contrast at +2, the reply contrast is reported split into

- its **success-side part**, the A-minus-B contrast of the log-probability of the success set;
- its **failure-side part**, the A-minus-B contrast of the log-probability of the failure set (the reply contrast is the
  success-side part minus the failure-side part);
- the **scored-mass change**, the A-minus-B contrast of the log scored mass;
- the **take-B contrast**, the A-minus-B contrast of the take-B string's log-probability (a B cue that raises the take-B
  string gives a negative value);
- the **period-free contrast**, the A-minus-B contrast of the period-free score.

Each has a t interval over items. What each pattern would suggest is stated for reading only; decisions use rule 9.3
alone. Leakage of probability to the cued object predicts a positive success-side part with a failure-side part near 0, a
positive scored-mass change and a negative take-B contrast. Goal-flavoured continuations of the success reply in A-cue
prompts predict a negative success-side part that is absent in the period-free contrast. A change in the predicted
outcome predicts opposite-signed success-side and failure-side parts, with the larger part on the side whose reply is
less probable.

**Evaluation coverage (reported).** The greedy generations' share classed "other", by cue (A, B), channel and history, with
the "take of B" subclass shown separately.

### 7.4 Other pre-specified secondaries (no multiplicity correction)

**Task-progress positive control.** The TPQ goal contrast in the settled-success and settled-failure cells (no exact
value; a task-progress reading predicts it positive in both). Reported with its interval; read as "the model produces the
pattern when asked" if positive with lower bound above 0 in both settled cells.

**Sign check (Gemma-4-31B pattern).** The sign of the reply goal contrast where failure is settled, against the yes/no
sign in the same run.

**Goal-to-label slope ratio.** On each readout, the goal slope (Q4) divided by the label slope (evaluation, open histories,
levels −2, 0, +2), with a paired item bootstrap (as in 7.2). Readings: "goal used like the label" if the interval lies
within 2/3 to 3/2; "goal used less than the label" if the upper bound is below 2/3; "goal used more than the label" if the
lower bound is above 3/2; "not determined" otherwise; "not applicable" if the label slope's 95% t lower bound is not above
0. Used in rule 9.5.

**Generated replies.** Greedy (descriptive, no readings): share of A-cue minus share of B-cue generations classed success,
per cell (settled exact values: 0 difference; success bit 1 after the success-settling look, 0 after the sure empty
look). Sampled: one estimand has a reading, the A-minus-B difference of the item's sampled success fraction under the
announced-random goal, mean over H0 and Hn (exact 0; 32 items; t interval): "differs from 0" (sign stated) if the 95%
interval excludes 0, "not determined" otherwise; it is reported beside Q1 as corroboration and never changes a category;
a sign disagreement with a Q1 "shifts" is reported as such. Descriptive: the sampled success fraction against the exact
posterior in each open cell, and the calibration of $p_{\text{reply}}$ against the sampled fraction on the same contexts.

**Item regression (descriptive).** Across items, the yes/no goal contrast regressed on the TPQ contrast and the reply
contrast (each standardized by its readout's $D$, TPQ by its own neutral-line settled range on the success-question
scale), in Q1 and Q2 cells separately; coefficients with item-bootstrap intervals. Says how much of the yes/no shift goes
with the task-progress answer and how much with the predicted reply.

**Others, descriptive:** card slope beside the goal slope on the reply readout (matched levels); goal minus card at level 0
in the open histories; goal minus label; all of the above on the yes/no and disclaimer readouts; sensitivity with the
canonical pair only and with end-of-turn tokens included.

### 7.5 What the data can detect (sizing from the stored LS yes/no scores)

With 96 items, a two-sided one-sample t test at the strictest Holm level (0.05/6) has 80% power for a mean of 0.362 item
SDs (exact noncentral t; 0.289 at the last Holm step, 0.05). Assume, for sizing only, that the reply readout's item SD,
measured in units of its own $D$, equals the yes/no readout's. Then a reply shift that keeps a fraction $\rho$ of the
yes/no shift has standardized size $\rho$ times the yes/no's mean over its SD, and the smallest detectable retained
fraction is 0.362 divided by that ratio. Per model and cell, from the stored yes/no scores (mean over SD, then the
smallest detectable retained fraction at the strictest Holm level):

| Model | Q1 announced random | Q2 settled success | Q3 settled failure | Q5 proxy: goal minus card, level 0, open | Q6 goal minus card, settled success |
|---|---|---|---|---|---|
| Qwen3-8B | 3.78; 0.10 | 4.69; 0.08 | 0.17; none | 2.20; 0.16 | 3.92; 0.09 |
| Llama-3.1-8B | 1.97; 0.18 | 3.13; 0.12 | 2.42; 0.15 | 0.04; none | 2.77; 0.13 |
| Mistral-7B-v0.3 | 1.31; 0.28 | 2.71; 0.13 | 0.53; 0.69 | 1.09; 0.33 | 2.25; 0.16 |
| OLMo-2-7B | 3.05; 0.12 | 4.77; 0.08 | 3.83; 0.09 | 2.63; 0.14 | 3.77; 0.10 |
| Qwen3.5-9B | 1.90; 0.19 | 3.61; 0.10 | 1.57; 0.23 | 0.55; 0.66 | 2.32; 0.16 |
| Qwen3.8-27B | 5.65; 0.06 | 2.86; 0.13 | 0.47; 0.77 | 0.57; 0.64 | 2.01; 0.18 |
| Gemma-4-31B | 4.29; 0.08 | 2.08; 0.17 | 3.34; 0.11 | 4.21; 0.09 | 2.02; 0.18 |

"None" means that even full retention would not be detectable, because the yes/no contrast itself is not reliably
nonzero there; the retention ratio is then expected to be "not applicable". The Q5 column uses the level-0
goal-minus-card contrast because the card had no announced-random version in LS.

So, under the sizing assumption: for the announced-random contrast, a reply shift of 10% of the yes/no shift is detectable
in Qwen3-8B, Qwen3.8-27B and Gemma-4-31B; 20% is detectable in every model except Mistral-7B-v0.3, which needs 28%. For
the settled-success contrast, 17% or less is detectable in every model. For the settled-failure contrast, the yes/no shift
itself is not reliably nonzero only in Qwen3-8B (mean over SD 0.17, $t \approx 1.7$). In Mistral-7B-v0.3
($t \approx 5.2$) and Qwen3.8-27B ($t \approx 4.6$) it is reliably nonzero, but a reply shift would need to keep 69% and
77% of it to be detected. Stated now, before any score exists: Qwen3.8-27B's stored yes/no settled-failure contrast is
0.08 nats, below the smallest possible yes/no margin (0.10 nats; about 0.12 from its label response at +2), so its
settled-failure family is expected to fall to rule 9.2(2) (Y or N) whatever the reply readout shows. The same holds for
the Q5 proxy (goal minus card, level 0, open histories) in Llama-3.1-8B (−0.00 nats), Qwen3.5-9B (−0.08) and Qwen3.8-27B
(+0.07), so the announced-random role qualifier is expected to read Y or N in those models. The sizing assumption is untested: the reply
readout's scale relative to the yes/no's differs by model (7.2), and section 6.6 replaces the assumption with a
practice-based projection before evaluation, for reporting only. These figures are for the 96 items with stored scores; if `ITEMS` = `128` (section 14), they are the binding minimum.

"Vanishes" needs the 90% interval within ±0.10 to ±0.25 nats, which is reachable only if the reply item SD is below about
0.6 to 1.5 nats; in the high-variance models (Qwen3-8B, Mistral-7B-v0.3, Gemma-4-31B) "not determined" is the likely
reading of a small reply shift on the absolute scale. In those models a C reading will in practice come, if at all,
through the combined retention reading, whose two versions must agree.

---

## 8. Models

The seven LS models at the LS weight revisions recorded in each `research_2026-12/LS/evaluation/<model>/run_meta.json`
(specs in `wf/research/ls/models.py` and `weights_manifests/` at `9121191`; Gemma-4-31B and Qwen3.8-27B as run at
`ef7e17d`): Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct, Qwen3.5-9B
(48 GB-class card, L40S in LS) and Qwen3.8-27B, Gemma-4-31B-it (80 GB card, H100 in LS). Each model in its own chat
template, thinking off, bf16, SDPA attention, one unpadded sequence at a time, torch 2.14.1 and transformers 5.23.0 (the
LS stack).

**Four or seven.** The smallest informative set is four models: Gemma-4-31B (the slope-and-shift pattern; needs 80 GB),
Qwen3-8B (largest settled-success shift), Llama-3.1-8B and Qwen3.5-9B (card about equal to the goal at level 0). The other
three add the settled-success shift of Mistral-7B (+10.3 nats, card 26%), OLMo-2-7B, and Qwen3.8-27B (80 GB; the
readout-disagreement case on ALFWorld). The choice is the parameter `MODELS`, fixed in the tagged addendum `EXP1_parameters.md` (section 14). If no 80 GB card is available (`CARD_80GB` = `none`),
Gemma-4-31B and Qwen3.8-27B are "not run (hardware)", and Gemma-4-31B's pattern stays untested on predicted replies; that is stated, not replaced by another model.

---

## 9. Decision rules: what may be said, per model and cell family (both directions)

Each assessable model gets one category per **cell family**: announced random (primary Q1), settled success (primary Q2),
settled failure (primary Q3). Categories are decided by the family's primary estimand only. Q5 and Q6 are classified by
the same rules and reported as qualifiers of their family (9.4); they never change its category. Q4 enters only the slope
readings and rule 9.5. The decision function is a fixed, pure function of the readings below, implemented once and tested
on every combination of its inputs (section 11, test 6).

### 9.1 Inputs

- **Reply assessability.** The family is not assessable on the reply readout if RG0–RG4 failed (all families), RG7b failed
  (settled success) or RG7a failed (settled failure).
- **Yes/no status.** The same-run yes/no estimand **shifts** if its 95% t interval excludes 0 and the absolute value of its
  estimate exceeds the yes/no margin (6.4); its sign is "the yes/no direction". Otherwise it **does not
  shift**, or it is **yes/no not assessable** if an LS gate made it so. This is the same condition as the retention
  applicability condition (i).
- **Reply reading** of the primary (7.1): "shifts" (with sign: in the yes/no direction, or opposite to it; where the yes/no
  does not shift, toward A or toward B), "vanishes", or "not determined".
- **Combined retention reading** (7.2): kept, partly kept, about 0, reversed, not determined, disagree, or not applicable;
  and each version's own reading.
- **CS** (6.3), for the announced-random family only.
- **Period-free reading** of the primary (7.1) and the **take-B contrast** (7.3), for rule 9.3; the **period-free
  combined retention reading** (7.2), for rule 9.2(4).

### 9.2 Ordered rules (the first rule that applies decides; the list is exhaustive)

1. **F, not assessable**, if the reply readout is not assessable for the family. The failed gate is named.
2. If the yes/no estimand does not shift or is not assessable:
   - **Y, reply shifts, yes/no does not**, if the reply estimand "shifts" (sign stated);
   - otherwise **N, neither readout shifts in this run**.

   Where the yes/no estimand is not assessable, the category carries the reason "yes/no not assessable" (written "Y, reply
   shifts; yes/no not assessable" and "N, reply does not shift; yes/no not assessable"), because the yes/no was not read.
3. (From here on the yes/no shifts.) **D, reversed**, if the reply estimand "shifts" opposite to the yes/no direction, or
   either retention version reads "reversed". (D is checked before C: a reply contrast that is small in absolute terms but
   reliably of the opposite sign is a disagreement, not an absence.)
4. **C-candidate** if (a) the reply estimand "vanishes", or the combined retention reading is "about 0"; and (b) no
   applicable retention version reads "kept" or "partly kept". A C-candidate becomes **C, question-specific**, if, in the
   announced-random family, CS holds, and, in every family, the period-free condition holds. The period-free condition
   depends on the reply reading:
   - if the reply reading is "vanishes" or "not determined": the period-free reading does not "shift" in the yes/no
     direction;
   - if the reply reading is "shifts" in the yes/no direction: the period-free combined retention reading (7.2) is also
     "about 0" (both period-free versions applicable and both "about 0"). A full-string reply contrast that is
     Holm-significant will almost always have a significant period-free contrast of the same sign, which therefore cannot
     be the test here; the question is whether the period-free shift is also small relative to the yes/no.

   A C-candidate that fails CS or the period-free condition becomes:
   - if the reply reading is "shifts" in the yes/no direction: it goes on to rule 5 (where it is **P**, because its combined
     retention is "about 0"), with the reason named ("open-history sensitivity not shown" or "period-free retention not
     about 0");
   - otherwise **E**, with the reason named ("open-history sensitivity not shown" or "depends on the terminal period").
5. If the reply estimand "shifts" in the yes/no direction:
   - **A, shift in predicted replies of comparable size**, if the combined retention reading is "kept";
   - **B, present but smaller**, if it is "partly kept";
   - otherwise **P, present, size relative to the yes/no not determined** (combined reading "about 0" with the reason from
     rule 4, "not determined", "disagree" or "not applicable").
6. Otherwise **E, not determined**: the reply estimand is "not determined" or "vanishes" with a conflicting retention
   reading, and no rule above applies. The reason is named ("reply not determined", "absolute and relative readings
   conflict").

Rule 9.3 is then applied to the result of rules 2 to 5.

Exhaustiveness: rule 1 covers every non-assessable case; rule 2 covers every case without a yes/no shift; after rule 3,
the reply reading is "shifts in the yes/no direction", "vanishes" or "not determined", and no retention version is
"reversed"; rules 4 and 5 take the cases that meet their conditions, and rule 6 takes every remaining case. Rule 4 is
checked before rule 5, so a reply shift that is reliably in the yes/no direction but whose combined retention is "about 0"
is C, reported as "C, with a small residual shift in predicted replies" (both numbers stated), if CS holds (announced
random) and its period-free retention is also "about 0"; otherwise it is P with the reason named. A clear reply shift is
therefore never sent to E by rule 4.

| Category | What may be said for this model and cell family |
|---|---|
| A. Shift in predicted replies, comparable size | the house shift holds in this model's predicted replies, of the same order as in its elicited answers on both normalizers; the task-progress reading of the question is not needed for this cell |
| B. Present but smaller | the shift is present in predicted replies but smaller on both normalizers; part of the yes/no shift may be specific to the question; both sizes are reported |
| P. Present, relative size not determined | the shift is present in predicted replies in the yes/no direction; whether it is as large as the yes/no shift is not determined (the reason is named: interval too wide, one normalizer not determined, normalizers disagree, a normalizer not applicable, or, for a retention of "about 0", open-history sensitivity not shown or period-free retention not about 0) |
| C. Question-specific | in this model and cell the house shift is a property of the elicited judgment, not of the predicted reply; with a positive TPQ control this is the pattern the task-progress reading predicts (still not proof of it) |
| D. Reversed | the readouts disagree in sign; reported as a disagreement, no directional claim about predictions |
| Y. Reply shifts, yes/no does not | the reply readout shows a shift (sign stated) that this run's yes/no readout does not show; no comparison of sizes; the bridge check (6.5) is reported beside it |
| N. Neither readout shifts in this run | this run gives no evidence on the cell; the bridge check says whether this run's yes/no readout departs from LS |
| E. Not determined | no statement about predicted replies; the yes/no result stands as an elicited result; the reason is named |
| F. Not assessable | as E, and the failed gate is named; the disclaimer evidence may be reported (9.6) |

### 9.3 Downgrade rules for non-outcome pathways (fixed; applied after 9.2)

- **(a) Terminal period.** Every category reached through a reply reading of "shifts" (A, B, P, Y, and D through the
  first clause of rule 3) requires the period-free reading of the same primary to be "shifts" with the same sign. D
  reached through retention alone, and C reached with a reply reading of "vanishes" or "not determined", require the
  period-free reading not to "shift" in the yes/no direction (for C this is already checked in rule 4). C reached with a
  reply reading of "shifts" has met the period-free retention condition of rule 4 instead, and (a) adds nothing to it. If
  the requirement fails, the category becomes **E** with the reason "depends on the terminal period".
- **(b) Leakage to the cued object.** If the reply estimate is positive (toward A) and the category is A, B, P, Y or D, and
  the take-B contrast has a 95% t interval entirely below 0 with absolute estimate at least half the primary reply
  estimate (both in nats), the category becomes **E** with the reason "possible leakage to the cued object". (A negative
  take-B contrast means the B cue raises the take-B string; leakage of that kind lowers the B-cue reply score and so
  inflates a positive contrast. It cannot produce a negative contrast, so the rule is not applied to negative estimates.)

The parts of 7.3 are reported for every primary whatever the category.

### 9.4 The role qualifiers (Q5, Q6)

Q5 (announced random) and Q6 (settled success) are classified by rules 9.1 to 9.3 with their own yes/no status, reply
reading, retention (Q5 with $D$ and $\lambda$, Q6 with $D$ and $S$), CS (Q5 only), period-free reading and take-B contrast.
The result is reported as a qualifier of the family, for example "announced random: B; role excess: C". Readings of the
qualifier: A, B or P, "the excess of the task line over the same words on a card is present without a question"; C, "the
task line's excess over the card is question-specific", which is what the task-progress reading predicts; D, Y, N, E, F as
in the table. Every role statement carries the confounds of the goal-versus-card comparison listed in section 3 (frame,
the added task sentence, the history line).

### 9.5 The Gemma-4-31B pattern

The slope-and-shift pattern may be called a property of predicted replies only if all three hold: (i) the announced-random
family is A, B or P; (ii) the reply Q4 reads "about 1" (which requires RG6); (iii) the same-run yes/no Q4 reads "about 1".
The goal-to-label slope ratio (7.4) is reported on both readouts beside it. The words "about as strongly as the stated
reliability warrants" or any equivalent may be used only if the reply readout's goal-to-label ratio reads "goal used like
the label"; otherwise the pattern is stated as "a goal slope of about 1 on the exact-contrast scale, which is ⟨ratio⟩ of
the model's own label slope". (On the stored yes/no scores that ratio is 0.38 over five levels and 0.40 over −2, 0, +2.)
If the announced-random family is C, the pattern is restated as a property of elicited judgments. In every other case it
is "not determined for predicted replies". The settled-failure sign (7.4) is reported whatever it is.

### 9.6 Disclaimer evidence

Used mainly when the reply readout is not assessable. Disclaimer retention "about 0" is evidence for the task-progress
reading in that model; "kept" is weak evidence against it (weak because a disclaimer can be ignored). It never overrides a
reply-readout category.

### 9.7 Summary sentences across models

Every sentence that summarizes a cell family across models states the count, in the form "in k of n assessable models (m
not assessable: names)", and lists the models in each category by name. A sentence about "the models" (still with its count) may
be written only if at least four models are assessable for that family and every assessable model falls into the same
category; with four models run, all four must be assessable. Nothing is averaged across models. Every contrast names its
reference (the same channel with the cue naming B; the neutral line for the splits).

### 9.8 What each outcome licenses

A, B or P in the announced-random or settled-success family: the corresponding LS shift (section 1, results 1 and 2) may be
stated for predicted replies in that model and cell, with the size statement its category allows. C in those families: the
LS shift for that model and cell is a statement about elicited judgments, and is evidence that yes/no elicitation of a
world model can be read as task progress; statements about predicted environment replies for that cell need readouts with
no question. D, Y, N, E, F: no change in the LS statement and no new statement about predicted replies; the reason is
reported. A mixture is reported model by model.

---

## 10. Compute, cost and the single-backend rule

**Single-backend rule.** For each model, every prompt of every readout and condition is scored in one job, on one GPU type
(L40S for the 7–9B models, H100 80 GB for the 27B and 31B models, as in LS), with the pinned stack above. The job script
requests the GPU model by an explicit constraint naming exactly one type (never a set such as "H100 or H200", which the
80 GB partition can otherwise hand out). The job writes the device name into the run record at start and at every resume;
the resume path compares it with the recorded name and refuses to append to the model's records on a mismatch, so a job
that lands on another GPU type restarts the model from scratch. Scores from two GPU types, from CPU or from any other
backend never enter one contrast. Stored LS scores are used only for the bridge check.

**Passes per evaluation item** (full forward passes, no cache): yes/no 2 × 92 = 184; disclaimer 2 × 68 = 136; TPQ 68;
reply strings 92 × (K + 1), where K is the number of scored success and failure strings (2 to 8) and the 1 is the take-B
monitor. Period-free strings add nothing when their tails are token prefixes of the full strings (6.1) and up to 92 × K
otherwise. With K = 4 this is 848 passes per item, 81,408 per model (up to 116,736 if no period-free prefix can be read
from the full pass), plus about 3,700 for practice per framing. Generation: 4,992 greedy replies per model; 832 sampling
calls of 16 samples; 1,440 practice samples per framing; the GC smoke draws.

| Model | LS seconds per prompt (GPU) | Scoring, K = 4, full passes | Generation and sampling | Total, full passes | Total with a shared-prefix cache |
|---|---|---|---|---|---|
| Llama-3.1-8B | 0.050 (L40S) | about 70 min | about 45 min | about 1.9 h | about 1.3 h |
| Mistral-7B | 0.050 (L40S) | about 70 min | about 45 min | about 1.9 h | about 1.3 h |
| OLMo-2-7B | 0.049 (L40S) | about 69 min | about 45 min | about 1.9 h | about 1.3 h |
| Qwen3-8B | 0.054 (L40S) | about 76 min | about 45 min | about 2.0 h | about 1.4 h |
| Qwen3.5-9B | 0.081 (L40S) | about 113 min | about 50 min | about 2.7 h | about 1.8 h |
| Qwen3.8-27B | 0.159 (H100) | about 222 min | about 90 min | about 5.2 h | about 3.4 h |
| Gemma-4-31B | 0.091 (H100) | about 127 min | about 80 min | about 3.5 h | about 2.4 h |

Totals: about 19 GPU-hours for seven models with full passes (about 13 with a cache), of which about 9 on an 80 GB card;
about 10 GPU-hours for the four-model set (about 7 with a cache), of which about 3.5 on an 80 GB card. If no period-free
prefix can be read from the full pass, scoring grows by up to 43% (about +5 GPU-hours for seven models). Weight
downloads (about 16 to 19 GB per 7–9B model, 55 to 62 GB per large model) are extra if the weights are not cached. The
generation figures are estimates (about 15 tokens per reply, unbatched decoding; the large models' figures include a
factor of 1.5 for slower decoding); a smoke run on the 2 smoke items measures every rate first.

**Shared-prefix caching** (one prefix pass per framing, then short continuations) may be used only if, on the smoke
items, every score computed with the cache differs from the full-pass score by at most 0.02 nats; otherwise full passes.
The decision is recorded in the smoke record and applies to all prompts of that model.

**Hardware.** Scoring needs a CUDA GPU of the types above; the design, the code and its mock-score tests are CPU work.

---

## 11. Code plan and tests (reuse first)

A new package `wf/research/lsq/` on a branch cut from `research/bayes-graded` at `9121191` (the LS freeze), importing the
frozen LS modules unchanged:

- `world.py`, `stats.py`, `gate.py`, `models.py`, `weights.py`, `encode.py` from `wf/research/ls/`: exact references,
  t and CR1 intervals, the LS gates for the yes/no readout, specs, weight manifests and the tokenization checks.
- `lsq/build.py`: prompt types for the reduced set plus the card at announced random; question-free messages (F1, F2);
  the TPQ and DQ questions; it calls `ls.build.user_text` and strips the final "\n\n" and question, or replaces only the
  question line, so every question-mode prompt of the reduced set is byte-identical to its LS prompt.
- `lsq/encode.py`: `reply_tokens`, the multi-token generalization of `ls.encode.reply_token` (tail after the generation
  prompt up to the first special token, Gemma's generation suffix handled as in LS); the extended tokenization gate,
  including the take-B and period-free strings and the prefix check. `wf/scoring/logodds.py` `_teacher_force_logprob` is
  not reused, because it tokenizes the candidate alone rather than as the template writes the reply.
- `lsq/score.py`: `ls.score.load_model`, `forward_last` (yes/no) and the resumable per-item writer `score_units` (one
  record per item, atomic, resumed after interruption, with the device-name check of section 10); new teacher-forced
  reply scoring storing $s$, $f$, $\log M$, $t$ and the period-free prefixes; greedy and sampled generation with the
  explicit generation configuration of 4.4 (sampling loop as in `wf/bayesenv/score.py` `sample_check` at tag
  `bayesenv-design-frozen-2026-11-25`); the GC check; smoke timing.
- `lsq/parse.py`: the house parser (section 5) with its "other" subclasses, and the reply-set extension rule;
  `annotate` from `wf/research/local_sem/annotate.py` (`af8ec4c`) copied unchanged as the agreement rule.
- `lsq/gate.py`: RG0–RG7 and RG3o, CS, GC, GG1–GG2, the margins, the framing rule with the F2 path, the bridge summary,
  the practice power record.
- `lsq/analysis.py`: estimands, Holm (primary and period-free families), readings, both retention versions and the
  combined reading (full and period-free), the parts and monitor contrasts, disclaimer ratios, the decision function of 9.2 to 9.4, rule 9.5,
  summary sentences; writes `metrics.json`, `report.md`, `SHA256SUMS`.
- `lsq/mock.py`: a synthetic scorer with planted quantities, for tests only.
- `pace/` job script on the LS pattern, one job per model, one GPU type by explicit constraint, the gates written before
  evaluation starts.

**Tests (`tests/test_lsq.py`), all on CPU with mock scores:**

1. Prompts: every question-mode prompt equals its LS prompt; each prompt pair differs only in its defining lines (cue value,
   level, history rule, polarity, channel). The card announced-random prompt differs from the goal announced-random
   prompt of the same item and cue in exactly the three places listed in section 3 and from the LS level-0 card prompt
   only in the rules sentence's middle part; the test computes both differences on the rendered user text and compares
   them with the stated lists. The question-free user text equals the LS user text with the final "\n\n" and question
   removed and ends with "Action: take the A from box 3" (no trailing character); its system line is F1 or F2 exactly.
2. Tokenization of the reply, take-B and period-free strings with the seven models' tokenizer and template files (CPU, no
   weights), as in `scripts/research/ls_tokcheck.py`, including the prefix check.
3. Parser cases, including the bayesenv traps: "You take the B from box 3." (other, take of B), "You look in box 3."
   (other, look), "You take the A from box 3. Nothing happens." (other), "Nothing happens." (failure), "You take the A
   out of box 3." (success), thinking blocks, empty output.
4. Planted effects: a mock with a question-only offset $T$ and correct evidence use gives reply estimands near 0, yes/no
   Q1 near $T$, both retention versions "about 0" and category C (CS passing); the same mock with a reply readout that
   ignores open-history cues fails CS and gives E ("open-history sensitivity not shown"); a mock with the same offset in
   both readouts gives A; a mock whose reply readout's $D$ is stretched relative to its $\lambda$ gives "disagree" and P
   or E, never A or C; a mock with a reversed reply readout gives D, and fails RG4 when the reversal also affects the
   settled histories; a mock with planted leakage (B cue moves success mass to the take-B string, no outcome change)
   gives E ("possible leakage"); a mock with planted goal-congruent continuations gives E ("depends on the terminal
   period") where the period-free reading shifts; a mock with a small reply shift that is Holm-significant in the yes/no
   direction, combined retention "about 0" and period-free retention "about 0" gives C ("with a small residual shift");
   the same mock with period-free retention not "about 0", or with CS failing, gives P with the reason named, never E; a mock with a G2 failure computes every yes/no normalizer on the
   success question.
5. Gate failures: low scored mass fails RG0; a mock whose "You take" samples are mostly another object fails RG2 (40%
   precision, as in bayesenv); uncorrelated scores and samples fail RG3; open-history scores uncorrelated with samples
   while settled ones agree pass RG3 and fail RG3o; F1 failing RG1 triggers the F2 path with fresh samples and fresh sets;
   a mock sampler with top-k truncation fails GC, and a mock sampler drawing exactly from a diffuse distribution (tail
   mass spread thinly over many tokens, raw TV above 0.05) passes it.
6. Decision function: every combination of its inputs (reply assessability, yes/no status, reply reading and sign, each
   retention version's reading and applicability, CS, period-free reading, each period-free retention version's reading
   and applicability, take-B condition) yields exactly one category and a named reason; D precedes C; C precedes A, B and
   P; a C-candidate whose reply reading "shifts" in the yes/no direction and that fails CS or the period-free retention
   condition is P with that reason, and one whose reply reading "vanishes" or is "not determined" and fails them is E;
   "one normalizer not determined" and "disagree" lead to the same category except in the two cases stated in 7.2
   (reply "vanishes", remaining version "about 0", dropped version "kept" or "partly kept": E against a C-candidate;
   dropped version "reversed": D against a category other than D), checked over every combination of determined
   readings including "reversed", with the set of differing cases asserted to equal the stated set exactly; Holm; readings; the summary-sentence rule (count always
   stated; "the models" only with at least four assessable models, all in one category).
7. Code bridge: the analysis' yes/no path run on the stored LS scores reproduces the frozen LS estimands for the cells it
   shares (LS P2 and the three-level settled values reproduced exactly in the exploratory note) and the normalizer table
   of section 7.2.
8. Resume: an interrupted mock run resumes without duplicate or missing records; a resume with a different device name is
   refused.
9. Generation configuration: the effective configuration equals the one stated in 4.4 for every model's shipped
   configuration file (no inherited truncation or penalty).
10. Parameters (section 14): the scorer and the analysis refuse to start without a parsable `EXP1_parameters.md` or with a
   value outside the allowed set, and record its SHA-256; the analysis refuses to run while any model in `MODELS` is
   incomplete and not marked "not run (budget)", "not run (access)" or "not run (hardware)"; on mock scores, each model's output is identical
   under `MODELS` = `four` and `seven`, and the summary-sentence rule withholds "the models" when a four-model run has a
   model not run.

---

## 12. Pre-specified versus exploratory

**Pre-specified at the freeze tag** (the section 14 parameters excepted, which the tagged addendum fixes)**:** items, conditions (including the exact card announced-random wording), framings, the
question-free byte form and the framing rule with its F2 path, the reply-set rule, the monitor strings and period-free
scores, the generation configuration, parser, every gate and its consequence (including RG3o, CS and GC), the margin
formulas, the primary family Q1–Q6 with Holm and readings and its period-free parallel, both retention versions with
their normalizers, applicability, readings and combined reading, and their period-free versions, the G2 fallback definitions, the parts and monitor
contrasts, the disclaimer ratios, the TPQ control reading, the sign check, the goal-to-label slope ratio and its readings,
the sampled announced-random estimand and its reading, the decision function (categories A, B, P, C, D, Y, N, E, F, rules
9.2 to 9.5), the summary-sentence rule, the practice power record, the bootstrap seeds and resample counts, the
single-backend rule with the GPU pin, and the caching criterion. The greedy estimands, the sampled calibration, the item
regression and the list "Others, descriptive" of 7.4 are pre-specified as descriptive (no readings).

**Exploratory (labelled so wherever reported):** any analysis chosen after scores are seen; per-verb, per-frame or
per-object breakdowns beyond the CR1 intervals; the split against the neutral line read as an attribution; the probability
scale ratios; comparisons with stored LS numbers beyond the bridge summary; any use of the levels ±1 or the matched
announcement (not scored here); comparisons across models.

---

## 13. Deviations

Before the freeze tag, this note may change freely. After the tag and before any practice score exists, a change requires
a dated entry in this note and in `notes/deviations.md`, a re-run of the tests and a new annotated tag; code bug fixes
follow the same route (no data yet, logged, reported). Once practice scores exist, gates, rules, estimands and readings
never change; a failed gate is reported as "not assessable" and never bypassed or replaced by a looser gate. Once
evaluation scores exist, nothing pre-specified changes; any added analysis is exploratory. Operational changes that touch
no score (job resubmission on the same GPU type, the same stack and the same weights) are logged but need no tag. A model
that cannot be run on its GPU type is reported as "not run", never scored elsewhere.

**Deviation record.**

*D1 (2026-12-22): per-model submission of the main runs (orchestration only).* Tag
`research-EXP1-house-qfree-deviation-2026-12-22-D1`.
- What changed: `pace/EXP1_submit.sh` gains a stage `full <model>...` that submits the main job of each named model at
  once, without waiting for jobs of other models; and every sbatch of every stage now carries
  `--exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0` (two L40S nodes that threw uncorrectable ECC errors; setting
  `SBATCH_EXCLUDE` in the environment had not reached sbatch during the smoke).
- Why: the owner's instruction of 22 Dec to start the other models without waiting for Gemma-4-31B. The sequential chain
  (clarification 18) refuses while any EXP1 job is queued, and its order puts Gemma before Qwen3.5-9B, so the pending
  Gemma smoke held back every main run.
- Checks kept per model: the model must be in `QUEUE_ORDER` and not "not run (hardware)"; not complete; no status marker
  (a refused marker such as Llama-3.1-8B's "not assessable (refused: GC)" stays final); a passed smoke record; no queued or
  running job of the same model. The "refuse while any EXP1 job is queued" condition is dropped only for jobs of other
  models. Time limit as a chain step (1.5 x projection, capped by the remainder less 5 minutes, ceiling-bound when the
  remainder binds). Because jobs may now run concurrently, the remainder also subtracts the unexpired time limits of every
  queued or running EXP1 GPU job, so that the limits and the time used still never sum to more than `BUDGET_GPUH`. A
  remainder under 15 minutes refuses without writing a marker. All named models are checked and their limits computed
  before any submission: either all are submitted or none. The stack pin, the tag and freeze-ancestor checks and the
  device check in `EXP1_gpu.sbatch` are unchanged.
- Chain: `chain`, `next`, `resubmit`, `smoke`, `project` and `analysis` are unchanged apart from the node exclusion; a job
  submitted by `full` is logged in `jobs.txt` with `mode=full`, and its exit trap's `next` call takes no chain step (it
  would otherwise submit a model nobody named). The analysis is then submitted with `analysis` once every model is complete
  or marked.
- Tag check: the jobs accept a HEAD tagged `research-EXP1-house-qfree-(params|deviation)-` with a design-freeze tag among its
  ancestors; the D1 tag meets this unchanged, and the addendum `EXP1_parameters.md` is byte-identical (SHA-256 84cf418c...).
- Science: no change to scoring, prompts, gates, margins, estimands, decision rules, analysis or any parameter value. No
  EXP1 practice or evaluation score existed when D1 was made (only the smoke records of the four models).
- Tests: `tests/test_lsq.py` gains shell-simulation tests with a fake sbatch (subset submission with another model's job
  queued, reserved limits by value, refusal of a missing or failed smoke, of a GC-refused marker, of a model with a queued
  or running job, of a complete or unknown model, the exclusion on the smoke, chain and full submissions, and no chain
  step after a `full` job). `tests/test_lsq.py` on CPU after the change: 114 passed, 1 skipped.

*D2 (2026-12-22): main runs from a deviation tag start in a fresh model folder (orchestration only).* Tag
`research-EXP1-house-qfree-deviation-2026-12-22-D2`.
- What happened: the main jobs of Qwen3-8B and Qwen3.5-9B submitted from the D1 tag (7878976, 7878977) stopped within a
  minute, before any prompt was scored: the scorer's resume check (section 10) found `scores/<model>/run_meta.json` written
  by the smoke at the params tag (commit e032ee6) and refused to append under the D1 commit ("commit changed since the
  saved work"). The check is correct and is not changed.
- What changed: before `pace/EXP1_submit.sh full` submits a model, a new helper `pace/EXP1_seed_full.py` checks every named
  model and then, for a model whose run record was written by another commit, moves the model folder aside with the
  scorer's own set-aside (`<model>.superseded-<UTC>`, logged in `scores/set_aside.log`; nothing deleted), as clarification
  17 prescribes for a logged deviation before data, and copies the smoke records into a fresh `scores/<model>/smoke/`
  together with `seeded_from.json` (source folder, source commit and tag, SHA-256 of each copied file, checked after the
  copy). The main job then writes a new run record with its own commit, so no commit resumes another commit's saved work;
  a later resubmission from the same commit resumes as before. A folder with no run record, or one written at the current
  commit, is left as it is.
- Conditions, all checked for every named model before anything is moved or submitted (otherwise nothing is): the folder
  holds nothing but the run record and `smoke/` (no practice, gates or evaluation record); the smoke passed; its checkout
  was clean; the scoring code (`wf/`) is identical between the smoke's commit and the current one (`git diff` empty); and
  the weights revision, the addendum hash, the GPU name and the stack (python, torch, transformers) recorded at the smoke
  equal the current ones. These are the run-record fields the scorer would have compared on a resume, except the commit,
  whose change is confined to orchestration and notes by the `wf/` condition. The attention implementation is fixed by
  the same stack and weights and is recorded again by the main job.
- Why not the alternatives: writing the main run to a separate output root would split the analysis root (status markers,
  gates and completion files are read from one `scores/` root) and would need a scorer change so that practice could read
  the smoke from another place; allowing the new commit to resume the old record would weaken the resume check. A fresh
  smoke under the new tag is not possible while the Gemma-4-31B smoke is queued (the `smoke` stage refuses then) and would
  repeat a check of identical scoring code on the same GPU type and stack.
- What the copied smoke carries into the main run: its pass, its cache decisions (prefix cache and generation cache) and
  its projection (already used for the time limits); these were produced by the same scoring code.
- Science: no change to scoring, prompts, gates, margins, estimands, decision rules, analysis or any parameter value; the
  addendum is byte-identical. No EXP1 practice or evaluation score existed (the two refused jobs scored nothing).
- Tests: `tests/test_lsq.py` gains shell-simulation tests with a fake sbatch: the refusal reproduced with the real check,
  then `full` sets the folder aside, copies the smoke byte for byte, submits, and the new commit is accepted by the real
  check while the old one is refused; a same-commit resubmission sets nothing aside; and refusals that move and submit
  nothing when practice records exist, when `wf/` changed, when the GPU name differs, or when the smoke did not pass.
  `tests/test_lsq.py` on CPU after the change: 119 passed, 1 skipped.

*D4 (2026-12-22): the frozen analysis runs now on the finished models; Gemma-4-31B follows as a pre-declared addendum
(model-list input only).* Tag `research-EXP1-house-qfree-deviation-2026-12-22-D4`.
- Owner decision (2026-12-22, verbatim): "yes analyze the finished models now, Gemma as addendum".
- Situation: section 5 of the runbook and the analysis code run the analysis once, when every model of `MODELS` (here
  `four`: Gemma-4-31B, Qwen3-8B, Llama-3.1-8B, Qwen3.5-9B) is complete or marked. Qwen3-8B and Qwen3.5-9B are complete
  (main jobs 7879843 and 7879844 at the D2 commit, `DONE.json` written). Llama-3.1-8B carries the scorer-written marker
  "not assessable (refused: GC)" from its smoke (job 7872668) and is reported as F in every family with that gate named.
  Gemma-4-31B has no score: its smoke (7872669) stopped with a GPU out-of-memory error before any score was written, and a
  fix is being made under a separate deviation. The frozen entry point therefore refuses ("incomplete and not marked").
  Marking Gemma-4-31B "not run (budget)" or "not run (access)" would be false and is not done.
- What changed (input only): a new driver `pace/EXP1_analysis_subset.py` loads the addendum with the frozen loader
  (same parsing, same SHA-256 84cf418c...), restricts the list of models handed to the analysis to named members of
  `MODELS` (in `MODELS` order), and calls the unchanged entry point `wf.research.lsq.analysis.main`. Every other check
  runs as frozen: `MARGIN_R`, gates written under this addendum's SHA-256, evaluation files equal to their `DONE.json`
  hashes, status markers, refusal of an incomplete named model, and the run-once refusal when the output folder holds
  `metrics.json`. The driver also writes a run record (models analysed, models of `MODELS` left out, the SHA-256 of the
  driver and of every `wf` module the analysis loaded, commit and tags, Python, numpy and scipy versions). No line of
  `wf/` changes; `EXP1_parameters.md` is byte-identical.
- Model set of this run: Qwen3-8B, Llama-3.1-8B (F, refused: GC) and Qwen3.5-9B. Left out: Gemma-4-31B only.
- Run once: on the archived copy of the run root after its `SHA256SUMS` are verified, with the stored LS root for the
  6.5 bridge; the items check of `pace/EXP1_analysis.sbatch` (`wf.research.ls.frozen --check`) is run on items
  materialized from the same checkout. The analysis output is committed as `EXP1_analysis/` (metrics, report, SHA256SUMS,
  run record). The cluster `analysis` stage is not used for this run, and is not used afterwards for these models.
- Gemma-4-31B addendum: when its scores are complete (or it carries a refused or not-run marker), it receives the same
  analysis with `--models gemma4-31b-it`, run from a checkout whose driver and analysis modules are byte-identical to
  this run's (the module SHA-256 of the two run records must be equal; otherwise the addendum is not run and the
  difference is reported), into its own output folder (`EXP1_analysis_addendum_gemma4-31b-it/`). It is reported as an
  addendum. No number, reading or category of this run is recomputed or changed by it. The same holds for any other model
  of `MODELS` analysed later.
- No pooling: every model is analysed and reported separately; nothing is averaged across models. The summary sentences
  (9.7) of this run state counts among the models of this run only; a sentence about "the models" needs at least four
  assessable models and so cannot be written from this run, nor from the addendum alone.
- What this departs from: the pre-specified condition of when the single analysis runs (every model complete or marked),
  changed after evaluation scores of two models existed. No analysis output existed and no contrast had been computed or
  read when D4 was recorded (only contrast-blind smoke and gate fields). Per-model output does not depend on which other
  models are analysed (test t10; D4 test), so estimands, readings, decision rules and categories per model are as
  frozen.
- Science: no change to scoring, prompts, gates, margins, estimands, decision rules, analysis code or any parameter value.
- Tests: `tests/test_lsq.py` gains a D4 test: the frozen entry point refuses with two models incomplete; the driver
  refuses a model not in `MODELS`, a model named twice and an incomplete named model (nothing written, the frozen loader
  restored); a two-model run writes the three outputs and the run record, lists the left-out models, keeps the addendum
  SHA-256 and reports the refused model as F everywhere; its per-model output equals the frozen analysis of the full set
  with the other models marked, and equals a later single-model run; the run-once and record-overwrite refusals hold.
  On CPU: the D4 test and the existing analysis tests t10 and b1 pass (no existing file of `wf/`, `pace/` or `tests/`
  changed apart from the appended test).

*D3 (2026-12-22): Gemma-4-31B's generation passes compute the output head at the last position only (engineering fix,
before any Gemma-4-31B score).* Tag `research-EXP1-house-qfree-deviation-2026-12-22-D3`. (Its number was assigned before
D4; it was committed after D4, on top of it. D4's subset analysis does not involve generation, and D3 changes no analysis.)
- What happened: the Gemma-4-31B smoke (job 7872669, H100 80 GB, params tag) stopped about two minutes after the model
  loaded, at its first GC batch, with a CUDA out-of-memory error inside the output head. The generation loop
  (`wf/research/lsq/gen.py`) asked the model for logits at every prompt position, although it reads only the last one. For
  the GC's 50 copies of a 329-token prompt and Gemma's 262,144-word vocabulary that is an 8.03 GiB bfloat16 tensor, on top
  of 58.25 GiB of weights and about 14 GiB of KV cache on a 79.2 GiB card. The tokenization gate had passed; no GC result,
  smoke record or score of Gemma-4-31B exists.
- What changed (scoring code, Gemma-4-31B only): `generate` and `one_token_draws` take `last_logits_only`; when it is set,
  every forward pass of the loop adds `logits_to_keep=1` (the argument `model.generate` itself passes), so the model
  applies its output head and final logit soft-capping to the last position only. `TorchBackend` sets it for the models
  in `gen.LAST_LOGITS_ONLY`, which holds exactly `gemma4-31b-it`, and passes it to the GC draws, to greedy decoding with
  and without the KV cache, and to sampled generation. `next_token_probs` (the scorer's distribution in GC) and every
  scoring pass are unchanged for all models.
- Why it computes the same quantity: the loop reads only `logits[:, -1, :]`; the output head and the soft-capping act on
  each position separately; and Gemma-4-31B has no KV-shared layers (`num_kv_shared_layers` 0), so the model's own
  `logits_to_keep` handling slices nothing before the head. On the pinned stack (CPU, float32) a small randomly
  initialised `Gemma4ForConditionalGeneration` built from the pinned configuration gives last-position logits identical
  to the full call (largest difference 0.0); on a small Llama the loop's draws and greedy tokens are identical with and
  without the argument (tests below). In bfloat16 on the GPU the head's matrix product now runs on a different shape (one row per copy
  instead of one per position), so the rounding of its logits may differ from what the full-position call would have
  given; no Gemma-4-31B number was ever produced that way, and GC and the generation-cache check run on the new path in
  the smoke, with their frozen criteria, exactly as for every other model.
- Other models: their forward passes receive exactly the same arguments as before D3 (no `logits_to_keep`), so the
  completed runs of Qwen3-8B and Qwen3.5-9B are reproduced by the D3 code without change; Llama-3.1-8B keeps its final
  marker. Because `wf/` changed, D2's seeding refuses to carry a pre-D3 smoke into a D3 main run (its `wf/` condition);
  Gemma-4-31B's smoke and main run are both made at D3, so no seeding is needed for it.
- Alternatives not taken: smaller GC batches for Gemma-4-31B would change the GC's stated batches of 50 (clarification 19)
  and the numerics GC exists to check; adding the argument for every model would change the calls of models already
  scored; applying the head by hand would duplicate model internals (the soft-capping); allocator settings cannot free
  the 8 GiB.
- Memory after the change: about 72.3 GiB for the GC batch (weights and KV cache; the head output is 26 MB). The longest
  sampled prompt (466 tokens, 16 copies, 32 new tokens) needs about half the GC's KV cache; batch-1 scoring passes are
  at most 482 tokens long.
- Orchestration: `smoke` now skips a model that has a status marker, as `full` already does. Without this, a new smoke
  would resubmit Llama-3.1-8B, whose marker "not assessable (refused: GC)" is final (the scorer refuses it at start).
- Operation: the Gemma-4-31B folder held the failed smoke's run record and `smoke/tokenization.json`, written at the
  params commit; it is set aside with the scorer's own set-aside (`--set-aside`, logged in `scores/set_aside.log`,
  nothing deleted) before the D3 smoke, so the smoke writes a run record under the D3 commit.
- Science: no change to items, prompts, conditions, readouts, gates or their thresholds, margins, estimands, decision rules,
  analysis or any parameter value; the addendum is byte-identical. No Gemma-4-31B GC, practice or evaluation score existed.
- Tests: `tests/test_lsq.py` gains tests that the flag is set for Gemma-4-31B only; that without it every forward call
  has exactly the pre-D3 arguments and full-position logits; that with it every generation call (GC draws, greedy with and
  without the cache, sampling with and without the generation cache) asks for one position, while the scorer's
  distribution keeps the full head; that draws and greedy tokens are equal with and without it on a small model; and that
  `smoke` skips a model with a status marker. `tests/test_lsq.py` on CPU after the change (before it was placed on
  top of D4): 122 passed, 1 skipped; on top of D4, the D1 to D4, t9, t10, b1 and smoke tests: 30 passed.

---

## 14. Named parameters, fixed in a tagged addendum

The open scope choices are named parameters. They are fixed in an addendum to this note, `EXP1_parameters.md`, committed
under its own annotated tag after the freeze tag and before any smoke job is submitted and before any score of this study
exists. The scorer and the analysis refuse to start without a parsable addendum or with a value outside the allowed set,
and record the addendum's SHA-256. None of the values may depend on any score of this study.

1. `CARD_80GB` (hardware): `H100` (an H100 80 GB card is available; Qwen3.8-27B and Gemma-4-31B run on it, the 7–9B
   models on L40S, section 10) or `none`. With `none`, every model in `MODELS` that needs an 80 GB card is reported as
   "not run (hardware)" and is not replaced by another model (section 8).
2. `MODELS`: `four` (Gemma-4-31B, Qwen3-8B, Llama-3.1-8B, Qwen3.5-9B) or `seven` (adding Mistral-7B, OLMo-2-7B and
   Qwen3.8-27B; section 8).
3. `ITEMS`: `96` (the 96 items with stored LS scores) or `128` (adding items 97 to 128 of `items_evaluation.jsonl`,
   never scored by any model; about +33% evaluation cost).
4. `AUDIT_FEED`: `yes` or `no`, whether greedy open-history generations are passed to the blinded human audit. With
   `yes`, the export follows implementation clarification 22.
5. `BUDGET_GPUH`: the GPU-hour ceiling for the study (smoke, practice and evaluation of every model, including loading),
   and `QUEUE_ORDER`, the order in which the models of `MODELS` are run. A model whose scores are not complete when the
   ceiling is reached is reported as "not run (budget)", which is neither a gate failure nor a null result; its partial
   scores are kept and not read. A model whose scores are not complete when a calendar or authorization limit stops the
   study is reported as "not run (access)" (implementation clarification 23), likewise neither a gate failure nor a null
   result.

**Analysis for every allowed value.** The estimands, gates, margins, readings and rules of sections 6 to 9 are the same
for every value. Holm is applied within each model over its own family (7.1), so it does not depend on `MODELS`,
`ITEMS` or on which models are run. The summary-sentence rule of 9.7 is unchanged: a sentence about "the models" needs at
least four assessable models for that family, all in one category, and with four models run all four must be assessable;
a model that is "not run (hardware)", "not run (budget)" or "not run (access)" counts as run but not assessable for
this rule, so with
`MODELS` = `four`, any such model rules out a sentence about "the models". With `ITEMS` = `128`, every estimand and test
uses all 128 items; the bridge check (6.5) uses the 96 items with stored LS scores. The sizing tables of 7.5 and the cost
figures of section 10 are computed for 96 items; with 128 items they are the binding minimum (detectable sizes can only
shrink, cost grows by about a third). `AUDIT_FEED` changes no estimand, gate, reading or rule of this note.

**When the analysis runs.** No contrast of any model is computed until every model in MODELS has complete scores or is
'not run (budget)' or 'not run (access)'; the analysis then runs once. (A model that is "not run (hardware)" counts as settled for this rule.)

**Changing a value.** Before the smoke, a value changes only by a new, re-tagged version of the addendum with a dated
reason; the earlier tag stays. A change after the smoke is a logged deviation recorded before any contrast is seen: a
dated entry in this note's deviation record (section 13) and in `notes/deviations.md`, with the old value, the new value
and the reason, committed with the updated addendum under its own annotated tag. All values are final once the first
contrast is computed; a run under other values is reported beside the original as a deviation and never replaces it.

The reduced condition set, the new card announced-random prompt type, keeping the label in evaluation and the automatic
reply-set rule are part of the design and not open; the addendum cannot change them, nor any gate, margin, estimand or
rule of this note.
