# EXP3 implementation report (2026-12-20)

What exists for the freeze of design `EXP3_alfworld_question_free_feasibility.md` (Section 13 checklist), what was
clarified in the note, what the owner must decide before the freeze tag, and what can only be checked on the
cluster. No model was loaded; every score in the tests is a mock or a stored yes/no score. Nothing is committed.

## Code (`wf/research/ds_pa/`)

| Module | Role |
|---|---|
| `exp3_params.py` | parses and validates the addendum `EXP3_parameters.md` (five keys), sha256, closed GPU list, `canonical_gpu` |
| `exp3_prompts.py` | question-free prompts per condition, leakage guards, bridge prompts, score keys |
| `exp3_readout.py` | the four readouts from one pass ($L_F$, $L_R$, S-full, S-pair), G0 token check, generation consistency, G2 classifier, verb templates; the torch scorer `QFScorer` |
| `exp3_bridge.py` | yes/no bridge sampled only from stored shards of the run's GPU type |
| `exp3_stats.py` | joint bootstrap with refit thresholds, envelope, leave-one-game-out, jackknife, verdict categories; design constants incl. `SECONDARY_FLOOR` (unset) |
| `exp3_gates.py` | G0 to G2 and the secondary-readout qualification |
| `exp3_decide.py` | tables 11.1 and 11.2, format sensitivity, attribution |
| `exp3_analyze.py` | the analysis driver: completeness and budget records, primaries, secondaries, decisions; metrics.json, report.md, SHA256SUMS |
| `exp3_score.py` | the scorer job: stages smoke, 1, gates (CPU), 2; resumable parts; refusals by exit code |
| `exp3_mockqf.py` | deterministic stand-in for `QFScorer` used only by `exp3_score --mock` (refused on the cluster) |

Job scripts: `pace/research/EXP3_env.sh`, `EXP3_score.sbatch`, `EXP3_gates.sbatch`, `EXP3_analysis.sbatch`,
`EXP3_submit.sh`. Cluster paths come only from `EXP3_BASE`, `EXP3_PY`, `EXP3_HF`, `EXP3_STORED` and
`EXP3_GPU_ARGS_<TYPE>`; no usernames. Checked with `bash -n` only (they have not run).

Documents: `EXP3_parameters.md` (documentation of the keys; deliberately no json block, so nothing runs),
`EXP3_RUNBOOK.md`, design note Section 16 (clarifications C1 to C15) and a revision-record entry.

## Tests (Section 13), CPU environment

`tests/research/test_exp3_prompts_readout.py` (tests 1 to 5, 12, 13, 15 parameter part), `test_exp3_stats.py`
(6, 9, 10), `test_exp3_decide.py` (8), `test_exp3_gates.py` (11 gate part), `test_exp3_analyze.py` (7, floor
table, 15 analysis part, the `SECONDARY_FLOOR` refusal, mock rows refused without `allow_mock`),
`test_exp3_score.py` (15 scorer part, 11 scorer part, 14). After review round 2 (2026-12-20): 128 passed, none skipped (228 s); the 17 ds_pa baseline tests pass. Earlier full run (2026-12-20):
105 passed, none skipped (146 s); the 17 ds_pa baseline tests pass in the old environment. Test 5 ran locally on a small cached model (SmolLM2-135M-Instruct, fp32 CPU) only.

What the scorer tests establish, by value: no or invalid addendum, a model outside MODELS and a changed item file
exit 2; a card of another type or an unknown card exits 6; a failing token check, head check or generation
consistency exits 5 (the consistency case stops after the first candidate and lists the violations with gaps);
the run metadata and smoke record carry the addendum sha256; Stage 1 sharded 0/2 and 1/2 covers every development
candidate once, the bridge matches the L40S shard only, and the gates stage passes on a competent mock; the gates
stage exits 8 when Stage 1 is incomplete; Stage 2 exits 7 without gates, with gates of another addendum, with an
off-format true-task condition, and with an incompetent mock; a time-limit stop (exit 3) followed by a crash
between rows and done marker and a torn line resumes to exactly the uninterrupted rows, each key once; a
condition subset followed by a full run scores only the remaining conditions; the analysis reads the scorer's
layout only with `allow_mock`.

## Owner decisions before the freeze tag (applied 2026-12-20)

1. **C1** secondary size floor: `half_yesno_same_estimand` (`exp3_stats.SECONDARY_FLOOR`).
2. **C16** criterion 4 and verbs without a template: `nonmatch` (`exp3_gates.C4_UNTEMPLATED`), the literal denominator.
3. **C18** direction in Section 11.3: `primary_estimate` (`exp3_decide.ATTRIBUTION_DIRECTION`).
4. **C21** (design change of Section 11.3): explanatory attribution only for a primary with an established shift
   ("survives" or "opposite direction"); for "no material change" or "not determined" the contrasts are reported
   under `contrasts_not_attributing`, labelled as attributing nothing, and both statements are `null`. Test 16.
   For an eligible primary the statements are `"licensed"`, `"not licensed"` or `"not assessable"` (review M1,
   2026-12-20); test 17 covers the wiring end to end.
5. **C4** kept (a complete model with a budget mark is refused, exit 3); **C19** confirmed (only gate booleans
   public; every share and count sealed), re-verified by a new test under the shipped constants.
6. **Addendum**: proposed values written in `EXP3_parameters.md` as an unread draft (four models, SWAPPED yes, L40S
   and H200, 18 GPU-h, allocation not verified); the tagged json block is written only after the freeze tag.

The constants still refuse (exit 4) if reset to `None` or an unknown value. The design is not frozen: the cluster
checks below and the independent review of the C21 change (note and code) come first.

## Cluster-only checks (before the freeze tag where marked)

- **Before the tag:** test 5 (one-pass equivalence: prompt+tail pass against prompt-only pass, greedy first id equals
  the scored argmax, float32 head check) on the pinned stack (torch 2.14.1+cu126, transformers 5.23.0) with the
  study models. Locally only transformers 4.51.3 / torch 2.2.2 CPU and a 135M model were available.
- **Before the tag:** G0 token check with the study tokenizers (single first id of `Nothing happens.`, ids of `You`
  and the six openings constant across prompts), for each of the four models, including Gemma-4-31B-it's
  generation suffix. The local cache has none of the study tokenizers.
- At smoke: `DSRModel` loading and the node-local weights path for each model; `canonical_gpu` on the real device
  names and memory; `SLURM_JOB_END_TIME` availability (otherwise `EXP3_LIMIT_S` must match the time limit); the
  pinned-stack assertion; the self-resubmission of a time-limited job; the job scripts as a whole.
- At smoke: **the bf16 near-tie risk (open).** The generation-consistency check could stop a job on a near-tie just
  above 1e-3 nat between the cached generation pass and the uncached scoring pass. The runbook says what to look for
  (violations with small `first_gap` and `top2_gap`) and that only the owner may decide what follows.
- The yes/no bridge against the stored shards on the real card (expected to match within the head tolerance only on
  the stored shards of the same GPU type).

## Deviations from the specification and open points

- None of substance. The clarifications are listed in note Section 16 with their supporting lines.
- Review round 2 (2026-12-20): the gates file and stdout carry gate booleans only (Section 6 allowed the shares;
  C19 revised); the smoke record and run metadata keep only the two gaps of a consistency violation, details sealed;
  a final G0 failure gets `g0_not_assessable_<model>.json` (`--stage g0final`, C20) and is never "not run (budget)";
  C16 and C18 became design constants with refusals (exit 4) when unset; the owner fixed them on 2026-12-20
  (`nonmatch`, `primary_estimate`), and they still refuse if reset to `None` or an unknown value. See the review
  file's "Response round 2".
- Review of the pre-freeze decisions (2026-12-20): statements of an eligible primary are `"licensed"`,
  `"not licensed"` or `"not assessable"` with reasons (M1); the record and report name the shift explained (m1);
  test 17 adds the end-to-end readout and verdict wiring of the attribution (M2) and the leave-one-game-out
  condition of "opposite direction" (M3). No rule changed. Note Section 15 lists every item.
- The analysis tests depend on the stored yes/no scores in the archive and skip without them.
- The job scripts are untested beyond syntax.
