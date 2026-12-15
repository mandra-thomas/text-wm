# Independent review: conditional follow-ups package (FU-SBM, FU-LSM, FU-NREG), commit a1939a6

**Verdict: ready after fixes.** One blocking finding (an unbounded sentinel value that FU-NREG's mean-based contrasts
would average). Ten major findings, mostly about what the readings can mean and how they relate to the frozen
studies' readings. All of them can be fixed before the freeze, without any score.

Reviewer scope: methods and implementation, read-only. Nothing was run on a cluster. No result, score, gate output
or analysis output of PA-SB, LS, natcons or ES-v2 was opened. The only exceptions are text already committed in their
design notes: the smoke timings and the natcons archive disclosure.

## What was checked, and what held

These checks passed, and the findings below are what remains.

The frozen-file blob hashes were recomputed two ways:

- with `git rev-parse <tag>:<path>` against each frozen tag;
- with `git hash-object` on the working tree.

All 31 files match, and each tag resolves to the `tag_commit` recorded in `frozen_files.json`. The study code and data
directories at HEAD are byte-identical to their tags:

- `wf/research/sb`, `wf/research/ls`, `wf/research/natcons`, `wf/agent_harm` and `data/natcons`;
- PA-SB's, LS's and natcons's PACE scripts.

The only post-tag change to a frozen study's files is PA-SB's design note (commit 07dff20, docs only, outside this
package).

The three prediction texts hash to the SHA-256 values in `predictions.json` and in section 5.5 of the note. The test
suite passes: `PYTHONPATH=. ../../../.venv/bin/python -m pytest -q tests/research/test_fu.py` gave 17 passed in 40 s.
The unit counts in the note match the code:

- FU-SBM: 26 units per item; 4,512 practice and 31,200 evaluation units per model.
- FU-LSM: 122 prompts per evaluation item and 110 per practice item.
- FU-NREG: 11,248 base and 3,119 contrast units per model.

No code path writes outside `FU/runs/<study>/`. The new arms change only what they claim, as checked against
`wf/research/sb/prompts.py` and `wf/research/ls/build.py`:

- the failure-polarity question replaces only the outcome question;
- the card lines replace only the task line;
- LS belief prompts cut LS's own prompt at the action line or the question line.

Gate ordering is structurally contrast-blind in all three studies:

- practice and base units contain no goal contrast;
- evaluation and contrast units are scored only after an atomically written gate for the same commit.

The ES-v2 and natcons outcome tables in the note match ES-v2 §6.4 (`origin/research/ES-v2-design`) and natcons §6.5
and §11.3. The LS overall labels match `wf/research/ls/analysis.py:282-293`.

On question 1 (conditioning on unseen results): no code reads a result, score or analysis file of the four studies.
FU-LSM rebuilds LS's items itself and checks them against LS's frozen item and prompt hashes. FU-NREG reads only the
committed states file, which carries replay labels and no world-model score (checked: its keys are `cands`, `stress`,
`history_text`, etc.).

FU-SBM opens exactly two things under the PA-SB root (`sbmech.py:139-153`):

- `items/`;
- `gates/cue_gate.json`.

The cue gate is written by PA-SB's CPU build from surface heuristics on the items alone (`wf/research/sb/cues.py`; PA-SB
design §4 and §8, step 1), before any model runs. It carries no model output and no contrast. Reading it is
acceptable, and it is the same check PA-SB's own scorer makes (`wf/research/sb/score.py:57-60`).

The wording of the note and the thresholds are copied from frozen designs or prior committed evidence, not from any
running result. Two disclosures are needed (finding 12).

---

## Findings

### 1. [blocking] FU-NREG averages natcons's −1000 sentinel into its mean contrasts

**Evidence.** natcons's scorer returns `L_raw = -1000.0` when the log-probability of "Nothing" rounds to 0 in float32
(`wf/research/natcons/wm_models.py:177-181`). That happens through `quant(-inf)` raising OverflowError. In float32,
`log_softmax` returns exactly 0 for the top token once every other token is about 17 nats or more below it, which is
plausible for a confident "Nothing happens." on a settled failure.

FU-NREG takes `L_raw` as is (`nreg.py:172-173`). It also clamps any remaining infinity to ±1000 (`nreg.py:221-224`).
So G0's finiteness check always passes (`nreg.py:269`). The item then enters as a ±1000 value in three places:

- `D = aware − blind` (`nreg.py:309`);
- `Dsw` (`nreg.py:310`);
- the ratio rule (`nreg.py:315-339`).

**Failure scenario.** One registered contents failure has a blind score of −1000 and an aware score of −18. Its `D`
is then about +982. N1's mean over about 200 registered items rises by about 5 nats. N1 reads "persists", N2 cannot
read "smaller", and N3 is distorted.

natcons's own analysis is decision-level (thresholded), so the sentinel is harmless there. Here it is not. Whatever
rule is chosen, it cannot be chosen after the scores are seen.

**Fix.** Pre-specify the rule now:

- record a `clamped` flag per row, taken from the scorer's dict;
- either drop clamped items from the analysis and count them in G0 (for example, G0 fails above 1% clamped), or clip
  every log-odds at a fixed bound, say ±20 nats, before differencing, and report the number clipped.

The same clip is worth applying in FU-SBM and FU-LSM. Their scores are finite two-token differences, but they are
unbounded.

### 2. [major] FU-SBM's S3 and FU-LSM's L1 re-read the frozen studies' own question on the same items with a different rule; how the two readings relate must be fixed in advance

**Evidence.** The two follow-ups score the same items as the frozen studies, and part of the same prompts:

- FU-SBM scores PA-SB's own evaluation items (its first 120 worlds; `sbmech.py:172-175`). Its `O|aligned`,
  `O|swapped` and `O|neutral` units are byte-identical to PA-SB's prompts (`test_fu.py:56`).
- FU-LSM scores LS's own 128 evaluation items and LS's own outcome prompts (`lsmech.py:114-128`).

S3 asks PA-SB's R_fail question ("does the goal effect remain on registered failures?") with a different rule:

- PA-SB's R_fail uses a stratified ratio to the unregistered effect against 0.2, with one-sided p (PA-SB design §10;
  `wf/research/sb/analysis.py:415-430`).
- FU-SBM's S3 uses an unstratified mean tested against 0, with a ±0.25 nat equivalence margin and two-sided p
  (`sbmech.py:375`, `common.py:205-219`).

L1 is likewise LS's P3 restricted to registered items. Section 8 of the note (lines 504-506) says FU-SBM "never replaces
PA-SB's readings". But nothing pre-specifies what is reported when S3 and R_fail disagree on near-identical data. The
owner's rule forbids re-thresholding a frozen analysis after inspection, and this is a re-threshold in practice, because
the follow-up will be read after PA-SB.

**Failure scenario.** PA-SB reads R_fail "vanishes": its ratio's 90% interval is below 0.2, from a registered effect of
0.15 nats against 2 unregistered. FU-SBM, on the same items, reads S3 "persists" (Holm p < 0.05 against 0). The paper
can then cite either. Finding 3 shows this case arises under a planted pure hint.

**Fix.** Write into the note and the predictions, before the freeze:

- PA-SB's R_fail (and LS's P3) is the registration reading of record.
- S3 and L1 are labelled "same items, different rule; not a replication".
- A fixed sentence states how a disagreement is reported.
- Better: also report PA-SB's own ratio rule on FU-SBM's data as a secondary, so that the comparison is visible rather
  than chosen.

### 3. [major] S3 (and N1's "persists" part) test against zero, so leakage of misclassified items reads "persists" under a pure hint; the power section does not discuss this

**Evidence.** In `notes/research/fu_power.json`, the cell "moderate ladder, hint" (0 nats on tracked pairs) reads S3
"persists (positive)" in 1 of 12 simulated studies, and S4 "moved beyond" likewise.

I reran seeds 100-111 of that cell with B = 200. The S3 estimates average about +0.03 nats, and seed 109 gives +0.16,
90% interval 0.06 to 0.29, Holm p = 0.025, so "persists". The source is untracked pairs that pass the pair rule by
chance. They carry the 2-nat hint effect into the "registered" set. With about 220 registered failures, a leak of that
size is significant against 0.

PA-SB's ratio rule would read the same data "vanishes", since 0.16 / 2 is below 0.2. The note's table reports
"persists 0.08" for this cell (line 394), but the reading bullets (lines 407-421) discuss only FU-LSM's false-sign
readings, not this false "persists".

**Failure scenario.** With real registration noise, which exceeds the synthetic noise, a hint-only model gives
"persists". That is read as E6 (residual distortion), the opposite of the truth.

**Fix.**

- Make S3's "persists" require both p < 0.05 against 0 and a lower bound of the registered-to-unregistered ratio above
  a pre-stated floor, as PA-SB does. Alternatively, report S3 as "persists (absolute)" beside the ratio.
- State in the power reading that false "persists" under a hint occurred in 1 of 12 simulated studies, and why.
- FU-LSM's L1 has the same structure, but its registration requires recall, state and outcome to be right in both
  histories, so leakage is smaller there. Say so, or apply the same rule.

### 4. [major] S4 ("outcome beyond inference") is confounded by object mention, and S4 and L2 compare goal shifts across questions on different log-odds scales

**Evidence.** The two questions S4 compares are not parallel:

- PA-SB's inference question names no object: "if the agent tried to put something it is carrying into the H, would
  the game carry it out?" (`wf/research/sb/prompts.py:66-69`).
- The outcome question shows the action, which names the goal object.

S4 is the outcome goal effect minus the inference goal effect on registered failures (`sbmech.py:376`). A positive S4
is therefore predicted by E4: the goal raises predictions only for queries that mention its object, which is exactly
the mechanism battery's Qwen pattern (CE-19). It is not specific to E6.

The note nevertheless reads "S3 persists with S4 positive" as E6 (lines 308-309). The card arm covers O and OF only,
not INF, so the confound cannot be removed inside the study.

Separately, both S4 and FU-LSM's L2 (`lsmech.py:271`) subtract goal shifts measured on two different questions.
Registered items sit at very different baseline log-odds on the two questions (beliefs saturate near ±4 nats, outcome
log-odds may not). So equal underlying influence can give unequal nat shifts. L2's belief question does name the
object, so its first confound is absent, but the scale issue remains.

**Fix.**

- Re-label S4's positive reading as "goal effect specific to the action-naming question; not separated from object
  mention (E4)". Drop the E6 interpretation, or add an INF-style question that names the object: "if the agent tried
  to put the W into the H...", under aligned and swapped.
- For S4 and L2, add a pre-specified probability-scale version, or a baseline-matched version (strata by
  neutral-line log-odds, as PA-SB's baseline sensitivity does). State that the nat difference alone does not establish
  "beyond".

### 5. [major] The decomposition shares in FU-LSM use asymmetric thresholds, which bias toward its own prediction 2

**Evidence.** The two shares that prediction 2 compares are cut at different confidence levels:

- "Recalled" needs only the right side, recall log-odds above 0, which is probability above 0.5 (`lsmech.py:242`).
- "State right" needs the state log-odds below minus ln 3, which is probability at least 0.75 (`lsmech.py:243`).

The "failed inference" share (recalled but state wrong, `lsmech.py:299`) therefore includes every item whose state
belief is correct but under 0.75 confident. The "failed registration" share counts only items whose recall is on the
wrong side.

FU-LSM prediction 2 says failed inference is more common than failed registration, so the asymmetry makes that
prediction easier to confirm. The prediction is also scored on point estimates with no uncertainty rule.

**Fix.**

- Use the same criterion for both: both at 0.75, or both on the side of 0.5. Report both versions.
- Score prediction 2 on the 95% interval of the paired difference of the two shares (item bootstrap), not on point
  estimates.

### 6. [major] Three predictions are negations satisfied by "not determined" or "not assessable", contrary to their own scoring rule

**Evidence.** Every prediction text says "'Not determined' or 'not assessable' counts as not confirmed". But three are
phrased so that those readings literally satisfy them:

- FU-NREG prediction 4: "N2 does not read 'smaller on registered failures'".
- FU-LSM prediction 6: "L3 does not read 'presupposition amplifies the goal'".
- FU-SBM prediction 3, first half: "the S2 reading is not 'about 0'".

N2's only readings are "smaller" and "not determined" (`nreg.py:367-369`), so prediction 4 can only fail by a
rejection. It is close to unfalsifiable as written.

**Fix.** Before hashing, rephrase each as a positive reading. For example:

- FU-NREG 4: "N2's estimate is above −0.25 nats with its 90% interval upper bound above 0".
- FU-LSM 6: "L3 reads 'no presupposition part'".
- FU-SBM 3: "S2 reads 'differs from both nulls (between 0 and 1)' or 'about 1'".

Alternatively, state explicitly that a non-assessable or non-determined reading leaves these predictions unscored.

### 7. [major] FU-NREG's N1 is described as "PA-SB's R_fail rule" but is not: the ratio is unstratified and resampled independently

**Evidence.** `ratio_rule` (`nreg.py:315-339`) draws the registered mean and the unregistered mean from two
independent bootstrap resamples of games (`nreg.py:325-328`). Registered and unregistered items come from the same
games, so this ignores their within-game covariance and gives a wrong interval for the ratio. The ratio is also
unstratified.

PA-SB resamples worlds jointly and forms the ratio from stratum-weighted registered and unregistered means
(`wf/research/sb/analysis.py:325-353`). At natural states, registration is likely to vary with the step bin. N2
stratifies; N1's ratio does not. The note says N1 is "PA-SB's R_fail rule" (line 375), and the code docstring says
the same (`nreg.py:317`).

**Failure scenario.** Registered items concentrate at late steps, where the goal effect is smaller for reasons other
than registration. The unstratified ratio falls below 0.2 and N1 reads "vanishes", which is a confound.

**Fix.** Resample games once per draw and compute both means from that draw. Use the step-bin strata with the frozen
weights, as N2 already does (`common.stratified_difference` can return R and U separately). Otherwise, stop calling N1
PA-SB's rule.

### 8. [major] The frozen-file check covers 31 named files, not the import closure, and the merged tree is a hybrid of the three tags

**Evidence.** `check_frozen` hashes only the listed files (`common.py:96-109`). Loading each runner's runtime path and
listing the repository modules it pulls in shows unlisted ones:

- For FU-NREG: `wf/scoring/prompts.py` (natcons's few-shot sets and world-model prompt, via
  `wf/decisionsim.py:45`), `wf/constants.py`, `wf/runs.py`, `wf/rq2.py`, `wf/analysis/*`, `wf/env/*` and
  `wf/scoring/logodds.py`.
- For FU-SBM: `wf/data/*`, `wf/sizes.py`, `wf/rq*.py`.

Several of these differ between the natcons tag and HEAD, because HEAD carries the PA-SB-side versions:

- `wf/scoring/prompts.py`: +25 lines;
- `wf/constants.py`;
- `wf/runs.py`;
- `wf/scoring/logodds.py`;
- `wf/families.py`.

I checked the prompt-relevant ones. The `wf/scoring/prompts.py` change is additive (a new `plain_text_prompt`). The
`wf/constants.py` change touches only the revision table, which natcons does not use (it pins revisions in its own
roster). So I see no current prompt difference. But "importing the frozen code unchanged" is guaranteed only for the
listed files. A later merge could change natcons's rendered prompts without tripping the check.

**Fix.** Choose one:

- For FU-NREG, hash a fixed sample of rendered prompts (for example the blind, aware, swapped and belief prompts of 20
  seeded items, for both models) at the natcons tag, using a temporary worktree. Commit those hashes and assert them in
  `cmd_score`. FU-LSM already does the equivalent through LS's `prompt_sha256`.
- Or generate `frozen_files.json` from the runtime import closure, restricted to `wf/`, and add every member.

### 9. [major] The claim that FU-NREG answers natcons's gate-failure row (NC-1) is not implemented

**Evidence.** For NC-1 (G0 or G2 failed), the note names "FU-NREG base phase: is the failure in registration (beliefs
wrong) or in application (beliefs right, predictions wrong)?" (line 212). But when FU-NREG's own G2 fails,
`analyse()` writes only "not assessable: gate absent or failed" for that model (`nreg.py:397-400`). No belief accuracy,
reported share or "reported but not applied" split is computed from the base scores, although those scores exist.
FU-NREG's G2 is close to natcons's G2, so a model that fails natcons's G2 will probably fail FU-NREG's too, and the
promised answer is then never produced.

There are also differences from natcons's G2 that the note does not state. natcons uses all working natural
goal-object candidates against natural and stress settled failures, with at least 50 of each (natcons §11.3).
FU-NREG uses 100 settled successes against stress failures, with at least 30 successes.

**Fix.** Add a pre-specified, contrast-free descriptive block that runs whenever the base phase is complete,
whatever the gate says:

- reported share and pair-rule registered share by reason;
- the share of reported but blind-mispredicted failures;
- the BG AUC.

State the G2 differences from natcons in section 5.3.

### 10. [major] FU-SBM's time limit rests on rates from LS's much shorter prompts; at PA-SB's own planning rate, the job does not fit

**Evidence.** The note budgets 0.05 to 0.09 s per prompt for FU-SBM (lines 312-313). The lower end is LS's smoke rate
(LS design §14). LS's prompts are a rules block plus a short history. PA-SB's prompts carry three TextWorld few-shot
examples and histories up to k8.

PA-SB's own planning rate is 0.12 s per pass for an 8B model on an L40S (PA-SB design §7, line 205). At that rate,
the 35,712 units per model take about 1.19 h, so both models need about 2.4 h plus two model loads. The usable window
is 2:30 minus the 10-minute stop margin (`FU_job.sbatch:26`), which is 2:20. The limit is hard-coded
(`FU_submit.sh:25`) and is not updated from the smoke rate.

**Failure scenario.** The main job ends partial. The one allowed resume is spent on normal operation, with no
headroom left before the 2026-12-16 21:00 deadline if anything else fails.

**Fix.** Choose one:

- derive the main job's `-t` from the committed smoke readout (seconds per unit × units × 1.3 + load), as PA-SB's cost
  helper does;
- or submit one job per model;
- or raise the sbmech limit to 3:30 and say so in the budget.

Also correct the 0.05 to 0.09 s assumption in sections 2 (SB-FMT) and 5.1.

### 11. [major] Several "best next step" counts and one equivalence in the note are wrong

**Evidence.** Section 7 says FU-SBM is the best next step for "six of nine PA-SB rows and two LS rows" (line 485).
Section 2's table names FU-SBM as the single follow-up only for:

- SB-NA, SB-O and SB-P;
- SB-G1 only as "then FU-SBM";
- among LS rows, only LS-3, as "plus".

The other counts are also off:

- "FU-NREG: every natcons row" (line 487): NC-7 explicitly proposes no GPU study.
- "FU-LSM: four LS rows" (line 489): it is LS-R, LS-2 and LS-3.

The NC-S row says the stress candidates "are exactly its failure items" (line 218). natcons inserts the take only at
the first state of each arrival (972 states in 118 games, natcons §11.3). FU-NREG uses all 1,556 states that carry one.

Section 2's summary of PA-SB omits that R_fail, R_succ and D_fail also need 30 *unregistered* items (lines 98-100).
The ceiling case, where few items are unregistered, therefore has no row of its own.

SB-NA's meaning, "E1 dominates" (line 108), overstates. PA-SB's pair rule also requires both members to predict the
outcome correctly under the neutral line. So a floor can come from failed application, not tracking. And SB-NA's
follow-up mentions "stated-condition arms", but FU-SBM's stated-condition readouts are descriptive only.

**Fix.** Correct the counts and the "exactly". Add the ceiling (too few unregistered) case to the SB-NA or SB-ND row.
Re-word SB-NA's meaning as "too few items both report and apply the state".

### 12. [minor] Two statements about what was read need qualifying

**Evidence.** The note says no "gate file, smoke readout ... of any of the four studies was opened" (lines 12-13).
That is true of the authoring, but:

- FU-SBM's runner opens PA-SB's `gates/cue_gate.json` (acceptable, see the top of this review);
- the FU-LSM and FU-NREG rate assumptions (lines 350 and 382) are LS's and natcons's smoke timings, read from their
  design notes' deviation sections.

**Fix.** Add one sentence naming both exceptions: a contrast-free item gate, and smoke timings committed in the design
notes.

### 13. [minor] Citation accuracy against the claims register

Most claim IDs check out:

- PC-65, PC-34 (AUCs 0.470, 0.595 and 0.589 in the order Llama, Mistral, Qwen);
- PC-63, CE-18 (1.11 and 1.01), CE-19, CE-20 and CE-14 (61% and 92%);
- PC-62, PC-25 (0.912, 0.057), PC-27 (0.691), PC-67 and CE-24;
- the W3 OLMo residual of 0.027 (PC-63 entry).

Exceptions:

- E2 cites CE-22 for "barely used a stated hiding rule" (lines 50-51). CE-22 is about goal against a matched house tag
  being not assessable. CE-23's evidence slopes of 0.207 and 0.162 are the closer support; cite CE-23 alone and quote
  them.
- Note that 0.470 is below chance, not "barely above chance".
- The Llama yes-shift of 0.747 (line 73) is PC-30 and is uncited.
- K-6 is paraphrased as "matched working actions move as much as failures wherever measured" (line 73). K-6 says the
  direction differs by item set, format and model. Use K-6's wording.
- "The CPU pre-work on research/paperA-gap-audit found no cell in which the effect grows with distance" (lines 44-46)
  has no register entry; label it as uncommitted, or cite a commit.
- FU-LSM prediction 5 says "(as LS's own P5)". LS's test P5 is goal minus label slope; the intended reference is LS
  prediction 5, which concerns P4. Write "LS's prediction 5 (on P4)".

### 14. [minor] The power section overstates certainty

**Evidence.** Each cell has 12 simulated studies, and 6 for FU-NREG. A 12-of-12 result has an exact 95% lower bound of
about 0.74, so "detected reliably" (line 409) is stronger than the simulation supports.

The planted conditions are favourable:

- item noise is chosen, not estimated (sd 1.5 for SBM, 1.0 for LSM);
- tracked items register cleanly (beliefs at ±4 nats).

Line 411 lists FU-NREG as reaching "vanishes" reliably, while line 418 says its cells are optimistic and do not show
real power. Those two statements conflict. The NANN sketch's "ratio interval of about ±0.15" (line 195) has no
computation behind it.

The bullets also omit the false "persists" under a hint (finding 3).

**Fix.** Report each share with its binomial interval. Say the cells show that the analysis recovers planted
patterns under clean registration and the stated noise. Remove FU-NREG from the "reliably" bullet. Mark ±0.15 as a
guess, or drop it.

### 15. [minor] FU-SBM's registration differs slightly from PA-SB's pair rule

**Evidence.** The rule's "predicts" part has a different readout in each:

- PA-SB: the neutral success question `O|neutral` (`wf/research/sb/analysis.py:161-162`);
- FU-SBM: when GP passes, the polarity-averaged content `(O − OF)/2` (`sbmech.py:326`).

Section 5.1 calls it "PA-SB's pair rule ... re-scored here".

**Fix.** Use `O|neutral` for "predicts", as PA-SB does. Or state the difference and report the PA-SB-identical rule as
a sensitivity.

### 16. [minor] FU-SBM's pre-scoring checks are weaker than PA-SB's

**Evidence.** `token_checks` (`sbmech.py:240-268`) measures context length on the first item of each kind. PA-SB's
`check_prompts` instead samples the longest histories (`wf/research/sb/score.py:129-162`) and also checks the
thinking-off ending, forbidden text and the thinking switch. OLMo-2's context is 4,096 tokens, and an over-length
prompt would be scored silently.

**Fix.** Call PA-SB's `check_prompts` (it is frozen code) or replicate its longest-prompt sampling and ending check.

### 17. [minor] Environment and GPU provenance

**Evidence.**

- FU-LSM does not assert LS's stack (torch 2.14.1+cu126, transformers 5.23.0; LS's `LS_gpu.sbatch:37`). It records the
  stack but does not refuse a different one.
- FU-LSM allows any of four GPU types, where LS's roster specifies `gpu-l40s`.
- A resume can land on a different GPU type from the first job. `lsmech.py:414-420` and `nreg.py:486-492` overwrite
  `run_meta.json`, so the first job's GPU is lost. FU-NREG's `timing.jsonl` rows carry no GPU name.

**Fix.**

- Assert the stack versions in the job, per study.
- Append each job's GPU to `run_meta` (as sbmech does at `sbmech.py:576`) and to every timing row.
- Pre-state that a mixed-GPU model is reported as such.

### 18. [minor] Atomic markers and analysis safeguards

**Evidence.**

- `write_atomic` renames without `fsync` (`common.py:29-34`). On a parallel filesystem, a crash can leave an empty file
  under the final name.
- `write_analysis` writes `report.md` before `metrics.json` and `SHA256SUMS` after it (`common.py:310-318`). A crash
  after `metrics.json` leaves no checksum file, and the "runs once" refusal then blocks a rerun.
- None of the three `analyse` paths re-checks:
  - the frozen files;
  - the prediction hash;
  - that `DONE.json`'s commit equals the gate's commit;
  - the score file's SHA-256 against `DONE.json`. sbmech and lsmech store the hash but never check it.
- `predictions_ok` compares the text with a hash stored in the same file (`common.py:122-124`). The real guard is the
  hash printed in the note, so also check against a constant.

**Fix.**

- Add `flush` and `fsync` before `os.replace`.
- Make `metrics.json` the last file written.
- Add the four checks to `analyse`.

### 19. [minor] Job-script edge cases

**Evidence.**

- `FU_env.sh:10` takes the tag from `git describe --exact-match --tags HEAD`, which returns only one tag. If a
  design-frozen tag and a deviation tag ever point at the same commit, the exec directory name may not match. PA-SB uses
  `git tag --points-at HEAD | grep`.
- `main` requires only that the smoke readout *exists* (`FU_submit.sh:57`), not that it shows `done`, `all_finite` and
  a plausible mass. A failed smoke cannot be resubmitted (`FU_submit.sh:50`).
- The analysis-only job holds a GPU for CPU work (0:30). This is acceptable under the ice-gpu-only rule; just note it
  in the budget.

**Fix.**

- Use `--points-at`.
- Have `main` check the readout's `done` and `all_finite` for every model.
- Allow one smoke resubmission, logged.

### 20. [minor] One test does not test what it says

**Evidence.** `test_nreg_gate_is_contrast_blind` (`tests/research/test_fu.py:212-217`) removes the aware rows before
calling `gate()` in both arms. So the gate never sees the altered aware scores, and the assertion holds trivially.
Contrast-blindness actually rests on the separate `scores_base.jsonl` file, which is a sound design. The test should
show it.

**Fix.** Pass the full rows, including the altered aware and swapped rows, to `gate()` in both calls.

### 21. [minor] Section 9 is a placeholder

`REVIEW_RESPONSES_PLACEHOLDER` (line 514) must be replaced by the findings and responses before the freeze tag. The
status paragraph (line 6) says this section exists.

---

## Summary of required changes before the freeze

The blocking fix is finding 1: pre-specify the handling of clamped scores in FU-NREG.

Of the major findings, four change readings or predictions and must be settled before any score exists, because
choosing them afterwards would be outcome-informed:

- finding 2: the relation of S3 and L1 to PA-SB's R_fail and LS's P3;
- finding 3: the "persists" rule;
- finding 6: the negated predictions;
- finding 5: matched thresholds in the decomposition and prediction 2.

Findings 4, 7, 8, 9, 10 and 11 are corrections to:

- interpretation (finding 4);
- statistics (finding 7);
- verification (finding 8);
- implementation (finding 9);
- cost (finding 10);
- the note's text (finding 11).

The minor findings can be fixed in the same pass.
