<!-- Independent method-and-code review of the practice scoring at 625ae20, saved verbatim. -->

# Independent review: X34 practice scoring (research/X34-design at 625ae20), 2026-12-12

## What I did

I read the practice design note, the deviation log (X34-D1 to D3), the partition, builder, scorer, readout, BabyAI and τ builders, both sbatch scripts and the tests. I then checked the claims myself instead of taking them from the code.

- **Rebuild.** I rebuilt the practice file from a clean export of 625ae20 into scratch. It reproduced SHA-256 `b6eb73fa…` exactly, and the build report is byte-identical to the committed `notes/research/x34_practice_build_report.json`.
- **Tests.** I ran `tests/test_x34.py` on the export: 37 passed.
- **Labels and structure.** I re-checked every practice item: labels, the text-only checkers, the engine fields and the pair structure.
- **Few-shot examples.** I checked the X3 example users and orders and the X4 example worlds, using world fingerprints, against both the practice partition and the evaluation files.
- **Mock run.** I ran the practice file through the scorer and the readout in mock mode for Qwen and OLMo.
- **Prompt lengths.** I measured OLMo and Mistral prompt lengths with the public tokenizers.
- **Power.** I simulated how often the set-aside rule is triggered at realistic competence levels.
- **ICE (read-only).** I checked that X2's stored scores cover the identity items, that the serve2 versions and model weights are present, and what the earlier X34 jobs did.

No item from an evaluation population can reach the scorer, and I found nothing that would crash the job or let the gate pass wrongly. The problems are in the record and in the design's use rules. Some of these do not affect the practice job itself, but they do affect whether the evaluation population stays clean, or whether practice competence can steer the later choice between constructions.

---

## BLOCKER

### B1. The X3 evaluation file on record still contains every X3-designed practice item

**Where.**
- `notes/research/x34_runs.md`, line 12, names `items_x3.jsonl` with SHA `eddcb156…` (439 pairs) as the X3 item file.
- That file sits in `/storage/ice1/2/1/gmat3/research/X34/items/`, the folder the practice file will be copied into.
- `pace/x34_cpu.sbatch` uses it by default for tokcheck.
- The practice build report does not record which evaluation files the disjointness check ran against.

**Why it matters.** X34-D3 removed the 50 practice users from every evaluation builder, and the rebuilt evaluation file (`e3d6b5c2…`, 395 pairs, 269 users) is disjoint from the practice items. But the file the run record still calls "the X3 item file" is the pre-D3 build. I loaded it locally (`x34build/v2/tau/items_x3.jsonl`, same SHA as on ICE): it holds 29 practice-partition users and all 88 X3-designed practice items, with identical item hashes. If anything later scores the file the record points to, practice items end up in the evaluation population, which the owner's ruling forbids.

The design claims that the practice items are "disjoint from every evaluation set, checked by hash". That claim cannot be audited, because the report records counts but not the hashes of the evaluation files compared:
- X3 designed was checked against `e3d6b5c2…`;
- the X3 symmetric candidate against `30960d5a…`;
- X4 against `202fd07f…`.

**Fix before the freeze.** This is record-level work, minutes long:
- add the three evaluation-file SHAs to `practice_build_report.json`, the design §2 and `x34_runs.md`;
- mark `eddcb156…` as superseded (contains the practice partition), and rename or remove it on ICE;
- point the CPU sbatch's default tokcheck files away from it.

**Verify.** Load `v2/tau/items_x3.jsonl` and count users for which `practice.is_practice_user` is true (29), and item hashes shared with the practice file (88).

---

## SHOULD-FIX

### S1. The rule for setting a candidate aside treats "no evidence of competence" as "evidence of no competence", and it is badly underpowered for the X3 symmetric candidate

**Where.** Design §6: a candidate is set aside "only if no model's interval excludes 0.5", and that case is "reported as a result: the models cannot read the bound state".

**Why it matters.** I simulated the readout's own `_boot_auc` on the real cluster structure of the practice items. For the X3 symmetric candidate (22 pairs, 15 users, only 6 of them in the delivered family), the interval's lower bound exceeds 0.5 in only:
- 45% of runs for a model whose true AUC is 0.65;
- 68% at 0.70, which is the frozen competence threshold.

The median interval width is about 0.27. X3 designed (44 pairs) reaches 94% at 0.70, and X4 crossed (120 pairs) about 100%.

OLMo is not run on X3, so only three correlated models can save the candidate. The X3 symmetric candidate therefore has a material chance of being set aside on sample size alone. The asymmetry favours the designed construction, the opposite of the owner's stated priority. Even when the rule fires, "cannot read the bound state" says more than the data can.

**Fix.**
- Set a candidate aside only on positive evidence of incompetence, for example when every model's upper bound is below 0.70.
- Label the case where the interval includes 0.5 but the upper bound reaches 0.70 as "not determined (practice set too small)", and refer it to the owner.
- State the power figures in §5.

### S2. Practice competence previews the frozen claim-set gates, and the use rules leave room for it to steer decisions

**Where.** Design §6, the "May / May not" list. Also `x34_crossenv_rules.md` §4. That section's exclusion rules are:
- a competence gate: neutral-line AUC of at least 0.70 on the primary population, applied per family in X3;
- an R2 validity gate on the yes-plus-no mass;
- a non-degeneracy rule.

The practice readout computes exactly these quantities, under the same names, and its table header cites "X1's competence criterion is 0.70".

**Why it matters.** Whichever construction becomes primary is the population those gates are applied to. Practice readings per construction therefore show in advance which models would pass, and so the claim-set size and the outcome's "single model:" labelling, under each choice.

The construct-validity review the owner asked for has not happened yet. Its question 2 (`x34_constructions_2026-12-12.md` §5: "does binding … add a difficulty that changes the construct?") is the one the practice AUCs answer most directly, so the review would be read after the numbers.

The "May not" list forbids choosing a construction "because it shows more competence". It does not forbid changing any of these in response to practice readings:
- the prompt;
- the few-shot examples;
- the readout form;
- construction parameters (band quotas, path-length limits, cue rules);
- the model panel.

**Fix.**
- Extend "May not": no change to models, prompts, examples, readouts, thresholds or construction parameters on the basis of practice competence, yes/no mass or positive shares. Only an I1 to I5 failure licenses a change.
- Do one of the following before the practice section of the readout is opened:
  - freeze the construct-validity review's criteria and decision rule;
  - or complete the review blind to the practice section. For example, let the readout job write `gate.json` with the practice part in a separate file that is opened after the review's verdict is recorded.
- Drop the 0.70 reference from the practice table.

### S3. Predictions P1 and P2 and the outcome table use point estimates, the readout computes no difference interval, and the comparisons are confounded

**Where.** Design §5 says "differences are reported with their intervals". `smoke_readout.practice_readings` gives only per-part AUCs.

**Why it matters.** The table's rows ("below designed", "equal to or above") are decided by point estimates on 22 to 120 pairs. It then attributes the result to cues ("its designed-item competence may rest on cues"; "the cues did not carry…"). The comparisons differ in more than cues. In the practice build:

| Quantity | X4 crossed | X4 designed |
|---|---|---|
| History steps, median | 18 | 6 |
| Prior steps, median | 15 | 2 |
| History characters, median | 4,080 | 1,434 |

The crossed build applies no band quotas. In crossed items the failure's front cell holds an object, whereas in designed failures it is always empty and in designed successes always occupied, so "something is in front" decides the designed label outright.

For X3, the symmetric part has 16 pending and 6 delivered pairs against designed's 26 and 18, and its 15 users are a subset of designed's 29. A lower AUC on X4 crossed is therefore not identified as cue removal.

**Fix.**
- Add a cluster-bootstrap interval for the AUC difference between designed and candidate: resample users jointly for X3, since the users overlap; resample independently for X4, since the worlds are disjoint.
- Report AUC by history-length band, or at matched prior steps.
- Reword the outcome-table readings as descriptions and list these confounds beside them.
- State how P1 to P3 are scored (on the difference interval, not on point estimates).

### S4. The X4 seed partition is a convention, not a guard

**Where.** `babyai.build_level`, `babyai.build_crossed` and `babyai.main` (`--seed-offset` accepts any value). Also `practice.py`'s docstring ("a range no evaluation … builder uses").

**Why it matters.** X3 is enforced in code: `population_users` defaults to "evaluation". X4 is not. Nothing stops an evaluation or crossed build from using offsets in the 4,000,000 to 4,999,999 range; the crossed test itself builds at 4,600,000. A future crossed evaluation build needs a new offset, and none is reserved.

Disjointness by world fingerprint was checked only against today's X4 test file. Neither the future evaluation builders nor the main scorer (M10, not yet written) is required to refuse practice users, seeds or fingerprints.

**Fix.**
- In `build_level` and `build_crossed`: refuse practice seeds unless the tag is "practice", and refuse non-practice seeds when it is.
- Reserve a seed range for a crossed evaluation build.
- Add a binding rule to the deviation log, with a test: every future evaluation build excludes practice fingerprints, and the M10 scorer refuses any item that `practice.is_practice_item` or the practice user list matches.

### S5. Run the tokenization check of the practice file first, and make the GPU job depend on it passing

**Where.** Design §7 lists "a CPU tokenization check of the practice file" without fixing its order. The CPU sbatch's default files are the evaluation files, and the practice file needs `X34_TOK_FILES=practice_items.jsonl`.

**Why it matters.** I counted message tokens plus a per-message overhead with OLMo's public tokenizer. OLMo's longest X4 crossed prompt comes to about 3,870 tokens, against the limit of 4,032 that I4 enforces (4,096 minus 64). The median is about 2,590. Crossed histories are about three times as long as the designed ones that the previous tokcheck measured (designed maximum 3,609).

If the estimate is off, I4 fails for OLMo after the GPU time is spent. Resubmitting would exceed the 1 GPU-h cap.

**Fix.**
- Submit tokcheck with `X34_TOK_FILES=practice_items.jsonl`.
- Submit the GPU job with `--dependency=afterok:<tokcheck>`; tokcheck exits with 1 on failure.
- Write the exact commands into `x34_runs.md`.

### S6. The run record is stale about the identity smoke

**Where.** `x34_runs.md` records jobs 7688524 (GPU smoke) and 7688526 (readout) as submitted, with 0.34 GPU-h reserved. `sacct` shows both CANCELLED at 0 elapsed; only tokcheck 7688525 completed. There is no `X34/smoke/` directory on ICE. The practice design calls the identity part "the identity smoke … unchanged", which reads as if it had already run.

**Why it matters.** The identity check has never run. This job is its first execution, so I3 is a real gate here, not a re-confirmation. The record should say so before the freeze, and the 0.34 GPU-h reservation should be released or reconciled against the 1 GPU-h cap.

---

## MINOR

1. **The scorer's guard checks only metadata.** `_allowed` and `is_practice_item` read the practice flag and the user or seed fields, and `item_hash` covers neither user nor world. An evaluation item with edited `user`, `game_id` or `world_seed` would pass the guard; the test even constructs one. The real protection is the pinned SHA plus the build-time hash check. Cheap extra checks:
   - the X3 user id appears in `history_text` (it always does, via `get_user_details`);
   - the X4 `game_id` equals `level/seed`;
   - optionally, refuse item hashes that appear in the recorded evaluation files.
2. **`X34_MODELS` in the GPU sbatch accepts any model in `x1.chat_models()`.** Restrict it to the four models, since option A is deferred and kept out of the primary panel.
3. **Stale docstrings.**
   - `score.py`'s module docstring and smoke description still say X3 and X4 items are refused "until the owner rules".
   - `smoke_readout.py`'s docstring says it reads no X3 or X4 score.
   - `readout.md` is titled "identity smoke".
4. **`tau_items.main(OUT, "practice")` uses evaluation file names.** It writes `items_x3.jsonl`, `reserve_x3.jsonl` and `fewshot_x3.json`. Name the outputs by population, as `tau_symmetric` already does.
5. **Stale build log.** `x34build/v3/practice.log` ends with SHA `eccf6b6e…` from an earlier build with identical counts. The authoritative file is `b6eb73fa…`, which I reproduced from 625ae20. Note which build counts.
6. **Bootstrap coverage and families.**
   - A percentile bootstrap over 15 clusters (X3 symmetric) is likely to undercover; call the intervals approximate.
   - The frozen X3 competence gate applies per family. The practice readings pool the families, and the symmetric candidate has only 6 delivered pairs, so practice cannot speak to the per-family gate.
7. **Tokcheck pins nothing.** It hashes each file as it reads it, so a wrong file would not be caught. The readout and GPU paths are pinned.
8. **Queue priority.** `--nice=1200` ranks X34 above A2, B and X-probe (1,500) and X2 (2,000) in the agreed tiers, where X34 is not listed. Confirm with the coordinator.
9. **"No rules-stated prompt" needs a sentence.** X3 and X4 prompts always carry the frozen τ and BabyAI paragraphs, as the design intends. Design §3's "no rules-stated prompt" refers to X2's rules arm. Say so, and note that the engine audits required by `x34_crossenv_rules.md` §2 ran on every practice item with 0 mismatches and 0 uncovered steps. Otherwise a reader may think the job contradicts X34-D1 and X34-D2.

---

## Checked and found sound

**(1) Partition and disjointness**
- The 50 practice users come from a SHA-256 ranking with a fixed seed string; the seed range is 4,000,000 to 4,999,999.
- No model has scored any X3 or X4 item, so nothing about the partition can depend on an outcome; only build yields were seen.
- Practice items against the rebuilt evaluation files share no users, orders, item hashes or histories, and no world fingerprints. X3 symmetric was also checked against the designed evaluation set.
- `population_users` excludes the practice users from the X3 designed, symmetric, reserve and example builds. The rebuilt X3 evaluation set is 395 pairs from 269 users, and the symmetric set 154 pairs, as D3 states.
- X4 evaluation seeds run from 1,000,000 to 1,000,330. The practice designed and crossed worlds do not overlap each other.

**(2) Scorer guard**
- Arms are fixed in code to the neutral reply score and the neutral yes/no question; there is no CLI argument for arms, and other arms raise `ArmRefused`.
- `require_identity_items` runs after the SHA-checked load and before any weights load. It refuses evaluation items, forged practice flags, X2 items without the X2 prompt, and the rules prompt.
- The readout refuses any other arm and any item that is not allowed.

**(3) Items**
For all 492 practice items:
- every twin is labelled success and every failure is labelled failure;
- the text-only checkers agree with the labels, and so does the engine field;
- no pair is incomplete.

In X4 crossed, all 60 worlds give 4 items, with two histories that each appear once as success and once as failure, and one object in front in every last view. In X4 designed, the front cell is occupied in every success and empty in every failure. The examples are also outside the partition and the evaluation items:
- The X3 example users (ava_nguyen_4072, chen_brown_8075, daiki_silva_2903) and their orders are neither in the practice partition nor in the evaluation items. The few-shot file is byte-identical before and after D3 (`9c2a06…`).
- The X4 example worlds (seeds 2,000,000 to 2,000,004) are outside the partition, with no shared fingerprints.

**(4) Readout**
- **AUC direction.** The AUC is one minus the probability that a failure outscores a success, with ties counted as one half. That is correct.
- **Bootstrap.** Users (X3) and worlds (X4) are resampled with replacement, and the two pairs of a crossed world share their cluster.
- **Gate criteria.** I1 uses a set-equality test on the finite scores, so a missing or non-finite score fails. I3 requires every identity item to exist in X2's stored scores. I4 enforces the 64-token margin. I5 checks for a real run, the item SHA, the commit and every item hash.
- **OLMo.** OLMo is skipped on X3 in both scoring and readout; confirmed in the mock run.
- **Fails closed.** A model that never ran, a truncated file or an arm outside the neutral pair fails or is refused.

**(5) Job scripts**
- Freeze-tag pattern, clean-tree check, pinned item SHA, 0:55:00 limit, `--no-requeue`, L40S constraint, offline weights cache.
- The four models; a failure in one model does not stop the others.
- The stack assertion matches serve2 (torch 2.14.1+cu126, transformers 5.23.0); all four model snapshots are cached.
- X2's stored neutral-line scores cover all 80 identity items, both arms, all four models, with no conflicting duplicates.
- No earlier score directory exists that a resumed run could collide with.

**Runtime.** X2's TextWorld run did about 11,000 tokens per second on an L40S with a 47-second load. On that basis this job needs about 28 to 40 minutes, inside 55, with a moderate margin.

**(6) Scope and design structure**
- Only the neutral line is scored, so no treatment contrast can be computed.
- The use rules forbid touching the evaluation populations.
- The gate covers infrastructure only.

These parts of the design are sound; the gaps are those in S1 to S3.

**Bottom line.** Fix B1 and S5 (records and job ordering) before freezing. S1 and S2 should be fixed in the design text before any practice score is read, because they decide whether practice competence can steer the choice between designed and cue-balanced constructions. S3, S4 and S6 can go in the same revision.
