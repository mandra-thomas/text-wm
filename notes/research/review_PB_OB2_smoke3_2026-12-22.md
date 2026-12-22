# Review of PB-OB2 smoke 3 (contrast-blind Qwen3-1.7B-Base competence smoke), 2026-12-22

**Object.** Branch `research/PB-OB2` at `1c8c8fa`: `notes/research/PB_OB2_smoke3_design.md` (the design),
`wf/research/ob2/smoke3.py`, the `config.py` change (`git diff 9f592ef 1c8c8fa`), `pace/research/PB_OB2_smoke3.sbatch`,
`tests/research/test_ob2_smoke3.py`, and `notes/research/PB_OB2_design.md` section 6. Compared with the screen-2
review (findings B1 and B2) and with OB's trainer on `origin/research/origin-bridge` (`wf/research/ob/run.py`,
`wf/research/ob/config.py`, `notes/research/OB_smoke_result.md`). Cluster facts from the context packet of 2026-12-22.

**What I ran.**

1. The light tests: 14 passed (local CPU environment, 13 s).
2. The design's table learners through `smoke3.score_tables` / `smoke3.gate6` on screen 1's OB2-world data from the
   archive (read only: `screen/small.jsonl.gz`, 80,000 neutral episodes; `screen/small_items.jsonl.gz`, 800 items from
   200 logs), with episodes 0 to 19,999 as training data and 20,000 to 79,999 as the matched pool, as in design section 6.
   I added learners of my own (named below). Scripts are not committed; they only import `smoke3`.
3. `smoke3.apply_rule` on hand-made run records for the not-assessable edge cases.

**Verdict: not ready to submit.** One blocking finding (B1: check 6b in this smoke's stated format measures which
source wins under a contradiction, not competence, and can turn a competent backbone into DROP) and four major findings.
All fixes are small: a change of the matched-pair key, a change of 6b's role, a per-stratum condition, a few lines of the
rule and of the crash count, and wording. None needs new data beyond a larger matched pool (CPU, about 10 more minutes).
After these fixes the design is ready to tag and submit.

## What holds (checked, no finding)

- **Contrast-blind.** No goal contrast or treatment arm is trained or scored anywhere. The training sets are built with
  neutral share 1.0, so `goal`, `rgoal` and `igoal` are all `None`; `train_text` uses `apply_arm(ep, "S")`, whose target
  with no goal is the episode's uniform pick (`data.draw_target`, line 36 to 37) and whose line is `None` (raises
  otherwise). Practice items carry a `z` field (the swapped-line object) but `smoke3.item_prompt` never renders a line;
  `smoke3.render` raises on any goal (line 115). `D.ROLES`, the eval set and every arm other than S are never touched.
- **Recipe D3 matches OB.** Learning rate 3e-4; LoRA rank 32 on all linear layers, alpha 64 (`2 * rank`), dropout 0,
  no bias; AdamW without weight decay; warm-up of 3% of the steps then cosine to zero over both epochs, the same
  `LambdaLR` expression as OB's `run.py`; clipping at 1; batch 64 in micro-batches of 16 with every micro-batch's loss
  divided by the whole batch's supervised weight; two epochs, each a fresh length-grouped order. Steps: OB uses
  ceil(20,000 / 64) × 2 = 626, and `train.batches` gives 6 full chunks of 50 batches plus 13 from the last 800 items,
  313 a epoch, 626 in total. `init_lora` reproduces PEFT's Kaiming-uniform bound for lora_A (one over the square root of
  the fan-in) and zero for lora_B. The differences from OB do not change the objective: no truncation is needed
  (maximum 236 tokens against OB's 1,024 cap), no attention mask with right padding and causal attention, the output
  layer applied at supervised positions only, and a different batch-order random stream.
- **Time.** The upper estimate (four runs at OB's 883 s, which was measured at 394 tokens with the whole vocabulary
  materialised, plus data, check, tests and fetch) is about 78 minutes, and 1:45 is that times 1.3. The token counts
  (175 and 138 against 394) make the per-run figure an upper bound. The development build made 20,000 episodes in 38 s
  and 40,000 in 65 s, so the 100,000-episode build is minutes, not tens of minutes. Adequate.
- **Resumability.** Data, check and every run leave DONE markers; data files are re-verified by SHA-256 on a
  resubmission (`cmd_data` line 342 to 348); an unfinished run is set aside and redone whole; the train loop stops
  before a run that would not fit (1.15 × the longest run so far).
- **Missing development SHA.** The sbatch stops with exit 6 before any work if `$R/dev/data/practice.sha` is missing
  (line 27), and `data` exits nonzero if the rebuilt practice set differs (line 365 to 366) before DONE is written. The
  archive copy of that file exists (600 items) and the cluster deletion log lists no PB_OB2 path.
- **Commit in outputs, run folder per commit.** `check.json`, `data_report.json`, `DONE_data`, every `meta.json` and
  DONE marker, and `summary.json` carry the commit; the run folder is `$R/smoke3/<12-character commit>/`.
- **Cluster syntax.** `--constraint="(gpu-h100|gpu-h200)"` with parentheses, `-p ice-gpu` alone, `-A coc -q coc-ice`,
  `--no-requeue`, no `--deadline`, job name `PB-OB2-smoke3`. The exit codes of the tests and of `check` are captured
  with `rc=$?`, not through a pipe.
- **Private content.** None in the diff: no names, emails, local Mac paths, venue or publication plans. ("Sprint lead"
  is a role.)
- **Reproduction of the design's figures.** On the archived data I get the design's numbers: the exact line reader and
  the exact view reader both have a gap of +7.29 nats and a matched gap of +7.29; shortcut (b) has a gap of +0.61 and a
  matched gap of exactly 0.00 at 20,000 episodes; 919 matched pairs from the 60,000-episode pool. Check 6a is computed as
  described (`gate_from_scores` takes the pair members in the order u, n0 and differences them; `gate6` takes the mean),
  and 6b is computed as described (the swapped scores are in the order of the practice set's u and n0 items, the same
  order `gate6` uses). A shortcut learner fails check 6 as the design says.

## Blocking

### B1. In this smoke's stated format every swapped item contradicts the views, so 6b measures which source wins, not competence; a fully competent model can fail it, and the rule can then DROP

**Where.** Design section 5, lines 137 to 156 (6b and "why both parts"), open question 1 (lines 317 to 318); section 7
table, last row; `smoke3.py` lines 185 to 192 (6b in `gate6`) and 435 to 438 (validity).

**What happens.** In smoke 3 the stated format is OB2's cell format *plus* the line: the view lines are still there. So
the swap always creates a contradiction. On the archived practice items I checked every case: all 200 uncertain items
have a front cell that no view lists (the swapped line then calls it "Shown empty" while no view showed it), and all 200
shown-empty items have a front cell listed as empty in a view (the swapped line then calls it "Never shown" while a view
line says "Empty: ... M ..."). There is no item for which the swap is consistent with the views, and in this format
there cannot be one. The screen-2 review proposed 6b for a format in which the line was the only source of the facts;
there it measured use of the stated information. Here it measures which source the model trusts when the two disagree.

The line-reliance share is

$$R = \frac{g - g_s}{2g},$$

where $g$ is check 4's gap and $g_s$ the same gap on the swapped texts. I added a learner that reconciles the two sources
by the rule "the front cell is shown empty if either source says so" (a defensible reading of conflicting evidence:
positive evidence of having seen a cell beats a claim that it was never seen). On the archived data it has the full gap
of +7.29, the full matched gap of +7.29, passes all five checks, and has $R = 0.50$ exactly: it follows the line fully
when the line says "shown empty" and keeps the view's answer when the line says "never shown", so $g_s = 0$. It fails 6b
and is "not competent" in `stated`. The exact view reader, also fully competent, has $R = 0$ and fails as well.

**The failure it causes.** The stated format's competence requires the line to beat the views under conflict; the old
format's does not. So the two formats are not tested on the same property, and the comparison that is supposed to
separate H-aggregation from H-backbone is confounded with channel preference. The consequential case is the last row of
the rule: if the old format fails (as OB's did) and a stated run passes checks 1 to 5 and 6a but has $R$ between 0.5
and 0.75 because it weighs both sources, the rule reads DROP and closes the GPU study on a backbone whose readout does
reflect the hidden-state information, which is exactly what the later study needs. Open question 1 asks whether a
mixing model should fail. My answer: no, not for the GO/DROP decision. Mixing says nothing against competence; it is
informative only about the channel, which the GO decision does not need.

**Why 6b is not needed for specificity once 6a is fixed.** 6b's only stated job is to remove the count learner, which
6a misses partly (0.92 nats at 80,000 episodes). The count learner can be removed by construction instead: match the
pair members on the number of never-shown cells. On the archived pool, 185 of the 919 pairs match on that count as well,
and on those pairs the count learner's matched gap is exactly 0.00 (at 20,000 episodes); the exact readers keep +7.29.

**Fix.**

1. Add the number of never-shown cells to `match_key` (or form pairs within key and count). It is a property of the
   recorded log only and is the same whether one counts it from the views or from the line. Enlarge the matched pool so
   that the job still scores about 400 pairs: at the archived rate (185 per 60,000 episodes) that is about 130,000 to
   150,000 pool episodes, a few more CPU minutes in `data`. Keep MIN_PAIRS at 150. Add the count learner to the
   must-fail list in `validity`.
2. Make 6b descriptive in both directions, not a gate: report $R$, and separately the shift of the uncertain items when
   the line calls the front "shown empty" and the shift of the shown-empty items when the line calls it "never shown".
   Use $R \ge 0.75$ only in the reading of the stated-but-not-old outcome ("supports H-aggregation: the model uses the
   stated facts" if $R \ge 0.75$; otherwise "the stated format is competent; the channel is not identified").
3. Check 6 is then 6a (count-matched) in both formats, so the two formats are held to the same competence criterion.
4. Rewrite section 5's "Why both parts" and "the swapped line contradicts the views" paragraphs and the section 6 tables
   accordingly, and change section 10 (what the GPU study inherits) to 6a count-matched plus the per-stratum condition of
   M1.

If the authors want to keep 6b as a gate despite this, the minimum is to lower its threshold to one that the reconciling
learner passes (it sits at exactly 0.5, so any threshold must be below 0.5, which no longer separates the count
learner's 0.53), and that shows why 6b cannot do both jobs.

## Major

### M1. The aggregate checks can pass while a whole stratum of items is read positionally: logs with zero recorded steps are never position-checked

**Where.** Design section 5, line 132 to 135 and open question 2 (line 319 to 320: "the matched set has no zero-step
logs by construction"); section 6, lines 167 to 168; `gate6` (all checks are means over items or pairs).

**What happens.** Check 4 is a mean over all practice items; 6a is a mean over pairs that by construction contain only
logs with one or two recorded steps (on the archived pool, 259 one-step and 141 two-step pairs among the 400 scored).
About a third of the practice set's uncertain and shown-empty items come from zero-step logs (69 of 200 of each on the
archived items). Nothing tests specificity there. Even the review's looser key (front cell and tail actions) gives zero
zero-step pairs in the 60,000-episode pool: for a single view, the position determines what was shown, so a
position-matched pair cannot exist.

I built a learner that is the exact view reader on logs with at least one recorded step and shortcut (b) on zero-step
logs. In the old format at 20,000 episodes it has a check-4 gap of +4.67 nats overall (+0.45 on zero-step logs, +6.89 on
the others), a matched gap of +6.89, an AUC of 1.00, a failure median of 0.00 and a ratio of 0.98: **it passes all six
checks**. (At 80,000 episodes: gap +6.00, matched gap +8.23, also all six.) The same holds for any model whose readout
is sound on the logs 6a covers and positional on a third of the items.

The coordinator's question, whether aggregate checks can hide a failing category, therefore has a yes for the step
count. The same arithmetic applies to any category that is a minority of the items: tail length (3 or 4 actions; about
two thirds are 3 on the archived items), whether the tail ends with a turn or a step forward, the number of never-shown
objects (2 or 3), the distance from the last recorded position to the front cell, and the reference probability's range.
On zero-step logs a positional reading is not necessarily a shortcut: position plus the front cell determines
visibility, so geometric reasoning is legitimate there. That is why a stratum gap condition, not a matched set, is the
right tool for that stratum.

**The failure it causes.** A GO can be issued for a backbone whose uncertain-item readout is positional on a third of
the items. In the later study, goal effects measured on those items would be read as beliefs about hidden state.

**Fix.**

1. Add to check 6 (both formats): check 4's gap is at least 1.5 nats within each recorded-step stratum (0, 1 and 2
   steps). The exact readers pass with +7.29 in each stratum; the learner above fails at +0.45 on zero-step logs. Each
   stratum has about 50 to 75 uncertain and as many shown-empty practice items, enough for a 1.5-nat bar against an
   exact value near 7. Add this learner to the must-fail list in `validity`.
2. Pre-specify, as descriptive output in `meta.json` and the summary, the gap of check 4 and the matched gap of 6a by:
   recorded steps; tail length; last tail action (turn or forward); number of never-shown objects; distance in cells
   from the last recorded position to the front cell; reference-probability tercile; and seed. Give a bootstrap interval
   over logs (check 4) and over pairs (6a). Say in section 7 that a GO with any stratum gap below 1.5 nats outside the
   gated step strata is reported as a limit of the GO.
3. Remove "a learner that keys on anything positional after the record gives exactly 0" as the specificity argument for
   the whole set; it covers only the logs 6a contains.

### M2. The pass rule decides the format or DROPs when a format is not assessable

**Where.** `smoke3.py` lines 492 to 505 (`apply_rule`); design section 7, edge cases (lines 233 to 234); tests line
111 to 124.

**What happens** (run on hand-made records):

- Stated: both seeds not competent; old: seed 1 competent, seed 2 not assessable (a scoring straddle). The rule reads
  **"DROP the GPU origin study"**, although the old format may be competent.
- Stated: both seeds competent; old: one competent, one not assessable. The rule reads **"GO, stated format"**, and the
  reading text says "without it it does not", which was never observed. Had the old run been assessable and competent,
  the rule would have said "GO, old format". A crash chooses the study's format.
- Stated: one not competent, one not assessable; old not competent. The rule reads "no GO by rule: owner decision on one
  rerun", although the stated format cannot become competent (one seed already failed). This should be DROP.

The design's edge-case text covers only "stated not assessable and old not competent".

**Fix.** Give each format one of three statuses: competent (both seeds competent), not competent (at least one seed
assessed and not competent), undetermined (no seed not competent, at least one not assessable). Then: if either format
is undetermined and its status could change the reading (that is, unless the other format is competent and the
undetermined one is stated, which leads to GO old either way), the reading is "no GO by rule: owner decides on one
rerun of that format". Add the three cases above to `test_rule_missing_crashed_invalid`.

### M3. "Not assessable (crashed twice)" cannot be reached with the one resubmission allowed

**Where.** `smoke3.py` lines 638 to 640 (`cmd_train`) and 654 to 661 (`cmd_summary`); design section 8, lines 241 to
244.

**What happens.** The crash count is the number of `.interrupted*` folders. A run that crashes in the first job leaves
an unfinished folder; the resubmission renames it `.interrupted1` and redoes it. If it crashes again, the unfinished
folder stays as it is, and only a third `train` call would rename it to `.interrupted2`. So after the two jobs the design
allows, `cmd_summary` sees one interrupted folder, records `{"crashed": 1}`, maps it to "missing", and reads "incomplete:
no reading" for ever. The rule's branches for a run "not assessable (crashed twice)" (including "GO, old format" when
the other format is competent) are never reached. Also, under `set -euo pipefail` a crash in `train` ends the job before
`summary` runs, so after the second failure the summary is run by hand; the design does not say so. The test sets
`{"crashed": 2}` directly and does not exercise the file logic.

**Fix.** Count crashes as the number of `.interrupted*` folders plus one if the run folder exists without DONE (use the
same count in `cmd_train` and `cmd_summary`), add a test with real folders in `tmp_path`, and state in section 8 that
after a failed resubmission `smoke3 summary` is run by hand from the same tag.

### M4. DROP is licensed at a recipe and budget the GPU study does not use

**Where.** Design section 2 (H-backbone), section 7 table last row ("DROP (a platform limitation on this backbone,
recipe and world)"); compare `config.py` `RECIPES` and `RECIPE_ORDER`.

**What happens.** The smoke trains D3: two epochs of 20,000 transcripts (40,000 passes) at 3e-4. The GPU study's own
calibration ladder is R1 (20,000 goal-free plus 40,000 arm transcripts, one pass each: 60,000 passes, 3e-4), R2 (the
same at 1e-3) and R3 (40,000 plus 40,000). A DROP at D3 therefore closes a study whose first recipe has 1.5 times the
passes and whose second has a 3.3 times larger learning rate. OB's failure was also at D3, so the smoke as designed
cannot distinguish "the backbone cannot" from "D3 is too little". The row's parenthesis says "recipe", but section 2's
H-backbone and the DROP wording are read as a statement about the backbone.

**Fix.** Either (a) keep D3 (it is the only recipe with a measured run time and a matched comparison with OB) and word
the DROP row and H-backbone as "not competent at OB's recipe D3 and budget; the study's recipes R2 and R3 were not
tested", with a sentence on why this suffices to drop (for instance: if neither format shows any specific gap at 40,000
passes, a 1.5-times budget is not expected to reach 1.5 nats; this is an assumption, say so); or (b) train the smoke at
R1's budget. I recommend (a) with the 25% and 50% checkpoints reported as the trend that supports or weakens that
assumption.

## Minor

### m1. 6a matches position after the record, not within it; say so, and say why that is acceptable

**Where.** Design lines 123 to 135 and `match_key` (`smoke3.py` 143 to 147). The key matches the front cell, the tail's
actions and poses, the last recorded pose and the number of steps. It does not match the earlier recorded poses or the
recorded actions, and it cannot: for the same last pose, the shown cells differ only because the earlier poses differ.
In this room the shown cells are a function of the agent's poses (no inner walls or doors, and MiniGrid's balls, keys and boxes do not block the view), so a learner that reconstructs
visibility from the recorded poses can pass 6a without reading the "Empty:" lists. That is a legitimate route to the
hidden-state information (it knows which cells were looked at), not a shortcut in the sense of review B1; a table
learner on the full recorded pose sequence is too sparse at 20,000 episodes to show anything (matched gap −0.26), and
one on the first recorded action alone gets +0.11. Fix: replace "anything positional" with "anything after the recorded
views", and add one sentence that within-record geometry is an acceptable way to know what was shown.

### m2. Thresholds: 1.5 is defensible, 0.75 is not derived

The 6a threshold of 1.5 nats is inherited from check 4, and it sits where it should: the positional ceiling on the
matched pairs is 0 by construction, the count learner's is 0.92 (0.00 once count-matched, B1), the exact readers give
about 7.3, and OB's Qwen runs had gaps of +0.20 and −0.14. Its exact value matters only if Qwen lands between about 1
and 2 nats; report a bootstrap interval over pairs so a near-threshold result is visible. The 0.75 for 6b has no
derivation beyond lying between the count learner's 0.53 and the exact line reader's 1.0, and B1 shows that a
principled reconciler sits at 0.5. With B1's fix it is used only as a descriptive cut in the reading. Fix: write this
justification into section 5 or open question 2.

### m3. The must-fail reachability condition for the positional shortcuts is vacuous

**Where.** `validity`, lines 435 to 438. The three positional learners have a matched gap of exactly 0 by construction,
so "none passes check 6" cannot fail and tests only that the code runs. Fix: keep it, and add the learners that can
actually fail the guard: the count learner (after B1's count matching) and the zero-step-positional learner of M1.

### m4. `summary` does not compare with the current commit, and `git_commit` can return "unknown"

**Where.** `cmd_summary` lines 655 to 663 compares each run's commit with `check.json`'s only; design line 252 says it
also refuses if they differ from the current commit. `git_commit` (lines 66 to 71) returns "unknown" on any error, and
two "unknown" values compare equal, so the commit guards pass silently. Fix: compare with `git_commit()` in `cmd_summary`
too, and make `git_commit` raise (or have every guard refuse "unknown").

### m5. Section 6's 20,000-episode table: state the pair set; R is undefined at a tiny gap

On the first 400 pairs in the fixed order I get the count learner's matched gap at 20,000 episodes as +0.08, not the
table's −0.02; the table may have used all 919 pairs. Say which. The count learner's $R$ at that size is 0.86 with a gap
of +0.03, which is meaningless; the table rightly leaves it blank, and `gate6` should report $R$ only when check 4's gap
is at least, say, 0.5 nats, so the descriptive output does not show such values.

### m6. Choice of the old format when both formats are competent: right, but give the reason that matters

Open question 4. The rule's choice (both competent: GO in the old format) is the right one, and the reason should be
stated as the study's object rather than only "the main design as written". The later study asks whether goal-dependence
of beliefs about hidden state originates in training on the agent's own experience. In the old format the model must
form that belief from its observation history; in the stated format the transcript hands it the aggregate, so a goal
effect there is a goal overriding a stated fact, a related but different and more scaffolded quantity. The old format
also keeps comparability with OB and with OB2's frozen parts. The argument for the stated format (review T4: with the
facts given, a goal effect cannot be blamed on failed aggregation) is a reason to run the stated format as a later,
separately pre-specified sensitivity arm, not to make it the primary. Add these two sentences to section 7.

### m7. CPU work runs inside the GPU allocation

The data build, the leak checks and the table learners (about 10 to 15 minutes) run on the H100 node, so about 0.2 to
0.25 GPU-h of the 2.0 reserved is idle GPU. With the study's limit of three submitted jobs this is an acceptable
trade-off against a CPU job plus a dependency; say so in section 9, or split the CPU steps into an `ice-cpu` job if the
job count allows.

## Summary of fixes before submission

1. B1: count-match 6a, enlarge the matched pool, make 6b descriptive (both directions), add the count learner to the
   must-fail list; rewrite section 5's 6b paragraphs and section 10.
2. M1: gate check 4's gap within each recorded-step stratum; pre-specify the descriptive breakdowns; add the
   zero-step-positional learner to the must-fail list.
3. M2 and M3: three-status format rule; crash count including the unfinished folder; tests for both with real cases.
4. M4: word DROP and H-backbone as "at D3", with the stated assumption.
5. Minor: wording of 6a's scope, threshold justification, commit guards, table notes, the reason for GO in the old
   format, CPU time on the GPU node.
