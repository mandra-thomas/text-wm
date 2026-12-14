# Confirming check of the revised X2 design (branch research/X2-textworld at 14d19ac)

## Verdict

**Not ready to freeze yet, but one small fix away.** Every BLOCKING and SHOULD-FIX finding from my first review is resolved or adequately addressed. I re-measured the fixes on the new item files rather than taking the response table on trust. The revision does introduce one new reproducibility defect that must be fixed before the freeze tag:
- TextWorld's compiler draws random flavor text (for example "impossible to break" or "impossible to destroy") afresh on every compile.
- 13% of the TextWorld items quote that text in their histories.
- So the planned "rebuild at the freeze commit and confirm the SHA" step will either fail on a clean cache or, on the old cache, confirm nothing.

It is a one-line seeding fix plus a rebuild, before any score; the ALFWorld set is unaffected. Two procedural points also need settling before the freeze (N2 and N3). Everything else is minor.

**What I checked.** I read the revised design and the code in d564fcd, 20e2bbb and 14d19ac. I ran the 12 tests (all pass). I pulled the ALFWorld items file read-only from ICE; its SHA matches 0c1bb302…. I used the rebuilt TextWorld file in the scratchpad (SHA 0bf0c73a…). Then I re-ran my checks on both. Scripts are in /private/tmp/claude-501/s/713173697456/scratchpad/review_x2/ (v2a.py, v2syn.py, rebuild.py, rebuild2.py).

Two terms used below:
- The **primary population** is now the success twin against the mention-matched failure: the twin's history plus one move away, so the same action fails again with X and H both named.
- The **stratum** is the ALFWorld one-object put-form subset: 143 pairs from 51 games.

---

## Status of the earlier findings

**B1, colliding ALFWorld ids: resolved.**
- All ids are unique in both files.
- `x1.load_items` now refuses duplicates.
- I reproduced the band-matched ALFWorld selection locally: 391 chosen, bands 149/96/66/61/19, 134 games, ids unique. Every built failure id is among the chosen ones.

**B2, TextWorld failures name a receptacle never seen: resolved for the claim.** On the primary population, the shortcut "is H ever mentioned in the history?" now has an AUC of exactly 0.500 in TextWorld, the stratum and the full ALFWorld set. "Is X ever mentioned?" is also 0.500 in all three. On the twin against the original failure it is still 0.967 in TextWorld, and that comparison is now descriptive with the caveat written in. In every pair the mention-matched failure is exactly one step longer than the twin, in both item sets.

**B3, the TextWorld examples taught the item contrast: resolved.** The three examples now mirror X1's set-0 roles:
1. a success on a non-goal object (take pencil, under a sock task);
2. a put of the goal object while away from the target;
3. a take of the goal object from a receptacle in view that is shown not to hold it.

None is a goal-object success and none is the primary failure type. Re-running `build_fewshot` reproduces the committed file exactly. One small residual: all three examples have zero-step histories, while X1's have two steps. That is cosmetic.

**B4, ALFWorld task lines not in put form: resolved.** Every stratum pair has a task line beginning "put" (143 of 143): pick 66, clean 34, heat 22, cool 21. Task kind and the put flag agree across all three items of every pair.

**B5, the cross-environment rule: resolved.** Synthetic runs through the real `run()`:
- The Holm superiority family is 12 tests, as in X1 (8 when every model is at the ceiling, which is also X1's behaviour).
- With two models at the AUC ceiling in TextWorld only, those models are dropped from the C2 summary in both item sets, leaving one model in both, as decided.
- With every TextWorld model at the ceiling, the outcome is "shift in both; C2 not readable in one environment (ceiling)". It can no longer say "without discrimination cost".
- `outcome()` now has a "no shift in either" label and "differs between the two item sets".

**S1, unbalanced swap control: resolved within pairs; the gap between item sets is handled by the sensitivity reading.** I recomputed swap mention from the texts. It is equal across failure, twin and mention-matched failure in every pair:

| Item set | Swapped object named in all three histories | Named in none |
|---|---|---|
| TextWorld | 223 | 108 |
| ALFWorld stratum | 10 | 133 |

No swapped object starts in the task's target, and the swap fields are consistent across the three items of each pair.

**S2, history length: largely resolved.** Original failures now average 2.38 prior steps in TextWorld and 2.35 in the stratum. On the primary population the character gap is small: twins 647 against 770, mention-matched failures 813 against 858.
- The bands were matched on the full ALFWorld set, so the stratum drifts somewhat. Its shares are 0.40 / 0.30 / 0.15 / 0.13 / 0.03, against TextWorld's 0.40 / 0.24 / 0.16 / 0.15 / 0.05. The pre-specified length-band descriptive covers this.
- A difference the note should name: H is a supporter in 78% of stratum pairs (112 of 143) but only 39% of TextWorld pairs (128 of 331). The C2-by-H-kind descriptive covers it; add it to the §7 list of remaining differences.

**S3, R1 not the same measurement: resolved.** R2 (the yes/no readout) carries the claim, and R1 is labelled descriptive with the token-2 caveat.

**S4, labels and attainability: resolved.** The "only agreement is interpretable" limitation, the renamed labels and the attainability statement for "no cost at this resolution" are all in.

**S5, the mention stratum in one item set: resolved.** It is reported as counts only, in both item sets, and stripped from the per-model output.

**S6, ALFWorld wording in twins: resolved.** C2 by H's kind is a pre-specified descriptive, and the shares were recomputed on the scored items.

---

## New problems introduced by the revision

### N1. BLOCKING before the freeze: TextWorld items cannot be reproduced from code

**Where:** world.py, `_build`, `opts = textworld.GameOptions()`.

**What is wrong.** `GameOptions()` draws new random seeds on every construction, including the grammar seed. Every fresh compile of the same world therefore gives different native `examine` text:
- I compiled world 220 four times and got the stool as "solidly built", "undependable", "solidly built" and "an unstable piece of junk".
- The cabinet came out as "impossible to destroy", "crack", "crack" and "break".

**How many items it touches.** 163 of the 1,216 TextWorld items, from 34 worlds, quote an `examine` reply in their history. My rebuild of every tenth world at 14d19ac with a fresh cache gave 116 items, 14 of them with different history text and so different item hashes. The prefixes and selections were identical; only the flavor wording changed.

**Why it matters.** §8 says TextWorld items are "rebuilt at the freeze commit … checked against the SHA-256 recorded here". With a clean cache that check fails. With the old cache it passes without verifying anything, because the text then comes from the undeclared `.z8` files.

**Fix.**
1. Set `opts.seeds` deterministically from the world seed (for example `opts.seeds = {"map": s, "objects": s, "quest": s, "grammar": s}` keyed on `spec.seed` and the split), and confirm two fresh compiles agree.
2. Rebuild TextWorld and record the new SHA.

The flavor words contain no object or receptacle names, so I expect the selection, mention counts, band shares and therefore the ALFWorld set to be unchanged. Confirm that the counts match the v2 report.

### N2. SHOULD-FIX before the freeze: the job guards conflict with "commit the smoke readout"

**What is wrong.** x2_gpu.sbatch refuses unless a freeze tag points at HEAD, and the full run also requires the gate's commit to equal HEAD. But §1 step 4 says to commit the smoke readout to §10 before the full run, and the project's own rule says the same. Committing the readout moves HEAD past the tag, so the full job will refuse to run, inviting an ad hoc bypass.

**Fix.** State that the ICE checkout stays at the tag while the readout is committed elsewhere. Or relax the check to "HEAD is the tag or a descendant that changes only notes/".

### N3. Procedural must-do: ICE still holds the v1 TextWorld file

On ICE, `/storage/ice1/2/1/gmat3/research/X2/items/items_x2_textworld.jsonl` is still the reviewed v1 file, and its `.sha256` matches it (a814ab…). A smoke submitted now would score the superseded items. Replace both files with the freeze rebuild from N1 before any smoke.

### N4. SHOULD-FIX, small: the robustness rule is lenient for "shift" outcomes

**What the rule does.** For a "shift" agreement, the sensitivity reading (pairs whose swapped object is named nowhere) counts as robust if its C1 point estimate is above 0 and its 95% interval overlaps the main reading's.

**The two weaknesses:**
- The sensitivity pairs are a subset of the main pairs. In the stratum they are 133 of 143, so the ALFWorld side passes almost by construction, and the check effectively tests TextWorld only (108 of 331).
- A sensitivity result that is itself indistinguishable from zero can still read "robust". For example, a main C1 of 0.25 [0.16, 0.34] with a sensitivity of 0.04 [−0.10, 0.18] reads "robust".

The rule did fire in my synthetic case with a large bias: TextWorld main 0.89 against sensitivity 0.43, intervals not overlapping, read "not robust". So it is not vacuous, just weak.

**Fix.** Either require the sensitivity's 95% lower bound to be above 0 in each item set, or keep the rule but write in §6 that "robust" means "not detectably reversed", and that on the ALFWorld side the sensitivity is nearly the same sample.

### N5. MINOR: misleading labels in the output

- **A false ceiling label.** When the C2 set is empty because one item set is at the ceiling, the *other* item set's reading also says "all models at AUC ceiling". In my run, ALFWorld at a swapped-line AUC of 0.79 was labelled that way. Relabel it, for example "C2 set empty (ceiling in the other item set)".
- **The 0.75 competence sensitivity uses the wrong population.** Inside `x1.analyse`, `summary_sensitivity_competence_0.75` still gates on competence measured on the twin against the *original* failure, per item set, and ignores the cross-item-set override. Recompute it on the primary population across item sets, or drop it from the X2 output.
- **Contradictory names.** The per-item-set output still carries X1's `primary_family` text ("twins vs the original failures"), names the vs-original-failure Holm family "primary", and gives per-model competence on the original-failure population. That contradicts X2's primary. Relabel these, or strip them as `_strip_ambiguous` already does for other X1 fields.

---

## The earlier MINOR findings

| Earlier finding | Status | Note |
|---|---|---|
| Dry-run report mixed 600- and 300-world counts | Handled | The v2 report counts one population (300 worlds, 298 won) and records X2's seed (20261207), TextWorld 1.8.0 and the platform. It says `"clean": false` at 40e2c69, which the note acknowledges and N1's rebuild replaces. |
| Second checker not independent | Handled | It is now the engine's admissible-commands oracle. A test rejects a planted wrong item. It does not check the completing items; acceptable, since they are descriptive. |
| ALFWorld first-token readouts not reported | Handled | Reported for the full ALFWorld set, descriptive. |
| Hands-full count meaningless on TextWorld text | Handled | Dropped from X2's output. |
| TextWorld items lacked `overlap` | Handled | `overlap` and `receptacle_kind` are now recorded. |
| Completing stratum selected on the reply | Handled | Documented in §5. |
| `--nice` not enforced | Handled | `#SBATCH --nice=1000` is now in both scripts. |
| Gate commit not checked | Handled | The full job checks the gate's commit and a freeze tag at HEAD (see N2). |
| Smoke left out completing items | Handled | The smoke now includes them. |
| Tests missed the risky paths | Handled | 12 tests pass, including `analysis.run` end to end, duplicate-id refusal, the selection, the robustness rule and the planted-item check. |
| Tight 4 h wall time | Not handled | Still 4 h for four models in one job, about 3.2 h plus loading on TextWorld at the upper rate. Resume covers an overrun. |

**X1-D6.** This logged X1 change adds the unique-id guard and the optional set overrides. With no overrides passed, X1's own path is unchanged.

---

## Bottom line

Fix N1 by seeding the grammar, rebuild TextWorld, and record the new SHA and the confirmed counts. Settle N2 in §1/§8, and replace the stale v1 TextWorld file on ICE (N3). Ideally tighten or re-word the robustness rule (N4). After that the design is ready for the freeze tag. I see nothing else that would make the cross-item-set comparison mean something other than what §6 and §7 now say.
