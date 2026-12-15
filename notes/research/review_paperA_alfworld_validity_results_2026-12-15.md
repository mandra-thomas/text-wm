<!-- Saved verbatim as returned by the reviewer, a fresh agent that did not write the note. It read the draft, before the
fixes. Section 14 of the results note lists how each finding was addressed. -->

# Independent review: PA67 results note (Paper A, ALFWorld studies 6 and 7), 2026-12-15

Scope: `paperA_alfworld_validity_results_2026-12-15.md` against the frozen design, deviation D1, the predictions, the frozen code, the committed outputs and the raw Study 6 scores. No evaluation generation file or audit key was opened, and no Study 7 contrast was computed. Nothing in the worktree was changed.

**Summary.** The headline Study 6 result is correct and follows from the raw scores. Verdicts and multiplicity handling follow the frozen rules. Nothing leaks a Study 7 contrast. There are no blocking findings. Four major findings concern interpretation, omitted pre-specified results and one incomplete deviation record.

## Blocking

None.

## Major

**M1. Section 4, "Mention or goal?": the claim about the lift is not what the numbers show for Llama-3.1-8B.**
- *Place.* "So on these items most of the lift goes with naming the object at all." The note uses "lift" for the matching line minus neutral. The quoted 1.13 and 6.82 nats are something else: the swapped-plus line minus the other-object line.
- *Evidence.* Recomputed from the raw scores on the 138 plus-line failures, unweighted, each line minus neutral, in nats:

| Line | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Matching | 9.16 | 3.24 |
| Other-object | 2.79 | 1.54 |
| Matching, plus closing sentence | 7.88 | 3.13 |
| Other-object, plus closing sentence | 9.61 | 2.67 |

  - The added mention is about 35% of Llama's lift (1.13 of 3.24). It is about two thirds of Llama's matching-against-other contrast (1.13 of 1.70). For Qwen it is about 74% of the lift.
  - No share has an interval.
  - "Being the goal adds nothing beyond the closing mention" understates Qwen. Its goal-role contrast is negative with an interval excluding zero (−1.72, −2.71 to −0.72).
- *Fix.* Say "most of the difference between the two task lines". Give the subset contrasts (6.37 and 1.70) beside the mention figures. Say that for Qwen the line whose goal is the object scores lower than the line that only mentions it last. Note that for Llama both parts are positive. Keep the existing caveat about position and the asserted presence.

**M2. Section 5, matched successes: the "not assessable" rule is applied too widely, and pre-specified secondary results are dropped.**
- *Design rule.* Section 4 of the design gates only the cue-balanced contrast (M2 minus S2) on the neutral AUC. The distance-1 contrasts (M minus S, Ft minus S) are separate secondary readings with no gate.
- *What the note does.* It says the pair differences in section 6 "support no conclusion for these two models". That covers the ungated ones too.
- *What this hides.*
  - Llama-3.1-8B's failures move more than their twins: 1.76 nats (1.30 to 2.19) and 0.23 (0.09 to 0.39).
  - In Qwen3-8B both differences include zero.
  - In Mistral-7B and OLMo-2-7B the successes move more than the object-seen-then-left failures: −0.45 (−0.60 to −0.30) and −0.13 (−0.19 to −0.07).
- *Omitted entirely.* The design's discrimination of twins from mention-matched failures at distance 1 (`discrimination_distance1`) appears nowhere in the note or tables. AUC under the matching line minus the other-object line:

| Model | AUC change |
|---|---|
| Qwen3-8B | 0.021 (−0.031 to 0.076) |
| Llama-3.1-8B | −0.032 (−0.079 to 0.012) |
| Mistral-7B | 0.150 (0.101 to 0.209) |
| OLMo-2-7B | 0.041 (0.020 to 0.066) |
| Qwen3.5-9B | 0.068 (0.009 to 0.126) |
| Qwen3.8-27B | 0.000 (0.000 to 0.000) |

- *Fix.*
  - Restrict "not assessable" to the cue-balanced pairs.
  - Report the distance-1 contrasts in prose as confounded secondary readings. Whether the last observation names the object separates S from M at AUC 0.956. The neutral-line AUC of S against M is 0.586 for Qwen3-8B and 0.653 for Llama.
  - Add the distance-1 discrimination row and `neutral_auc_S_vs_M` to the tables.

**M3. Sections 4 and 6: the prose gives a one-sided picture of the further models.** The numbers are in the tables, but the prose omits results that cut against its message.
- *The split against the neutral line.* Section 4 covers only the two primary models and concludes "the effect is a lift". Section 6 never says that this does not carry over:
  - Mistral-7B: matching 0.55, other-object −0.40. On the two-reply probability, matching 0.019 (−0.017 to 0.055) and other-object −0.059 (−0.085 to −0.030). On that scale its contrast comes mostly from the other-object line lowering the prediction.
  - OLMo-2-7B, yes/no: matching 0.11 (−0.00 to 0.24), other-object −0.64.
  - Qwen3.8-27B: both lines lower the log-odds (−0.14 and −0.25). On yes/no both raise it.
  - Qwen3.5-9B: a lift, as in the primary models.
- *Qwen3.8-27B and OLMo-2-7B.* The prose adds that both are positive on the yes/no question. It does not say that Qwen3.8-27B's first-token effect is negative (−0.09, −0.17 to −0.02), opposite to its main readout. It also omits that the weighted effect on items with a history includes zero in both (0.08, −0.07 to 0.24; 0.07, −0.03 to 0.17). That is the estimate the design uses for the coherence reading.
- *Fix.* Add one paragraph to section 6 with these facts. Change the two bold section 4 statements to "in the two primary models". Change the section 3 heading "The effect does not need a goal-directed history" to "In the two primary models…".

**M4. Section 10, item 3: the deviation record on partitions is incomplete.**
- *Evidence.* D1 says "All jobs run on `-p ice-gpu` only". The note says only the two hand-submitted jobs were allowed on a second partition. Every archived GPU job log (two smoke jobs, two minimal, two preferred, three strong) reports `Partition: coc-gpu`. Yet `jobs.txt` records `-p ice-gpu` for the smoke, minimal and strong jobs.
- *Also missing.* The two hand-submitted jobs used `--nice=1000`, where the design requires `--nice=0`.
- *Effect.* None on the scores is visible. The card types match the design.
- *Fix.* State that all GPU jobs ran on the second partition according to their logs. Give the reason if known, or say it is unknown. Add the priority value.

## Minor

**m1. Section 6, "Specificity reading" column.** The table prints "not failure-specific" for the four models whose cue-balanced contrast is not assessable. The design says the contrast is then "not assessable". *Fix:* in `pa67_collect.py`, print "not assessable" whenever `cue_balanced_assessable` is false. Put the same mark on the two cue-balanced difference rows and the AUC change.

**m2. Section 12, redaction statement.** "The machine name in the three metrics files is redacted" is only partly true. The top-level host is redacted. Ten cluster node names remain in the per-model gate records under `PA67_analysis/{minimal,preferred,strong}`. *Fix:* redact them in the collection script and regenerate `SHA256SUMS`, or correct the sentence. No personal name, account name, email or local path was found in the note, the outputs or the two scripts.

**m3. Committed metrics contradict section 7.** With the generation files left out, the frozen output has `interpretable_study7: false` for Qwen3-8B, Qwen3.5-9B and Qwen3.8-27B, though all three passed both gates. The archived analysis says "pending parser certification" for Qwen3-8B. The note explains this kind of artifact only for `preferred`. *Fix:* add one sentence to section 12 saying that this field is false because no generation files were supplied.

**m4. Section 6, multiplicity with Gemma-4-31B pending.** The statement is correct: Holm-adjusted values never fall when one p-value is replaced by 1. It can be made stronger. If Gemma's p is as small as possible, the corrected p for OLMo-2-7B and Qwen3.8-27B falls from 0.105 only to 0.070. *Fix:* add "and it cannot turn either 'not determined' into 'positive'; their corrected p can fall at most to 0.070". Also say that the 0.105 in the prose must then be updated.

**m5. Two intervals for the same estimate.** Section 3 gives 5.62 to 7.47 for Qwen3-8B, and the post hoc split table gives 5.59 to 7.46. Llama has the same pattern. *Fix:* say in section 4 and above the split tables that those intervals come from the independent recomputation's own bootstrap.

**m6. Scale ordering in section 3.** "The scales order the two models differently" rests on two separate intervals. A quick paired check supports it: Llama minus Qwen probability shift 0.069 (0.021 to 0.117) unweighted and 0.065 (0.021 to 0.109) weighted. *Fix:* cite such a check, marked post hoc, or say the ordering was not tested.

**m7. Missing limits on freshness.** The scored games share floorplans with the `train` split, which supplied the practice games and the prompt's worked examples. The design's second, targeted scan for earlier use stopped at its timeout. *Fix:* add both to section 11. In section 2, next to "their rooms differ from RQ2's four floorplans", say that the rooms are not new relative to the prompt examples.

**m8. Uncited claim in section 4.** "Two other studies in this project" are not named. *Fix:* name them and give their results notes, or drop the sentence.

**m9. Prompt check without a script.** "All 7,218 prompts per model contain exactly one task line" has no committed code. The independent script checks items, not rendered prompts. *Fix:* commit the check or mark it as an uncommitted one-off.

**m10. Readability for an outsider.**
- The tables use terms the text never defines: "Take failure, chain start", "object seen then left", "left-object failure", "plus-line subset", "AUC change, cue-balanced".
- "Practice games", "tier", "frozen" and "tag" are used before or without explanation.
- Two table rows say "aligned against swapped" where the prose says "matching" and "other-object".
- The surface-baseline line is raw JSON with code names.
- *Fix:* add a short key before the tables, use one set of names, and write the baseline line in words.
- The displayed equations are outside lists and tables and read correctly.

**m11. The "In short" paragraph.** It does not mention the further models. *Fix:* add that two of four scored so far are positive, and that the other two, including the largest and most accurate, are not determined.

**m12. Smaller wording points.**
- The plus-line failures come from 24 games with items among the first 30.
- Section 8: for Llama-3.1-8B, P7.1 to P7.5 and P7.7 are unevaluated for two reasons, the failed generation gate and the failed audit.
- Section 5 does not mention that irrelevant-object successes fall in Llama (−0.22, −0.37 to −0.08) and slightly in Qwen3.5-9B (−0.12, −0.25 to −0.00).

**m13. Adding the pending model (section 12).** A dry run of `pa67_collect.py` with a copied model in Gemma's place worked. All generated tables refilled, the note's markers were handled correctly, and the only "pending" text left was hand-written. Four gaps remain:
- If Gemma fails its scoring gate, the script still prints "pending (entered as p = 1)" and "pending" rows. A gate failure would be shown as unfinished. *Fix:* print "not interpretable (gate failed)" when a gate record exists and did not pass.
- `--frozen` must hold all three tiers, not only the rerun `strong` one. The committed `minimal` and `preferred` folders can be reused.
- The instruction should repeat that generation files are kept out of the analysis input folder. It should also give the exact commands.
- The hand-edit list should also name section 10 items 4 and 6 and any "six models" count.

## Checked and found correct

- **Primary estimates.** A separate script (own joins and cell counts, the committed table of RQ2 composition counts, numpy bootstrap with 20,000 draws) gives 6.504 (5.57 to 7.44) for Qwen3-8B and 1.388 (1.14 to 1.65) for Llama-3.1-8B. Standardized values are 0.86 and 0.70. The sign-flip p is at its floor in both.
- **Other numbers from raw scores.** Unweighted means, weighted and unweighted probability shifts, the log-odds split against neutral, shares turning positive, and median neutral scores (−20.9 and −2.9) all match.
- **Counts.** 1,157 items, 548 primary failures in 91 games, 12 with weight zero, 92% composition coverage, effective size 466, 78 cue-balanced pairs, 91 twins, 138 plus-line failures, and 7,218 unique score rows for each scored model. Games split 44 own-object to 47 assigned.
- **Tables.** All 37 rows for six models match the metrics files. The note's tables equal `tables.md`. All checksums verify.
- **Frozen code and predictions.** `wf/` is unchanged since the D1 commit. The predictions file has the registered SHA-256. The analysis provenance names the D1 tag with a clean tree.
- **Verdicts.** "Supported (strong)" twice and "replicated" follow the frozen rule. Holm values of 0.002 (two models) and 0.007 and 0.105 (seven models) are right. P6.1, P6.2 and P6.5 to P6.7 are met. P6.3 is partly met. P6.4's second part is not assessable, as the prediction allows.
- **Scope of "replication".** Correctly limited to a conceptual replication. The lack of a test of equal size, and the wide own-minus-assigned interval, are stated honestly.
- **Study 7.** The audit figures match `gates/parser_audit.json`: 150 of 180; 107 of 120; 43 of 60; 26 and 4 disagreements; no reversals. The remark that Llama could never reach 80 rows is correct. The 228 "other" practice texts for Llama are confirmed, and many are failures in other words. No text, number or row list implies a direction of any contrast. The exposure of 13 rows is disclosed without saying which line they carried.
- **Other.** Gate values match the gate files. Compute matches the job logs (8.475 GPU-hours). The archived and local primary analyses agree to about 1.3e-12. Post hoc analyses are marked as such. Incidents 4 and 5 match the logs.

## Not checked

- Anything in the evaluation generations, the thinking-on outputs or the audit key, by instruction.
- The identity and independence of the labeller, the circumstances of the 13-row exposure, and the cluster-side archive hashes.
- The prompt check in m9, and the freshness scan of earlier runs.
- The frozen bootstrap was not rerun; intervals were compared with an independent one.

**Verdict: ready after fixes** (M1 to M4 before the note is cited; no rerun of any model is needed).
