# Independent review: X34v2 results note (2026-12-15)

**Verdict: ready after fixes. 1 blocking, 8 major, 10 minor.**

The reported numbers reproduce. The problems are in the account of when results were read, in several interpretive sentences, and in an incomplete prediction list. No frozen label changes. Times below are EST. "Std." means standardized effect.

## Blocking

**1. Section 6, "Interim readouts": two statements are false.**

- *"All later scoring had been submitted before either ran."* The job log and archive contradict this.
  - Readout 7754023 wrote its BabyAI effects file at 20:16:35 on 2026-12-14 and finished at 20:17:24.
  - The retail, first-version retail and balanced BabyAI scoring jobs (7755564 to 7755567) were logged at 20:17:06, after the BabyAI effects file existed.
  - The rewording jobs (7755698 to 7755707) were logged at 20:25:25 to 20:25:27, eight minutes after that readout finished.
- *"Each covered effects only for the runs it was planned for and gave status only for the rest."* This is wrong for readout 7755568.
  - Its planned runs were the two first-version retail sets, the retail uncertain set and balanced BabyAI.
  - Its report (about 05:00 on 2026-12-15) also gives the BabyAI uncertain and standard readings, and rewording estimates for Qwen, Llama and OLMo.
  - Mistral's rewording jobs were unfinished at that time. They ended at about 05:02 and 05:06.
- Design section 9, step 8 allows no estimate of any kind until every planned run and model is done. The code checks only the runs named for that readout.

*Fix:* Correct the text and give the times. Log a deviation (X34-D8). State the evidence that nothing changed in response: the same commit, item files pinned by SHA-256, the retail item hash equal to the one in the design, and sizes and arms fixed at the tag.

## Major

**2. Section 2, item 4: "the reversal comes from settled successes, not failures".**
- This holds only for the identity-shown set, and only by a post hoc test that is not marked as post hoc there.
- On the main uncertain set, the frozen, gate-passing comparison with settled failures alone is also negative (-1.42 std., -2.24 nats), as section 4 says.

*Fix:* Limit the sentence to the identity-shown set, mark it post hoc, and give the frozen failure comparison beside it.

**3. Section 4: "the task line counts for more wherever the model already finds success plausible".**
- The frozen adjustment for the neutral log-odds (linear plus absolute terms) moves the identity-shown comparison only from -0.38 to -0.34 std.
- Neutral plausibility, as modelled in the frozen analysis, therefore does not account for the reversal.

*Fix:* Say so beside the explanation, or drop the explanation.

**4. Section 2, item 2 and the main table: the confirmatory positive reverses sign under the other readout.**
- For Qwen, the first-token readout gives -0.27 (-0.34 to -0.20) on uncertain items and -0.13 (-0.20 to -0.06) on the mention-matched set. This appears only at the end of section 3.3.
- Llama's first-token effect on uncertain items is positive, 0.26 nats (0.21 to 0.30), about the same as on settled items (0.27). It is not reported.

*Fix:* State Qwen's disagreement with the headline result. Report the first-token effect for every model and class, labelled descriptive.

**5. Section 6, "Relation to earlier results": "what matters is whether the model extracts the fact".**
- The note's own data do not support this. Llama clearly extracts the fact (AUC 0.969) and still shifts on settled items. Qwen's effect is smallest where the fact is absent.
- The design describes the earlier TextWorld finding as the *outcome-specific* effect disappearing once the relation is stated. The note describes it as "Qwen's effect".

*Fix:* Delete the suggestion or state these counterexamples. Correct the description of the earlier finding.

**6. Section 6: "two models, with opposite outcomes".**
- "Positive" and "not determined" are not opposite. The wording treats a null as evidence of absence.

*Fix:* "with different labels (one positive, one not determined)".

**7. Sections 5.1 and 5.2: nulls described as absence, and contradicted for OLMo.**
- "No model scores an unseen cell differently from one known to be empty" is given without intervals for three models: Llama -0.04 to 0.05, Mistral -0.08 to 0.01, OLMo -0.04 to 0.05. Qwen's interval reaches 0.30.
- "A model that does not see whether the outcome is settled cannot treat the two differently" and "about the same standardized size" conflict with OLMo. Its uncertain-minus-settled value is 0.11 (0.05 to 0.17), or 0.12 adjusted (0.07 to 0.16), and both intervals exclude zero.

*Fix:* Add the intervals, write "no difference detected", drop "cannot", and mention OLMo's value as gated and descriptive.

**8. Section 5.4: "rewording one fixed sentence triples Llama's standardized effect".**
- The variant rewrites the whole notes line (several sentences in a new order). It also changes the missing-observation marker in the last four replies.

*Fix:*
- Describe both changes.
- State the agreement rule as applied: "agrees" means the 90% interval lies inside plus or minus 0.15, and "differs" means the 95% interval lies wholly outside it.
- Say that only the uncertain items enter that reading.

**9. Section 7: the prediction list is incomplete and partly wrong.**

Missing:
- BabyAI "effect on settled failures not negative" (design 2.1), and the prediction that the BabyAI effect would be small, with vanishing more likely than in any text game.
- The first version's discrimination-cost label probabilities for retail and BabyAI. The frozen label "ceiling" includes an empty set, and it was given 0.02 and 0.35.
- The first version's cross-environment probabilities (0.35 on "not determined, including an unreadable X3 or X4").

Wrong:
- "The label rated most likely in each" does not hold for the eight BabyAI cells.
- For Qwen's uncertain-items test, gate failure was tied with "positive" at 0.40.

*Fix:* List every registered prediction with its outcome, and its score or the reason it is not scored. Correct the two statements.

## Minor

**10. Section 4, post hoc comparison of identity-shown items with failures and successes.**
- It compares all 600 identity-shown items with 224 or 376 settled items, although the items are paired by base.
- On the same bases the differences are +1.15 nats against failures (simple standard error 0.32) and -3.51 nats against successes (0.28). The directions hold and are stronger.

*Fix:* Report the paired version, or say the comparison is unpaired.

**11. Sections 3.1 and 6: "14,400 prompts exceed the frozen length limit" (OLMo).**
- OLMo was excluded by a model-level rule. The tokenization check did not measure OLMo's lengths.
- Under Llama's tokenizer, 652 of the 14,400 prompts are 4,096 tokens or shorter (the shortest is 3,667), so some may fit.

*Fix:* "excluded in advance by a model-level length rule".

**12. Section 5.1: "the stricter floor was fixed before the data because 0.738 is hardly more than the cues give".**
- A choice made before the data cannot rest on that number.

*Fix:* "the floor was fixed before the data so that a model cannot pass on cues alone; 0.738 is only 0.018 above it".

**13. Quantities the retail design says are reported are missing.** My values from the output files:

| Quantity | Qwen | Llama | Mistral |
|---|---|---|---|
| Overlap shares (three comparisons) | 0.44 / 0.35 / 0.90 | 0.91 / 0.92 / 0.92 | 0.86 / 0.89 / 0.90 |
| Calibration score | -8.94 | -0.13 | -0.15 |
| Quadratic adjustment | -0.40 | 0.14 | 0.06 |

*Fix:* Add a small table or a sentence. Qwen's low overlap matters for reading its adjusted comparisons.

**14. Llama's uncertain-items null.**
- The post hoc probability effect excludes zero: 0.005 (0.002 to 0.008).
- The effects on both control sets are 0.15 and 0.13 std., and the note never interprets them.

*Fix:* Say that "not determined" here means below or near the margin, not absent.

**15. Section 3.1, Qwen's "Result" cell.**
- It omits the settled-items effect and the comparison with settled failures, which were also read.

*Fix:* Add both.

**16. Section 2 table: "positive, small" for Llama beside plain "positive" for Qwen.**
- This invites the cross-model size comparison that section 1 rules out.

*Fix:* Drop "small".

**17. Section 8: GPU types and job ranges.**
- Primary scoring used the L40S, except OLMo's balanced BabyAI run (H200). The other types (A100 40 GB and 80 GB, H100) are in the rewording runs, so some primary-against-variant comparisons cross GPU types.
- The range 7755698 to 7755707 includes a tokenization job (7755703) and an id that is not in the log (7755699).

*Fix:* Give GPU type by run, and list the job ids.

**18. Design status and deviation X34-D6.**
- The design files still open with "NOT frozen. NOT approved".
- The retail design (section 9, step 6) always planned a separate readout command, so D6 changed where it ran, not the plan.

*Fix:* Say the tag supersedes the status lines, and reword D6.

**19. Undefined or opaque terms.**
- These are "first-token readout", "Brier score", "log score", "readable-looking", "W3", "ledger", "frozen table's entry" and "the account". The first version's account is a different one from the hint account.

*Fix:* Define each at first use, or replace it with plain words.

## Checked and found right

**Numbers**
- 866 numbers in the tables of sections 3.2, 3.3, 5.2, 5.3 and 5.4 match the output files at printed precision, with no mismatches. Frozen labels and rewording readings also match.
- I recomputed the retail results from raw scores with separate code and a separate bootstrap. All values match the note, including the neutral splits:

| Model | AUC | Uncertain, nats | Settled, nats | Settled failures, nats | Settled successes, nats |
|---|---|---|---|---|---|
| Qwen | 0.728 (floor 0.726) | 0.577 | 5.278 | 2.820 | 6.742 |
| Llama | 0.969 | 0.015 | 0.063 | -0.046 | 0.127 |
| Mistral | 0.639 | 0.118 | 0.118 | 0.060 | 0.153 |

- Qwen's identity-shown comparison reproduces: 0.688 nats (0.228 to 1.136) against settled failures, and -3.23 nats against successes.
- BabyAI effects, class sizes (2000, 1785, 600, 600) and AUCs (0.738, 0.659, 0.634, 0.570) reproduce.
- 55.5% of user resamples reach Qwen's competence floor.
- The prediction scores that are given reproduce.

**Items and gates**
- Positive log-odds mean "Yes". There are 376 settled successes and 224 settled failures.
- Settled labels match the shown availability in all 600 items. Availability does not leak into the uncertain or control sets.
- The 600 bases are paired with the same action, and uncertain and settled items have the same outcome.
- Gated results are marked as gated throughout the tables, and confirmatory and exploratory labels follow the design.
- Qwen's frozen outcome-table entry and the cross-model summary are quoted correctly.

**Reproducibility and privacy**
- 114 estimates compared between readouts differ by at most 1.3e-14. All listed checksums verify.
- The ledger entries sum to 25.04 GPU-hours, and the archive holds 1,069 files. Both match the note.
- I found no personal names or cluster or local paths in the note, its analysis folder or the post hoc scripts.

**Not verified**
- File-by-file identity of the local archive with the cluster copy. I checked only the count and the listed checksums.
- The original source of the earlier TextWorld result. I checked only the design's description of it.
