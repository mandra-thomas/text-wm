<!-- Saved verbatim as returned by the reviewer, a fresh agent that did not write the note. It read the draft, before the
fixes. Section 14 of the results note lists how each finding was addressed. -->

# Independent review: PA67 results note, Gemma-4-31B and Study 7

**Verdict: ready after fixes.** Every number I recomputed from the raw files matches the note. The licence to read Study 7 for the two certified models is sound. There is no blocking finding. Three major findings concern the Qwen3.8-27B reading, one comparison that has the wrong direction, and one false generalisation.

## Findings

**1. Major. Section 7.2, "Qwen3.8-27B shows no determined change"; also "In short".** The pooled null hides a subgroup result that the study's own script computed and the note does not report. `independent_study7.json` contains post hoc shifts by kind of action:

| Kind of action, Qwen3.8-27B | Failures | Change in written success | Change in log-odds score, unweighted |
|---|---|---|---|
| Take | 338 | −0.3 points (−3.1 to 2.5) | −0.03 |
| Move | 154 | 0.0 (no success written under either line) | +0.65 (0.49 to 0.81) |
| Heat, cool, clean | 56, from 31 games | +16.1 points (8.0 to 25.0) | −0.25 (−0.49 to 0.03) |

- In the last row, 21% of failures are written as success against 5%: ten items flip to success and one to failure. My uncorrected sign-flip p is 0.004.
- The score and the written reply therefore disagree by kind of action. The score effect sits in moves, where no reply changes. The replies change for heat, cool and clean, where the score effect is not positive. The positive pooled rank correlation does not show this.
- "An effect of Qwen3.5-9B's size is excluded" holds only for this item mix.

*Fix:* report the split for both models, marked post hoc, uncorrected and small-sample. Qwen3.5-9B's values are 24.3, 42.2 and 42.9 points. Limit the exclusion sentence to the pooled average, and state the score/reply disagreement. Adjust "In short" to "no determined difference on average".

**2. Major. Section 7.2, "Next to the prompt-format study".** "Both studies point the same way for both models" is wrong for Qwen3.8-27B. The estimates are +1.5 points here and −2.7 there; neither is determined.

*Fix:* "Both find a clear shift in Qwen3.5-9B and no detected difference in Qwen3.8-27B, where the point estimates have opposite signs."

**3. Major. Section 7.2, "Where nothing can move".** "Once the object has been seen, this model always writes that taking it works" is contradicted by the composition failures.

- In 52 of those take failures, an earlier observation names the exact object. Qwen3.5-9B writes a success for 35 of them under each line, not for all.
- The exceptions are mostly cases where the named receptacle was seen not to hold the object (22 items, 6 and 7 successes).
- The claim does hold for the left-object and cue-balanced items (91 of 91 and 78 of 78 under both lines).

*Fix:* "When the history showed the object in the named receptacle and the agent has since walked away, this model writes a success in all the twin-chain items."

**4. Minor. Section 7.2, cue-balanced failures of Qwen3.8-27B; section 6, "The two largest models are the most accurate".** "A weak spot for a model whose scores separate those pairs perfectly" suggests that score and reply conflict. They do not. The score itself is positive on 53% and 45% of these failures, close to the 58% and 50% written. The AUC of 1.000 measures ranking only, with no threshold.

*Fix:* say this in both places, and replace "most accurate" with "rank successes above failures best".

**5. Minor. Section 7.2, greedy against sampled size.** 31.2 points (all games) is set beside 19.0 (first 30 games) as agreeing "in direction". On the same 138 failures the greedy shift is 29.7 points (20.5 to 39.7). The same-item gap is therefore real, because greedy decoding turns probability into a yes or no.

Also, "the classifier's known weakness does not touch the greedy figure" needs its counterpart: about 12% of Qwen3.5-9B's sampled replies on these failures are classed "other". My check shows this matters little. Counting every reply that is not a failure gives 19.6 points.

*Fix:* give the same-item figure and the sampled "other" share.

**6. Minor. Section 7.2, score and written change.**

- The ratio and the slope are never defined. The design compares the sampled change with the change in the first-token probability that the reply does *not begin "Nothing"*.
- The note labels only the greedy correlation as internal consistency. The design (section 9) also says that agreement between this probability and sampled frequency is "close to guaranteed" for that class. The ratio near one is thus largely expected too.
- "About as large" should be "compatible with equal size; up to about 40% larger is not excluded".

**7. Minor. Section 7.2, ceilings.** The text covers greedy replies only. Qwen3.5-9B's *sampled* success share on settled successes does rise (3.8 points, 0.7 to 7.1). It appears in the table but not in the prose.

*Fix:* add one sentence.

**8. Minor. Section 7.2, heading "Qwen3.5-9B writes what the task line suggests".** This is stronger than the data. The model writes a success for 37% of failures when the line names another object, and does not for 32% when it names this one.

*Fix:* "writes success more often when the task line names the action's object". Say also that Study 7's shift is unweighted, unlike Study 6's primary estimate. With composition weights I get 32.7 points and 1.9 (−0.2 to 4.2). The second upper limit exceeds the "about 3 points" now stated.

**9. Minor. Section 11 and "In short", free predictions of the other models.** "Whether the primary models would write them is unanswered" is true of this study only. The prompt-format study the note quotes has an audited written readout for Qwen3-8B (5.5 points, 1.5 to 10.3, labelled provisional) and for Gemma-4-31B (no success written at all).

*Fix:* add "in this study" and cite that result with its caveat. It does not certify anything here.

**10. Minor. Section 12, outdated number.** "Interval limits differ by at most 0.10 nats (Qwen3-8B …)" is no longer true. `comparison.json` gives 0.121 for Gemma-4-31B on items with no history.

**11. Minor. Section 12, coverage of the Study 7 recomputation.** The "14 estimates" exclude the ratio and the slope, although both are in the tables. I recomputed them and they match (1.175 and 0.982; 0.465 and 0.369).

*Fix:* say which readouts are not covered, or add them.

**12. Minor. Pre-specified secondary readouts not mentioned.** The design lists calibration error, Brier scores for the two score-based probabilities, kappa, and the rule "accept if the score is positive". All are in the frozen output. The note gives only the sampled Brier score.

*Fix:* add a short table, or one sentence pointing to the metrics file.

**13. Minor. Wording and record.**

- "Study 7's two primary tests" are two tests per model, four in the Holm family.
- Section 14 should record this second review; its "pending model" rows describe an earlier state.
- "Every disagreement has one form" is followed by two forms. Say "in every disagreement the classifier said 'other'".

## Answers to the remaining questions

**Licence.** D1 certifies each strong-tier model on its own rows (at least 80, agreement at least 0.95, reversals at most 1%). The gate file confirms that only Qwen3.5-9B (98 of 100) and Qwen3.8-27B (103 of 107) pass. The tier-level checks also hold. Treating the results as secondary and uncorrected, with no confirmatory test, follows D1. Using the seven-model Holm family and not the three-model one follows the design. I found nothing read in the note that should not be read.

**Post hoc marking.** The neutral-line comparisons in section 7.2 and the weighted split are marked. The per-kind written shifts will need the same mark once added.

**Clarity and privacy.** Terms are mostly defined, apart from finding 6. I found no equations in lists or tables. A pattern search and my reading found no personal names, emails, local absolute paths or venue plans. Host names in the metrics files are redacted.

## What I recomputed

All with my own code and a separate bootstrap. I used only the RQ2 cell counts from the frozen code.

- **Gemma-4-31B, Study 6:** weighted effect 1.223 (0.78 to 1.69); neutral split 1.73 and 0.50; take 2.42, move −0.51, heat/cool/clean −0.01; no history 4.03, with history 0.84; probability 0.017; median neutral score −23.6. All match.
- **Holm correction, seven models:** weighted estimates match for all seven. With 200,000 sign flips the same five are positive, and the other two have a corrected p of 0.072 (note: 0.070).
- **Study 7, both allowed models:** greedy levels, shifts and flips; neutral split; sampled shift; both accuracy readouts; both Brier changes; both rank correlations; flip AUC; ratio; slope. Estimates match to rounding, and intervals match within bootstrap noise. The Brier change over all items was first 0.1378 against 0.1363. My classifier had mislabelled one sampled reply that opens with an empty thinking block; the stored class is right.
- **Record:** the checksum list verifies, job partitions and card types match section 10, and the audit counts match the gate files.

## What I did not check

- The audit keys, the labels themselves, and the count of unclosed reasoning traces.
- Any generation or Study 7 value for Qwen3-8B, Llama-3.1-8B, Gemma-4-31B or the thinking-on condition.
- The GPU-hour total, the prompt rendering check, and unchanged text, except where new material affects it.
- For Gemma-4-31B, the yes/no split, twin comparisons and AUC rows; I read these in the tables but did not recompute them.
