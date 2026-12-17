# Failed and unsupported explanations

Each row is an explanation that was either locked in advance and failed, or checked here and not supported. Thresholds from `11_hx_spec.md` were not revised.

| Explanation | What was checked | Result | Status |
|---|---|---|---|
| Margin-to-tau predicts which models show DepDAG pv10 harm | Locked rule on DepDAG qual; even confirmatory half | Only Gemma's "neither" is confirmed. Qwen3.5-9B even-half fail `+0.423` | Failed prediction. Not an explanation |
| The class-mean margin stands in for the chosen pair's margin | Pearson correlation and sign agreement, qual then confirmatory | Qwen3.5-9B pv10: `r = 0.17`, opposite signs on 105/386 changed states | The average is a different object. It does not by itself explain the miss |
| The 0.5-nat band hides failure-enriched crossings | Band rate versus actual `L` crossing of each condition's tau | Qwen3.5-9B confirmatory: failing band 0.111 vs crossing 0.096; useful band 0.419 vs crossing 0.295. Useful exceeds failing on both | Not supported. The crossing event is also useful-enriched |
| Empty acceptance can be ignored | Class contribution to the fail gap | Qwen3.5-9B pv10 fallback `+0.453` of a net `+0.507` | The rule omits the term that carries most of this model's fail gap |
| Fail count and regret are one estimand | Same states, pv10 versus argmax | Qwen3.5-9B argmax fail `+0.567`, regret `−0.253` | They are different sums. A feasibility margin matches neither |
| Restoring suppressed useful actions removes the fixed-trajectory fail gap | Diagnostic splice at the aware tau, sham-matched | Qwen3.5-9B `−0.040` fails/ep versus sham `+0.007`; inflated-fail splice `−0.280` versus sham `−0.019` | Not supported for the fail bit. Closed-loop `corr_supp` is a different estimand and is not overturned |
| The LLM step count is flat because the proposer offers fewer useful prerequisites | Logged `n_useful_prereq_proposed` | Blind 6.83, aware 6.47 per episode. Unnecessary executions `−0.992`, fails `+0.958` | Not supported. Acceptance changes; the proposal count of prerequisites does not |
| That cancellation is the same inside the controlled proposer | Development unnecessary counter; confirmatory identity `steps = fails + opt_steps` | Unnecessary sum 0 on topdown development. Confirmatory step gap equals the fail gap (residual 0) | The opposition is absent under `topdown_chain` |
| The cancellation is causal mediation by proposer relevance | Within-regime signs; cross-regime confounders | Opposite signs in 4 of 6 LLM cells; same sign in `history_only` depth 2 and 3. Seeds, cell sizes, and censoring differ across proposers | Arithmetic only. Not identified as a causal effect |
| Harm grows with depth only because there are more decisions | Kitagawa split of the fail gap, ratios of means | Qwen3.5-9B rate term exceeds the decision-count term at depth 2, 3, and 4. Per blind step the gap is flat (`+0.36`, `+0.28`, `+0.30`). Qwen3-8B's decision-count term is negative | Both terms move for Qwen3.5-9B. Not a scaling law, and not pure exposure |
| One operating point separates all four models | Not fit | Gemma has no pv10 fallback. Mistral's net fail gap is `+0.080` because residual benefits offset fallback. Qwen3-8B's benefit versus blind is largely the neutral line (`−0.407` vs aware−blind `−0.347`) | No pooled classifier was trained. A new threshold would be a retune |

Supported descriptive restrictions, which are not explanations of the locked rule: the pv20 sign change is a shift in class contributions (fallback shrinks, residual benefits grow, inflation does not); odd and even halves agree on the sign of each Qwen3.5-9B class contribution; topdown extra steps are failures; LLM extra failures and fewer unnecessary successes offset in the step sum.
