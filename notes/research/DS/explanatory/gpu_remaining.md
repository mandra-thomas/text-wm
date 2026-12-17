# Inference that archived scores cannot support

Ordered by what it would change in the paper. CPU work that is already done is not listed. Do not resubmit a frozen gate, and do not refit taus.

1. **Closed-loop re-execution of one splice class.** The fixed-trajectory splice says Qwen3.5-9B's pv10 fail bit moves when inflated failures are put back on the blind logit (`−0.280` fails/ep) and barely moves when suppressed useful actions are restored (`−0.040`). The frozen closed-loop suppression correction removed the `+2.678` step gap and the inflation correction removed none of it. Those estimands meet only if the restored scores are followed into the states they actually produce. Archived traces store `L` on the realized path. Successor states were not scored. One confirmatory design, Qwen3.5-9B, both proposers, three diagnostic arms plus a count-matched sham, is the experiment that distinguishes "the fail bit moved" from "the episode left the logged path." Label the arms diagnostic.

2. **Natural ALFWorld closed loop, not another fixed-trajectory pass.** withlist fail harm is frozen for three models (`+0.257`, `+0.607`, `+0.629`) and null for Gemma (`−0.021`). CF1 confirms the one-step labels. CF5 intervals on cumulative fails contain 0. A real episode in ALFWorld is the missing occupancy term. It needs the environment and fresh scores along the counterfactual path. DepDAG does not substitute for it.

3. **Do not run Qwen3-8B or Mistral as LLM self-proposers for a harm test.** Development qualification already shows they are not competent proposers (win rates about 0 to 0.07). A failed competence gate would make the contrast not assessable. Gemma as a self-proposer was not in that screen; it is a separate design if the question is whether an immune verifier stays immune when it also proposes.

4. **Regret on withlist is a CPU labelling gap, not a GPU gap,** if the ALFWorld engine can still compute cost-to-go for the 3114 candidates whose `regret` field is null. Do not impute 0. Until that field exists, withlist claims stay on the fail endpoint.

5. **Not worth new scores.** Another margin threshold. A pooled model slope. Rescoring DepDAG qual to remove the duplicate blind files (the confirmatory copy is the one that matches frozen tau; the duplicate is documented). TextCraft, where the verifier does not change the decision.
