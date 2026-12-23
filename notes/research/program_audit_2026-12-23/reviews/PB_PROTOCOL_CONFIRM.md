# Independent confirmation of the amended protocol

**Ready for implementation and independent code review.** I compared `PB_PLAN_v1.md` (SHA-256 `b867b21b3200b4ec40e8686c1b43071ee7836be75682ead3cc40cddd8a53bf59`) with `PB_PLAN.md` (SHA-256 `f5e8e3ff267238b77920f3d6b95f7168360b9416e4cef589c8592001a6f8da59`). Lines 1–116 are unchanged. The binding amendments address all five ranked findings in `PB_PROTOCOL_REVIEW.md`.

Lines 120–128 supply the missing normalized measures and denominator convention, paired changes in absolute excess, gross changes, and evidence and length partitions. The descriptive finer forecast preserves the nine-test family. Lines 130–142 resolve file and role binding, gate attestation, signed forecast interpretation, and independent arithmetic checks. Lines 144–148 specify symmetric gain and loss rules, a conservative numerical-constant convention, precision limits and aggregation. The original holdout and comparator restrictions continue to apply.

One implementation detail deserves an explicit label. Average the within-seed partition decompositions as required on line 128. Their sum is the average of the **per-seed** cancellation amounts. Computing cancellation after averaging the seed signed means instead also includes cancellation between seeds. For seed means $B_s$ and mean absolute movements $M_s$, the exact relation is

$$
E_s[M_s]-|E_s[B_s]|=E_s[M_s-|B_s|]+E_s[|B_s|]-|E_s[B_s]|.
$$

If both quantities appear, show the between-seed term or label the totals separately. A planted pair of opposite constant shifts across seeds distinguishes them. Keep the seed-mean-item pattern separate as specified. This is an implementation clarification with no extra hypothesis test.

No score fields or empirical contrasts were opened. Execution remains conditional on the independent implementation review and passing planted tests at lines 106–115. No substantive protocol changes remain.
