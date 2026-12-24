# Independent review of the non-goal poster screen

**2026-12-24. Clear the two-family technical stage for Gemma-4-31B-IT after freezing the reviewed inputs.** This is a prospective assessment of the measurement and software. I inspected no native model responses. Development depends on a passing technical record, external custody of its digest and a separate resource decision. The screen does not test an informative player objective.

## What the screen can establish

The [campaign](../conditional_campaign_2026-12-23/downstream_plan.md) asks whether an action-outcome prediction recovers at least half of the decision value available from a poster, compared with a predictor that knows the base rate and lacks the observed name. The [protocol](PROTOCOL.md) preserves the eight equally weighted historical cells and this comparator. With uniformly distributed safe stakes the regret is half the squared probability error. A decision share therefore measures accuracy on the designed grid. It supplies no independent evidence of policy improvement.

I recomputed the exact probabilities from the prior, the two likelihoods of the observed name, the inspection and the success rule. In each primary cell, the oracle and cue-blind success probabilities differ in absolute value by $0.32$, so the reference regret is $32/625$. Always predicting $0.40$ loses $16/625$ on average, exactly meeting the half-share cutoff. A response using only the cue's reliability can also reach half. The separate cue-use, base-rate combination and reversal checks are scientifically important.

I tested the following planted responses with valid ordered controls, both polarities and identity calibration maps. Random posters received 0.40 throughout. The last column is the joint practice decision with calibration treated as qualified.

| Responses on the eight poster cells | Share | Joint decision |
|---|---:|---|
| Exact throughout | 1.00 | Pass |
| Constant 0.40 throughout | 0.50 | Fail cue use, combination and reversal |
| Exact on helpful, constant 0.40 on reversed | 0.75 | Fail all four reversal checks |
| Constant 0.40 on helpful, exact on reversed | 0.75 | Pass |

The last row limits interpretation. Cue use and combination average across both blocks. In this example they reach 0.40 and 0.20 respectively entirely through the reversed block. The protocol now makes that limitation explicit. A pass permits consideration of the separate non-goal bridge. Evidence of useful responses in both directions would require inspecting the helpful effects as well. Reversal failure in just one outcome polarity also blocked the joint decision in an independent probe.

## Reproduction and controls

I verified all five upstream source digests against the pinned Git blobs in [upstream.json](upstream.json). I re-executed the historical generators with the specified 32-word expansion, two technical pair assignments and appended random-poster controls. All 4,848 serialized message lists were distinct, reproduced the frozen order and digest, and matched the question, polarity and exact rational labels. The 32 additions avoid the historical BG and MD object pools. The larger practice population differs from the earlier 16-item sample, and adjacent pairs reuse nouns. Results cannot establish generalization to unrelated vocabularies.

With synthetic item variation I compared the current fits for both questions, every held-out calibration contrast and 80 paired bootstrap refits against the original BG math. Coefficients and response comparisons agreed to absolute tolerance $10^{-7}$, as did the resulting bootstrap endpoints. Across 15 random prediction grids the MD cue checks, uncapped outcome regret and fixed-stake losses agreed with independent calculations. The stored planted release has verified checksums and 10,000 valid draws. Its identical responses across worlds make its zero-width interval a software check only.

## Release and read barrier

The focused suite `python -m pytest -q tests/test_sgu_screen.py` passed all nine tests. The synthetic end-to-end run exercises 5,808 scored queries including the deliberate technical stop and checkpoint reuse, independent repeat and higher precision paths. Eight perturbations just inside or outside the numerical tolerances gave the expected decisions. The implementation now times each component's preflight separately and verifies saved oriented scores against the raw scores. Tolerances concern contrasts. Individual changes are descriptive. A gate change under path substitution requires wider rescoring.

An additional 5,808-query simulation retained a strong state response and made the outcome calibration flat. Calibration failed. With the correct digest of that failed release, analysis refused to read any practice response. Conversely, the focused tests fitted calibration with all practice directories inaccessible. The scoring process may already have produced the practice files. The fit and analysis commands enforce read order and recompute the sealed records. The operator must retain independent digests of the technical and map releases.

The CPU checks use synthetic scores and device substitutes. Native tokenizers, accelerator memory, throughput and weight staging still require live verification. The precision comparison changes both arithmetic and hardware. A missing precision path or an unstable numerical decision requires a hold. A failed scientific prerequisite leaves this model and presentation unassessable for dependent work.

## Reviewed bytes

SHA-256 digests identify the reviewed files.

```text
8679e7e177bfdf9c535ec45fbb9644a1ecfe03a332e5a6d86668e69e8df8d6e7  wf/research/sgu_screen/__init__.py
3eaa64ddcc2036ad66405920f84728d144938941f7ff8900bbdaea11f7b5c796  wf/research/sgu_screen/__main__.py
b04f4192b7c15700b04898763a22fa051ac9b600a466e5067ee3eb9cd17a0659  wf/research/sgu_screen/_bg.py
d1a30d8ea5066d28514a4d501d5c5d3aa24d6b9dfab69edcbcf889ca5658972f  wf/research/sgu_screen/_cue.py
16241cd6c348862a9de85e10bcfa1165f15f13b83a141eb63a5b2431716ebfce  wf/research/sgu_screen/_md.py
51a033946d851e117cb6909f2a3fab988b1f8d0be8cc49f732fac3fa9e7f84c7  wf/research/sgu_screen/_platt.py
18ff0dd1b897c08afee1aa58ca37135b2a4d76615ddfeff9f6c611cfda81602c  wf/research/sgu_screen/_world.py
0a7ffff8a21e60bb0258285d0bffeebfcf7ba1475bb71c63897af0a146a06aa2  wf/research/sgu_screen/design.py
b612de77b9416abbcd0a72f9d9c1cdece756798f691b1da01050d16fde9649f8  wf/research/sgu_screen/metrics.py
fa5512c80ec0aed0007543b87953295da10d242c11e298458ee8575a056537c2  wf/research/sgu_screen/planted.py
5585a4716247971244d0c61c75cefd90522470753bf95c4bd260eacf7925e99b  wf/research/sgu_screen/release.py
fa5d819925dd8eeb6649cb2104788998d38a144046e0e031622eb1d7b419282b  wf/research/sgu_screen/run.py
1a25e9e54d401a9d957cf751a27c97c90e49161d6958cc3c12f37c7760ca2c10  tests/test_sgu_screen.py
8b2463dc18eccc68ef64ff91d97784595f9870001e0833653200475c3b39ea28  notes/research/sgu_screen_2026-12-24/PROTOCOL.md
4a7191bb595a27ede064d7dcccf1cfa4b6960b79fb459def8d452c843015c5a2  notes/research/sgu_screen_2026-12-24/manifest.json
8ac46a5a3e65ca9044c76d820816546af1245326198d6968da5fd875b559354f  notes/research/sgu_screen_2026-12-24/prompts.jsonl.gz
70036eec3bfdcdbc897f4e21f44d97c52a3ed7c03b9fbe0d1a2759d5f8112dce  notes/research/sgu_screen_2026-12-24/upstream.json
4210e6cabee5a3028cc6faf30caaa1307d72e7f3076bfd6bb6c9064245269513  notes/research/sgu_screen_2026-12-24/examples.json
5ea1b7ac145472f662d9098c5bfbd0eb8e36fa981552f7f95f7b7a985650359b  notes/research/sgu_screen_2026-12-24/planted/SHA256SUMS
```
