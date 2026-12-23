# Handoff: Paper A conditional cost (manuscript)

Resume from `notes/research/DS/explanatory/HANDOFF.md` on branch `research/paperA-explanatory`.

## Goal

State the conditions under which a goal-induced change in a feasibility score changes execution cost, without a new classifier and without new GPU scores.

## Done

Branch `research/paperA-explanatory`, forked from `research/paperA-downstream` at `43efc25`. Frozen metrics were not edited.

- `notes/research/DS/explanatory/report.md` — the note to draft from.
- `framework.md` — identities, bounds, illustrations. Textbook results are labelled textbook.
- `decision/` — pv20 classes, severity, chosen-pair margin, band versus crossing. Gate: 40/40 DepDAG point estimates.
- `closedloop/` — step identity, depth accounting, proposal counts. Gate matched. LLM `steps_used` left not assessable.
- `interventions/` — three diagnostic splices and shams.
- `repro_audit.md` — duplicate qual scores, missing withlist regret, the two fail CIs.
- `failed_hypotheses.md`, `claims_matrix.md`, `gpu_remaining.md`.
- `review_round1.md` — independent check, 25 tests passed. One wording error (depth split called "more decisions") was corrected in `closedloop/report.md` before this handoff.

## Findings

1. Qwen3.5-9B DepDAG pv10 fail `+0.507` splits into fallback `+0.453`, inflation `+0.220`, suppression `+0.187`, other `−0.353` (`decision/metrics.json`). pv20 net `−0.080` because fallback shrinks to `+0.087` and other grows to `−0.487`; inflation stays `+0.253`.
2. Topdown closed loop: step gap equals fail gap, residual 0, because `opt_steps` is initial cost-to-go and every episode is won. Qwen3.5-9B `+2.678`, of which fallback `+4.456`.
3. LLM proposer: steps not assessable. Fails `+0.958` and unnecessary `−0.992` offset. Useful proposals 6.83 versus 6.47. Not mediation.
4. Diagnostic splice, fixed trajectory (Qwen3.5-9B, logged states). Correction (23 Dec): an earlier version of this item read the raw-copy splice as "restoring suppressed useful actions barely moves the fail bit" (`−0.040`, sham `+0.007`). That reading does not hold. The aware tau (`1.484`) is above the blind tau (`0.516`), so after the raw copy 296 of the 338 suppressed useful candidates are still rejected; the raw copy hardly restores them. Under the margin edit, restoring suppressed feasible actions removes `0.693` fails per episode, more than the whole `+0.507` gap (the edited policy fails `0.880`, below the blind `1.067`), and restoring inflated failures removes `0.280`. Both exceed their shams. The class deltas overlap and do not add to the gap. Details, intervals and scripts are in `margin_edit/report.md`; the class split is post hoc. The margin edit points the same way as the frozen closed-loop `corr_supp`.

## Reasoning

The manuscript should use the occupation identity, not a new threshold. Fixed-trajectory fail and closed-loop steps answer different questions: the first changes when the executed `works` bit changes; the second changes when the new action visits new states. Margin-to-tau stays a failed prediction. The band-versus-crossing check did not rescue it, because crossings are useful-enriched too. Depth is reported as an accounting split, per model, not as a law. Qwen3-8B's benefit versus blind is mostly the neutral line; the aware−neutral closed-loop gap is still `+1.011` steps.

## Running

Nothing in this analysis is waiting on a job. Do not touch the dirty `text-wm-research-paperA-downstream` checkout.

## Decisions waiting for the user

Whether the draft leads with the Qwen3.5-9B condition (fallback under a feasibility threshold; no cancellation when every success is necessary) or with the cross-model heterogeneity. The evidence supports the first as a mechanism paragraph and requires the second in the same section. Gemma is not a small version of the same effect.

## Next steps

1. Draft from `report.md` and `claims_matrix.md`. Stop if a sentence needs a number that is not in a metrics JSON.
2. Keep DS-CL-LLM `steps_used` out of the abstract. The secondary fail and unnecessary numbers may appear only with the failed gate named.
3. New scores only for item 1 in `gpu_remaining.md`, and only after that design is frozen.

## Traps

- Do not add the class contributions to the splice effects. They overlap.
- Do not impute withlist regret.
- Do not say the proposer caused the cancellation.
- Duplicate qual scores: quote taus from the confirmatory copy.
- `review_round1.md` still contains the old "more decisions" quotation. The corrected sentence is in `closedloop/report.md`.
