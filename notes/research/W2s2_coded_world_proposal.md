# W2s2 proposal: the shortcut test in a fully coded world (NOT approved; 2026-12-12)

**Status: proposal only. NOT approved, not reviewed, not frozen; nothing has been run.** It would be post hoc (motivated
by `W2s_results.md` and `W2s_followup.md`).

## Question

W2s found that breaking the training data's take–listing contingency removes about half of the absent arm's goal effect
on take failures in nats, and most of its mention effect. A limit fixed in advance remains: that cannot tell

1. a shortcut **learned** from the transcripts, from
2. a **pretrained** link between a named object and success that the broken data's counter-evidence overrides.

## Design in one paragraph

Repeat W2s's absent arm, with broken and sham versions and seeds 16 to 24, in a world where every object-type name is
replaced by W2's fixed codebook word wherever it occurs: observations, actions, room line and test lines (aligned,
swapped and mention). Receptacles are coded too. The codes have no pretrained meaning, so any sham effect is learned
from the transcripts, and so is its loss in the broken version. Compare the coded r with W2s's r of 0.49:
- a coded r near 0 with a clear sham effect shows the contingency alone can produce the effect;
- a coded sham effect near the backbone would mean the natural-word effect needs pretrained meaning.

## What it would need

- **Code:** a coding transform applied before W2s's `modify.build`, plus coded item prompts. Small, and reusing
  `lines.CODEBOOK`.
- **Checks:** that the coded vocabulary tokenizes cleanly, and that the cue tables are unchanged by coding.
- **Process:** fresh seeds, one methodological and one implementation review, a freeze, and a smoke. Its gate would
  need a fresh competence calibration on coded data.
- **Cost:** 18 runs at about 0.155 GPU-h, roughly 2.9 GPU-h, plus a smoke. This exceeds what remains of W2's cap
  (about 0.25 GPU-h), so it would need pool compute and a pre-specified rule.

## Risks

- A coded world may be harder to learn; competence could fail, which the gate would report.
- Coding also removes any pretrained help with the dynamics themselves, not only the link.
