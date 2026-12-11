# X34 deviation and decision log (append-only)

The frozen files (`x34_crossenv_rules.md`, `x34_predictions.md` and its companion) are never edited. Anything that bears
on how they are applied is recorded here, with its date, before any score it affects exists.

## X34-D1 (2026-12-11): no X3 or X4 item is scored until the project owner rules

**The question.** `x34_crossenv_rules.md` §4 admits option A's larger models "only if adopted before X3/X4's freeze and
never after any X3 or X4 score". A measurement check that scored X3 and X4 development items under the neutral task
line would compute no goal effect, but read literally it would still be an X3 or X4 score, and the quantities it
measures (neutral-line competence, yes/no mass, non-degeneracy) are the ones that decide which models enter the claim
set. Running it could therefore close option A. The methodological review of 2026-12-11 (finding R2) raised this.

**What was done.** The frozen rule was not reinterpreted. The question was put to the coordinator, who referred it to
the owner as a choice: rule that neutral-line scores on development items do not count, or decide option A now.

**The default, in force unless the owner rules otherwise:** no X3 or X4 item, and no rules-stated prompt, is scored by
any model. Only X2's own items may be scored, with X2's own prompt and the neutral line, to check the scoring path.
The code enforces this (`wf.research.x34.score.require_identity_items`, with a test). A ruling is recorded here, with
its date, before that guard is changed. This entry changes no frozen text.

**State at this entry.** No model has scored any X3 or X4 item, under any task line.

## X34-D2 (2026-12-11): parts removed from the planned smoke before anything ran

The smoke first drafted (commit a3835ff) also scored the rules-stated arm on X2's items and two "cue-balanced"
constructions. All three were removed before any job was submitted.
- **The rules-stated arm**, because `x34_crossenv_rules.md` §2 requires the engine audit "before any score of the arm or
  stage", and the audit of the ALFWorld and TextWorld paragraphs has not been built (milestone M12a).
- **The cue-balanced constructions**, because a wider cue check showed they are not balanced (`x34_milestones.md`, M5b).
