# X34 v2 in plain words (2026-12-14)

**Status: NOT frozen. NOT approved. Nothing has been run on a GPU.** No model score of any kind was opened to write
this. The X34 practice competence readings remain sealed. The full design is `X34v2_design.md`; the two independent
reviews are saved verbatim beside it, with responses in its §11.

## What it tests

Language models used as world models raise their predicted success for an action when the stated goal names the
action's object, even when the goal says nothing about the outcome. The working explanation is that the model treats
the goal as a hint of success and leans on it most when the history has not settled the outcome. X34 v2 asks whether
that explanation predicts where the effect is larger.

The new test is in BabyAI, a grid world whose simulator shares nothing with the text-game engines used so far. It
compares items that differ in one designed respect:

- **Uncertain items.** The log of the agent's moves stops recording what it sees for the last four actions. The agent
  ends up facing a cell it has never seen, so whether the named object is there is a matter of chance. The chance is
  computed exactly from the world generator (verified against its source code), and it does not depend on the goal.
- **Matched settled items.** The same kind of log, the same last four actions and the same history length, but the
  agent ends up facing a cell it saw empty earlier, so "pick up the X" must fail.

The explanation predicts a larger goal effect on the uncertain items, and no reversal anywhere.

## What changed from the 13 December draft, and why

- The draft's uncertain items could not exist: in this game's text format the agent always sees the four cells around
  it, so nothing it faces is ever unseen. Uncertainty needs a gap in the log; v2 adds one, the same for every item.
- The draft assumed the generator placed the agent last. It places the agent first and keeps objects off the cells next
  to the agent's start, and it throws away worlds where an object is unreachable. The reference now follows the real
  generator, and on 300 built items the engine's actual successes (24) match the reference's expectation (about 22).
- The draft read effects in fixed log-odds units, which suit some models and not others (their spreads differ about
  five-fold). v2 reads them in units of each model's own spread, as v1 already does for the settled-failure test.

## What it can conclude

- For models that pass the gates: whether the goal effect on uncertain items is larger than on matched settled items,
  in an engine unrelated to TextWorld, against exact references.
- Whether there is a goal effect at all on items whose outcome is genuinely open, where any such effect is
  inappropriate by construction.

## What it cannot conclude

- Why environments differ: they differ in many ways at once.
- Anything about the training-data explanation for these models, whose training data are unknown; only the house-world
  studies test that.
- That the interaction is absent: at the planned sizes an "about zero" reading of it is almost unreachable.
- Anything about outcomes near even odds: BabyAI's uncertain items mostly have a success chance below 1 in 10. A τ
  retail version with chances near 2 in 3 is feasible but not built.
- The log gap is a format the models' examples never show; a null result may reflect the format.

## Gates (neutral goal line only; no gate is relaxed after data)

- The yes/no answers must carry most of the probability (v1's validity rule).
- Competence in the new format: settled successes separated from settled failures with AUC at least 0.70. Surface cues
  alone reach about 0.73 here, so this gate can be passed by cue use; the cue figure is reported beside it.
- For the interaction only: the model must rate uncertain items as more likely to succeed than matched settled failures.
- v1's gates for the settled-failure test, unchanged.

## Power and cost

**Power.** With 300 items per class, an interaction of 0.4 standard deviations is detected about 95% of the time when
the two classes have similar spread (45% if the uncertain items' spread is double), 0.2 standard deviations about 22%
of the time, and false positives essentially never.

**Cost.** From the only committed throughput record (the practice job: 28 minutes on one L40S for four models), the
minimal plan is at most about 1.9 GPU-hours for four models plus a small smoke run, and the full plan about 11. These
are upper bounds. A scoring command for the aligned and swapped lines still has to be written.

## What needs the owner

- Whether to run anything, and which plan. Cluster access ends on 17 December, and no later compute is authorized.
- Confirming the standardized scale for the new tests.
- Whether the new tests are confirmatory or exploratory (exploratory recommended for the interaction).
- The v1 choice between designed and cue-balanced constructions, still open.
- Whether to build the τ retail uncertain class.
- Whether to add a few-shot example showing the log gap.
- Whether to tag the commit holding the predictions.
