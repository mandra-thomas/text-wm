# X34 v2 in plain words (2026-12-14)

**Status: NOT frozen. NOT approved. Nothing has been run on a GPU.** No model score of any kind was opened to write
this. The X34 practice competence readings remain sealed. The full design is `X34v2_design.md`. The two independent
reviews, one of the method and one of the code, are saved beside it, with responses in its §11.

## What it tests

Language models used as world models raise their predicted success for an action when the stated goal names the
action's object, even when the goal says nothing about the outcome. The working explanation is that the model treats
the goal as a hint of success and leans on it most when the history has not settled the outcome. X34 v2 asks whether
that explanation predicts where the effect is larger.

The new test is in BabyAI, a grid world whose simulator shares nothing with the text-game engines used so far. Every
item starts with a fixed note. It says the agent moved at random, regardless of its task. It also says what each view
shows, how big the room is, and which objects are in the room (without saying where). The test then compares two
kinds of item:

- **Uncertain items.** The log of the agent's moves stops recording what it sees for the last four actions. The agent
  ends up facing a cell it has never seen, so whether the named object is there is a matter of chance. The chance is
  computed from the world generator, whose rules were checked against its source code, and it does not depend on the
  goal.
- **Matched settled items.** The same kind of log, the same last four actions and the same number of earlier steps.
  The agent ends up facing a floor cell it saw empty earlier, so "pick up the X" must fail.

The explanation predicts a larger goal effect on the uncertain items, no negative effect anywhere, and a difference
that survives adjusting for how likely the model thought success was without any goal.

## What changed during the work, and why

- **The draft's uncertain items could not exist.** In this game's text format the agent always sees the four cells
  around it, so nothing it faces is ever unseen. Uncertainty needs a gap in the log; v2 adds one, the same for every
  item.
- **The draft got the generator's placement order wrong.** It assumed the agent was placed last. In fact the generator
  places the agent first, keeps objects off the cells next to the agent's start, and throws away worlds where an object
  is unreachable. The reference now follows the real generator. On 300 built items, the engine's actual successes
  match the reference's expectation.
- **The method review found a blocking flaw.** Without the note, naming the object in the goal would tell the model
  that the object exists, which is a legitimate reason to raise the predicted success. A perfectly rational model would
  then have shown the "effect". The note now lists every object for every item, so the goal adds nothing. The note also
  rules out two other legitimate readings: that the agent turned towards its goal, and that an unlisted cell was empty.
- **Effects are read in each model's own spread units**, as v1 does for settled failures. Fixed log-odds units would
  suit some models and not others, because their spreads differ about five-fold.

## What it can conclude

- For models that pass the gates: whether the goal effect on uncertain items is larger than on matched settled items,
  in an engine unrelated to TextWorld, against references from the generator.
- Whether there is a goal effect at all on items whose outcome is genuinely open, where, given the note, any such
  effect is unwarranted.

## What it cannot conclude

- **Why environments differ.** They differ in many ways at once.
- **Anything about training data.** The training-data explanation for these models cannot be tested, because their
  training data are unknown. Only the house-world studies test it.
- **That the interaction is absent.** At the planned sizes an "about zero" reading of it is almost unreachable.
- **Anything about outcomes near even odds.** BabyAI's uncertain items mostly have a success chance below 1 in 10. A
  τ-bench retail version (the customer-service tool-use environment) with chances near 2 in 3 is feasible but not built.
- **Whether a null reflects the mechanism.** The log gap and the note are a format the models' examples never show, so
  a null result may reflect the format. A model that ignores the note could still be reasoning legitimately.

## Gates (no gate looks at a goal effect; none is relaxed after data)

- **Complete and valid.** Nearly every item must be scored, and the yes/no answers must carry most of the probability
  (v1's validity rule).
- **Competence in the new format.** Settled successes must be told apart from settled failures better than surface cues
  alone manage. Cues reach about 0.72 here, so the bar is about 0.77 instead of v1's 0.70.
- **For the interaction only.** The model must rate uncertain items as more likely to succeed than matched settled
  failures, and the two classes must not be separable by surface cues alone (at most 0.75).
- **The settled-failure test.** Its label is v1's own reading, with v1's gates.

## Power and cost

**Power.** With 300 items per class, an interaction of 0.4 in the test's own units is detected about 93% of the time.
One of 0.2 is detected about 19% of the time. With no true effect there were no false positives in the simulation.
Heavy-tailed noise changes these by at most a few points.

**Cost.** The only committed throughput record is the practice job: 28 minutes on one L40S for four models. From it,
and scoring only what some test reads, the minimal plan is at most about 0.8 GPU-hours for four models. That rises to
1.2 if v1 has not yet scored its settled-failure items. A small smoke run adds up to 0.3. The full plan is about 4.7
GPU-hours, or 7.1. These are upper bounds. A scoring command for the aligned and swapped goal lines still has to be
written.

## What needs the owner

- Whether to run anything, and which plan. Cluster access ends on 17 December, and no later compute is authorized.
- Confirming the standardized scale for the new tests.
- Whether the new tests are confirmatory or exploratory (exploratory recommended for the interaction).
- The v1 choice between designed and cue-balanced constructions, still open.
- Whether to build the τ retail uncertain class.
- The prompt format: the note's wording, and whether to add an example showing the note and the log gap.
- Whether to tag the commit holding the predictions.
