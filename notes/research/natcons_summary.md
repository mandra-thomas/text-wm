# Natural consequences of goal-dependent world-model errors: summary in plain words (2026-12-14)

**This is a design, not a result. It is NOT frozen and NOT approved, and nothing in it was run on a GPU.** The full
design is `natcons_design.md`; the independent review of its first version is `review_natcons_method_2026-12-13.md`.
The changes made after that review have not been reviewed again.

## What the question is

When a language model is asked to predict what an ALFWorld game will reply to an action, it predicts success more
often for actions on the object the agent's task names, even when the game's history already shows that the action
must fail. The question is whether this changes what a real agent does, and whether that costs it games.

## Why earlier attempts could not answer it

The decision that matters is rare. A competent agent (the frozen Qwen3-8B agent that sees the list of legal actions)
proposes a failing action on its task's object at about 3 steps in 100, in about one game in six. Its world model can
only change the outcome of such a step about half the time, because a rejected proposal is executed anyway unless the
agent has an acceptable alternative. That leaves about one such decision every three games. Earlier studies either used
a planner that offered these actions far more often than the agent would propose them (so its exposure was not
natural), used a rule under which the world model almost never changed a choice, or removed the list of legal actions,
which produced an agent that never wins. Even if the bias were total, one wasted step every three games could not cost
much success. These are rates already in committed results; what is not known is how many of those failing proposals
are ones the history had already settled.

## What the design does

It keeps one agent and one decision rule fixed and changes only whether the world model is told the task. In the
representative part, the agent plays new training games with the task-blind world model; nothing is selected. The
design counts how often a decision arises where the world model's verdict on a settled-failing action would change what
the agent does. At exactly those states it then asks what the task-aware world model would have made the agent do, so
the comparison is made on states the treatment did not shape. A second, task-aware run of the same games measures
success. In a separately labelled stress test, a settled-failing action is put first in front of the rule at every
natural opportunity, so that its cost can be measured when it does arise; that part says nothing about how often it
arises.

Gates come before any comparison: the agent must win at least 30% of pilot games on its own, the task-blind world
model must tell working from failing actions well, and the natural number of relevant decisions must reach a threshold
fixed in advance (0.5 per game for 400 games, 0.25 for 800). If a gate fails, the study stops there and says so.

## What it can and cannot tell us, from simulations built on committed numbers

- With about 800 new games, a decision-level effect of the size seen offline would very probably be detected, **if**
  most of the agent's failing proposals turn out to be settled ones. With 400 games it might well stop at the
  exposure gate.
- A change in success cannot be detected at natural rates with any affordable number of games. At best the study can
  say that success did not change by more than about 2 points, and how confidently it can say even that depends on
  how often episodes that start to differ end differently.
- In the stress test the decision effect would be clear, but a success cost of 1 to 3 points would usually still go
  undetected at 274 games.

## Cost

From measured speeds of earlier runs: about 5.6 GPU-hours for a decision-level-only version with 400 games, 6.6 with
the success arm, and about 21 for the full version with 800 games, a second world model, an oracle and the stress test.
The program has 7.4 unallocated GPU-hours, and cluster access ends on 17 December. The version the simulations say is
needed (800 games) is therefore over budget.

## What should happen first, without a GPU

Three counts can be computed on the laptop from archived records: how many of the agent's failing proposals were
already settled; how often the task-aware and task-blind world models disagree in the "wrong" direction; and how many
distinct alternatives the agent's samples offer. The first of these decides whether the representative test is
feasible at all.

## Decisions left to the owner

Whether to spend any GPU time and on which version; whether the recommended agent is acceptable, given that it was
chosen after reading earlier results; the assumed success cost of one wasted step (it sets the margin); whether to run
the three archive counts first; and whether the revised design needs a second independent review before freezing.

## Update, 14 December evening (laptop): what the archived per-state data show, and what is now ready

**Still a design: NOT frozen, NOT approved; nothing has run on a GPU.** Details are in `natcons_design.md`, section 11.

The archived step-by-step records of the earlier ALFWorld runs were read on the laptop. For the competent agent (the
one that sees the list of legal actions), a failing action on its task's object whose failure the history already
settles appears among the agent's own candidate actions at about 4 steps in 100, in one game in six. Under the stricter
definition the design uses (the agent has never yet handled the object), it appears at about 2 or 3 steps in 1,000: in
the whole archived population there are only a handful of such decisions. With the broad definition there are 64 to 90
decisions in 134 games at which the world model's verdict could change what the agent does.

On the owner's instruction the main deliverable is now a **decision-level comparison at exactly those archived
states**: each world model is shown each state twice, once with the task and once without, and the same decision rules
(verify-then-fall-back, trust-the-model, and SayCan's product) are applied to both sets of scores, with a perfect world
model as the reference. Seven world models are ready to score (four smaller "anchor" models and three larger ones). A
separately labelled stress test puts a settled failing action first in front of the rule at about 1,500 states, so
that the effect's size can be measured where the decision does arise. Whole-game success comparisons are dropped: they
cannot detect anything at natural rates.

What it can tell us (revised after the pipeline review): almost all of these natural decisions are failures because
the agent is in the wrong place or has its hands full, not because it has already seen that the object is absent, and
the agent often repeats the same failing action in a loop, so the 64 to 90 decisions are only about 25 to 30 distinct
ones. At natural rates the decision-level test therefore has about a 10% chance of detecting an effect of the size
measured earlier (11 points), and roughly even odds for a large one (25 points). Detecting the earlier size would need
about twelve times as many natural games, which is out of budget. The run is still worth its cost for the stress test
(972 inserted decisions of the "object already seen absent" kind), for measuring how well each world model predicts
action outcomes on natural states, and for comparing seven models on identical decisions. Cost: about 2.8 GPU-hours for
the four anchor models (Llama and Mistral reuse their archived scores), 5.4 more for the three larger ones, after a
smoke of about 0.45 GPU-hours.
