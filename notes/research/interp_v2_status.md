# Interpretability v2 (IV2): status of the existing Qwen3-8B pilot, 2026-12-15

This note answers one question before any new design: what did the first interpretability study on Qwen3-8B
establish, what do its reviews say about the limits of those results, and what remains unidentified. Everything here
is read from committed notes and code; nothing was rerun. The new design that follows from it is
`notes/research/interp_v2_design.md`.

## 1. What was run

The **minimal interpretability pilot** asked where, inside Qwen3-8B, the agent's task line enters the model's yes/no
prediction of whether an ALFWorld action will succeed, for failing actions whose failure the history already decides.

- Design: `notes/interp_design.md`, five amendments, five review rounds (`notes/interp_review5.md` is the last; its one
  must-fix item, R5-MF1, about direct-path exclusions moving the onset earlier, was fixed before the freeze). Frozen at
  tag `interp-design-frozen-2026-11-22` (commit `7ade3b9`, branch `interp`).
- GPU stages: one L40S job (7245822, 3 h 33 min) at the frozen commit, in the older study stack (torch 2.6.0,
  transformers 4.51.3).
- Analysis: one deviation before any output was read (`notes/interp_deviation_analysis_fix.md`); the reported run is job
  7295359 at `c73147e`.
- Results: `notes/interp_results.md`, including section 13, an independent audit made after the results were written
  (merged from branch `interp-results-audit`). Compact metrics: `notes/interp_metrics.json`.
- Code: `wf/interp/` (prompts, hooks, patching, directions, probes, pilot, analysis), tests `tests/test_interp*.py`.

The readout was the yes/no log-odds at the answer position,

$$
D = z_{\text{Yes}} - z_{\text{No}},
$$

and the goal effect on an item was the change in that readout when the task line names the action's object (the
"aligned" task) instead of another object in the room (the "swapped" task),

$$
\Delta D = D(\text{aligned}) - D(\text{swapped}).
$$

Its mean over the 4,666 history-decided failures was about 2.8 nats. Qwen answers "No" on nearly all of these items
under both tasks, so the pilot localizes a shift of log-odds inside an answer that stays "No".

The study was a calibration run by design: it reports readings against provisional bands and attaches no verdict to
any hypothesis.

## 2. What the pilot established

These results survive the audit (section 13 of the results note), with the qualifications given in section 3 below.

1. **The tooling is valid on the real model.** Every item's effect was reproduced: 2.782 nats against 2.783 logged, with
   an item correlation of 0.998. Prefix, batch and rounding checks held. Random directions removed nothing (−0.006 to
   +0.014 of the effect). A CPU re-implementation of the last-layer ablation agreed with the GPU (0.497 against 0.499
   at step 0).
2. **The path of the aligned-versus-swapped difference through the token positions.** This was measured by activation
   patching. Noising means running the aligned prompt and overwriting one group of positions at one layer with the
   swapped run's activations; it asks whether those activations are needed. On 100 patched items the difference starts
   at the object's name in the task line. By layers 11 to 15 it sits almost entirely on the action's own object word.
   That word alone carries 0.81 of the effect under noising at layer 15, and its aligned state is also sufficient:
   0.85 under denoising, the reverse patch. The difference then passes through the question (peak 0.54 at layers 19 to
   21) and reaches the answer position, which carries more than 0.9 of it from layer 22 on.
3. **One direction at the answer position carries most of the effect after it arrives there, on later steps.** The
   direction is the mean aligned-minus-swapped difference, estimated on the other half of the games. Mean ablation
   (setting a direction's component to a fixed midpoint) removed 0.81 of the effect at layer 24 and 0.90 at layer 28
   on later steps. At layer 28 this kept 93% of the model's neutral-task gap between succeeding and failing actions
   (ratio 0.938), but it raised every neutral readout by about 1.2 nats.
4. **After step 0, naming the object without making it the goal reproduces almost the whole effect** (audit, section
   13.2). For the 3,861 later failures whose history does not name the object, a sentence "There is a {object}
   somewhere in the room." added to the swapped prompt raised the readout by 2.26 nats, against 2.29 nats for the
   aligned task. At step 0 it reproduced only 29% (2.21 against 7.70 nats).

## 3. Limits found by the reviews and the audit

The audit's own classification (results note, section 13.4) is: replication achieved; causal localization partial;
computational mechanism not achieved; semantic interpretation not achieved. The specific limits are these.

- **The route is largely forced by prompt order.** In a causal model the only later positions that can carry "which
  object the action concerns" are the action's object tokens. Any account must route through them, so the patching
  map says where the difference is used, not what it means. Group shares are also not additive. At layers 9 to 12 the
  shares show redundancy (the task-line name and the action's object word each suffice). At layers 18 to 22 they show
  synergy (the question and template tokens are each needed). No edge of the route was tested.
- **The low history share cannot detect the history being used as evidence.** The history tokens after the task line
  hold the same text in both prompts, so a model that reads unchanged evidence but weighs it differently under the two
  tasks shows a history share of zero. Testing evidence use needs the task crossed with counterfactual histories. The
  pilot had none.
- **"After arrival" is fragile.** The later-step onset reading rests on one percentile lower bound (0.566 against a 0.6
  threshold). It flips to "inconclusive" under normal or basic bootstrap intervals. The onset rule is also asymmetric:
  a wide interval at the arrival layer gives a substantive reading.
- **The step-0 "inconclusive" reading mostly reflects a pooled direction.** The step-0 and later mean differences
  have cosines of 0.41 to 0.58. A step-0-specific direction removes 0.88 to 0.94 of the step-0 effect at the last layer,
  against 0.50 for the pooled one.
- **The 0.44 cosine between the task direction and the model's "success" direction is confounded with object
  mention.** 88% of determined successes have a history naming the object, against 7% of later failures. A
  failures-only contrast between "history names the object" and "history does not" aligns with the task direction as
  much as the success direction does, or more.
- **The generic-success (H4) intervention rows were empty by construction.** They were defined at the answer position
  before the effect arrives there, where no edit can move the readout. The audit recommends reading them at the
  action's object position, where the effect lives at those depths.
- **The hidden-state probe was trained on failures only and shares the mention confound.** Its shift cannot be read as
  a belief shift.
- **The mention control asserts existence.** "There is a saltshaker somewhere in the room." states that the object
  exists. It therefore cannot separate a lexical or entity-mention account from the task being used as evidence that
  the object exists.
- **Format.** Every readout used Qwen's thinking-off template with its empty think block. The block enlarges the effect
  in nats and shapes the step-0 numbers.
- **Scope.** One model, one format, one GPU type, 100 patching items and 125 ablation items from one half of the games.
  No attention heads or MLP blocks were patched.

## 4. What remains unidentified

The audit listed four accounts that each reproduce every patching and ablation result of the pilot. These are lexical
repetition; goal relevance or plan consistency at the action; a belief that a named goal object is available (a weak
form of belief change); and a mixture of these by step. The pilot excludes none of them.

Measured against the owner's list of competing explanations, the pilot leaves these questions open.

| Explanation | What the pilot could say | Why not more |
|---|---|---|
| Failed state registration | nothing | no probe of the deciding fact from the history (stage 1 was never run); ALFWorld facts are confounded with mention |
| Failed inference from a registered state | nothing | no state representation was measured, so "represented but not used" cannot be read |
| Action presupposition | nothing | no item shows the same state question with and without the action |
| Semantic priming by the goal object's mention | consistent (mention reproduces the later-step effect) | the mention sentence also asserts existence; no equal-words control without existence or goal role |
| Generic success or answer bias | not assessable | the H4 rows were empty by construction; the success direction is confounded with mention; no polarity-reversed question |
| Residual distortion after correct registration | nothing | registration was not measured on the same items |
| Legitimate evidence use | nothing | ALFWorld has no stated informativeness, so legitimate and inappropriate use cannot be told apart |

Behavioural studies since the pilot narrow the space but do not decide it, as summarized in the claims register
(`notes/research/claims_register_2026-12.md`, K-7 and K-13). X2N found that lexical priming, semantic association and
verb-frame accounts are each contradicted in TextWorld, while goal role at equal words added 0.42 of the effect. W3
found that stating the deciding value removes most of Qwen's effect in TextWorld. Study E found that, after a forced
correct answer to the deciding-fact question, most of the effect remains in plain text (application share 0.91,
flagged fragile). F3b found that chat Qwen can report the deciding location without the action and ignores it in its
prediction. No study has measured, on the same items, whether the model internally represents the deciding state and
how the goal enters relative to that representation.

## 5. Why the new stimuli change what can be identified

Two controlled stimulus sets now exist. Both are frozen designs; IV2 uses their items only and never reads their
results.

- **LS** (`notes/research/paperA_legit_semantic_design.md`) is a stated-generator house game with an exact correct
  probability for every prompt. It has a goal cue at stated informativeness levels (−2 to +2), an announced-random goal,
  open and settled histories, a box label driven by the identical generator (legitimate evidence of known strength
  without a goal role), an equal-words card (the goal's exact words without a goal role), an "ignore" note, and both
  question polarities.
- **PA-SB** (`notes/research/paperA_state_belief_design.md`) is a set of TextWorld success/failure pairs that differ only
  in one deciding step. That step is placed 1, 2, 4 or 8 steps before the question, or stated outright. The items
  carry the action-free state questions (forced choice and polarity-balanced yes/no) and the same state question
  asked after the action is shown.

Together they supply what the pilot lacked:

- a state label that is not confounded with mention (both members of a PA-SB pair name the same receptacle);
- graded registration difficulty within worlds;
- a non-goal evidence channel of matched strength (the LS label);
- a mention without goal role and without an existence claim (the LS card at level 0);
- settled outcomes in both directions;
- a polarity-reversed question for the answer-bias account;
- the same state question with and without the action, for the presupposition account.

The design note turns these into representational probes and causal interventions on held-out items.

## 6. Practical status of the pilot's code

`wf/interp/hooks.py` and `wf/interp/model.py` (residual capture, per-row patching, direction edits, a float32 readout
from the pre-norm residual) are reused unchanged. They support Qwen3 and Llama layouts. The pilot ran under
transformers 4.51.3. IV2 runs in the serve2 stack (torch 2.14.1+cu126, transformers 5.23.0), whose decoder layers can
return a tensor rather than a tuple; the hooks already handle both. The pilot's analysis needed scikit-learn, which
serve2 lacks, so IV2's probes are written in numpy. The ALFWorld-specific prompt and pilot code (`wf/interp/pilot.py`,
`analysis.py`) are not reused.
