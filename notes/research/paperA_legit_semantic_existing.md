# Paper A, studies 3 and 5: what existing evidence already answers (2026-12-14)

**Purpose.** Before building anything, this note maps each question in the owner's brief for study 3 (legitimate
versus inappropriate goal dependence in off-the-shelf models) and study 5 (semantic and goal-role controls) to what the
program has already established, with the entry that establishes it, and to what is genuinely missing. Only the
missing parts are built (`notes/research/paperA_legit_semantic_design.md`). Sources: the claims register
(`notes/research/claims_register_2026-12.md`, sixth update), `status_2026-12-13.md`, `coverage_audit_2026-12-14.md`,
`notes/bayesenv_results.md` (with `wf/bayesenv/`), the results notes on the branches `research/W3-oracle-info`,
`research/F2-cuefree`, `research/F3-belief` (F3b), `research/X2N-names`, the mechanism battery
(`notes/mechanism2_results.md`), lexsem (`notes/lexsem_results.md`), the RQ2 neutral-goal decomposition, the tau-bench
authorization study (`notes/tau_auth_results.md`) and the ES-v2 design (`research/ES-v2-design`, a trained-model
study).

Throughout, "the goal effect" is the change in a model's predicted success of an action when the task line names the
action's object rather than another object. "Settled" means the visible history proves the outcome. "Exact" means a
probability computed from the stated generative story.

## 1. Verdicts by question

| Owner question | Already established | Where | Genuinely missing |
|---|---|---|---|
| Do off-the-shelf models use a goal that is genuinely informative about hidden state, by about the right amount? | No positive evidence. In the Bayesian house, the goal and house-tag slopes on their exact effect are near zero (Qwen3-8B 0.045, Llama-3.1-8B −0.006); the information was stated through a hiding rule that the models barely read | CE-22, CE-23; bayesenv §4 | A platform whose informative cue the models can demonstrably read (a matched non-goal positive control), a graded informativeness including an anti-informative goal (the correct shift reverses), and a calibration readout normalized by the model's own evidence use |
| Do they shift when the goal carries no information? | Yes, for Qwen3-8B and Llama-3.1-8B: the announced-random task still moves predictions (+1.41 and +0.42 nats); key tag versus coin tag at zero information moves them (+0.31, −0.13); in tau-bench, stating that the backend ignores the task removes none of Qwen's effect | CE-23, CE-24 | The same question for the stronger roster, and at matched text in the cells where legitimate use is also measured |
| Does the shift vanish where the outcome is settled? | In ALFWorld and TextWorld the goal moves predictions on settled failures (RQ2, X1, X2); whether the model registers the settling evidence varies (K-13); stating the deciding condition removes Qwen's effect in TextWorld (W3); on cue-free histories no model is competent (F2) | K-1, K-13, PC-48, PC-63, PC-65 | Settled against uncertain at matched text (the same look, only its stated reliability differing), crossed with an informative goal, with exact references; no study has crossed informativeness with settledness in off-the-shelf models (ES-v2 does it in trained models only) |
| Exact references and positive controls for legitimate use | Exact posteriors exist in the Bayesian house; its evidence slopes are about 0.2 and its stated base rate is used backwards | CE-23 | A positive control that uses the identical stated generator through a non-goal channel, so "legitimate use" has a model-specific yardstick |
| Desired versus undesired outcomes | Wishful prediction is not the driver: the hope-polarity contrast is trivial for Qwen (+0.42 nats, ratio 0.07), null for Llama, negative for Mistral; in TextWorld the undesirable-goal contrast U(a) is +0.34 of the goal effect but misses Holm, and Qwen and OLMo disagree in sign | CE-19; mechanism2 P2; PC-62 | The contrast at matched, exactly known information (so a legitimate component is separated from a desirability component), and in the stronger models. Cheap on the new platform, so added as a secondary arm |
| Neutral mentions | A bare mention reproduces most of the effect: Qwen's "Ignore the X" ratio about 1.03; lexsem name-only sentences 0.74 to 1.23 of the assertion (Qwen), 0.47 and 0.33 (Llama); X2N: goal role at equal words D(a) positive | CE-19, CE-20, PC-62 | Nothing new needed as a separate arm. On the new platform a mention without goal role and without information falls out of the design (the non-goal label at zero informativeness) |
| Existential information | Claims are read as evidence (denial lowers by 3.15 and 2.21 nats); naming the object's existence removes all of Llama's effect, a universal existence claim a third; caretaker notes in the Bayesian house, with Qwen's redundancy pattern where existence is settled | CE-17, CE-21, CE-23 | Not missing; not re-run |
| Equally informative non-goal evidence | Bayesenv's goal minus matched house tag is **not assessable** at the target size (MDE 0.59 and 0.34 nats against about 0.1), because few shared wordings made the contrast imprecise; lexsem: a non-goal assertion reproduces the later-step effect | CE-22; CE-20 | **The central missing contrast.** Goal against a non-goal cue with the identical stated generator, mention and position, at several informativeness levels, with each item drawing its own object pair and wording so that wording variance is item variance |
| General answer-polarity effects | A goal moves a placebo yes/no answer (W3; E's format control: aligned minus swapped 2.65 nats for Qwen plain); E's reversed fact question failed for Llama (47.7% correct). In ALFWorld the main effect also exists on the two-candidate reply readout, which has no yes/no polarity, so a pure yes-bias cannot carry it there | PC-63, PC-29, PC-30; CE-1, CE-16 | Polarity on the new platform's own outcome question: its only usable readout in the Bayesian house was yes/no, so each prompt is asked in both polarities and the goal effect is split into a content part and a yes-shift part |
| Goal role (goal versus non-goal cue at equal words) | Positive in TextWorld (X2N D(a) +0.42 of G); in ALFWorld mention dominates and the goal-directed part is small and model-specific (CE-15) | PC-62, CE-15 | At matched information with an exact reference: covered by the equal-information contrast above |
| Stronger models | Wave B: the yes/no item share is positive in Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B; no semantic, information or settled contrasts were run in them | CE-5, CE-6 | All of the above in the three stronger models |
| Reasoning (thinking on) | Not determined for Qwen3-8B (CE-27) | CE-27 | An optional reasoning condition for Qwen3.8-27B, expanded tier only |

## 2. What this means for the build

**Study 3 is a new platform, not a re-run of the Bayesian house.** The house's generator stated informativeness
through a hiding rule over "objects the task or tag refers to", combined it with locks, six boxes, base rates and
existence, and the models used none of it in the right way. Its goal-minus-tag contrast was imprecise because two goal
and three tag wordings were shared by every item. The new platform keeps the house's exact-reference discipline, its
yes/no world-model readout (the only readout that passed its gates for both models) and its scorer code, and changes
four things.

1. The goal's informativeness is stated directly, as natural frequencies tying the task line to box 3's content, at
   five levels from anti-informative to informative.
2. The identical stated generator drives a non-goal label on box 3, the positive control and the equal-information
   comparison.
3. The uncertain and settled histories differ only in the stated reliability of one look.
4. Each item draws its own object pair and wording, and both question polarities are asked.

**Study 5 adds only what is missing.** It adds these arms on the study 3 platform, each an aligned-versus-swapped pair
(revised after the coordinator's binding flags and the independent review; design note, sections 4 and 13):

- goal against equally informative non-goal evidence: a content label on box 3 (the positive control) and a card that
  shows the goal's exact words without the goal role (goal role at equal words);
- an announced-random task against a matched non-informative announcement of the same position and length;
- question polarity (both polarities on every prompt);
- desired against undesired tasks, matched in presupposition and information (secondary);
- a mention with an instruction to ignore it (secondary);
- the "agent intent as evidence" provenance pair, read only if its comprehension gate passes (secondary).

Existential information, unconditional assertions and made-up names are already established and are not re-run. A
mention without goal role or information appears on the new platform anyway, as the label or card at zero
informativeness.

**Relation to ES-v2.** ES-v2 crosses goal informativeness with whether choices reveal hidden information, in models
trained on house data. The new platform is for off-the-shelf models with no training, so the two do not duplicate each
other. ES-v2's matched settled-versus-open idea (one observation, two readings) is the same idea as the matched
reliability contrast here.

## 3. Caveats on the existing evidence that carry over

- Every established result above comes from Qwen3-8B and Llama-3.1-8B; X2N and the F-series add OLMo-2-7B-Instruct;
  in TextWorld, Llama and Mistral were degenerate (yes to everything). The new platform's gates may fail for some
  anchors as well, and that is a finding, not a defect.
- Qwen3-8B's nats are many times other models' (CE-8); the analysis normalizes by each model's own evidence response
  and never pools fractions across models.
- The yes/no readout may be read partly as a question about task progress (bayesenv §9). Both polarities limit, but do
  not remove, that ambiguity.
