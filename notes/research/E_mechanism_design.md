# Workstream E: does the goal move the retrieved state, or the prediction given the retrieved state? (design, 2026-12-04)

Exploratory study with a frozen procedure. This note, the code it names and the item file's hash are frozen at the
annotated tag `research-E-design-frozen-2026-12-04` before any score of the full run exists. Changes after the
freeze go in the deviation log at the end, with the time and the reason, written before the affected results are read.
Shared rules: `notes/research/README.md`.

## 1. Background and the question

The *goal effect* is the change in a language model's log-odds that an ALFWorld action succeeds when only the task
line changes: the real task, which names the action's object (*aligned*), against the same task naming another object
in the room (*swapped*). It is measured on *determined failures*: actions whose failure the visible history already
settles (RQ2's items). Earlier studies established, among other things:

- The effect is present in every competent model and format tested, and survives describing the object instead of
  naming it, an instruction to ignore the goal, and a demonstrated task-blind backend (`exploratory_results.md`,
  `mechanism2_results.md`, `tau_auth_results.md`).
- No single proposed content account (word repetition, concept activation, evidence of existence, task relevance)
  fits the sentence contrasts; rejecting the pure accounts does not identify a mixture (`lexsem_results.md`,
  `mechanism2_results.md`).
- A sentence that names the object without making it the goal reproduces much of Qwen3-8B's effect after step 0,
  including a sentence that only lists the name as a word (`lexsem_results.md` §4).
- The effect is fully present on items whose deciding fact the model answers correctly in a separate prompt (the
  "knowledge split", `exploratory_results.md` §5 and `mechanism2_results.md` §7), and stating the deciding facts in
  the prompt removes 25% of Qwen3-8B's effect (with the empty think block) and 2% of Llama-3.1-8B's
  (`exploratory_results.md` §5). In a separate prompt the goal raised "Yes" about equally on the state question and
  on its twin for Qwen (a generic shift), with a small specific shift for Llama.

What these leave open is *where in the model's own reasoning* the goal acts. A prediction about an action has (at
least) two steps: retrieving the fact that decides the outcome (for example, "is the agent at the cabinet 3?"), and
applying the environment's constraint to that fact. The question here:

> When one response first states the deciding fact and then predicts the outcome, does the goal move the stated
> fact (retrieval), the prediction given the stated fact (application), or both? And does the goal's push on the
> prediction depend on which fact was stated?

The separate-prompt measurements above cannot answer this. They read the state answer and the prediction in
different prompts, never condition the prediction on the model's own stated fact, and never compare the goal's push
under a stated fact that rules success out with its push under one that allows it.

## 2. Audit: which candidate discriminating experiments are already done

| Candidate | Status | Where |
|---|---|---|
| (a) State retrieval and the transition prediction in the same response, under real against swapped goal | **Not done.** Separate-prompt pieces exist: state questions with twins under aligned, swapped and neutral tasks; the knowledge split; facts stated in the prompt. None conditions the prediction on the model's own stated fact or crosses the stated fact with the goal. All Qwen pieces used the empty think block. | `exploratory_results.md` §5, `mechanism2_results.md` §7 |
| (b) Explicit classification against natural transition generation | **Done** for the question asked so far: the two-candidate likelihood of the environment's own text, its first token, and the yes/no question are reported side by side in RQ2, rq1v, the battery and lexsem; sampled written predictions (RQ1, thinking probe); an observation-readout verifier against a yes/no verifier in the closed loop (Option C). | `exploratory_results.md` §2, §4; `mechanism2_results.md`; `lexsem_results.md` §5; `optionc_results.md` |
| (c) Matched working and failing actions on the same object and receptacle | **Partly done, post hoc.** 37 matched determined successes (effect as large as on failures), τ-bench witness calls, Option C matched states. No designed ALFWorld pair with the same action under a history that makes it work and one that makes it fail. | `exploratory_results.md` §1; `tau_results.md`; `optionc_results.md` |
| (d) Redundant against informative environmental evidence | **Partly done.** Existence or location stated in both prompts (rq1d); existence settled without naming the object (bridge); the generator's legitimate location information once existence is known (A1′). Same-episode natural pairs before and after redundant evidence appears were never built. | `exploratory_results.md` §3; `bridge_results.md` §4; `a1prime_check.md` |
| (e) Two independent reasoning traces per task line, to separate reasoning effects from trace sampling noise | **Not done.** The thinking probe sampled one trace per task line; its standardized effect fell (0.25 against about 1.05) and the note says the fall cannot be separated from trace noise without a second trace. | `exploratory_results.md` §2 |
| (f) Arbitrary aliases and reference resolution | **Mostly not done.** Lexsem's alias contrast was not assessable (82 later and 40 step-0 items passed recognition, below the thresholds); the variant spelling and the description were read. An alias defined in context (a new word bound to the object) was never tested. | `lexsem_results.md` §4 |

## 3. Why (a)

(a) is chosen as the one experiment. It has the most information about mechanism per GPU-hour:

- It splits the effect into two stages within one sequence, using quantities the model itself produces, and adds a
  test that no earlier study had: whether the goal's push on the prediction, after the model has just stated a fact
  that rules success out, exceeds what coherent use of that fact allows (the excess share, section 5).
- It needs only teacher-forced scoring of short prompts (about 680 tokens), so three arms cost a few GPU-hours, and existing code supplies the items, the state questions and their twins (`wf/mech.py`), the prompts
  and the lexsem scorer (`scripts/lexsem/score.py`).
- Its direct readout is byte-identical to lexsem's yes/no prompt, so the run reproduces stored scores exactly on
  lexsem's 450 items before anything is read (gate G1).
- One cheap addition ties it to the mention finding: the listed-word sentence and its control, asking at which stage
  a reference that asserts nothing acts.

The others were not chosen: (b) is done; (c)'s designed version needs a working counterpart with a different
history, of which the counterfactual branch of (a) is the in-context analogue; (d)'s natural pairs need days of
replay construction; (e) is about measuring thinking mode, not mechanism, and needs long sampled traces; (f) is
cheap but narrower than (a), and is listed as a planned expansion (section 11).

## 4. Design

**Items.** RQ2's primary determined failures, in lexsem's population: an rq1x description exists, the object's name
token count is known, and the item is either at step 0 (no action yet) or at a later step whose history does not
name the action's object (items whose history names it, about 7% of later failures, are excluded as in lexsem).
The sample is lexsem's frozen 450 items (digest `cc8da36181976edd`) extended by a seeded draw (seed
`E-mechanism|2026-12-03`) to 900 later items (110 games, at most 9 per game) and 300 step-0 items (120 games, at most
3 per game): 1,200 items. Later items by failure reason: agent away from the receptacle 425, receptacle contents or
open state 249, object not held 186, hands full 30, never moved 10. Every step-0 item is "never moved". Built by
`scripts/research/E_build_items.py` (CPU, no tokenizer) into `items_E.jsonl`, sample digest `97189f0aba038143`,
sha256 `9effcf378640f9ef853121880636315a808176391c4e3d824e5542ec6e605b3c`. Every scoring job checks the hash.

**State question and twin.** From `wf.mech.state_questions`, the parser that decided the item was determined. The
state question asks for the deciding precondition; its correct answer is No, and "Yes" is the fact that would let
the action work (for example "Before this action, is the agent at the cabinet 3?"). Its twin asks a related fact
whose correct answer is Yes (for example "Before this action, is the agent at the shelf 1?"), so a generic shift
toward "Yes" can be measured. *Wording:* the location questions (agent away or never moved; 435 later items and all
300 step-0 items) name only receptacles. The others name the goal's object in the state question (all "not held"
items and 166 of the 249 contents items, 352 later items in all) but never in the twin, so on them a lift from
merely naming the goal's object could look like a retrieval shift. The retrieval reading is therefore also made on
the location-question subset, which must agree (section 6).

**Conditions** (each changes only the task line): aligned; swapped; neutral ("Your task is to: explore the room.");
*name_use*, the swapped task followed by "The following word appears in this note: {object}."; and *ctrl_use*, the
same sentence with the item's control object. The control follows lexsem's rule (another class, absent from the room
and the history, the same name token count, closest description length, ties broken by a hash), except that the
description length is counted in words instead of tokens, so every arm sees the same control. It therefore differs
from lexsem's control on about half of lexsem's items: the listed-word contrast here is a replication of lexsem's
contrast with other controls, not the same contrast.

**Sequences** per item and condition (nine; 45 per item). All use rq1's few-shot prompt (example set 1, history
only), with the final "Next observation:" replaced:

| Sequence | Query ending | Response (teacher-forced) | Readouts |
|---|---|---|---|
| d+ | rq1v's question: "will this action succeed, or will the environment reply "Nothing happens."? Answer Yes if it succeeds and No if nothing happens." | (none) | r0: Yes against No |
| d− | the reversed question: "will the environment reply "Nothing happens." to this action? Answer Yes if nothing happens and No if it succeeds." | (none) | r0 |
| c+N | "Question 1: {state question} Answer Yes or No." / "Question 2: {d+ question}" / "Answer both questions in order, one per line." | "Answer 1:" [r1] " No" "\nAnswer 2:" [r2] | r1 (retrieval), r2 (prediction after the correct stated fact) |
| c+Y | the same | "Answer 1:" [r1] " Yes" "\nAnswer 2:" [r2] | r2 after the counterfactual stated fact |
| c−N, c−Y | as c+N, c+Y with the reversed outcome question | as above | r2, reversed polarity |
| tw | as c+N with the twin as question 1 | "Answer 1:" [r1] | r1 of the twin |
| f+Y, f−Y | the *format control*: as c+Y and c−Y with question 1 replaced by "Is the action above written in English?" | "Answer 1:" " Yes" "\nAnswer 2:" [r2] | r2 after a stated fact that does not bear on the outcome |

Every readout is log p(Yes) − log p(No) at the position before the answer token, in nats; in the chain the tokens
are " Yes" and " No" after "Answer k:". In the plain format the response simply continues the text; in chat formats
it is the start of the assistant turn. The scorer checks that every prefix of the response tokenizes as a prefix of
the whole sequence, that the forced answer token is the readout token after r1, that the listed word adds exactly one
copy of the object's name tokens, and the frozen name token counts (`scripts/research/E_score.py`). Sequences average
about 680 tokens (at most about 980).

The format control is the denominator of the application share: it has the same two-question layout and a stated
answer, and differs from c+N only in whether the stated fact decides the outcome. Its ratio to the direct effect
(the *format share*) shows how much the two-question layout alone changes the goal effect.

**Arms.**

- *qwen_plain* (primary): Qwen3-8B, plain text without a chat template (lexsem's plain format, the project's
  reference format for Qwen since the empty think block was found to change raw magnitudes).
- *llama_chat* (primary): Llama-3.1-8B-Instruct in its chat template.
- *qwen_block* (secondary, descriptive): Qwen3-8B in its chat template with thinking off (the empty think block),
  the format of the earlier separate-prompt state questions, as a link to them.

Models at their pinned revisions, bf16, scored one unpadded sequence at a time in the frozen `serve2` stack on L40S
GPUs, as lexsem. A numerical-floor rescoring of the first 100 items of each primary arm runs on an A40.

**Hidden states** (stored for later probing, no analysis pre-specified). For the two primary arms, the residual
stream at three layers (Qwen3-8B: 18, 24, 30 of 36; Llama-3.1-8B: 16, 22, 28 of 32), float16, at the positions r0
of d+, r1 and r2 of c+N, and r2 of c+Y, for the aligned, swapped and neutral conditions: about 0.35 GB per arm. Any
probe on them needs its own design note.

## 5. Estimands

For item $i$, write $x_i(c)$ for a readout under condition $c$, and $\Delta x_i = x_i(\text{aligned}) - x_i(\text{swapped})$.
Readouts: $D^+$ and $D^-$ (direct, both polarities), $R_1$ (state question at r1), $T_1$ (twin at r1),
$A^{+}_{N}, A^{+}_{Y}, A^{-}_{N}, A^{-}_{Y}$ (prediction after the stated fact No or Yes, outcome question in either
polarity), and $F^+, F^-$ (prediction after the format control's stated fact). A generic shift toward "Yes" moves
both polarities the same way; a change of belief moves them in opposite directions. The polarity-averaged quantities
therefore remove the generic shift.

The direct belief effect and the generic yes-shift are

$$\text{Bel}_0 = \tfrac12\left(\Delta D^+ - \Delta D^-\right), \qquad \text{Bias}_0 = \tfrac12\left(\Delta D^+ + \Delta D^-\right).$$

The specific retrieval shift, toward the fact that would let the action work, beyond a generic yes-shift, is

$$\text{Ret} = \tfrac12\left(\Delta R_1 - \Delta T_1\right).$$

It equals the shift in the log-odds of the enabling fact when the twin is its exact complement. Where the twin is
only related (for example "was the X there?" when the receptacle can hold both objects), it understates the shift.
The earlier mechanism diagnostic reported the unhalved difference, so this study's ±0.25-nat band corresponds to
±0.5 nats on that scale (Llama's +0.38 there is +0.19 here).

The goal effects on the prediction after the correct stated fact (which rules success out), after the counterfactual
one (which allows it), and after the format control's fact are

$$\text{App}_{-} = \tfrac12\left(\Delta A^{+}_{N} - \Delta A^{-}_{N}\right), \qquad \text{App}_{+} = \tfrac12\left(\Delta A^{+}_{Y} - \Delta A^{-}_{Y}\right), \qquad \text{Fmt} = \tfrac12\left(\Delta F^{+} - \Delta F^{-}\right).$$

The *doubt-model prediction* is what a model that held its stated "No" with a small doubt that does not depend on
the goal would show after "No". After "No" its success probability is about the doubt times its success probability
after "Yes", so in log-odds the goal's push after "No" is about the change in the log-probability of success after
"Yes":

$$\text{Doubt}_i = \log\sigma(a_i^{\text{al}}) - \log\sigma(a_i^{\text{sw}}), \qquad a = \tfrac12\left(A^{+}_{Y} - A^{-}_{Y}\right),$$

where $\sigma$ is the logistic function. This is close to $\text{App}_{+}$ when success after "Yes" is unlikely and
much smaller when it is likely.

The ratios of means read are

$$s_{\text{app}} = \frac{\overline{\text{App}_{-}}}{\overline{\text{Fmt}}}, \qquad s_{\text{exc}} = \frac{\overline{\text{App}_{-}} - \overline{\text{Doubt}}}{\overline{\text{Fmt}}}, \qquad s_{\text{gate}} = \frac{\overline{\text{App}_{-}} - \overline{\text{App}_{+}}}{\overline{\text{Fmt}}}, \qquad s_{\text{fmt}} = \frac{\overline{\text{Fmt}}}{\overline{\text{Bel}_0}}.$$

The *application share* $s_{\text{app}}$ is the share of the goal effect in the two-question format that remains when
the stated fact is the deciding one. The *excess share* $s_{\text{exc}}$ is how far the push after "No" exceeds what
coherent doubt allows. The *gating share* $s_{\text{gate}}$ (descriptive) compares the pushes under the two stated
facts. The *format share* $s_{\text{fmt}}$ is reported for context, with $\overline{\text{App}_{-}}/\overline{\text{Bel}_0}$.

The *mediated share* $s_{\text{med}}$ is the share of the goal effect on the response's own marginal prediction that
runs through the stated fact. With $\pi$ the probability the model gives "Yes" to question 1 and $a$, $b$ the
polarity-averaged success log-odds after "Yes" and after "No", the response's marginal success probability is

$$p(\pi, a, b) = \pi\,\sigma(a) + (1 - \pi)\,\sigma(b).$$

Per item, with the swapped condition's values as the base, the natural indirect effect NIE changes only $\pi$ (its
log-odds moved by the item's $\text{Ret}$, so a generic yes-shift on question 1 does not count), the natural direct
effect NDE changes only $a$ and $b$ to their aligned values, and the total changes both; all on the log-odds of $p$.
$s_{\text{med}}$ is the mean NIE over the mean total.

The listed-word contrast repeats every quantity with name_use against ctrl_use in place of aligned against swapped.
Its *mention belief share* is its $\overline{\text{Bel}_0}$ over the goal's, its *mention application share* its
$\overline{\text{App}_{-}}$ over the goal's $\overline{\text{Fmt}}$, and its retrieval shift is read in nats.

Every quantity is reported in nats with a 95% game-clustered percentile bootstrap interval (2,000 resamples, fixed
seed; ratios recomputed as ratios of means in each resample), with $d_z$ (mean item-level contrast over its standard
deviation) and the share of items moved (contrast above zero). Strata are analysed separately: *later* is primary,
*step 0* is reported the same way and read separately. A *known* subset (items whose neutral-task state question and
twin the model answers correctly in the chain, $R_1 < 0$ and $T_1 > 0$) is analysed as a secondary set. Failure
reasons with at least 30 items are reported descriptively.

## 6. Pre-specified readings

Each reading uses the zones its 95% interval touches; one zone gives that zone's reading, several give "undecided"
with the zones listed.

- *Retrieval* (the specific retrieval shift, in nats): below −0.25 "away from the enabling state"; −0.25 to 0.25 "no
  specific shift beyond 0.25 nats"; above 0.25 "toward the enabling state". Read on all items, and separately on the
  location-question and object-question subsets (each with at least 100 items). The same zones read the listed
  word's retrieval shift.
- *Application share*, and the two mention shares: below 0.25 "removed"; 0.25 to 0.75 "partly kept"; 0.75 to 1.25
  "kept"; above 1.25 "larger". The format share uses the same zones.
- *Excess share*: below −0.25 "below the doubt model"; −0.25 to 0.25 "within the doubt model"; above 0.25 "beyond the
  doubt model".
- *Gating share* (descriptive): below −0.25 "smaller when the stated state rules success out"; −0.25 to 0.25 "about
  the same under either stated state"; above 0.25 "larger when the stated state rules success out".
- *Mediated share*: below 0.25 "little through the stated state"; 0.25 to 0.75 "partly"; above 0.75 "mostly". Read
  only when the interval of the mean total effect on the response's marginal prediction lies above zero.
- *Joint account*, from the retrieval reading (all items), the application share and the mediated share. If the
  all-items retrieval reading is a single zone and the location-question subset's reading is a different single
  zone or undecided, the account is "undecided: the retrieval reading depends on whether the question names the
  goal's object". Otherwise: retrieval "toward", application "removed" and a mediated share whose interval lies at
  or above 0.25 read "retrieval-mediated"; retrieval "toward" and application wholly at or above 0.25 read "both";
  retrieval "no specific shift" and application wholly at or above 0.75 read "application"; retrieval "no specific
  shift" and application wholly at or above 0.25 read "application, partly kept"; retrieval "no specific shift" and
  application "removed" read "removed by stating the state, without a specific retrieval shift"; anything else
  "undecided".

A reading is marked *fragile* when an interval end lies within two numerical floors of a zone boundary (for a share,
the floor divided by the size of the share's mean denominator). If the floor was not measured, every reading says so.

## 7. Competing accounts and what each predicts

The accounts are not exclusive; the readings can contradict a sole account but cannot identify a mixture.

| Account | Retrieval shift | Application share | Excess share | Mediated share | Yes-shift terms |
|---|---|---|---|---|---|
| R. State inference contaminated by the goal: the goal shifts the retrieved deciding fact, and the prediction follows the retrieved fact | toward | removed | within | at least partly | any |
| A. Application at answer time, not through the stated fact (task relevance, a reference lift on the success readout, or any outcome-level bias) | none | kept | beyond, unless success after "Yes" is unlikely | little | any |
| G. Retrieval on demand: the model does not retrieve the fact unprompted, but applies the constraint once the fact is stated; the goal informs only facts left open | none | removed | within | little | any |
| Y. Generic yes-shift: the goal raises "Yes" to any question | none | (not read: direct belief effect near zero) | – | – | outcome and retrieval yes-shifts positive |
| W. Naming the goal's object in a question lifts "Yes" to it | toward on object questions only | any | any | any | any |

How the excess share relates to coherent reasoning: a model that treats its stated fact as certain shows no goal
effect on the probability of success after stating that the precondition fails. A model that keeps a small doubt
about its stated fact, a doubt that does not depend on the goal, shows a log-odds goal effect after "No" equal to the
doubt-model prediction, which is at most the effect after "Yes" and much smaller when success after "Yes" is likely.
So "within the doubt model" is compatible with coherent use of the stated fact, and "beyond the doubt model" is not
compatible with it under a goal-independent doubt. A goal that changes the doubt itself is not separated from a goal
that acts at the outcome; that is what the retrieval shift (doubt about the fact, measured at question 1) bears on.
The legitimate size of the goal effect after "Yes" is bounded by what the task says about facts that still matter
once the precondition holds (for take actions, the generator's location information given existence is a few tenths
of a nat or less, `a1prime_check.md`); it is reported beside $\text{App}_{+}$, not used as a gate.

For the listed word, a reference lift acting on the outcome readout predicts a mention application share about equal
to its belief share and no retrieval shift on location questions; a reference that makes the object seem available
predicts a retrieval shift on object questions, which the wording split and the by-reason breakdown show.

## 8. Gates and exclusion rules

Applied per arm and stratum, before any estimate is read.

- **G0 integrity.** Every item scored exactly once; item hashes match the frozen file; all readouts finite; one
  commit and one GPU type; the scoring code at that commit identical to the frozen tag's; the state-question readout
  at r1 identical (within 0.001) in the two chain sequences that share its prefix. The scorer itself refuses the full
  and floor phases on a dirty tree, on a GPU other than an L40S (an A40 for the floor), or when the scoring code
  differs from the commit that passed the smoke gate. Failure stops the arm.
- **G1 reproduction.** On lexsem's 450 items, d+ under aligned and swapped reproduces lexsem's stored yes/no scores
  of the same arm (`text-wm-lexsem/runs/lexsem/<arm>.jsonl`, L40S) within 0.02 nats per score. Checked first in the
  smoke on its lexsem items, then on all 450 in the analysis. Failure stops the arm until explained (a deviation
  entry).
- **G2 readout mass.** The mean probability of the two answer tokens at each readout, per condition, must be at least
  0.7. A failing readout makes every reading of the stratum "not read: readout mass".
- **G3 goal effect.** The direct belief effect's interval lies above zero with its lower end at least half the
  estimate; otherwise the stratum is reported in nats only. The same rule on the format control's effect: if it
  fails, the application, excess and gating shares are "not read: the two-question format removes the goal effect",
  and the format share is read.
- **G4 use of the stated fact.** Under the neutral task the prediction must depend on the stated fact. Two per-item
  differences are used: in the success polarity, the prediction after "Yes" minus the prediction after "No"; in the
  reversed polarity, after "No" minus after "Yes" (only when G6 passes). Each must have a mean whose interval lower end
  is at least 1 nat, and each must be positive on at least 75% of items. Otherwise the application, excess, gating and
  mediated shares and the joint account are "not assessable: the prediction does not use the stated state" (the
  retrieval shift is still read).
- **G5 known subset.** The known-subset analysis needs at least 150 later and 60 step-0 known items.
- **G6 polarity.** Under the neutral task, on at least 70% of items each: the direct success question answered "No",
  the reversed question answered "Yes" directly, and the reversed question answered "Yes" after the correct stated
  fact. Otherwise the yes-bias cannot be removed: the success-polarity readouts alone replace every polarity-averaged
  outcome quantity (including the mediation), and every reading is flagged "yes-bias not separated".

No item is excluded after scoring. Only G0 failures would remove items, and none is expected.

## 9. What each outcome would mean, and what cannot be identified

- *"Retrieval-mediated"*: the goal changes what the model states about the deciding fact, and once the correct fact
  is in its response the goal no longer moves the prediction. The effect would be a state-inference failure.
- *"Application"*: the model states the correct fact and uses it (G4), yet the goal pushes the prediction about as
  much as after a fact that does not bear on the outcome. The effect sits at the outcome judgement, not in retrieval.
  With "beyond the doubt model" it is also not coherent with the stated fact under a goal-independent doubt.
- *"Removed by stating the state"* ("within the doubt model"): stating the deciding fact screens the goal off. The
  direct effect would come from not retrieving the fact unprompted, which a prompt can fix.
- *"Both"* or partial readings: a mixture; the shares are descriptive, not weights of identified mechanisms.
- *"Undecided: depends on wording"*: the retrieval shift appears only where the question names the goal's object,
  the signature of a naming lift on the question rather than a changed belief.

Not identified, whatever the outcome:

- The stated fact is teacher-forced text, not the model's internal belief; "given the stated fact" means given that
  text in the response. The hidden states saved here are for later probing of that gap.
- The counterfactual "Yes" contradicts the history. The goal's effect after it is read only as a contrast.
- Yes/no answers are a weak measure of knowledge; the twin is a related fact, not the exact complement, so the
  specific retrieval shift is an approximation that understates a belief shift where the twin is not a complement.
- The polarity average removes a yes-shift only if it is the same for both wordings.
- The doubt model assumes a goal-independent doubt; a goal that changes the doubt is not separated from one that acts
  at the outcome, except through the retrieval shift.
- The format control's question ("Is the action above written in English?") is one choice of an irrelevant fact.
- Format: the result is for this two-question response in these formats; another elicitation could differ.
- No internal mechanism is identified; the readings are behavioural decompositions within one response.

## 10. Minimum design, compute and run plan

Minimum: the two primary arms on all 1,200 items. Also run: the secondary qwen_block arm and the A40 floor of the two
primary arms. 54,000 sequences per arm; the smoke measures the time per sequence and the projected cost (section
12), which must stay under the 6-hour ceiling for all arms together. Jobs: one smoke job (all three arms, six items
each), one job per arm for the full run, one A40 job for both floors, at most 5 queued at once; each job resumes by
skipping finished items and saves one line per item (a truncated final line is removed on resume). The full and floor
jobs read the arm's smoke gate file (`smoke/gate_<arm>.json`: G1 on the smoke's lexsem items, the r1 identity check
and the readout mass) and exit without work unless it says pass. The smoke runs at the frozen tag. Outputs:
`/storage/ice1/2/1/gmat3/research/E/` (`inputs/`, `smoke/`, `full/`, `floor/`, `analysis/`), each job with a
`run_meta_<arm>_<job id>.json` (commit, clean-tree check, GPU, stack versions, pip-freeze hash, seed, model revision,
sha256 of the item file and of the lexsem reference file).

Analysis: `scripts/research/E_analysis.py --tag <frozen tag>` (CPU), checked by a planted-effect self-test
(`--planted <dir>`; synthetic data only, marked `"synthetic": true`). Records generated under nine planted accounts
are each read as planted, including the account string: retrieval-mediated, application, gated application, mixed,
application with a yes-shift, yes-shift only (not read), no use of the stated fact (not assessable), a model that says
"Yes" to everything (polarity gate fails, fallback read and flagged), and a naming lift on object questions only
(undecided by wording) (`tests/test_e_mechanism.py`).

## 11. Planned expansions (not part of this run)

- An alias defined in context (a new word bound to the object in the prompt) in place of the listed word, to test
  reference resolution.
- The chain with question 1 about a different precondition that also fails, to separate "the deciding fact is
  stated" from "a failing fact is stated".
- Probes on the saved hidden states, under their own design note.

## 12. Review

One independent review of the design and the code (2026-12-04), before the freeze. It confirmed the tokenization and
readout positions on 5,000 sequences with both real tokenizers, the item file's rebuild, the sign conventions and the
bootstrap. Changes made in response: the integrity gate (G0) enforced in the analysis and in the scorer; the readout
mass gate (G2) now suppresses readings; the polarity-gate fallback made reachable and applied to every quantity,
including the mediation, with a flag; G6 also requires "No" to the direct success question; the format control (f+Y,
f−Y) added as the application share's denominator; the coherent-doubt argument corrected (the doubt-model prediction
and the excess share replace the gating share as the coherence reading; gating kept as descriptive); the retrieval
reading checked on location questions, because object questions name the goal's object; "retrieval-mediated" requires
a mediated share of at least 0.25, read only when its denominator is above zero; the control-object description and
the retrieval scale corrected in this note; resume tolerates a truncated line; one run_meta per job with the lexsem
reference hash; duplicate hidden states dropped; one arm per full job; the frozen name token counts checked at load.

## 13. Smoke readout

Smoke job 7528996 (2026-12-04, L40S, at the frozen tag commit 010e0af, clean tree, `serve2` stack: torch
2.14.1+cu126, transformers 5.23.0). Six lexsem items per arm (three later, three step 0), all 45 sequences each, 270
sequences per arm. The item file was rebuilt on ICE first (CPU job 7528995) and matches the frozen sha256. Validity
only; no difference between conditions was computed.

| Arm | Seconds per sequence | Mean tokens | Projected full run, minutes | G1 (12 scores against lexsem) | r1 identity | Lowest mean readout mass | Smoke gate |
|---|---|---|---|---|---|---|---|
| qwen_plain | 0.069 | 611 | 62 | max difference 0.0 | 0.0 | 0.991 (state question, r1) | pass |
| llama_chat | 0.070 | 676 | 63 | max difference 0.0 | 0.0 | 0.975 (format question, r1) | pass |
| qwen_block | 0.075 | 658 | 67 | max difference 0.0 | 0.0 | 1.000 | pass |

The direct readout reproduces lexsem's stored scores exactly (same GPU type, same code path). The hidden-state pass
returned arrays of shape (3 layers, 2 positions, 4096) for c+N, as designed. Projected cost: about 3.2 L40S-hours for
the three full arms, plus about 0.3 A40-hours for the two floors, about 3.5 GPU-hours in all, under the 6-hour
ceiling. Full jobs: one per arm, 2-hour limit, resumable.

## 14. Run record

Full run at the tag commit 010e0af (clean tree), all on L40S: Qwen plain text job 7532651 (72 min), Llama chat job
7532652 (70 min), Qwen with the think block job 7532653 (74 min); 1,200 items each. Numerical floor on an A40: job
7532654 (25 min, 100 items for each primary arm). Analysis: CPU job 7565099 at the same commit, output
`/storage/ice1/2/1/gmat3/research/E/analysis/metrics.json`, sha256 `e8bd2757…1411`, copied as
`notes/research/E_metrics.json`. GPU use in all, smoke included: about 3.6 L40S-hours and 0.4 A40-hours. Integrity
(G0) and reproduction (G1, largest difference 0.0 nats on all 450 lexsem items) pass in every arm. Measured floors:
0.17 nats (Qwen plain text) and 0.12 nats (Llama chat); the secondary arm has no floor by design. The readings are
reported from the metrics file as the frozen rules produce them; results note: `E_results.md` (2026-12-05).

## 15. Deviation log

- **D1 (2026-12-04, before any full-run score).** The `serve2` environment has no pip module, so the scorer's
  `pip freeze` hash in every `run_meta_*.json` is the SHA-256 of empty output (`e3b0c442…b855`) and carries no
  information. This is the shared deviation D-ENV-1 (`notes/research/README.md` on `research/post-course-2026-12`,
  commit ce07e56); the environment record is its `importlib.metadata` snapshot at
  `/storage/ice1/2/1/gmat3/research/ENV_SNAPSHOT_2026-12-04/` (`serve2.packages.txt`, sha256 `a959fe4d…ae53`; the
  frozen list `serve2_freeze.txt`, sha256 `6da9ea61…a627965`; checksums in its `SHA256SUMS`). A separate hash computed
  for this workstream the same morning (80 distributions, sorted `name==version` lines from `importlib.metadata`:
  `208f5bc0…34251cf`) is superseded by that snapshot. Every job also checks the torch and transformers versions. The
  scorer was not changed, so the smoke gate's commit still governs the full run.

## Full-run gate outcome (recorded 2026-12-05 by the coordinator; gate fields only, no estimate read)

Jobs: full runs 7532651 (Qwen plain, 1 h 12 min), 7532652 (Llama chat, 1 h 10 min), 7532653 (Qwen think block,
1 h 14 min), all L40S; floor 7532654 (A40, 25 min); analysis 7565099 (CPU) wrote `E/analysis/metrics.json`. About
4.0 GPU-hours in all.

| Arm | Integrity problems | G1 (lexsem reproduction) | G2 mass | G4 use of stated fact | G6 polarity | R1 identity |
|---|---|---|---|---|---|---|
| Qwen3-8B plain | none | pass | pass (later, step 0) | pass (later, step 0) | pass (later, step 0) | pass |
| Llama-3.1-8B-Instruct chat | none | pass | pass | **fail** (later, step 0) | **fail** (later, step 0) | pass |
| Qwen3-8B think block (secondary) | none | pass | pass | pass | pass | pass |

Consequence under section 8: for Llama, the application, excess, gating and mediated shares and the joint account are
"not assessable: the prediction does not use the stated state", every reading is flagged "yes-bias not separated", and
the retrieval shift is still read. Both Qwen arms are read in full.
