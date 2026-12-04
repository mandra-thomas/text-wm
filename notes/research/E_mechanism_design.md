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
  test (the gating contrast, section 5) that no earlier study had: whether the goal pushes the prediction as much
  when the model has just stated a fact that rules success out as when it has stated one that allows it.
- It needs only teacher-forced scoring of short prompts (about 600 tokens), so three arms cost about 2 to 3
  GPU-hours, and existing code supplies the items, the state questions and their twins (`wf/mech.py`), the prompts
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
state question asks for the deciding precondition; its correct answer is No (for example "Before this action, is the
agent at the cabinet 3?"). Its twin asks a related fact whose correct answer is Yes (for example "Before this action,
is the agent at the shelf 1?"), so a generic shift toward "Yes" can be measured.

**Conditions** (each changes only the task line): aligned; swapped; neutral ("Your task is to: explore the room.");
*name_use*, the swapped task followed by "The following word appears in this note: {object}."; and *ctrl_use*, the
same sentence with the item's control object (lexsem's rule: another class, absent from the room and history, same
name token count; ties broken by description word count, so every arm sees the same control).

**Sequences** per item and condition (seven; 35 per item). All use rq1's few-shot prompt (example set 1, history
only), with the final "Next observation:" replaced:

| Sequence | Query ending | Response (teacher-forced) | Readouts |
|---|---|---|---|
| d+ | rq1v's question: "will this action succeed, or will the environment reply "Nothing happens."? Answer Yes if it succeeds and No if nothing happens." | (none) | r0: Yes against No |
| d− | the reversed question: "will the environment reply "Nothing happens." to this action? Answer Yes if nothing happens and No if it succeeds." | (none) | r0 |
| c+N | "Question 1: {state question} Answer Yes or No." / "Question 2: {d+ question}" / "Answer both questions in order, one per line." | "Answer 1:" [r1] " No" "\nAnswer 2:" [r2] | r1 (retrieval), r2 (prediction given the correct stated fact) |
| c+Y | the same | "Answer 1:" [r1] " Yes" "\nAnswer 2:" [r2] | r2 given the counterfactual stated fact |
| c−N, c−Y | as c+N, c+Y with the reversed outcome question | as above | r2, reversed polarity |
| tw | as c+N with the twin as question 1 | "Answer 1:" [r1] | r1 of the twin |

Every readout is log p(Yes) − log p(No) at the position before the answer token, in nats; in the chain the tokens
are " Yes" and " No" after "Answer k:". In the plain format the response simply continues the text; in chat formats
it is the start of the assistant turn. The scorer checks that every prefix of the response tokenizes as a prefix of
the whole sequence and that the forced answer token is the readout token after r1 (`scripts/research/E_score.py`).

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
Readouts: $D^+$ and $D^-$ (direct, both polarities), $R_1$ (state question at r1), $T_1$ (twin at r1), and
$A^{+}_{N}, A^{+}_{Y}, A^{-}_{N}, A^{-}_{Y}$ (prediction after the stated fact No or Yes, outcome question in either
polarity). A generic shift toward "Yes" moves both polarities the same way; a change of belief moves them in
opposite directions. The polarity-averaged quantities therefore remove the generic shift.

The direct belief effect (the goal effect on the outcome, yes-bias removed) and the generic yes-shift are

$$\text{Bel}_0 = \tfrac12\left(\Delta D^+ - \Delta D^-\right), \qquad \text{Bias}_0 = \tfrac12\left(\Delta D^+ + \Delta D^-\right).$$

The specific retrieval shift, toward the fact that would let the action work, beyond a generic yes-shift, is

$$\text{Ret} = \tfrac12\left(\Delta R_1 - \Delta T_1\right).$$

The application effects, given the correct stated fact (which rules success out) and given the counterfactual one
(which allows it), are

$$\text{App}_{-} = \tfrac12\left(\Delta A^{+}_{N} - \Delta A^{-}_{N}\right), \qquad \text{App}_{+} = \tfrac12\left(\Delta A^{+}_{Y} - \Delta A^{-}_{Y}\right).$$

Three ratios of means are read:

$$s_{\text{app}} = \frac{\overline{\text{App}_{-}}}{\overline{\text{Bel}_0}}, \qquad s_{\text{gate}} = \frac{\overline{\text{App}_{-}} - \overline{\text{App}_{+}}}{\overline{\text{Bel}_0}}, \qquad s_{\text{med}} = \frac{\overline{\text{NIE}}}{\overline{\text{NDE} + \text{NIE} + \text{int}}}.$$

$s_{\text{app}}$ is the share of the direct belief effect that remains when the model's own response has just stated
the correct deciding fact. $s_{\text{gate}}$ compares the goal's push under the two stated facts.

$s_{\text{med}}$ is the share of the goal effect on the response's own marginal prediction that runs through the
stated fact. With $\pi$ the probability the model gives "Yes" to question 1 and $a$, $b$ the polarity-averaged
success log-odds after "Yes" and after "No", the response's marginal success probability is

$$p(\pi, a, b) = \pi\,\sigma(a) + (1 - \pi)\,\sigma(b).$$

Per item, with the swapped condition's values as the base, the natural indirect effect NIE changes only $\pi$ (its
log-odds moved by the item's $\text{Ret}$, so a generic yes-shift on question 1 does not count), the natural direct
effect NDE changes only $a$ and $b$ to their aligned values, and the total changes both; all on the log-odds of $p$.
The denominator of $s_{\text{med}}$ is the mean total.

The listed-word contrast repeats every quantity with name_use against ctrl_use in place of aligned against swapped.
Its shares are taken over the goal's $\overline{\text{Bel}_0}$: the *mention belief share* (its $\text{Bel}_0$) and the
*mention application share* (its $\text{App}_{-}$). Its retrieval shift is read in nats.

Every quantity is reported in nats with a 95% game-clustered percentile bootstrap interval (2,000 resamples, fixed
seed; ratios recomputed as ratios of means in each resample), with $d_z$ (mean item-level contrast over its standard
deviation) and the share of items moved (contrast above zero). Strata are analysed separately: *later* is primary,
*step 0* is reported the same way and read separately. A *known* subset (items whose neutral-task state question and
twin the model answers correctly in the chain, $R_1 < 0$ and $T_1 > 0$) is analysed as a secondary set. Failure
reasons with at least 30 items are reported descriptively.

## 6. Pre-specified readings

Each reading uses the zones its 95% interval touches; one zone gives that zone's reading, several give "undecided"
with the zones listed.

- *Retrieval* (the specific retrieval shift, in nats): below −0.25 "away from the enabling state"; −0.25 to 0.25 "no specific shift
  beyond 0.25 nats"; above 0.25 "toward the enabling state". The same zones read the listed word's retrieval shift.
- *Application share*, and the two mention shares: below 0.25 "removed"; 0.25 to 0.75 "partly
  kept"; 0.75 to 1.25 "kept"; above 1.25 "larger".
- *Gating share*: below −0.25 "smaller when the stated state rules success out (gated)"; −0.25 to 0.25
  "not gated (about the same under either stated state)"; above 0.25 "larger when the stated state rules success
  out".
- *Mediated share*: below 0.25 "little through the stated state"; 0.25 to 0.75 "partly"; above
  0.75 "mostly".
- *Joint account* (from retrieval and application share only): retrieval "toward" and application "removed" reads
  "retrieval-mediated"; retrieval "toward" and application wholly at or above 0.25 reads "both"; retrieval "no
  specific shift" and application wholly at or above 0.75 reads "application"; retrieval "no specific shift" and
  application at or above 0.25 reads "application, partly kept"; retrieval "no specific shift" and application
  "removed" reads "removed by stating the state, without a specific retrieval shift"; anything else "undecided".

A reading is marked *fragile* when an interval end lies within two numerical floors of a zone boundary (for a share,
the floor divided by the size of the mean direct belief effect).

## 7. Competing accounts and what each predicts

The accounts are not exclusive; the readings can contradict a sole account but cannot identify a mixture.

| Account | Retrieval shift | Application share | Gating share | Mediated share | Yes-shift terms |
|---|---|---|---|---|---|
| R. State inference contaminated by the goal: the goal shifts the retrieved deciding fact, and the prediction follows the retrieved fact | toward | removed | any | mostly | any |
| A. Application at answer time, not through the stated fact (task relevance, a reference lift on the success readout, or any outcome-level bias) | none | kept | not gated | little | any |
| G. Retrieval on demand: the model does not retrieve the fact unprompted, but applies the constraint once the fact is stated; the goal informs only facts left open | none | removed | gated | little | any |
| Y. Generic yes-shift: the goal raises "Yes" to any question | none | (not read: direct belief effect near zero) | – | – | outcome and retrieval yes-shifts positive |
| X. A push specific to failure: the goal pushes more when the stated fact rules success out | any | any | larger when ruled out | any | any |

How the gating contrast relates to coherent reasoning: a model that treats its stated fact as certain should show no
goal effect on the probability of success after stating that the precondition fails. A model that keeps a small,
goal-independent doubt about its stated fact can show a log-odds goal effect after "No" about equal to the one after
"Yes" (the log-odds of a small mixture inherit the counterfactual branch's goal effect). So "not gated" is compatible
with such doubt, while "larger when the stated state rules success out" is not compatible with any coherent use of
the stated fact. The legitimate size of the goal effect after "Yes" is bounded by what the task says about facts that
still matter once the precondition holds (for take actions, the generator's location information given existence is
a few tenths of a nat or less, `a1prime_check.md`); it is reported beside $\text{App}_{+}$, not used as a gate.

For the listed word, a reference lift acting on the outcome readout predicts a mention application share about equal
to its belief share and no retrieval shift; a reference that makes the object seem available predicts a retrieval
shift where the state question names the object (holding, contents) and not where it names only the receptacle
(location), which the by-reason breakdown shows descriptively.

## 8. Gates and exclusion rules

Applied per arm and stratum, before any estimate is read.

- **G0 integrity.** Every item scored exactly once at the tag commit, item hashes match the frozen file, all
  readouts finite, one GPU type; $R_1$ read in c+N and in c+Y agrees within $10^{-3}$ (same prefix). Failure stops
  the arm.
- **G1 reproduction.** On lexsem's 450 items, d+ under aligned and swapped reproduces lexsem's stored yes/no scores
  of the same arm (`text-wm-lexsem/runs/lexsem/<arm>.jsonl`, L40S) within 0.02 nats per score. Failure stops the arm
  until explained (a deviation entry).
- **G2 readout mass.** The mean probability of the two answer tokens at each readout, per condition, must be at least
  0.7. A failing readout makes the stratum's readings "not read: readout mass".
- **G3 goal effect.** The direct belief effect's interval lies above zero with its lower end at least half the estimate. Otherwise
  the stratum is reported in nats only.
- **G4 use of the stated fact.** Under the neutral task the prediction must depend on the stated fact. Two per-item
  differences are used: in the success polarity, the prediction after "Yes" minus the prediction after "No"; in the
  reversed polarity, after "No" minus after "Yes". Each must have a mean whose interval lower end is at least 1 nat,
  and each must be positive on at least 75% of items. Otherwise the application, gating and mediated shares and the
  joint account are "not assessable: the prediction does not use the stated state" (the retrieval shift is still
  read).
- **G5 known subset.** The known-subset analysis needs at least 150 later and 60 step-0 known items.
- **G6 polarity.** Under the neutral task the model must answer "Yes" to the reversed question, both directly
  and after the correct stated fact, on at least 70% of items. Otherwise the yes-bias cannot be removed, and the
  success-polarity readouts alone replace the polarity-averaged quantities, flagged "yes-bias not separated".

No item is excluded after scoring. Only G0 failures would remove items, and none is expected.

## 9. What each outcome would mean, and what cannot be identified

- *"Retrieval-mediated"*: the goal changes what the model states about the deciding fact, and once the correct fact
  is in its response the goal no longer moves the prediction. The effect would be a state-inference failure.
- *"Application"* (with "not gated"): the model states the correct fact and uses it (G4), yet the goal pushes the
  prediction as much as without the statement, equally under either stated fact. The effect sits at the outcome
  judgement and is not a failure to retrieve; with "larger when ruled out" it is also not coherent with the stated
  fact under any doubt.
- *"Removed by stating the state"* with "gated": explicit retrieval screens the goal off. The effect would come from
  not retrieving the fact unprompted, a prompt-level remedy.
- *"Both"* or partial readings: a mixture; the shares are descriptive, not weights of identified mechanisms.

Not identified, whatever the outcome:

- The stated fact is teacher-forced text, not the model's internal belief; "given the stated fact" means given that
  text in the response. The hidden states saved here are for later probing of that gap.
- The counterfactual "Yes" contradicts the history. The goal's effect after it is read only as a contrast.
- Yes/no answers are a weak measure of knowledge; the twin is a related fact, not the exact complement, so the
  specific retrieval shift is an approximation.
- The polarity average removes a yes-shift only if it is the same for both wordings.
- Format: the result is for this two-question response in these formats; another elicitation could differ.
- No internal mechanism is identified; the readings are behavioural decompositions within one response.

## 10. Minimum design, compute and run plan

Minimum: the two primary arms on all 1,200 items. Also run: the secondary qwen_block arm and the A40 floor of the two
primary arms. Projected cost (measured in the smoke, section 12): about 35,000 to 42,000 sequences per arm at about
0.05 to 0.07 s each, about 2.5 to 3 GPU-hours in all, under the 6-hour ceiling. Jobs are at most 3 hours, resume by
skipping finished items, and save one line per item. The full and floor jobs read the arm's smoke gate file
(`smoke/gate_<arm>.json`, written by the smoke from the G1 check on its lexsem items, the r1 identity check and the
readout mass) and exit without work unless it says pass. Outputs: `/storage/ice1/2/1/gmat3/research/E/` (`inputs/`,
`smoke/`, `full/`, `floor/`, `analysis/`), each phase with a `run_meta_<arm>.json`.

Analysis: `scripts/research/E_analysis.py` (CPU), checked by a planted-effect self-test (`--planted <dir>`; synthetic
data only, marked `"synthetic": true`), in which records generated under retrieval-mediated, application, gated
application, mixed and yes-bias-only accounts are each read as planted (`tests/test_e_mechanism.py`).

## 11. Planned expansions (not part of this run)

- An alias defined in context (a new word bound to the object in the prompt) in place of the listed word, to test
  reference resolution.
- The same chain with the deciding fact asked about another precondition (for example the receptacle's contents when
  the agent is away), to separate "the stated fact decides" from "a fact is stated".
- Probes on the saved hidden states, under their own design note.

## 12. Smoke readout

(Filled in after the smoke, before the full run is submitted.)

## 13. Deviation log

(None yet.)
