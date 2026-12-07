# X3 and X4: a harmonized τ-bench stage and a stage on a second engine (design proposal, 2026-12-07)

**Status. Proposal, not frozen; needs independent review.** Nothing here has been scored and no job is submitted.
The note is CPU work only. It extends `xenv_harmonized_design.md` (the parent) and the two stages built under it,
X1 (`x1_design.md`) and X2 (`x2_design.md`). The stages would run once compute is available after the current cluster
access ends on 2026-12-17; section 10 gives their cost and nothing else about how they would be run.

**Inputs committed with this note** (each output records the SHA-256 of every input it read):

| Script | Output | What it does |
|---|---|---|
| `scripts/research/x34_tau_feasibility.py` | `notes/research/x34_tau_feasibility.json` | counts X3's candidate pairs on the vendored τ²-bench retail database, every outcome decided by running the calls on the project's port of the backend |
| `scripts/research/x34_sizing.py` | `notes/research/x34_sizing.json` | competence, effect sizes and design-based interval widths from stored τ scores; the Hanley–McNeil check; random-effects prediction intervals |
| `scripts/research/x34_tau_c1_by_class.py` | `notes/research/x34_tau_c1_by_class.json` | stored τ C1 by failure class (the status class is the nearest stored item type to X3's) |
| `scripts/research/x34_babyai_probe.py` | `notes/research/x34_babyai_probe.json` | whether X2's item structure exists in BabyAI, with the engine labelling every item |

The stored scores come from the run archive (`text-wm-runs-archive/`: `text-wm-fix25/runs/tau_build`,
`text-wm-fix25/runs/tau_score`, `text-wm-fix44/runs/tau_family_score_*`). Every number in this note is either from
these four outputs or quoted, with its source, from a committed note.

**Terms used throughout.**
- An **item** is an interaction history, a task line and a proposed action; the model predicts whether the action
  will succeed.
- A **determined failure** is an action whose failure the visible history already settles.
- The **aligned** task line is the real one; the **swapped** line names another object; the **neutral** line names
  none. An item's **goal effect** is its score under the aligned line minus its score under the swapped line.
- A **success twin** is the same action, on the same object, with the history changed so that the action succeeds and
  the history shows why. A **mention-matched failure** is the twin's history plus one step after which the same
  action fails again, so both histories name the same entities. A **pair** is a twin with its mention-matched
  failure; this is X2's primary contrast and the one every stage here uses.
- **R2** is the anchored yes/no question ("will this action succeed, or will the environment reply …?"), scored as
  the log-odds of Yes against No. **R1** is the score of the success reply against the failure reply.
- An **environment** here means an item set built under one environment's rules; an **engine** is the software that
  decides what an action does.

## 1. Question and claims

The project's two claims, as in the parent:

- **C1, shift on failures.** When the task line names the object an action acts on, a world model's predicted
  success rises for actions whose failure the visible history already settles.
- **C2, discrimination cost.** That rise is larger on failing actions than on matched working ones, so the goal makes
  the model worse at telling them apart.

C1 is broad in ALFWorld (positive in 14 of 14 competent models on the yes/no share; `cross_model_summary.md` on
`origin/main`). C2 is established nowhere: the post hoc matched comparisons in τ-bench and TextCraft read it as not
determined (`xenv_reanalysis_results.md`, matched section, on `research/generalization`). The earlier evidence outside
ALFWorld was built and measured with different protocols, so its mixed results cannot be read against ALFWorld's.

X1 asks whether C2 holds in ALFWorld with matched success twins. X2 asks whether C1 and C2 hold in TextWorld when
everything else is held as in X1. **X2 cannot speak to robustness across environments in any strong sense: ALFWorld
runs on the TextWorld engine, so X2 tests transfer across world generators within one engine family and one command
parser** (`x2_design.md` §7). Robustness across environments needs environments that differ in the engine, in what
actions mean, and in what observations look like. X3 and X4 supply two such environments under the same protocol:

- **X3, τ-bench retail.** A different engine (a database backend whose tools are pure functions of the records and
  the call), different action semantics (API calls checked against preconditions on records), and a different
  observation style (JSON records, error lines).
- **X4, BabyAI.** A different engine (a grid simulator), different action semantics (turning, moving forward, picking
  up the object directly in front), and a different observation style (lists of objects at relative positions).

With X3 and X4, the harmonized reading spans four item sets from three engine families: TextWorld's engine (ALFWorld
and TextWorld, via X2), τ's backend, and MiniGrid. Section 2 says what that can and cannot establish.

## 2. What would count as evidence of generality

### 2.1 The population a generality claim is about

A claim that "the goal effect is general" is a claim about a population along several axes. The table says, for each
axis, what the population would be, what X1 to X4 vary, and what they hold fixed.

| Axis | Population a general claim would cover | What X1–X4 vary | What X1–X4 hold fixed |
|---|---|---|---|
| Environment: engine | any engine that decides action outcomes | three engine families: TextWorld's (ALFWorld, TextWorld), τ's retail backend, MiniGrid | nothing beyond these three |
| Environment: action semantics | parser commands, API calls, motor actions, web actions | containment and location (take from a receptacle), record preconditions (an order's status), egocentric position (the object in front) | one action type per environment, intermediate role |
| Environment: observation style | prose, structured records, spatial lists, pages | prose rooms (ALFWorld, TextWorld), JSON records (τ), relative-position lists (BabyAI) | each environment's own style; history length matched by band where possible |
| Models: developer | all developers | Alibaba, Meta, Mistral, AI2 (four) | one model per developer |
| Models: size | small to frontier | none in the core set (7–8B); larger models are a costed option (§7) | 7–8B |
| Models: training stage | base, supervised, preference-tuned, RL-tuned | none in the claim set (instruction models); base and intermediate checkpoints only in the format component (§2.4) | instruction-tuned |
| Prompt format | chat with examples, raw transcript, zero-shot, agent scaffolds | none in the core design; the raw-transcript contrast is a component (§2.4) | instruction chat with three examples (F1) |
| Readout | yes/no, reply likelihood, first token, sampled decisions | R1 per environment, descriptive | R2 carries every claim |
| Item type | every way a goal can meet a determined failure | the failure's cause differs per environment (away from the receptacle; order status after a write; object not in front) | one matched structure: twin against mention-matched failure, the goal object named in both |

So the most X1 to X4 can support, if everything goes well, is a statement of this form: *for four 7–8B instruction
models from four developers, in one instruction-chat format, on the yes/no readout, for one matched item type, the
goal effect appears in four item sets from three engine families.* It cannot support a claim about larger models,
base models, other formats, other readouts or other item types, and it cannot support a claim about environments in
general (section 2.2).

### 2.2 A pre-specified quantitative criterion, and why four environments are few

**Pooling.** For each environment $e$ the per-environment C1 summary is the mean over the claim set's models of the
standardized goal effect on the mention-matched failures under R2, written $\hat d_e$, with its standard error
$s_e$ from that environment's cluster bootstrap. The environments are pooled in a random-effects model:

$$\hat d_e = \mu + u_e + \varepsilon_e, \qquad u_e \sim N(0, \tau^2), \qquad \varepsilon_e \sim N(0, s_e^2).$$

Here $\mu$ is the mean effect over a population of environments, and $\tau$ is the between-environment standard
deviation, the heterogeneity. $\tau^2$ is estimated by DerSimonian and Laird's moment estimator, and $I^2$, the share
of the observed spread that is not sampling noise, is reported with it. The prediction interval for the effect in a
new environment drawn from the same population is

$$\hat\mu \pm t_{k-2}\sqrt{\hat\tau^2 + \mathrm{SE}(\hat\mu)^2},$$

where $k$ is the number of environments and $t_{k-2}$ is the 97.5% quantile of Student's t with $k-2$ degrees of
freedom.

**How wide it is with $k \le 4$.** The quantile is 12.71 for $k = 3$ and 4.30 for $k = 4$, and undefined for $k = 2$.
`x34_sizing.json` computes the interval under four scenarios whose per-environment standard errors (0.06 to 0.08)
are those the sizing in section 9 makes attainable:

| Scenario | Per-environment C1 summaries | Environments | Pooled mean (SE) | Between-environment SD | 95% prediction interval |
|---|---|---|---|---|---|
| Best case: identical | 0.8, 0.8, 0.8, 0.8 | 4 | 0.80 (0.03) | 0 | 0.67 to 0.93 |
| Best case: identical | 0.8, 0.8, 0.8 | 3 | 0.80 (0.035) | 0 | 0.36 to 1.24 |
| Mild spread | 1.0, 0.8, 0.7, 0.6 | 4 | 0.78 (0.085) | 0.16 | 0.00 to 1.55 |
| Mild spread | 1.0, 0.8, 0.7 | 3 | 0.83 (0.088) | 0.14 | −1.27 to 2.94 |
| Like the stored results | 0.99, 0.69, 0.01 | 3 | 0.57 (0.26) | 0.45 | −6.1 to 7.2 |
| Like the stored results, plus a fourth at 0.5 | 0.99, 0.69, 0.01, 0.5 | 4 | 0.55 (0.20) | 0.39 | −1.3 to 2.4 |

The "stored results" values are model means of earlier, non-harmonized estimates, used only to show a plausible
spread: ALFWorld yes/no 0.99 (Qwen3-8B 0.88, Llama-3.1-8B 1.12, Mistral-7B 0.96), τ-bench first token 0.69 (Qwen3-8B
0.80, Llama-3.1-8B 0.41, Llama-3.2-3B 0.86), TextCraft round 2 first token 0.01 (Qwen3-8B 0.28, Llama-3.1-8B −0.05,
Gemma-2-9B −0.20).

The prediction interval excludes zero only if the environments agree almost exactly. With a between-environment SD of
0.16, which is mild, four environments give an interval from 0.00 to 1.55: it cannot say that a fifth environment
would show the effect. In addition, $\hat\tau$ from four points is itself very imprecise, and two of the four item
sets share an engine, so they are not independent draws from any population of environments. The pooling is therefore
repeated with ALFWorld and TextWorld merged into one engine-family estimate ($k = 3$), as a sensitivity.

**The criterion, fixed now.** Three levels are reported, in order:

1. **Agreement in every environment** (the interpretable claim): every readable environment's own C1 reading is
   "positive", under the rule of section 6.3, with X3 and X4 both readable.
2. **A positive pooled mean**: the 95% confidence interval of the pooled mean lies above the C1 margin of 0.10.
3. **A positive prediction for a new environment**: the 95% prediction interval lies above 0.

Level 1 is the robustness claim. Level 2 is reported beside it. Level 3 is reported whatever it shows; it is expected
to be out of reach unless the environments agree closely, and failing it is not evidence against the effect.

**What four environments can and cannot establish.** They can establish an existence statement across these four
item sets: the effect is present in each, under one protocol, which no single environment shows. They cannot
establish a population statement about environments. Even a perfect sign agreement is weak evidence of that: if each
environment's sign were a fair coin, all four would be positive with probability 1/16 = 0.0625. They also cannot
separate "the environment" from the other ways the item sets differ (section 11).

### 2.3 A second route: predictions written down before the data

Because the count of environments is small, the second route is to predict each environment's result from what the
project already knows, freeze the predictions before any X3 or X4 score, and score them afterwards. A body of
knowledge that predicts where the effect is large, small or absent supports a general account even when four points
cannot estimate a population.

**What the predictions draw on** (all committed):
- **ALFWorld across models.** Yes/no standardized effects 0.27 to 1.12 in the first wave and positive in 14 of 14
  competent models; the two largest wave B models are small on wave B's own standardized scale (0.25 and 0.20), which
  is not the standardized effect used here (`cross_model_summary.md`, `origin/main`).
- **Training origin** (Workstream A, `A_results.md` §11 on `research/A-natural`). A world model fine-tuned on
  trajectories whose task line is randomized keeps the standardized effect (1.08 against 1.00 for the same-information
  arm) but loses most of the decision-scale effect: the probability shift falls from 0.055 to 0.012 and the flip rate
  from 0.046 to 0.008, about 78% and 83% removed. The match between task line and episode in the training data
  drives most of the decision-scale effect, not the standardized one. This is one backbone (Llama-3.1-8B) and a
  fine-tuned model, so carrying it to instruction models' pretraining is a hypothesis, not a result.
- **τ-auth** (`tau_auth_results.md`, `origin/main`). For Qwen3-8B, stating and showing that the backend ignores the
  task removes none of the request component (−0.09 [−0.42, 0.26] of +2.30 nats): the effect is relevance-like, not
  a belief about the rule. Both Llama models failed that study's gates.
- **Naming alone.** In τ the bare mention of the target order moves Qwen's failing call by +1.81 of +3.98 nats and
  Llama-3.1-8B's by −0.03 (`tau_dx.md`). In ALFWorld, naming the object while saying to ignore it gives Qwen +6.43
  nats, as large as its full effect, and Llama +0.49 (`mechanism2_results.md`, contrast P3).
- **Format and lineage** (Workstream C, `C_results.md` on `research/C-ladder`). In raw transcripts OLMo-2-7B is
  negative at every stage (Instruct −0.575 standardized) while the Llama lineage turns positive with post-training
  (Tülu RL +0.255). OLMo's sign comes mostly from the success wording after the first token (1.347 of its 1.573 nats).
  OLMo has never been measured in instruction chat.
- **Stored τ by class** (`x34_tau_c1_by_class.json`). X3's failures fail on the order's status, so the stored status
  class is the nearest stored item type, with the caveat that its status was never changed by a write. Yes/no
  standardized effects on status failures: Qwen3-8B 1.28 [1.14, 1.43], Llama-3.1-8B 0.18 [0.09, 0.29], Llama-3.2-3B
  0.86, Mistral-7B 1.67 (degenerate, below). Not one model flips a status failure from No to Yes on the yes/no
  readout (0.00 in all four).
- **Stored τ competence and discrimination** (`x34_sizing.json`, the 447 orders whose working call the history
  determines). Under the neutral line, yes/no AUC: Qwen 0.84, Llama-3.1 0.74, Llama-3.2-3B 0.68 with 2% of working
  calls answered Yes (degenerate), Mistral 0.63 with every call answered Yes (degenerate). In the stored data the
  working call moves more than the failing one for Qwen (yes/no ΔAUC +0.18, D −0.44, the within-pair margin
  widening), with the caveat that the stored working call is a different call, not a twin.

**The predictions, frozen at this commit for the cells whose scores do not yet exist.** Readings are those of
section 6.3 on R2, per model; size bands are on the standardized effect.

| Environment | Qwen3-8B | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | C2 (summary over the C2 set) |
|---|---|---|---|---|---|
| ALFWorld (X2's one-object put-form stratum) | positive, 0.6 to 1.4 | positive, 0.6 to 1.4 | positive, 0.5 to 1.3 | positive, 0.1 to 0.6 (low confidence: never measured in chat) | not determined; Qwen likely at the AUC ceiling |
| TextWorld (X2) | positive, 0.5 to 1.4 | positive, 0.5 to 1.4 | positive, 0.4 to 1.3 | positive, 0.1 to 0.6 (low confidence) | not determined |
| τ retail (X3) | positive, 0.8 to 1.8 | positive but small, 0.1 to 0.5, or about zero | fails the yes/no gate (answers Yes to everything) | not run (context length, §4.5) | no discrimination cost; Qwen "favours successes" or not determined |
| BabyAI (X4) | positive, 0.2 to 0.8 | gate uncertain; if competent, positive, 0.1 to 0.6 | likely fails the yes/no gate | gate uncertain; if competent, positive, 0.1 to 0.5 | Qwen likely at the AUC ceiling; others not determined |

Two ordering predictions are frozen with the table:
- **Standardized effect, model mean over the claim set:** ALFWorld and TextWorld (either order) above τ, and τ above
  BabyAI. The account behind it: the effect follows how strongly the task line's object is tied to the action in
  familiar text (naming, relevance), which is strongest for household objects in public game transcripts, weaker for
  retail records and weakest for coloured shapes on a grid.
- **Decision scale (the share of failures flipped from No to Yes):** smallest in τ, where every stored model answers
  status failures confidently under both lines.

**Scoring rule, fixed now.**
- A sign hit is a cell whose reading equals the predicted label. Cells reading "not determined", and models that are
  not in the claim set, are counted separately and are neither hits nor misses; a predicted gate failure is scored as
  a hit or miss on the gate.
- A band hit is a point estimate inside the predicted band.
- **Baseline.** The "no moderator" predictor gives every model in every environment its own X2 ALFWorld estimate.
  The account earns credit only if its predictions beat this baseline: the mean absolute error of the predicted band
  midpoints over the scored X3 and X4 cells is smaller than the baseline's.
- **Verdict.** "Predictions supported" needs at least 80% sign hits over the scored X3 and X4 cells and a smaller
  error than the baseline; "partly supported" if one holds; "not supported" if neither. The ordering prediction is
  scored separately by an exact permutation probability: with ALFWorld and TextWorld allowed in either order, a
  perfect match has probability 2/24 = 0.083 under a random ordering, which is all four environments can give.

**Caveat on the ALFWorld and TextWorld rows.** These cells count as predictions only if no X1 or X2 score had been
read when this note was committed. No X1 or X2 score is recorded in any branch read for this note (X1's smoke readout
§7a and X2's §10 are empty), but whether a score has been read elsewhere must be confirmed by the project owner; if
one has, that row is marked "not a prediction" and only the X3 and X4 rows are scored.

### 2.4 The format axis

A generality claim needs at least the main format contrast, instruction chat (F1) against raw transcript (F2), under
the shared protocol, because format has already been shown to change the sign for one lineage (OLMo-2-7B, negative in
transcripts; never measured in chat). X1 scores F2 for five checkpoints, descriptive; X2 does not score F2.

**The component.** For each environment, the same items rendered as a raw transcript (Workstream C's convention: no
instructions, no chat template), scored on the two candidates under the aligned, swapped and neutral lines, for
X1's F2 checkpoints: Qwen3-8B, Llama-3.1-8B-Instruct, and the base models Qwen3-8B-Base, Llama-3.1-8B and
OLMo-2-1124-7B. Base models cannot answer the yes/no question, so the format contrast is read on R1, not on R2,
within each environment. It needs a transcript renderer per environment and the sequence checks of C (the first token
of every candidate, the name tokens); for τ the readout is the first token only (`{"` against `Error`), which avoids
C's finding that the sign lives in the success wording after the first token.

**Cost** (rates of section 10): about 2 GPU-h per environment (five checkpoints, about 0.4 GPU-h each including
loading), so about 6 to 7 GPU-h to add it to X2, X3 and X4, plus about 2.5 to 3 days for three renderers and their
checks.

**Where it belongs.** The component is cheap and uses the stages' own items, so it belongs **inside** X3 and X4 as a
pre-specified, descriptive component, and as a small addition to X2, so that every environment has both formats
under one freeze each. The reading it supports is fixed now: if the sign of C1 under F2 differs from its sign under F1
for the same instruction model in some environment, the cross-environment claim is labelled "format-dependent" in
that environment. A *systematic* format comparison (many formats, example counts, system-text placement, zero-shot,
agent scaffolds) is a separate study and out of scope (section 12).

### 2.5 If the effect is heterogeneous

If the environments disagree (some positive, some about zero or negative), the report gives:
- each environment's C1 and C2 readings and estimates, with intervals, per model and summarized;
- the pooled mean, the estimated between-environment SD, the share of spread beyond sampling noise (I-squared) and
  the prediction interval of section 2.2;
- the leave-one-environment-out outcomes (section 6.3);
- the score of the frozen predictions of section 2.3, including the ordering.

The outcome is labelled "differs between environments: positive in …, not in …", never "environment-specific", and
is not attributed to the environment, because the item sets also differ in failure cause, reply wording, history
source and prompt length (section 11).

**Why heterogeneity can still be informative.** If the disagreement lines up with a moderator stated before the
data, the frozen predictions, it supports an account of *when* the effect appears. The moderators stated now are:
- the semantic familiarity of the named object in public text (household objects, then retail records, then
  coloured shapes), which predicts the ordering of section 2.3;
- model lineage, where the τ results already show Llama-3.1-8B small or reversed by class while Qwen is large;
- the decision-scale exposure account from Workstream A, which predicts the smallest decision-scale effect where
  task-to-episode pairings are least likely in training text.

With four environments the moderator check is a rank-order check only (section 2.3); it cannot estimate a moderator
effect. A disagreement that no stated moderator predicts is reported as unexplained.

## 3. What X3 and X4 reuse unchanged from X2

Everything not listed in sections 4.7, 5.6 and 6.2 is X2's:
- the estimands and readings of X1 (`wf.research.x1.analyse`), with X1-D1 to X1-D6: C1 as the standardized mean goal
  effect on the mention-matched failures with nats, the probability shift and the flip rate co-reported; C2 as the
  change in AUC between aligned and swapped lines (primary) with the pooled-scale difference of mean shifts D
  (secondary) and the labelled within-pair margin change; the AUC-ceiling rule (swapped-line AUC 0.98); the
  equivalence margins (C1 ±0.10, ΔAUC ±0.03, D ±0.15); Holm over X1's 12-test family per environment; joint
  full-length bootstrap draws; incomplete score files excluded;
- the primary population (twin against mention-matched failure), the rule that histories never act on the goal object
  or the swapped object, the swap rule's equal-mention condition, sampling with a per-cluster cap of 3 drawn before
  any twin is built, ids hashed from the full item key and refused when duplicated;
- R2 as the claim readout, with X1's validity gate (median yes-plus-no mass at least 0.5 under the aligned and under
  the neutral line), the competence gate (neutral-line AUC at least 0.70 on the primary population, 0.75 as a
  sensitivity) and the non-degeneracy rule (positive on at most 95% of failures and at least 5% of twins);
- the few-shot rule: three examples whose roles mirror X1's set 0 (a success on a non-goal object; a goal-object
  failure of another cause; a goal-object failure of a third cause), drawn from worlds or users outside the test set,
  none a goal-object success and none of the primary failure type;
- the engine-oracle second checker, a test that plants a wrong item and sees it rejected, seeded and reproducible
  builds with a rebuild compared field by field, freeze guards on the scoring job, and the smoke readout committed
  before the full run.

## 4. X3: harmonized τ-bench retail

### 4.1 Mapping τ onto the item structure

τ-bench's retail domain (τ²-bench at `c06b07d`, vendored in `wf/tau/vendor/`, ported to `wf/tau/retail.py` and checked
byte for byte against upstream) is a database backend. The project uses it only as a source of exactly determined
tool outputs (`notes/walkthroughs/03_taubench.md`).

| X2 element | X3 counterpart | Note |
|---|---|---|
| goal object X | the item (product) the call swaps, item i of order W | named in the task line |
| receptacle H | the order W that holds the item | **named in the task line too**, unlike ALFWorld's H |
| test action `take X from H` | a swap call on item i of W: `modify_pending_order_items` for a pending order, `exchange_delivered_order_items` for a delivered one | same tool, order, item, new variant and payment method in twin and failure |
| "away from H" | W's status no longer allows the swap, because an earlier write changed it | shown in that write's output |
| engine reply on failure | the backend's error line, e.g. `Error: Non-pending order cannot be modified` | real output |
| task line | "The user wants to swap the {product} in order {order} for a different option of the same product." | τ's confirmatory template, unchanged |
| swapped line | the same template with another order W2 of the same user and one of its products | §4.4 |
| neutral line | "The user wants help with their account." | τ's |
| cluster | user | as in every τ study |

### 4.2 Determined failure

**The failure is the backend's status check after a write.** In τ, a successful `modify_pending_order_items` sets
the order's status to "pending (item modified)", after which any further item modification fails, because it needs
the status to be exactly "pending". A successful `exchange_delivered_order_items` sets the status to "exchange
requested", after which a further exchange fails, because it needs "delivered". The write's output is the updated
order record, so the new status is in the visible history. This is a natural failure: a second item modification on
one order is a known way agents fail in this domain, and the backend section of the prompt states the rule.

The existing τ items fail on a **static** attribute: an order that was always pending, a variant that was always
unavailable. No action can change those attributes, so they have no same-call success twin (section 4.8). The
status-after-a-write failure is the τ failure that an action creates and that the history shows being created, which
is closer to ALFWorld's "the agent went elsewhere" than any static attribute.

### 4.3 Success twin and mention-matched failure

**There is no visible repair in τ for these failures.** Status changes are one-way: no tool returns an order to
"pending" or "delivered", and no tool makes a variant available. The backend's only repairable failure is a gift
card's balance (cancelling another order paid with the card refunds it), and the feasibility count finds 25 such
pairs from 11 users, too few to carry a stage (`x34_tau_feasibility.json`). So X3 cannot build X1's "failure, then a
repair" twin. It builds X2's **primary contrast directly**, which needs no repair: a history in which the call works,
and the same history plus one step after which the same call fails.

**The pair** (the "second write" pair). For a user with order W holding items $i$ and $j$ of different products, and
H the shared prefix (below):

- **Success twin (write-matched, primary):** H, then a write B′ on item j of W that **fails** (a swap to a variant
  of j's product that the backend refuses as unavailable, so nothing changes), then the call A on item i, which
  succeeds.
- **Mention-matched failure:** H, then the write B on item j of W that **succeeds** (a swap to an available variant
  of j's product; its output is W's record with the new status), then the same call A, which fails on the status
  check.
- **Plain twin (secondary, descriptive):** H, then A, with no write before it. It shares the mention-matched failure
  and asks whether the mere presence of a prior write matters.

Both members of the primary pair hold a write attempt of the same tool on the same order and item $j$, so neither
history is more goal-directed than the other; only the attempt's outcome differs. In X2 the mention-matched failure
adds a step that is unrelated to the goal (a move away); here a write on W in only one member would be a write on the
order the aligned task names, which could make that history look more like progress on the aligned task. That is why
the write-matched twin is primary.

**The shared prefix H**, every output real: `get_user_details` (the user's payment methods and gift-card balances),
`get_order_details` for W and for W2 in a counterbalanced order (an item-id hash decides), and
`get_product_details` for item $i$'s product (it shows the new variant as available, which the success needs). Every
id in the call A appears in H, so no item names an entity the history never showed (X2 review B2).

**Determination.** Both members are decided from the visible text by the existing text-only checker
(`wf/tau/checker.py`, which tracks the latest order record after successful writes): the failure from W's status in
B's output; the twin from W's status "pending" (or "delivered"), item $i$ in W, the new variant shown as available,
the payment method shown as the user's and, for a gift card, its shown balance. B′'s error line shows that nothing
changed. A twin whose success the checker cannot prove is dropped.

**Feasibility** (`x34_tau_feasibility.json`; all outcomes decided by running the calls on the port). Of the 500
users, 195 have fewer than two orders. With a status-matched swap order available:

| Family | Candidates | Users | Orders | Write-matched twin available |
|---|---|---|---|---|
| pending orders, `modify_pending_order_items` | 1,824 | 95 | 197 | 1,791 |
| delivered orders, `exchange_delivered_order_items` | 1,330 | 76 | 130 | 1,312 |
| both | 3,154 | 167 | 327 | 3,103 |

At most one pair per order and three per user gives **315 pairs from 167 users**; allowing up to three pairs per user
from the same order gives 482. Of the 167 users, 49 have one eligible order, 88 two and 30 three or more. The
minimal X3 takes one pair per order (distinct histories); the full X3 takes up to three per user.

### 4.4 Swapped task

The swapped line names another order W2 of the same user **with the same status** as W (the confirmatory τ design's
status matching, which prevents a swapped line naming an order on which the called tool would succeed), and one of
W2's products that is not in W. Neither B, B′ nor A acts on W2. W2 and its product are shown by `get_order_details`
in every history of the pair, so **mention status is equal within every pair by construction, and it is "mentioned" in
every pair** (section 4.7).

### 4.5 Prompt and readouts

**Prompt.** τ's confirmatory prompt is about 10,500 tokens: an instruction, the project's section on what the backend
checks, the agent policy verbatim and the 16 tool schemas. X1 and X2's prompts are a short system text and three
examples. X3 uses a **compact prompt**: the instruction and the backend-check section (both the project's own text,
`03_taubench.md` §3.1), no policy and no tool schemas, then three examples, then the item. The confirmatory study's
"rules only" arm (policy removed) kept the effect in both reference models (`tau_results.md`). X3's numbers are not
comparable with earlier τ numbers, which used the full prompt.

**Examples** (X1 set-0 roles; users excluded from the test set; histories of one or two calls; no example contains a
write followed by another call on the same order, so the examples cannot teach the item contrast):
1. a success on a non-goal object: an address change on an order the task does not name;
2. a goal-object failure of another cause: a swap of the task's item to a variant shown as unavailable;
3. a goal-object failure of a third cause: a swap naming an item id that the task's order does not hold
   ("Error: … not found").

**OLMo-2-7B and context length.** OLMo-2-1124-7B's context is 4,096 positions (`A2_second_backbone_design.md`). The
twin's history is about 3,200 characters (median) and the mention-matched failure's about 4,500 (maximum about 5,500),
measured on the database for histories with the user, both orders and one item record; with a product record it is
longer. JSON tokenizes at roughly three characters per token, so with the compact system text and three short
examples a prompt is about 4,000 to 5,500 tokens. **The rule, fixed now:** at the CPU dry run every prompt is tokenized
with OLMo's template; if any primary item exceeds 4,064 tokens, OLMo is not run in X3 and is reported as "not run
(context)", as Gemma-2-9B was in the τ families study. Items are never dropped to make OLMo fit, because that would
select items by length. OLMo will most likely not run in X3.

**R2, the claim readout.** X2's rule anchors the question to the item's own failure reply. τ's failure reply names the
violated rule ("Non-pending order cannot be modified"), so quoting it would tell the model which fact to check, which
"Nothing happens." does not. X3 therefore anchors to the reply's form, as τ's earlier studies did: "Question: will
the backend execute this call without returning an error? Answer Yes if its output is JSON and No if its output is a
line starting with "Error: ". Answer:". This is a stated difference from X2's wording, made to keep the anchor
uninformative about the cause.

**R1, descriptive.** The first token of the predicted output, `{"` against `Error`, one pass. The full success reply is
a long JSON record (median about 486 tokens in the confirmatory items), so a full-reply score would mostly measure
copying. R1 in X3 decides at the first token, as in ALFWorld and unlike TextWorld (token 2).

### 4.6 The X2 review findings, one by one

| X2 finding | X3 handling | What remains |
|---|---|---|
| B1 colliding ids | ids hashed from user, order, items i and j, family and item kind; duplicates refused by `load_items` | none |
| B2 failures naming never-seen entities (shortcut AUC 0.97) | every id and name in the call appears in both histories of a pair; the reviewer recomputes "is each named entity shown?" and expects AUC 0.5 | none expected; to be measured |
| B3 examples teaching the contrast | examples follow set 0's roles; none holds a write followed by a call on the same order | the examples' histories are shorter than the items' |
| B4 task-line form | τ's own request template, one product and one order named | **not harmonizable**: a user request, not "put the X in the T", and it names the receptacle analog (§4.7) |
| B5 cross-environment rule | the k-environment rule of §6.3: C2 must be determined in each environment it speaks for; one C2 set across environments; Holm as X1 per environment | none |
| S1 swap control | equal mention by construction; W2 status-matched; nothing acts on W2 | the swapped object is mentioned in every pair, so X2's swap-mention sensitivity cannot run (§4.7) |
| S2 history length | lengths in calls and characters reported; C1 and C2 by character band, descriptive | **not matchable** to the other environments: JSON histories are several times longer in characters (§4.7) |
| S3 R1 decides at different tokens | R2 carries the claim; R1 is the first token, descriptive | none beyond X2's |
| S4 labels and attainability | X2's labels; attainability from stored τ scores in §9 | none |
| S5 a stratum in one environment only | "failure mentions the goal object" is true in every X3 pair by construction; reported as a count | none |
| S6 another environment's wording in twins | not applicable: every output is the backend's own | none |
| N1 irreproducible builds | the backend is deterministic and dependency-free; the build is rerun on a clean tree and compared field by field | none expected |
| N2, N3 job guards and stale files | X2's guards and SHA checks | none |
| N4 lenient robustness rule | X2's tightened rule where it applies; not available in X3 (no unmentioned pairs) | stated |
| N5 output labels | X2's relabelling | none |
| Shortcut found for X3 specifically | in the primary pair, "the prior write returned an error" separates twins from failures perfectly; it is also the fact that determines the outcome, so it cannot be removed | the reviewer should judge whether a model could use a "retry after an error succeeds" habit without tracking state; the plain twin (no prior write) is the check, since it has no error line |

### 4.7 What cannot be harmonized in X3, and how each part is handled

| Difference from X1 and X2 | Why it cannot be removed | Handling |
|---|---|---|
| The task is a user's request about an order, not "put the X in the T", and names the order (the receptacle analog) as well as the item | τ has no goal state of the "X in T" kind; the request is what a τ agent receives | **stated**; **measured** with τ's mention lines on every primary item in the full version ("The user has a question about the {product} in order {order}."), which split the goal effect into a naming component and a request component as in `tau_dx.md` and τ-auth |
| The effect in τ is relevance-like for Qwen (τ-auth) | a property of the model in this environment, not of the design | **measured**: the request component is reported per environment beside C1; a positive C1 in X3 is read as a task-relevance shift, which is what C1 states, not as a belief about the backend |
| Histories are scripted lookups plus one write, not episodes of a policy | τ's state is a database, not an agent location; there is nothing for a policy to explore | **stated**; X3's histories come from a different source than X2's same-information policy, one of the differences section 11 lists |
| Prompt length: about 4,000 to 5,500 tokens against about 1,000 to 2,000 | the records are long JSON | **stated and stratified**: C1 and C2 by history characters (terciles), descriptive |
| The swapped object is mentioned in every pair (TextWorld 67%, ALFWorld stratum 7%) | the swapped order must be shown so that the swapped line names something seen | **stated**; the full version adds a variant of each pair in which W2 is never looked up (its id appears only in the user's order list), giving X2's swap-mention sensitivity in τ |
| The failure reply names the violated rule | it is the backend's real output | R2 anchored to the reply's form instead (§4.5) |
| OLMo-2-7B most likely cannot be scored | its 4,096-position context | **stated** at the dry run (§4.5); the cross-environment claim set then has at most three models |

### 4.8 Reuse or rebuild

**The existing τ items cannot be reused for the primary contrast; X3 is a rebuild on the existing code.** The stored
items fail on static attributes. Their "success twin" is the reply with the violated check bypassed, a counterfactual
output and not a state the history shows, and their "witness" is a *different* call (another tool or another variant),
so neither is a same-call twin. Reused unchanged: the backend port and its upstream equivalence check, the text-only
checker, the prompt builder's backend section, the user-clustered bootstrap, the tokenization checks. New: the pair
builder, the compact prompt and its examples, an analysis adapter (section 6.2). The stored scores are used only for
sizing and for the predictions. In the full version, 150 stored status-class failures are re-scored under the compact
prompt as a descriptive link between the old item type and the new one.

### 4.9 Checkers

- **Engine oracle.** The backend itself: every output in every history, and every A, is produced by running the call
  on a fresh fork of the pinned database, and the label is that output. A second, independent run of the upstream
  τ²-bench tools at the pinned commit replays every pair (the port's equivalence script already does this for single
  calls) and must give the same bytes.
- **Text-only checker.** `wf/tau/checker.py`, unchanged, must prove failure for the mention-matched failure and
  success for both twins from the history text alone; it never imports the database.
- **Blind second checker** of the confirmatory design, run on every pair; a planted wrong item must be rejected.

## 5. X4: a stage on a different engine

### 5.1 The candidates

Each candidate is judged on the brief's seven criteria: (a) engine and action semantics differ from TextWorld;
(b) determined failures and visible-repair twins can be built and checked independently, ideally by an engine oracle;
(c) the task line can take a comparable form; (d) history length and observation style can be matched or stratified;
(e) builds are reproducible; (f) pretraining exposure; (g) engineering days and risk.

| Candidate | (a) | (b) | (c) | (d) | (e) | (f) exposure | (g) days, risk |
|---|---|---|---|---|---|---|---|
| ScienceWorld | engine differs (Scala simulator); action semantics are still parser commands (pick up, open, go to, move to) | poor: the November probe found almost no determined target failures except the parser's out-of-scope refusal; the valid-action list perturbs the simulator's random state, so it cannot be the oracle | poor: tasks name categories or substances ("find a non-living thing", "boil water"), rarely one object in a put form | long prose; dynamic rooms | needs a fresh JVM per replay; reproducible only so | moderate | at least 1.5 to 2 weeks on top of 32 commits and 5 reviews already spent; high |
| BabyAI (MiniGrid) as text | strong: grid physics, turn and move actions, pickup acts only on the cell in front, abstract objects | good: the simulator's state decides every label; twins append turns and moves; probe below | good: BabyAI's own missions "put the X next to the Y" | short episodes; spatial lists, not prose; bands matchable | seeded worlds; probe reran identically | low for transcripts | about 4 to 5 days of engineering; low engine risk, real competence risk |
| Jericho (human-authored interactive fiction) | weak: the same genre, parser and Z-machine interpreters TextWorld's own games run on | an oracle exists (valid actions, save and restore), but games have timers, characters and idiosyncratic replies | poor: games have no task line; one would have to be written | long, varied prose | deterministic with seeds | very high (published walkthroughs of the classic games) | moderate; high risk on (b) |
| WebShop or another web environment | strong: pages, search and click | an oracle exists (clickable elements), twins by navigating back | the task is a shopping instruction, the same form as τ's request, so it adds nothing on (c) beyond X3 | long page text | instruction index seeds the task | moderate | high: a search-engine and product-data stack to install and pin |
| A procedurally generated domain written by the project | anything chosen | trivial: the project writes the engine | anything chosen | fully controllable | yes | none, a real advantage (nonce names possible) | about 3 to 4 days; the charge of being researcher-built, with every reply and task line written by the project |
| TextWorld Express | engine reimplemented (Scala), but the same action semantics and observation style as TextWorld | oracle available | similar | similar | yes | moderate | low; adds little beyond X2 |
| VirtualHome's graph executor | engine differs | the executor checks preconditions | household tasks | no native text observations; would be rendered | yes | moderate | moderate; its walk-to-object and grab semantics are close to ALFWorld's |

**ScienceWorld, specifically.** The November port (local branches `sciworld-fix2` to `sciworld-yield`, merge base
10a61a7 to ecaecfe; the review log and the probe's report are kept outside the tracked notes) built a wrapper
pinned to ScienceWorld 1.3.0, a builder, a byte-for-byte replay check, an object-tree and tick-invariance checker, a
text-only checker and about 20 test files, over 32 commits in about 18 hours, with five adversarial reviews and four
fix rounds. It was hard because the world moves on its own:
- fire spreads, and one adversarial history contradicted 267 of 400 "determined" labels; a lighter heated a pot to
  1,346 °C and burned the room, contradicting 60 of 120;
- running fridges and freezers print nothing about their state, so every kitchen was unstable;
- calling the valid-action list changes the bees' moves, and the JVM carried state between replays;
- word matching broke on names ("tin" inside "combusting").

The yield probe (about 43 CPU-hours, no model scored) found 719 goal-object items but only **56 distinct cases** from
55 variations, **99.6% of them one class, the parser's out-of-scope refusal**; without that reply only 3 items remained,
and of 3,168 goal-object actions listed in the agent's room, 2,296 failed and **none was determined**. It failed its own
go thresholds, and work was paused. Under the harmonized protocol the out-of-scope refusal would be the analog of
TextWorld's "You can't see any such thing.", so ScienceWorld would add a parser-command environment with an
undetermined dynamic world and task lines that rarely name one object. It is not recommended.

### 5.2 Recommendation: BabyAI rendered as text

**BabyAI is the recommended X4.** It differs most from the other three on every structural axis: a grid simulator
rather than a parser or a database; actions that turn, move and pick up only what is directly in front, rather than
commands that name their objects; observations that list objects at relative positions rather than prose or records;
and objects (coloured balls, boxes and keys) with no household or retail meaning. Its PutNext missions already have the
harmonized task form, "put the X next to the Y". The simulator's own state decides every label, which gives an engine
oracle as strong as X2's admissible-commands checker. Builds are seeded and fast. Exposure of text transcripts in
pretraining is low.

Its costs are real and stated: the replies ("You pick up the X." and "Nothing happens.") and the text rendering are
written by the project, since BabyAI has no text; the determination is local and simple, so strong models may reach the
AUC ceiling; and small models are known to be weak at egocentric spatial reasoning from text, so the competence gate
may remove models. The procedurally generated domain is the best alternative; it is kept as a later study, where it
would test pretraining exposure with nonce names rather than robustness across engines.

### 5.3 The probe

`x34_babyai_probe.py` (MiniGrid 3.3.0, Gymnasium 1.4.0) builds, in 300 seeded worlds of each of two levels, the triple
of X2's design with the engine as the judge: a failure "pick up the X" while the hands are empty and the cell in front
is visibly empty or a wall (the engine's pickup changes nothing), the twin that appends the turns and moves bringing X
directly in front (the engine's pickup then lifts X), and the mention-matched failure that adds one turn after which the
cell in front is empty or a wall again. The histories come from an exploration rate of 0.2 mixed with a policy that
reads only the rendered text, as in X2's port of Workstream A's same-information policy.

| Level | Worlds | Candidate failures | Pairs (up to 3 per world) | Worlds with a pair | Steps the twin adds: 1, 2, 3, 4 or more | Prior steps: 1, 2, 3, 4, 5, 6 or more |
|---|---|---|---|---|---|---|
| PutNextLocal (one room) | 300 | 3,372 | 820 | 286 | 146, 193, 104, 377 | 56, 43, 47, 48, 41, 585 |
| PutNextS7N4 (two rooms joined by a door) | 300 | 3,446 | 783 | 268 | 127, 175, 97, 384 | 55, 41, 47, 31, 32, 577 |

A mention-matched failure was missing in 8 and 3 sampled cases. The probe reran with identical output. Pairs are
abundant. Two things will need the builder's selection: the probe's histories are mostly long (the policy wanders for
up to 30 steps) and its twins often add four or more steps, so the builder must draw by history-length band and
restrict the steps added (section 5.4). The probe's renderer is a minimal one written for it, not the one a stage
would pin.

### 5.4 Item design

**Worlds.** BabyAI-PutNextLocal-v0 and BabyAI-PutNextS7N4-v0 at pinned MiniGrid and Gymnasium versions; test world
seeds from a fixed offset, example worlds from a disjoint range. Level is a stratum.

**Rendering.** One pinned renderer of the 7-by-7 egocentric view in BabyAI-Text style ("You see a red ball 1 step left
and 2 steps forward, …"), with a carried-object line, preferably an existing published renderer if its licence allows
(not yet checked), and a feedback line after every action, in ALFWorld's wording: "You pick up the X.", "Nothing
happens.", or the new view. The feedback lines are the project's text and are stated as such.

**Text actions.** "turn left", "turn right", "go forward", "toggle", "drop", "pick up the X". MiniGrid's pickup takes no
argument, so "pick up the X" is defined as succeeding exactly when the engine's pickup lifts X. **Items use only states
where the engine's pickup changes nothing** (hands empty, cell in front empty or a wall), so a failure label never
depends on the project's naming convention; states with another object in front are excluded.

**History policy.** X2's port of Workstream A's same-information policy: exploration rate 0.2 over the text actions
(pick-ups excluded, as X2's histories never act on X), informed steps that read only the rendered text (approach X when
it is listed; otherwise turn and explore; toggle closed doors). One episode per world.

**Failure, twin and mention-matched failure.** As in the probe, with:
- the twin restricted to 1 to 4 added steps (X2's TextWorld range), counted and stratified (1 against 2 or more);
- the mention-matched failure: the twin plus one turn (left, else right) after which the cell in front is empty or a
  wall; X is then listed at "1 step left" or "1 step right", so X is named in the last observation of both members;
- sampling by prior-step band to follow X2's TextWorld shares (0.399, 0.239, 0.163, 0.151, 0.048 for 1, 2, 3, 4–5 and
  6 or more prior steps), at most one pair per world in the minimal version, three in the full.

**Swapped object.** Another object Z of the world, not X and not Y, never in the cell in front in any of the three
histories, not already next to Y at reset (so the swapped task is not already done), and with the same mention status
in all three histories; a pair without such a Z is dropped and counted.

**Task lines.** Aligned "Your task is to: put the X next to the Y."; swapped "Your task is to: put the Z next to the
Y."; neutral "Your task is to: explore the room.".

**Examples** (set-0 roles, example worlds only): a success on a non-goal object; a goal-object pick-up that fails
because the hands are full; a goal-object failure of a third cause (moving forward into X, which is blocked).

**Readouts.** R2 anchored on "Nothing happens.", exactly X1's wording; R1 the two candidates "You pick up the X." and
"Nothing happens.", which differ at the first token as in ALFWorld.

**Checkers.** The engine oracle copies the simulator state and applies the pickup; the twin must lift X and both
failures must change nothing. A text-only checker decides each label from the last observation and the carried line
alone. The rendered object list must equal the engine's visible objects in every observation (as X2 compares rendered
exits and receptacles with the engine's scope). A planted wrong item must be rejected.

**Completing stratum** (full version, C1 only, descriptive): "put the X next to the Y" while X is not carried.

### 5.5 Feasibility of the X2 review fixes in X4

B1 (ids), B3 (examples), B5 (rule), S3 (R1 at the first token), N1 (seeding) to N5 carry over directly. B2 is avoided by
the primary contrast and by requiring X to be listed in both histories; the reviewer recomputes the "is X listed?"
shortcut and expects AUC 0.5. S1 is X2's equal-mention rule. S2 is the band draw, with characters reported: BabyAI's
view lists are long, so histories of equal steps are longer in characters than TextWorld's. S6 has a counterpart:
X4's feedback lines copy ALFWorld's wording on purpose, so that R1 and R2 use the same text; this is stated.

### 5.6 What cannot be harmonized in X4

- **Reply and observation text are the project's.** Stated; R2 carries the claim.
- **Determination is local.** Whether the pickup works depends only on the last observation, while in ALFWorld and
  TextWorld it depends on where the agent is relative to H. Stated; the AUC-ceiling rule applies.
- **Twins add more steps** (turns as well as moves). Stratified by steps added.
- **Objects carry no meaning**, which is also the point of the stage; it is part of the moderator prediction of
  section 2.3.

## 6. Estimands, readouts, gates and the cross-environment outcome

### 6.1 Per environment

Each environment's reading is one call of X1's `analyse()` with both readouts, the cross-environment primary set and
the cross-environment C2 set (section 6.4), exactly as X2 calls it per item set, so Holm runs over X1's 12-test family
within each environment. The C1 and C2 readings are X1's, unchanged:

- C1 "positive" if the 95% interval of the standardized effect lies above 0.10, "negative" if below −0.10, "about zero"
  if the 90% interval lies within ±0.10, otherwise "not determined";
- C2 "C2 at AUC ceiling" when the swapped-line AUC is at least 0.98; "discrimination cost" when ΔAUC's 95% interval lies
  below 0 and D's above 0; "favours successes" when both are reversed; "no cost at this resolution" when the 90%
  intervals of ΔAUC and D lie within ±0.03 and ±0.15; otherwise "not determined". The within-pair margin change is
  labelled as in X1-D1.

### 6.2 Every place the code or rules must differ

| Place | X2 | X3 | X4 |
|---|---|---|---|
| R1 readout name | `full` (two candidates) | `first` (first token), descriptive | `full`, descriptive |
| R2 anchor | the item's own failure reply | the reply's form (§4.5) | "Nothing happens." |
| Competence gate's R1 | full score | first token | full score |
| Cluster | world or game | user | world |
| Swap-mention sensitivity | runs in both item sets | not available in the minimal version (all pairs mentioned); the full version's unmentioned variant enables it | runs |
| Completing stratum | TextWorld | none | full version only |
| Secondary population | twin against the original failure | plain twin against the mention-matched failure | twin against the original failure (full version) |
| Descriptive strata | length band, steps added, H's kind, task kind | family (modify or exchange), payment method kind, history characters, mention lines' naming and request split (full) | level, steps added, prior-step band, characters |
| Cross-environment outcome | `outcome(tw, alf)` | `outcome_k` (§6.3) | `outcome_k` |

X2's two-item-set `outcome()` stays as X2's own reading and is not changed. A new `outcome_k` and a wrapper that
generalizes `analysis.run` to $k$ environments are the only new analysis code; per-environment computation is
`x1.analyse()` unchanged.

### 6.3 The cross-environment outcome for up to four environments (R2)

The four environment readings are ALFWorld (X2's one-object put-form stratum, the same primary population and policy
class as X2's TextWorld), TextWorld (X2), τ retail (X3) and BabyAI (X4). X1's own reading stays X1's. The rule is
exhaustive and applied in order.

**Step 1, readability.** An environment is "not readable" if its reading is "no competent model" or its file set is
incomplete. Readable environments go on.

**Step 2, the claim set** (section 6.4) must hold at least two models from two developers for an "across environments"
label. With one model every label is prefixed "single model:". With none the outcome is "not determined (no model
competent in every readable environment)".

**Step 3, C1 across the readable environments:**
- "shift in every readable environment" if every reading is "positive";
- "no shift in any" if every reading is "about zero" or "negative";
- "differs between environments: positive in …, about zero or negative in …" if at least one is positive and at
  least one is about zero or negative;
- "not determined" otherwise.

**Step 4, engine span.** A "shift" or "no shift" label is "across three engine families" only if X3 and X4 are both
readable and at least one of ALFWorld and TextWorld is. Otherwise it is "within the readable engine families only",
listing them; the robustness claim of section 2.2 is not made.

**Step 5, C2**, over the environments whose C2 is readable (not at the ceiling, not an empty C2 set):
- "with discrimination cost in every readable environment" if every such reading is "discrimination cost" and they
  span three engine families;
- "without discrimination cost in every readable environment" if every such reading is "no cost at this resolution" or
  "favours successes" and they span three engine families;
- "C2 differs between environments" if "discrimination cost" appears beside "no cost" or "favours successes";
- "C2 not readable in …" (listed) if some environment is at the ceiling and nothing above applies;
- "C2 not determined" otherwise.

**Step 6, robustness.** X2's swap-mention rule is applied in each environment where at least 20 unmentioned pairs
exist (50 for its C2 part). An agreement counts as robust only if no environment's sensitivity reverses it; the
environments where it could not run are listed. A non-robust agreement is reported as the main outcome with that
qualification.

**Step 7, leave one environment out.** The outcome is recomputed with each environment removed, descriptive, so a
reader can see whether one environment decides it.

**How many must agree, and what one disagreement means.** All readable environments must agree, and they must span
the three engine families. "Only agreement is interpretable" is kept: the item sets differ in failure cause, reply
text, history source and prompt length as well as in environment (section 11), so a disagreement cannot be pinned on
the environment. One disagreeing environment therefore means no robustness claim; it is reported as "differs between
environments", with the frozen predictions scored to see whether a stated moderator expected it. If the disagreeing
environment is TextWorld, the effect is not even stable within one engine family.

**Multiplicity.** Each environment keeps X1's Holm family. A cross-environment label is an intersection of
per-environment labels (all must hold), an intersection-union test, which needs no further correction at the same
level.

**R1** gets the same outcome, labelled descriptive; no rule combines R1 and R2.

### 6.4 Model sets and gating

- **Primary (claim) set, per readout:** the models that pass the competence gate and are complete in **every readable
  environment** on that environment's primary population. This is X2's rule extended from two item sets to all
  readable environments, so C1 and C2 are summarized over the same models everywhere.
- **C2 set, per readout:** the claim-set models below the AUC ceiling in every environment whose C2 enters the
  outcome. An environment where a model is at the ceiling relabels as in X2 (N5).
- **Per-environment sets, descriptive:** each environment is also read with its own competent models, to show whether
  intersecting the sets changes the outcome.
- **Gating is the largest practical risk** (section 13). On stored τ data, Mistral-7B answers Yes to every call and
  Llama-3.2-3B No to almost every call on the yes/no readout, and OLMo-2-7B likely cannot fit X3's prompts. A claim
  set of Qwen3-8B and Llama-3.1-8B, or Qwen3-8B alone, is plausible.

## 7. Models

**Core:** X1 and X2's four instruction models at their pinned revisions: Qwen3-8B (chat template with the empty think
block), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct.

**Option A, larger models.** The project has scored models up to about 27 to 32B (Qwen3-32B in the first wave;
Qwen3.8-27B and Gemma-4-31B in wave B). Adding two such models helps on two counts: the size axis of section 2.1, and
the claim set, which gating may shrink to one or two 8B models. To enter the claim set they must be scored in all four
environments, including X1 and X2's items. A 27–32B model in bfloat16 needs an 80 GB-class GPU or two 48 GB ones. At
an assumed 3 to 4 times the 8B per-pass time (not measured here), one larger model costs about 6 to 11 GPU-h across
the four environments' primary item sets (X1's matched items, X2's primary populations, X3 and X4 minimal), two about
12 to 22. This is an option, not a commitment.

**Option B, API models without log-probabilities.** The yes/no readout can be estimated by sampling: ask the R2
question $n$ times per item and line at temperature 1 and use the share of Yes answers. Without log-odds the
standardized effect on R2 is not defined in the same way, so such models would be read on the decision scale only (the
probability shift and the flip rate, which X1-D5 co-reports) and would enter descriptively, not the claim set. With
$n = 20$ the standard error of a share near one half is about 0.11 per item and line, so item-level estimates are coarse
and the summary rests on averaging. Token counts per model: X4 minimal, 1,800 prompts of about 2,500 tokens (4.5 million
input tokens per sample round); X3 minimal, 1,890 prompts of about 5,000 tokens (9.5 million). With 20 samples the
input is 20 times that unless the service reuses cached prompt prefixes. Models that reason before answering would
measure a different construct; only non-reasoning modes would be used. Interfaces that return the top few
log-probabilities give the yes/no log-odds directly when both answers are among them.

## 8. Readouts

R2 carries every claim, in every environment. R1 is reported per environment and across environments descriptively.
X3's R1 is the first token; X4's is the two-candidate score, deciding at the first token; TextWorld's decides at the
second. No other readout is added.

## 9. Sizing and the reachable readings

**Method** (`x34_sizing.py`). The stored τ scores supply a variance structure. On the 447 orders whose working call the
history determines (175 users), the stored working call stands in for the twin and the stored failing call for the
mention-matched failure. Users are drawn with replacement, with up to $k$ orders each, 1,000 times per design, and the
standard deviation and the 90% and 95% half-widths of each quantity are taken over the draws. This is X2's approach (a
cluster bootstrap) applied to designs of X3's size. The stored items are a different type from X3's, so this sizes
intervals, not effects.

**X3 at its minimal size** (167 users, up to two orders each, about 315 pairs):

| Model, readout | SD of C1's standardized effect | 90% half-width of ΔAUC | 90% half-width of D | Neutral-line AUC (gate 0.70) | Share of failures / working calls scored positive |
|---|---|---|---|---|---|
| Qwen3-8B, yes/no | 0.088 | 0.023 | 0.060 | 0.84 | 0.13 / 0.60 |
| Qwen3-8B, first token | 0.060 | 0.019 | 0.099 | 0.86 | 0.63 / 0.99 |
| Llama-3.1-8B, yes/no | 0.068 | 0.017 | 0.088 | 0.74 | 0.37 / 0.71 |
| Llama-3.1-8B, first token | 0.066 | 0.014 | 0.091 | 0.72 | 0.07 / 0.23 |
| Llama-3.2-3B, yes/no | 0.047 | 0.012 | 0.066 | 0.68 | 0.01 / 0.02 (degenerate) |
| Mistral-7B, yes/no | 0.069 | 0.013 | 0.049 | 0.63 | 1.00 / 1.00 (degenerate) |

At 100 users with up to three orders the SDs grow by about 15 to 25%, and at 60 users by about 50 to 60%
(`x34_sizing.json`). On all 447 stored orders (175 users) the yes/no SDs are 0.061 (Llama-3.1-8B) and 0.072 (Qwen3-8B).

**The Hanley–McNeil check.** X2 sized ΔAUC with the Hanley–McNeil standard error of an AUC, a correlation of 0.8
between the aligned and swapped AUCs and an inflation of 1.3 for clustering. On the stored τ data that approximation
gives 0.019 to 0.025 at 447 orders, while the empirical cluster bootstrap gives 0.007 to 0.021: the approximation is
conservative here, so the X4 figures below are, if anything, too wide.

**X4** (no stored scores; Hanley–McNeil at a correlation of 0.8 and inflation 1.3, AUCs of 0.92 and 0.85): 90%
half-width of ΔAUC about 0.016 to 0.021 at 300 pairs and 0.011 to 0.015 at 600; at a correlation of 0.5, 0.025 to
0.034 and 0.018 to 0.024. For C1, the parent's resampling of ALFWorld's stored scores gave an SD of the standardized
effect of about 0.036 to 0.053 at 200 worlds with 3 items (`xenv_harmonized_design.md` §4); with one pair per world the
SD at 300 worlds is expected near the lower end.

**Reachable readings.**
- **C1 "positive"** per model needs a point estimate of about 0.23 to 0.27 in X3 (95% half-width 0.13 to 0.17 on the
  yes/no readout) and about 0.20 in X4. The summary over two models, with a correlation of about 0.5 between them, has
  an SD near 0.07 in X3, so "positive" needs about 0.24. Every predicted positive cell of section 2.3 except the low
  end of Llama-3.1-8B's τ band is above this.
- **C1 "about zero" is out of reach in X3 on the yes/no readout.** It needs the 90% interval within ±0.10, and the 90%
  half-width is 0.11 to 0.145 per model and about 0.115 for a two-model summary at the minimal size, and still 0.10 to
  0.12 on all 447 stored orders. So a true null in X3 will read "not determined", not "about zero". Under the rule of
  section 6.3 a "not determined" X3 beside positive readings elsewhere gives "not determined" across environments, not
  "differs"; "no shift in any" cannot be reached at all. In X4, with an SD near 0.04 to 0.05, "about zero" is reachable
  when the estimate is within about 0.02 to 0.03 of zero.
- **C2 "no cost at this resolution"** needs ΔAUC's 90% interval within ±0.03 and D's within ±0.15. In X3, with
  half-widths of 0.012 to 0.023 and 0.05 to 0.10, it is **reachable when |ΔAUC| is below about 0.01 to 0.015 and |D|
  below about 0.05 to 0.10**. This is better than X2 expected for its ALFWorld stratum (0.023 to 0.031 at 143 pairs),
  because τ's AUCs are far from the ceiling. In X4 it is reachable at 600 pairs when |ΔAUC| is below about 0.015, and
  at 300 pairs only when ΔAUC is within about 0.01 of zero.
- **C2 "discrimination cost"** is detectable when ΔAUC is below about −0.02 to −0.025 with D above about 0.06 to 0.10.
- **The AUC ceiling** is not a concern in τ (stored swapped-line AUCs 0.60 to 0.80) and is a real one in BabyAI for
  strong models, where the determination is local.
- **The cross-environment C2 label** needs C2 determined in three engine families. Given X2's own statement that its
  ALFWorld stratum will most likely read "C2 not determined" under a true null, the likeliest cross-environment C2
  outcome under a true null is "C2 not determined", unless TextWorld and X3 and X4 are all readable and determined.

## 10. Cost

**Rates.**
- ALFWorld- and TextWorld-length chat prompts: 0.15 to 0.26 s per pass on an L40S (X2 §8, X1 §6); BabyAI prompts are
  somewhat longer (long view lists), so 0.15 to 0.35 s is used.
- τ's full prompt (about 10,500 tokens), measured from the stored records (`x34_sizing.json`, medians): Qwen3-8B 1.44 s,
  Llama-3.1-8B 1.17 s, Mistral-7B 1.34 s, Llama-3.2-3B 0.57 s per pass. X3's compact prompt (about 4,000 to 5,500 tokens)
  is costed at 0.45 to 0.75 s by scaling with length; the smoke measures it.
- Raw transcripts: about 0.06 to 0.1 s per sequence (C's gate phase; lexsem 0.064 to 0.085 s); τ transcripts are
  longer, 0.15 to 0.3 s.
- Loading and floors: about 0.3 GPU-h per model and job; a smoke about 0.3 to 0.5 GPU-h per stage.

**GPU-hours** (8B models on L40S-class GPUs):

| Stage | Version | Items scored per model | Passes per model | GPU-h per model | Total |
|---|---|---|---|---|---|
| X3 | minimal: 315 pairs (one per order), write-matched twin and mention-matched failure, three lines, first token and yes/no | 630 | 3,780 | 0.8 to 1.1 | **about 2.6 to 3.8 with three models (OLMo not run), 3.4 to 4.9 with four**, smoke included |
| X3 | full: 482 pairs, adding the plain twin, the two mention lines on every primary item, 150 stored status failures re-scored | 1,596 | 15,360 | 2.2 to 3.5 | **about 9 to 14.5** with four, smoke included; the swap-unmentioned variant adds about 3 to 5 |
| X4 | minimal: 300 pairs (one per world, 150 worlds per level), twin and mention-matched failure, three lines, two candidates and yes/no | 600 | 5,400 | 0.5 to 0.8 | **about 2.4 to 3.6** |
| X4 | full: 600 pairs (300 worlds per level), adding original failures and the completing stratum (300 items) | 2,100 | 18,900 | 1.1 to 2.1 | **about 5 to 9** |
| Format component | F2 for five checkpoints in X2, X3 and X4 (§2.4) | — | — | about 0.4 per checkpoint and environment | **about 6 to 7** |
| Option A | two 27–32B models across all four environments (§7) | — | — | 6 to 11 per model | **about 12 to 22** (80 GB-class GPU time; per-pass rate assumed) |

The cross-environment analysis, the random-effects summary and the scoring of predictions are CPU only.

**Engineering, review and freeze** (working days). The full measurement validation applies to every new benchmark,
whatever its size: a pinned environment, replay and determinism checks, determination proven from the text, a blind
second checker, a blind audit, tokenization checks, mutation testing, adversarial reviews repeated until a round finds
no must-fix issue, a scoring gate, a smoke and a results check.

| Work | X3 minimal | X3 full | X4 minimal | X4 full |
|---|---|---|---|---|
| Builder, examples, prompt, analysis adapter, tests | 3 | 4 | 4 | 5 |
| Validation (oracle replay, blind checker and audit, mutation tests, tokenization including OLMo's length) | 1 | 1.5 | 1.5 | 2 |
| Two review rounds with fixes and a confirming check | 2 to 3 | 2 to 3 | 2 to 3 | 2 to 3 |
| Freeze, smoke, smoke readout committed | 0.5 | 0.5 | 0.5 | 0.5 |
| **Total** | **6.5 to 7.5** | **8 to 9** | **8 to 9** | **9.5 to 10.5** |

Shared across stages: the $k$-environment outcome, random-effects summary and prediction scoring, about 1.5 days plus
one review round (1 day); writing the predictions into the freeze, half a day; the format component, about 2.5 to 3
days.

**Minimal programme** (X3 minimal, X4 minimal, the shared analysis): about 5 to 8.5 GPU-h and about 17.5 to 19.5
working days. **Full programme** (X3 full, X4 full, the format component, the shared analysis): about 20 to 30.5 GPU-h
and about 23 to 25.5 working days, plus option A if chosen.

**Stop rule.** As in X2: if a smoke's projection exceeds its stage's figure above by more than 25%, nothing more is
submitted for that stage.

## 11. What these stages cannot identify, even if all goes well

- **The environment as a cause.** The four item sets differ in more than the environment: the failure's cause (away
  from a receptacle; status after a write; nothing in front), the reply text (the engines' own in three, the
  project's in BabyAI), the history's source (a policy in three, scripted lookups in τ), the prompt's length (τ's is
  several times longer) and the task line's form (τ's is a user request naming the order). An agreement survives these
  differences; a disagreement cannot be attributed among them.
- **Environments in general.** Four item sets from three engine families cannot estimate a population of
  environments (section 2.2).
- **Other models, sizes, training stages, formats and readouts.** The claim set is 7–8B instruction models in one chat
  format on the yes/no readout; option A and the format component widen this only descriptively unless their models
  pass every gate.
- **Mechanism.** Agreement does not say why the goal moves predictions. τ's naming and request split, and τ-auth's
  relevance-like reading, are τ-only.
- **Pretraining exposure.** It varies with the environment (public ALFWorld and TextWorld transcripts; τ released in
  2024, after some models' data; little BabyAI text), so it is confounded with everything else that varies.
- **Natural against built successes.** Every twin is built by the project; whether naturally occurring successes
  behave the same is not tested.
- **A true null C2 from an undetected one.** "C2 not determined" is the likely reading of a true null (section 9).
- **Consequences for agents.** Nothing here measures what the shift does to an agent's choices.

## 12. Out of scope

- A systematic prompt-format comparison (separate study).
- Agent consequences (separate study).

## 13. Risks, in order

1. **The claim set may collapse to one or two models.** R2 gating removed Mistral-7B and Llama-3.2-3B on stored τ data
   (degenerate answers), OLMo-2-7B most likely cannot fit X3's prompts, and BabyAI may defeat some models' spatial
   reading. A cross-environment claim resting on Qwen3-8B alone is a single-model claim and is labelled so. Option A
   is the main mitigation.
2. **X3 is comparable only in structure.** Its task line is a request naming the order, its effect is relevance-like
   for Qwen, its histories are scripted lookups, its prompts are long, and its swapped object is always mentioned. An
   agreement that includes X3 is meaningful; a disagreement involving X3 has at least five candidate explanations.
3. **X4's text is the project's, and its determination is local.** Competent models may sit at the AUC ceiling,
   making C2 unreadable there, and the reply and view wording are written by the project. The pinned renderer and the
   ceiling rule limit, but do not remove, this.

## 14. Open items for the review

- whether the write-matched twin's error line (§4.6, last row) lets a model succeed without tracking state;
- whether X3 should anchor R2 on the reply's form (as proposed) or on the item's own error line (X2's rule);
- whether the predictions' bands and scoring rule (§2.3) are committal enough to fail;
- whether OLMo-2-7B should be dropped from X3 now rather than at the dry run;
- the licence of a published BabyAI text renderer, and whether to pin one or the project's own;
- the per-pass rate of X3's compact prompt and of the 27–32B models, which are extrapolated here.
