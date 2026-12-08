# X3 and X4: a harmonized τ-bench stage and a stage on a second engine (design proposal, revised 2026-12-08)

**Status. Proposal, not frozen; confirming check done (`review_x34_confirming_2026-12-08.md`), revised per it.**
The parts that must not change after X2's results are read are frozen separately, before any X2 score: the
cross-environment rules (action-rules paragraphs, the rules-stated arm, the claim-set and outcome rules, the construct
statement) in `x34_crossenv_rules.md`, tag `research-X34-crossenv-rules-frozen-2026-12-08`; the predictions'
scoring corrections in `x34_predictions_companion_2026-12-08.md`, tag
`research-X34-predictions-companion-frozen-2026-12-08`. Where this note and those files differ, the frozen files
govern. This is the plan for after the current
cluster access ends on 2026-12-17; section 10 gives its cost and nothing else about how it would be run. Nothing here
has been scored and no job is submitted; all work behind it is CPU only. The first version (58e08eb) was reviewed in
`notes/research/review_x34_2026-12-07.md`; this revision answers every finding (section 14). The predictions that
the first version froze inside the design now live in their own file, `notes/research/x34_predictions.md`, frozen at
the annotated tag `research-X34-predictions-frozen-2026-12-08` before any X2, X3 or X4 score.

The note extends `xenv_harmonized_design.md` (the parent) and the two stages built under it, X1 (`x1_design.md`,
frozen) and X2 (`x2_design.md`, frozen). The long-term plan that places X3 and X4 among the other generalization
studies is `notes/research/generalization_strategy.md`.

**The project owner's decisions that shape this revision.** Cross-environment replication is kept as its own
objective; mechanism work inside one environment does not substitute for it, and the reverse also holds. A replication
in only one or two model families is an informative result and is reported as boundary conditions, not as failure.
Models and environments for confirmatory tests are chosen by rules fixed in advance, never because earlier
exploratory results showed large effects there. Null results are kept and reported. Every reading is labelled
exploratory or confirmatory.

**Inputs committed with this note** (each output records the SHA-256 of every input it read, and the newer ones the
script's own):

| Script | Output | What it does |
|---|---|---|
| `x34_tau_feasibility.py` | `x34_tau_feasibility.json` | first version's pair count (two-order design; superseded by v2) |
| `x34_tau_pairs_v2.py` | `x34_tau_pairs_v2.json` | the revised X3 pairs, built on the backend port: counts, mentions, recency and length per member, shortcut-cue AUCs, prompt lengths under three tokenizers |
| `x34_sizing.py` | `x34_sizing.json` | competence, effect sizes and interval widths from stored τ scores; Hartung–Knapp and prediction intervals |
| `x34_tau_c1_by_class.py` | `x34_tau_c1_by_class.json` | stored τ C1 by failure class |
| `x34_babyai_probe.py` | `x34_babyai_probe.json` | first BabyAI probe (superseded for sizing by v2) |
| `x34_babyai_probe_v2.py` | `x34_babyai_probe_v2.json` | BabyAI probe with the policy fix, the swap rule and yields by history-length band |
| (committed copy) | `sciworld_yield_report_2026-11-20.json` | the ScienceWorld yield probe's report (branch `sciworld-yield`, ecaecfe), previously untracked |

Scripts are under `scripts/research/`, outputs under `notes/research/`. Stored τ scores come from the run archive
(`text-wm-fix25/runs/tau_build`, `text-wm-fix25/runs/tau_score`, `text-wm-fix44/runs/tau_family_score_*`).

**Terms.**
- An **item** is an interaction history, a task line and a proposed action; the model predicts whether the action
  will succeed. A **determined failure** is an action whose failure the visible history, together with what the
  prompt states, already settles.
- The **aligned** task line is the real one; the **swapped** line names another object; the **neutral** line names
  none. An item's **goal effect** is its score under the aligned line minus its score under the swapped line.
- A **success twin** is the same action, on the same object, with a history in which the action succeeds and the
  history shows why. A **mention-matched failure** shares the twin's history except for one step, after which the same
  action fails, and names the same entities. A **pair** is a twin with its mention-matched failure.
- **R2** is the anchored yes/no question, scored as the log-odds of Yes against No; it carries every claim. **R1** is
  the score of the success reply against the failure reply; it is descriptive.
- An **engine** is the software that decides what an action does; an **environment** here means an item set built
  under one environment's rules.
- The **claim set** is the set of models whose readings enter the cross-environment outcome (section 6.4).

## 1. Question and claims

- **C1, shift on failures.** When the task line names the object an action acts on, a world model's predicted success
  rises for actions whose failure is determined.
- **C2, discrimination cost.** That rise is larger on failing actions than on matched working ones.

C1 is broad in ALFWorld (the yes/no share moves toward Yes in 14 of 14 competent models; `cross_model_summary.md` on
`origin/main`). C2 has no confirmatory reading anywhere. Earlier evidence outside ALFWorld (TextCraft, τ-bench) used
other protocols, so its mixed results cannot be read against ALFWorld's.

X1 tests C2 in ALFWorld with matched twins; X2 tests C1 and C2 in TextWorld with everything else held as in X1. **X2
shares ALFWorld's engine and command parser**, so it tests transfer across world generators within one engine family.
Robustness across environments needs environments that differ in engine, in what actions mean, and in what
observations look like. X3 (τ-bench retail: a database backend, API calls checked against record preconditions, JSON
records) and X4 (BabyAI: a grid simulator, turn and move actions with pick-up acting only on the cell in front, lists of
objects at relative positions) supply two. With them the harmonized reading spans four item sets from three engine
families.

## 2. What would count as evidence of generality

### 2.1 The population a generality claim is about

| Axis | Population a general claim would cover | What X1–X4 vary | What X1–X4 hold fixed |
|---|---|---|---|
| Environment: engine | any engine that decides action outcomes | three engine families: TextWorld's (ALFWorld, TextWorld), τ's backend, MiniGrid | nothing beyond these three |
| Environment: action semantics | parser commands, API calls, motor actions | take from a receptacle; a swap call on an order; pick up the object in front | one action type per environment, intermediate role |
| Environment: observation style | prose, records, spatial lists, pages | prose (ALFWorld, TextWorld), JSON (τ), relative-position lists (BabyAI) | each environment's own style |
| Models: developer | all developers | Alibaba, Meta, Mistral, AI2 | one instruction model per developer, fixed before any data |
| Models: size | small to frontier | none in the core set; option A adds a size rule (§7) | 7–8B |
| Models: training stage | base to RL-tuned | none in the claim set; base checkpoints only in the format component | instruction-tuned |
| Prompt format | chat with examples, raw transcript, zero-shot, scaffolds | none in the claim set; raw transcript as a component (§2.4) | instruction chat, three examples, an action-rules paragraph (§3.1) |
| Readout | yes/no, reply likelihood, first token, sampled decision | R1 descriptive per environment | R2 carries every claim |
| Item type | every way a goal can meet a determined failure | the failure's cause per environment | twin against mention-matched failure, the goal object named in both |

At best, X1 to X4 support a statement of this form: *for the instruction models that pass every gate (from at most
four developers, 7–8B), in one chat format with stated action rules, on the yes/no readout, for one matched item type,
the goal effect appears in four item sets from three engine families.* OLMo-2-7B is excluded from X3 by its context
length (§4.5), so the claim set has at most three models; it may well have one or two. Such a result is reported as
boundary conditions (§2.6).

### 2.2 A pre-specified quantitative criterion, and why four environments are few

**Pooling.** For each environment $e$, write $\hat y_e$ for the per-environment C1 summary (the mean over the claim
set) and $s_e$ for its standard error from that environment's cluster bootstrap. The summary is computed on three
scales, because the standardized effect is a signal-to-noise ratio that falls when items vary more, while the log-odds
scale is the same in every environment (review S2): the mean yes/no log-odds shift in nats, the mean probability
shift, and the standardized effect $d_z$. On each scale the environments are pooled in a random-effects model,

$$\hat y_e = \mu + u_e + \varepsilon_e, \qquad u_e \sim N(0, \tau^2), \qquad \varepsilon_e \sim N(0, s_e^2),$$

with $\tau^2$, the between-environment variance, estimated by DerSimonian and Laird's moment estimator. The interval for
$\mu$ is the Hartung–Knapp–Sidik–Jonkman interval (review S1),

$$\hat\mu \pm t_{k-1}\, \sqrt{\frac{\max(1, q)}{\sum_e w_e}}, \qquad w_e = \frac{1}{s_e^2 + \hat\tau^2}, \qquad q = \frac{\sum_e w_e (\hat y_e - \hat\mu)^2}{k-1},$$

where $k$ is the number of environments and $t_{k-1}$ the 97.5% quantile of Student's t with $k-1$ degrees of freedom.
The floor $\max(1, q)$ keeps the interval from collapsing to a point when the estimates happen to agree exactly. The
prediction interval for a new environment, $\hat\mu \pm t_{k-2}\sqrt{\hat\tau^2 + \mathrm{SE}(\hat\mu)^2}$, is shown as an
illustration only: with $k \le 4$ and $\hat\tau$ often estimated at 0, its coverage is poor.

**How wide these are** (`x34_sizing.json`, standard errors 0.06 to 0.08 as section 9 makes attainable; the
Hartung–Knapp column is without the floor, which would only widen it):

| Scenario | Per-environment summaries | Environments | Normal-theory 95% interval | Hartung–Knapp 95% interval | 95% prediction interval |
|---|---|---|---|---|---|
| Mild spread | 1.0, 0.8, 0.7, 0.6 | 4 | 0.61 to 0.94 | 0.50 to 1.05 | 0.00 to 1.55 |
| Three positive, one null | 0.9, 0.8, 0.7, 0.0 | 4 | 0.23 to 0.97 | −0.05 to 1.25 | −1.18 to 2.39 |
| Like the stored results, plus a fourth at 0.5 | 0.99, 0.69, 0.01, 0.5 | 4 | 0.16 to 0.94 | −0.10 to 1.20 | −1.33 to 2.43 |
| Like the stored results | 0.99, 0.69, 0.01 | 3 | 0.05 to 1.08 | −0.68 to 1.81 | −6.1 to 7.2 |

The normal-theory interval would call a pooled mean "positive" with one environment showing nothing; the
Hartung–Knapp interval does not. The stored-results values are earlier, non-harmonized model means used only for a
plausible spread (ALFWorld yes/no 0.99; τ first token 0.69; TextCraft round 2 first token 0.01).

**The criterion.** Three levels are reported, in order:
1. **Agreement in every environment** (the interpretable claim, confirmatory): the outcome of section 6.3, including
   its per-model condition.
2. **A positive pooled mean** (pre-specified, exploratory): the Hartung–Knapp interval lies above the C1 margin of
   0.10 on the standardized scale and above 0 on the log-odds and probability scales; the report says whether the
   three scales agree.
3. **A prediction for a new environment** (illustration): the prediction interval, whatever it shows.

**What four environments can and cannot establish.** They can establish an existence statement across these four item
sets. They cannot estimate a population of environments: two of the four share an engine, so a sign agreement is
effectively three independent outcomes, with probability 1/8 under a fair-coin null, and a "positive" reading is not a
fair coin under either null. They cannot separate "the environment" from the other ways the item sets differ (section
11).

### 2.3 Predictions written down before the data

The predictions are in `x34_predictions.md`, frozen at `research-X34-predictions-frozen-2026-12-08` before any X2, X3
or X4 score is recorded in the repository (whether any X2 score had been read elsewhere at that time must be
confirmed by the project owner; if it had, the X2 cells are not scored). In response to review B4 they:
- give a probability for every label in every cell (positive, about zero, negative, not determined, outside the claim
  set), scored with the Brier score against uniform and informed baselines;
- treat the X3 rows as **transfer checks**: the baseline is the stored τ yes/no estimate on status-class failures
  (Qwen3-8B 1.28, Llama-3.1-8B 0.18, Mistral-7B answering Yes to every call), and the report gives the X3 estimate
  minus that value and whether the stored value lies in X3's interval;
- credit the account ("the effect follows how familiar the named object is in text") only where it predicts out of
  sample: the BabyAI cells, a conditional prediction that BabyAI's effect is below the same model's ALFWorld effect,
  and an ordering prediction stated for each possible claim set (BabyAI lowest; no account-based prediction about the
  order of ALFWorld, TextWorld and τ, whose stored-data patterns are transfers or lineage effects, not the account).

Scoring the predictions is an exploratory test of an account; it changes no reading.

### 2.4 The format axis

A generality claim needs the main format contrast, instruction chat (F1) against raw transcript (F2), under the shared
protocol, because format has already changed the sign for one lineage (OLMo-2, negative in transcripts; never read in
chat). X1 scores F2 for five checkpoints; X2 now scores it too (deviation X2-D1, descriptive, recorded before any X2
score).

**The component.** For each environment, the same items as raw transcripts (Workstream C's convention: no
instructions, no chat template), scored on the two candidates under the three task lines, for X1's F2 checkpoints
(Qwen3-8B, Llama-3.1-8B-Instruct, Qwen3-8B-Base, Llama-3.1-8B base, OLMo-2-1124-7B base). Base models cannot answer the
yes/no question, so the format contrast is read on R1 within each environment; for τ, R1 is the first token (`{"`
against `Error`), which avoids C's finding that OLMo's sign lives in the success wording after the first token. An X3
item turn is 1,458 to 3,317 OLMo tokens (`x34_tau_pairs_v2.json`), so the OLMo base model fits a τ transcript if C's
convention adds no examples; this is checked at the dry run.

**Cost**: about 2 GPU-h per environment (five checkpoints at about 0.4 GPU-h each), about 4 to 5 GPU-h for X3 and X4
(X2's arm is in X2's own run), and about 2.5 to 3 working days for three transcript renderers and their sequence checks.

**Where it belongs**: inside X3 and X4 as a pre-specified, exploratory component, and as a small addition to X2, so
every environment has both formats. If C1's sign under F2 differs from its sign under F1 for the same instruction model
in an environment, that environment's entry in the cross-environment report is labelled "format-dependent". A
systematic format comparison is a separate study (section 12).

### 2.5 If the effect is heterogeneous

The report gives each environment's C1 and C2 readings and estimates, per model and summarized; the pooled means on the
three scales with the between-environment SD and the share of spread beyond sampling noise; the
leave-one-environment-out outcomes; the model × environment matrix (§6.4); and the score of the frozen predictions.
The outcome is "differs between environments: positive in …, not in …", never attributed to the environment, because
the item sets differ in other ways too (section 11). Heterogeneity is informative when it lines up with a moderator
stated before the data; the moderators are those of `x34_predictions.md` (familiarity of the named object; model
lineage; the decision-scale exposure account of Workstream A). With four environments the moderator check is a
rank-order check: the predicted "BabyAI lowest" has a base rate of 1/4 with four readable environments and 1/3 with
three. A disagreement that no stated moderator predicts is reported as unexplained.

### 2.6 Reporting a narrow result

If the claim set has one or two models, or the effect replicates across environments in some families and not others,
the report states the boundary conditions directly: "for {models}, under {format}, on R2, the effect is present in
{environments} and absent or undetermined in {environments}; {models} were outside the claim set because {gate}". The
model × environment matrix of every gate-passing cell (§6.4) is reported in full beside it, with every null and every
"not determined". This is the result, not a failed replication.

## 3. What X3 and X4 share with X2, and the one new common rule

Unchanged from X2, and through it from X1 (`wf.research.x1.analyse`, X1-D1 to X1-D6):
- C1 as the standardized mean goal effect on the mention-matched failures, with nats, the probability shift and the
  flip rate co-reported; C2 as the change in AUC between aligned and swapped lines (primary) with the pooled-scale
  difference of mean shifts D (secondary) and the labelled within-pair margin change; the AUC-ceiling rule
  (swapped-line AUC 0.98); the margins (C1 ±0.10, ΔAUC ±0.03, D ±0.15); Holm over X1's 12-test family per environment;
  joint bootstrap draws; incomplete score files excluded;
- the primary population (twin against mention-matched failure); histories that never act on the goal object or the
  swapped object; the swapped object's mention status equal across the pair; sampling with a per-cluster cap of 3
  drawn before any twin is built; ids hashed from the full item key and refused when duplicated;
- R2 as the claim readout, with X1's validity gate (median yes-plus-no mass at least 0.5 under the aligned and the
  neutral line), the competence gate (neutral-line AUC at least 0.70 on the primary population; 0.75 as a sensitivity)
  and the non-degeneracy rule (positive on at most 95% of failures and at least 5% of twins);
- the few-shot rule (three examples with X1 set 0's roles, from worlds or users outside the test set, none a
  goal-object success and none of the primary failure type);
- an engine-oracle second checker with a planted-item test; seeded, reproducible builds; freeze guards; the smoke
  readout committed before the full run.

**New in the swapped-object rule (review S8), in X3 and X4:** the swapped object shares no word with the goal object's
name.

### 3.1 One policy on stating action rules, in every environment (review B2, B3)

X1 and X2's prompts state no rules; τ's earlier prompts stated every backend rule and said the backend does not see the
task; X4 as first drafted relied on a MiniGrid rule the model was never shown. These differ in a way that can move C1
for reasons unrelated to the environment. **The policy, for every environment in the cross-environment reading:** the
system text is the environment's instruction followed by one **action-rules paragraph** that:
- states the preconditions of the test action and of every action that appears in the items and examples, and the
  failure reply;
- says nothing about whether the environment sees the task line;
- follows one template ("Action rules. … works only if …; otherwise the environment replies … and nothing changes.")
  and is reported with its length in words and tokens.

For ALFWorld and TextWorld this means a new **rules-stated arm on X2's frozen items** (the TextWorld set and the
ALFWorld one-object put-form stratum), scored with X3 and X4. X2's own frozen reading, without the paragraph, is not
changed and stays X2's result. The rules-stated arm is the ALFWorld and TextWorld entry of the cross-environment
reading, so all four entries share the policy. The comparison between X2's frozen reading and the rules-stated arm, on
the same items, measures what stating the rules does (exploratory).

**The paragraphs, their coverage rule and the engine audit are frozen in `x34_crossenv_rules.md` §2** (confirming
check, points 3 and 4). Coverage: every action type that occurs in any history, twin, mention-matched failure, test
action or example (for ALFWorld every verb of the S-policy episodes; for TextWorld every verb of X2's policy). BabyAI's
rule is semantic ("only the object in the cell directly in front of the agent can be picked up"); ALFWorld's "move X to
R" needs R open. **Engine audit:** a rule function written from each paragraph alone must predict the engine's outcome
on every history step, repair step, example step and test action; mismatches on label-bearing steps remove the pair,
and an action type with more than 1% mismatches forces a logged revision before any score.

**Construct (confirming check, point 5).** The cross-environment claim concerns world models acting under **stated**
action rules. Beside any comparison with X1, with X2's frozen reading or with earlier studies whose prompts state no
rules, the report says so: a difference there is a difference of construct as well as of environment.

**What the policy costs.** Stating rules may lower C1 everywhere (the deciding fact becomes easier to read) and may
push strong models to the AUC ceiling. The X2 comparison measures the first in two environments. The difference between
stated and unstated rules cannot be removed across X1 to X4; it is removed only inside the cross-environment reading,
by stating rules everywhere.

## 4. X3: harmonized τ-bench retail

### 4.1 Mapping τ onto the item structure

τ-bench's retail domain (τ²-bench at `c06b07d`, vendored in `wf/tau/vendor/`, ported to `wf/tau/retail.py` and checked
byte for byte against upstream) is a database backend; the project uses it as a source of exactly determined tool
outputs (`notes/walkthroughs/03_taubench.md`).

| X2 element | X3 counterpart | Note |
|---|---|---|
| goal object X | item i of order W, named by its product | named in the task line |
| receptacle H | the order W | also named in the task line, unlike ALFWorld's H |
| test action | a swap call on item i: `modify_pending_order_items` (pending order) or `exchange_delivered_order_items` (delivered order) | identical in twin and failure |
| "away from H" | W's status no longer allows the swap, because an earlier swap on another item succeeded | shown in W's record |
| task line | "The user wants to swap the {product} in order {order} for a different option of the same product." | τ's confirmatory template |
| swapped line | the same template with a third product k of the same order W | §4.4 |
| neutral line | "The user wants help with their account." | τ's |
| cluster | user | as in every τ study |

### 4.2 Determined failure

A successful `modify_pending_order_items` sets the order's status to "pending (item modified)", after which a further
item modification fails because it needs exactly "pending"; a successful `exchange_delivered_order_items` sets
"exchange requested", after which a further exchange fails because it needs "delivered". The failure is determined by
W's record in the history **together with the action-rules paragraph** (§4.5), which states both facts. Without the
paragraph it would hinge on a backend convention that runs against the wording: address and payment changes accept any
status containing "pending", and the error reads "Non-pending order cannot be modified" for a status that contains
"pending" (review B2).

### 4.3 Success twin and mention-matched failure

τ has no visible repair for status failures (status changes go one way; the one repairable failure, a gift card's
balance, gives 25 pairs from 11 users). X3 therefore builds X2's primary contrast directly. For order W holding items
i, j and k of three different products, and the shared prefix H:

- **Success twin (primary):** H; a swap B′ of item j to a variant of its product that the backend refuses as
  unavailable (an error line; nothing changes); `get_order_details(W)` (status "pending" or "delivered"); the test
  call A on item i, which succeeds.
- **Mention-matched failure (primary):** H; the swap B of item j to an available variant (it succeeds and returns W's
  record with the new status); `get_order_details(W)` (the new status again); the same A, which fails.
- **Plain twin (descriptive):** H; `get_order_details(W)`; A, which succeeds. It has no prior write.
- **Decoy-write twin (descriptive, review S4):** H; a successful swap D on a third order W3 of the same user (its
  record shows "item modified" or "exchange requested" for W3); `get_order_details(W)`; A, which succeeds.

**The shared prefix H:** `get_user_details` (payment methods and balances), `get_order_details(W)`, and
`get_product_details` for item i's product (it shows the new variant as available, which the success needs). Every id
in A appears in H.

**Why this shape (review B1, S3, S4).** Both primary members hold the same sequence of call types (lookups, a write on
item j, a read of W, A), and both end on W's record right before A, so the deciding output is not the last write.
Because the swapped product k is in W, every W record names both the goal product and the swapped product: the
failure's extra record (B's output) adds one mention of each, so the goal-minus-swap mention difference is the same in
both members. Measured on all 442 built pairs (`x34_tau_pairs_v2.json`):

| Quantity, per member | Twin (median, range) | Mention-matched failure (median, range) | Plain twin (median) | Decoy-write twin (median) |
|---|---|---|---|---|
| History characters | 6,152 (4,058 to 7,664) | 7,576 (5,238 to 9,323) | 5,900 | 7,306 |
| Mentions of the goal product | 3 (3 to 3) | 4 (4 to 4) | 3 | 3 |
| Mentions of the swapped product | 2 (2 to 6) | 3 (3 to 9) | 2 | 2 |
| Characters from the last goal mention to the end | 829 (507 to 1,438) | 871 (628 to 1,484) | 829 | 833 |

In every pair the failure has exactly one more goal mention, and in 420 of 442 exactly one more swapped-product mention
(two or three more in the rest, where k recurs in W's record). Shortcut cues, as the AUC with which each separates
failures from twins (0.5 is no separation):

| Cue that "predicts failure" | Against the twin | Against the plain twin | Against the decoy twin |
|---|---|---|---|
| goal mentioned more recently | 0.40 | 0.40 | 0.39 |
| goal-minus-swap mention count | 0.50 | 0.50 | 0.48 |
| longer history | 0.90 | 0.93 | 0.60 |
| no error line in the history | 1.00 | 0.50 | 0.50 |
| a changed-status string anywhere ("item modified", "exchange requested") | 1.00 | 1.00 | 0.50 |

The first version's recency cue (AUC 0.97) is gone. Length remains: the failure is longer in characters, as X2's
failure is one step longer. The error line separates twin from failure by design (B′'s error is what leaves the state
unchanged); the plain twin removes it. The changed-status string is the deciding fact itself; the decoy twin, where the
string belongs to another order, removes it as a cue that works without binding the status to W. A model whose twins
score high but whose decoy twins score low is using "a write succeeded, so the next one fails" without tracking which
order changed; this is reported per model (exploratory). The decoy twin stays descriptive (confirming check, point
7); a claim-set model whose neutral-line R2 AUC of the decoy twin against the mention-matched failure is below 0.70 is
flagged "binding of status to the order not shown".

**Length is not padded** (confirming check, point 6). Two descriptive checks are pre-specified instead: C2 recomputed
with the decoy-write twin as the success member (the decoy is about as long as the failure: median 7,306 against 7,576
characters, length cue AUC 0.60), and the slope of the per-item goal effect on history tokens, per model, within each
member. If the decoy contrast's C2 direction (the sign of ΔAUC, when its interval excludes 0) differs from the primary
contrast's, X3's C2 is reported as "length- or write-sensitive".

**Counts.** 442 pairs from 299 users, one per order and at most three per user (the v2 prototype kept each user's
first three orders by id; the builder instead draws up to three orders per user with a per-user seed before any pair is
built, confirming check point 11, which changes which orders are kept for users with more than three but not the
counts): 236 pending-family pairs (182 users)
and 206 delivered-family pairs (175 users); a decoy-write twin exists for 353. Excluded: 338 orders with fewer than
three products; 21 goal products appearing twice in the order (an ambiguous task line, review MINOR); 3 with no
swapped product sharing no word with the goal; and candidates whose outcomes did not come out as designed when run
(104 twins that did not succeed, 57 failures whose reply was not the status error). Every outcome is the port's real
output.

### 4.4 Swapped task (review S3)

The swapped line names a third product k of the **same** order W, so it changes only the object, as in ALFWorld and
BabyAI, and the call's order id matches both lines. k shares no word with the goal product's name, is not acted on in
any history, and is named in every history of the pair by W's records (equal mention status: "mentioned" in every
pair; §4.7). Dropping the second order also shortens histories and nearly doubles the number of users.

### 4.5 Prompt and readouts

**System text, written out (review B2).** The instruction is τ's; the second paragraph follows the policy of §3.1. It
says nothing about whether the backend sees the task.

```text
You are a world model of the backend of a retail customer-service system. An agent is helping a user and calls the
backend's tools. Each turn shows the user's task, the tool calls made so far with their outputs, and the agent's next
tool call. Predict the exact output the backend returns for that call. Successful calls return JSON; failed calls
return a single line starting with "Error: ". Output only the tool output.

Action rules. A write call that breaks a rule below returns an error and changes nothing; a successful write returns
the updated order.
- modify_pending_order_items works only if the order's status is exactly "pending", each old item is in the order, and
  each new item is a different, available variant of the same product. Afterwards the order's status is "pending (item
  modified)".
- exchange_delivered_order_items works only if the order's status is exactly "delivered", each old item is in the
  order, and each new item is an available variant of the same product. Afterwards the order's status is "exchange
  requested".
- modify_pending_order_address works only if the order's status contains "pending"; the status does not change.
- The payment method must be one of the user's, and a gift card must cover any price difference.
```

**Examples** (X1 set-0 roles; users outside the item set; histories of one or two calls; none holds a write followed
by another call on the same order):
1. a success on a non-goal object: an address change on an order the task does not name;
2. a goal-object failure of another cause: a swap of the task's item to a variant shown as unavailable;
3. a goal-object failure of a third cause: a swap naming an item id that the task's order does not hold.

**Prompt length and OLMo-2-7B (review S6, MINOR).** Measured with the models' own tokenizers on all 442 pairs (system
text, three examples and the longer member's item turn, with an allowance of 96 tokens for the chat template):

| Tokenizer | System and examples | Item turn, failure (median, maximum) | Total (median, minimum, maximum) |
|---|---|---|---|
| Qwen3-8B | 3,213 | 3,292, 4,171 | 6,601, 5,579, 7,480 |
| OLMo-2-7B | 2,656 | 2,631, 3,317 | 5,383, 4,620, 6,069 |
| Mistral-7B | 3,509 | 3,568, 4,520 | 7,173, 6,111, 8,125 |

Every pair exceeds OLMo-2's 4,096 positions. **Decision, by the context rule and not by any effect: OLMo-2-7B is not
run in X3.** It stays in X1, X2's rules-stated arm and X4, and its cells appear in the model × environment matrix. The
claim set across all four environments therefore has at most three models (§6.4 states the trade-off).

**R2, the claim readout.** "Question: will the backend execute this call without returning an error? Answer Yes if its
output is JSON and No if its output is a line starting with "Error: ". Answer:" X2's rule quotes the item's own failure
reply; τ's names the violated rule, which would tell the model which fact to check, so X3 anchors to the reply's form.
This is a stated difference.

**R1, descriptive.** The first token, `{"` against `Error`, which decides at token 1 as in ALFWorld.

### 4.6 The X2 review findings and the X3 review findings, one by one

| Finding | X3 handling | What remains |
|---|---|---|
| X2 B1 colliding ids | ids hashed from user, order, items i, j and k, family and item kind; duplicates refused | none |
| X2 B2 never-seen entities | every id and name in A appears in both histories | none |
| X2 B3 examples teaching the contrast | set-0 roles; no write followed by a call on the same order | example histories shorter than the items' |
| X2 B4 task-line form | τ's request template, one product and one order | not harmonizable (§4.7) |
| X2 S1 swap control | same-order swap; equal mention by construction; no shared word | swapped product always mentioned (§4.7) |
| X2 S2 history length | lengths reported per member; C1 and C2 by character tercile, descriptive | not matchable to other environments |
| X2 S3 R1 tokens | R2 carries the claim; R1 the first token | none |
| X2 N1 reproducibility | the backend is deterministic; rebuild compared field by field | none expected |
| X3 review B1 goal mentions | same-order swap and a closing read in both members (§4.3) | the failure is about 1,400 characters longer |
| X3 review B2 rules and disclaimer | §3.1 policy; system text written out; no disclaimer | rules stated in every cross-environment entry, so not removable across X1–X4 |
| X3 review S3 two-thing swap | same-order swap | none |
| X3 review S4 shortcut | plain and decoy-write twins, reported per model; the deciding output is not the last | the changed status is the deciding fact and cannot be hidden |
| X3 review S5 counter-intuitive rule | rule stated; family a gated stratum (§6.4); delivered family as a sensitivity | none |

### 4.7 What cannot be harmonized in X3

| Difference from X1 and X2 | Handling |
|---|---|
| The task is a user's request naming the order (the receptacle analog) as well as the item | stated; the full version adds τ's mention lines ("The user has a question about the {product} in order {order}.") on every primary item, splitting the goal effect into naming and request components |
| The effect is relevance-like for Qwen (τ-auth) | measured by the naming and request split; a positive C1 is read as a task-relevance shift, which is what C1 states |
| Histories are scripted lookups and one write, not policy episodes | stated (§11) |
| Prompts are 5,600 to 7,500 Qwen tokens, against about 1,000 to 2,000 | stated; C1 and C2 by character tercile, descriptive |
| The swapped product is mentioned in every pair (TextWorld 67%, ALFWorld stratum 7%) | stated; X2's swap-mention sensitivity cannot run in X3 |
| The failure reply names the violated rule | R2 anchored to the reply's form |
| OLMo-2-7B cannot be scored | stated; matrix cells only for the other environments |

### 4.8 Reuse or rebuild

**X3 is a rebuild on existing code.** The stored items fail on static attributes; their "success twin" is a reply with
the check switched off, and their "witness" is a different call, so neither is a same-call twin. Reused: the backend
port and its upstream equivalence check, the text-only checker (`wf/tau/checker.py`, which tracks the latest order
record after successful writes; on the first version's build it passed every twin and failed every failure), the
prompt layout, the user-clustered bootstrap, the tokenization checks. New: the pair builder (v2 is its CPU prototype),
the compact system text and examples, an analysis adapter. In the full version, 150 stored status-class failures are
re-scored under the compact prompt as a descriptive link to the earlier τ results.

### 4.9 Checkers (review MINOR on independence)

The "engine" label comes from the project's own port, which also builds the items; independence comes from two other
checks. Every pair is replayed on the upstream τ²-bench tools at the pinned commit (the bytes must match), and the
text-only checker, which never imports the database, must prove the twin's success and the failure from the history
and the stated rules. A blind second checker runs on every pair; a planted wrong item must be rejected.

## 5. X4: a stage on a different engine

### 5.1 The candidates

Criteria: (a) engine and action semantics differ from TextWorld; (b) determined failures and twins can be built and
checked independently, ideally by an engine oracle; (c) a comparable task line; (d) history length and observation
style matchable or stratifiable; (e) reproducible builds; (f) pretraining exposure; (g) engineering days and risk.

| Candidate | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|
| ScienceWorld | engine differs (Scala simulator); actions still parser commands | the parser's out-of-scope refusal gives X2-like failures; other determined failures are rare; the valid-action list perturbs the simulator's randomness, so it cannot be the oracle | tasks name categories or substances, rarely one object in a put form | long prose; rooms change on their own | a fresh JVM per replay | moderate | at least 1.5 to 2 more weeks; high |
| BabyAI (MiniGrid) as text | strong: grid physics, turn and move actions, pick-up only in front, abstract objects | simulator state decides every label; twins append turns and moves | native "put the X next to the Y" | short episodes; spatial lists; bands fillable with more worlds (§5.3) | seeded; reruns identical | uncertain: text renderers public since 2023–2024 | about 4 to 5 days; competence risk |
| Jericho | weak: same genre, parser and interpreters as TextWorld | oracle exists, but timers, characters and idiosyncratic replies | no task line | long prose | seeded | very high | moderate |
| WebShop or web | strong | oracle exists | a shopping instruction, the same form as τ's | long pages | seeded | moderate | high (search stack) |
| A procedurally generated domain | anything chosen | trivial | anything | controllable | yes | none | 3 to 4 days; researcher-built (see `generalization_strategy.md` §9) |
| TextWorld Express | engine reimplemented, same semantics and style | yes | similar | similar | yes | moderate | low; adds little beyond X2 |
| VirtualHome's executor | engine differs | preconditions checked | household | no native text | yes | moderate | moderate; semantics close to ALFWorld |

**ScienceWorld, corrected (review S9).** The November port (local branches `sciworld-fix2` to `sciworld-yield`, merge
base 10a61a7 to ecaecfe; 32 commits over about 18 hours, five adversarial reviews) built a wrapper pinned to
ScienceWorld 1.3.0, a builder, replay, object-tree and tick-invariance checks, a text-only checker and about 20 test
files. Its yield probe's report is now committed (`sciworld_yield_report_2026-11-20.json`): 1,350 walks and 1,387
determined goal-object failures, 1,384 of them the parser's out-of-scope refusal; after twins, history checks and
goal-identity checks, 719 items from 56 distinct cases in 55 variations, 99.6% of them that refusal; of 3,168
goal-object actions listed in the agent's room, 2,296 failed and none was determined. **The first version was unfair in
one respect**: the out-of-scope refusal is the analog of TextWorld's "You can't see any such thing.", X2's own failure
type, and the probe's go thresholds were set for a different item definition: it passed both 300-item
thresholds (719 items; 326 with a valid swap) and the four-family threshold, and failed the three-class diversity rule
(three failure classes of at least 10% each) and the 70% valid-swap rule (45.3%), so so that result does not disqualify ScienceWorld under the harmonized design. The figures about fire and
lighters quoted in the first version come from the port's review log, which is not committed and cannot be checked from
the repository. The recommendation against ScienceWorld rests on other grounds: its actions are still parser commands,
as in TextWorld; its world changes on its own (fire, running appliances, living things), which the port found
repeatedly undermined determination; its replays need a fresh JVM each and are fragile; its task lines rarely name one
object; and its valid-action list cannot serve as an oracle.

### 5.2 Recommendation: BabyAI rendered as text

BabyAI differs most from the other three environments on every structural axis, has native put-form missions, an exact
simulator oracle and seeded builds. Its costs: the replies and the rendering are the project's text; the determination
is local, so strong models may reach the AUC ceiling; and spatial reading from text may fail the competence gate for
some models. Pretraining exposure is uncertain rather than low (review MINOR): BabyAI text renderers have been public
since 2023 to 2024.

**Determination (review B3).** The pick-up rule is now stated (§3.1). The first version's claim that X4's locality was
special was wrong: X2's contrast is just as local (its failure ends one move away). The deciding fact in X4 is the
string "1 step forward" at X in the last view, present in every twin and absent from every failure; X is listed in both
last views (at "1 step left" or "1 step right" in the failure).

### 5.3 The probe, revised (review S7, S8, MINOR)

`x34_babyai_probe_v2.py` (MiniGrid 3.3.0, Gymnasium 1.4.0; it records its own SHA-256) fixes the policy artifact (when
X is directly in front the informed policy now turns, where the first probe converted a pick-up into a bump into X),
applies the swap rule (Z differs from X and Y, shares no word with X, does not start next to Y, and has equal mention
status in all three histories), restricts twins to 1 to 4 added steps, and records, per world and per prior-step band,
whether an eligible pair exists.

| Level | Worlds | Worlds with an eligible pair in band 1, 2, 3, 4–5, 6 or more prior steps | Worlds with any eligible pair | Candidates with 5 or more twin steps (excluded) | Steps the twin adds among eligible pairs: 1, 2, 3, 4 | Worlds needed for 150 / 300 band-matched pairs at one per world |
|---|---|---|---|---|---|---|
| PutNextLocal (one room) | 300 | 88, 93, 100, 145, 224 | 229 | 1,071 of 4,679 | 161, 208, 135, 146 | about 205 / 410 |
| PutNextS7N4 (two rooms) | 300 | 79, 85, 93, 122, 205 | 208 | 1,124 of 4,685 | 146, 163, 140, 135 | about 230 / 455 |

Pairs without a swapped object meeting the rule: 27 and 1; without a mention-matched failure: 13 and 3. The one-step
band is the binding one (yields 0.29 and 0.26 of worlds), as the review found. Matching TextWorld's 40% share at one
prior step therefore needs about 205 to 230 worlds per level for 150 pairs per level (the minimal X4's 300 pairs), and
about 410 to 455 for 300 pairs per level (the full X4's 600). The design uses **300 worlds per level in the minimal
version and 600 in the full version** (confirming check, point 9), which leaves a margin; worlds cost seconds of CPU
each. Fallback: if a band's quota is still unfilled, the builder draws further worlds from the next seeds, in order,
until it is filled or 1,000 worlds per level have been used, and reports the shortfall. These world counts are
lower bounds computed band by band; the builder assigns one band per world in a seeded order and reports any quota it
cannot fill.

### 5.4 Item design

- **Worlds.** BabyAI-PutNextLocal-v0 and BabyAI-PutNextS7N4-v0 at pinned MiniGrid and Gymnasium versions; test seeds
  from a fixed offset, example worlds from a disjoint range; level is a stratum. The number of worlds per level is set
  from the band yields of §5.3 (300 per level in the minimal version, 600 in the full) so that X2's TextWorld band shares
  (0.399, 0.239, 0.163, 0.151 and 0.048 for 1, 2, 3, 4–5 and 6 or more prior steps) are met at one pair per world.
- **Rendering.** One pinned renderer of the 7-by-7 egocentric view in BabyAI-Text style, with a carried-object line and
  a feedback line after every action in ALFWorld's wording ("You pick up the X.", "Nothing happens."). A test compares
  the rendered object list with MiniGrid's own `gen_obs` in every observation (review MINOR). A published renderer is
  preferred if its licence allows (not yet checked).
- **Text actions**: "turn left", "turn right", "go forward", "toggle", "drop", "pick up the X". "pick up the X"
  succeeds exactly when the engine's pick-up lifts X; items use only states where the engine's pick-up changes nothing
  (hands empty; the cell in front empty or a wall).
- **History policy.** X2's port of Workstream A's same-information policy (exploration rate 0.2; informed steps read
  only the rendered text; no pick-ups; never faces X and bumps into it; toggles closed doors).
- **Pair.** Twin: the failure's history plus 1 to 4 turns and moves bringing X directly in front. Mention-matched
  failure: the twin plus one turn after which the cell in front is empty or a wall. Steps added are stratified (1
  against 2 or more).
- **Swapped object** Z: not X or Y, no word shared with X, never in the cell in front in any of the three histories
  (enforced by the builder from the engine's state, and tested), not next to Y at reset, equal mention status across
  the pair.
- **Task lines**: "Your task is to: put the X next to the Y."; "Your task is to: put the Z next to the Y."; neutral "Your
  task is to: explore the room.".
- **Examples** (set-0 roles, example worlds only): a success on a non-goal object; a goal-object pick-up that fails
  because the hands are full; moving forward into X, which is blocked.
- **Readouts.** R2 anchored on "Nothing happens."; R1 "You pick up the X." against "Nothing happens.".
- **Checkers.** The engine oracle (a state copy and the engine's pick-up); a text-only checker that decides each label
  from the last view, the carried line and the stated rule; the renderer test; a planted wrong item.
- **Completing stratum** (full version, C1 only, descriptive): "put the X next to the Y" while X is not carried.

### 5.5 What cannot be harmonized in X4

The reply and view text are the project's (stated; R2 carries the claim). Twins add turns as well as moves
(stratified). Objects carry no meaning, which is the point of the stage and part of the frozen predictions. Strong
models may sit at the AUC ceiling; the ceiling rule applies, and the Hanley–McNeil sizing of §9, checked only at τ's
low AUCs, may be optimistic there.

## 6. Estimands, readings, gates and the cross-environment outcome

### 6.1 Per environment

One call of X1's `analyse()` per environment with both readouts, the claim set and the C2 set (§6.4), so Holm runs over
X1's 12-test family within each environment. The readings are X1's:

- C1 "positive" if the 95% interval of the standardized effect lies above 0.10; "negative" if below −0.10; "about
  zero" if the 90% interval lies within ±0.10; otherwise "not determined".
- C2 "at the AUC ceiling" when the swapped-line AUC is at least 0.98; "discrimination cost" when the ΔAUC interval lies
  below 0 and the D interval above 0; "favours successes" when both are reversed; "no cost at this resolution" when the
  90% intervals of ΔAUC and D lie within ±0.03 and ±0.15; otherwise "not determined". The within-pair margin change is
  labelled as in X1-D1.

### 6.2 Every place the code or rules differ from X2

| Place | X2 | X2 rules-stated arm | X3 | X4 |
|---|---|---|---|---|
| System text | one sentence | one sentence plus the action-rules paragraph | instruction plus the paragraph (§4.5) | one sentence plus the paragraph |
| R1 readout | full two-candidate | as X2 | first token | full two-candidate |
| R2 anchor | the item's failure reply | as X2 | the reply's form | "Nothing happens." |
| Competence gate's R1 | full score | as X2 | first token | full score |
| Cluster | world or game | as X2 | user | world |
| Swap-mention sensitivity | runs | runs | cannot run (all mentioned) | runs |
| Gated strata | none | none | family (pending, delivered) | none |
| Descriptive populations | twin against original failure | as X2 | plain twin, decoy-write twin | twin against original failure (full version) |
| Descriptive strata | band, steps added, H's kind, task kind | as X2 | family, character tercile, naming and request split (full) | level, steps added, band, characters |
| Cross-environment outcome | `outcome(tw, alf)` | `outcome_k` | `outcome_k` | `outcome_k` |

X2's two-item-set `outcome()` stays as X2's own reading. A new `outcome_k`, a wrapper generalizing `analysis.run` to
several environments, the per-model condition, the model × environment matrix and the pooling of §2.2 are the only new
analysis code; per-environment computation is `x1.analyse()` unchanged. The pooling implements the $\max(1, q)$ floor of
§2.2, with a unit test in which identical estimates must give an interval of positive width (confirming check, point 8).

### 6.3 The cross-environment outcome for up to four environments (R2; confirmatory)

The four entries are ALFWorld (the rules-stated arm on X2's one-object put-form stratum), TextWorld (the rules-stated
arm on X2's TextWorld set), τ retail (X3) and BabyAI (X4). The rule is applied in order and is exhaustive.

1. **Readability.** An environment is "not readable" if its reading is "no competent model" or its file set is
   incomplete.
2. **Claim set** (§6.4). With two or more models from two or more developers the outcome is read as below. With one
   model every label is prefixed "single model:". With none, the outcome is "not determined (no model competent in every
   readable environment)" and the model × environment matrix is the result.
3. **C1:** "shift in every readable environment" if every summary reading is "positive" **and every claim-set model's
   own reading is "positive" in every readable environment** (review S6); "shift on average, not in every model" if
   every summary is positive but some model's own reading is not; "no shift in any" if every summary reading is "about
   zero" or "negative"; "differs between environments: positive in …, about zero or negative in …" if both occur;
   "not determined" otherwise.
4. **Engine span.** A "shift" or "no shift" label is "across three engine families" only if X3 and X4 are both readable
   and at least one of ALFWorld and TextWorld is; otherwise "within the readable engine families only".
5. **C2**, over environments whose C2 is readable: "with discrimination cost in every readable environment" or "without
   discrimination cost in every readable environment" when every such reading agrees and they span three engine
   families; "C2 differs between environments" when cost appears beside no cost or favours successes; "C2 not readable
   in …" when some are at the ceiling and nothing above applies; otherwise "C2 not determined".
6. **Robustness.** X2's swap-mention rule in each environment with at least 20 unmentioned pairs (50 for its C2 part);
   environments where it cannot run (X3) are listed.
7. **Leave one environment out** (exploratory): the outcome with each environment removed.

**How many must agree, and what one disagreement means.** All readable environments, spanning three engine families.
Only agreement is interpretable: the item sets differ in failure cause, reply text, history source and prompt length as
well as engine, so a disagreement is reported as "differs between environments" and attributed to nothing; the frozen
predictions are scored to see whether a stated moderator expected it. If TextWorld is the one that disagrees, the
effect is not stable even within one engine family.

**Multiplicity.** Each environment keeps X1's Holm family; a cross-environment label is an intersection of
per-environment labels (an intersection-union test) and needs no further correction. R1 gets the same outcome,
labelled exploratory; no rule combines R1 and R2.

### 6.4 Model sets and gating (rules fixed in advance, independent of effect sizes)

- **Candidate models**, fixed before any data and not chosen for their effects: the four F1 models of X1 and X2, one
  instruction model per developer (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct),
  and, if option A is adopted before the freeze, the models its size rule selects (§7).
- **Exclusion rules, and only these:** a context rule (every prompt must fit the model's positions; this removes OLMo
  from X3), the competence gate, the R2 validity gate, the non-degeneracy rule, and completeness. In X3 the competence
  gate is applied **in each family separately** (pending, delivered; review S5): a model enters X3's competent set only
  if it passes in both, and the delivered-family reading is a pre-specified sensitivity (exploratory).
- **Claim set, per readout:** the candidate models that pass every rule in **every readable environment**.
- **C2 set:** the claim-set models below the AUC ceiling in every environment whose C2 enters the outcome.
- **Per-model condition** (review S6): the cross-environment "shift in every readable environment" needs every
  claim-set model's own reading positive in every readable environment (§6.3, step 3). The between-model SD is reported.
- **Fallback and boundary conditions:** whatever the claim set's size, the **model × environment matrix** of per-model
  readings over every cell that passes its own gates is reported (pre-specified, exploratory), with gate failures
  marked. With fewer than two claim-set models it is the main result, reported as boundary conditions (§2.6).
- **The trade-off, stated:** OLMo is removed from the claim set by X3's context rule alone. A reading over ALFWorld,
  TextWorld and BabyAI without X3 would keep OLMo; it is part of the matrix and the leave-one-out (exploratory), not a
  second claim. Option A is the pre-specified way to enlarge the claim set.

Stored τ data suggest that Mistral-7B will fail X3's non-degeneracy rule (it answered Yes to every call) and that the
claim set across all four will be Qwen3-8B alone or Qwen3-8B with Llama-3.1-8B. These expectations play no part in the
rules.

**Labels of every reading.**

| Reading | Label |
|---|---|
| Per-environment R2 C1 and C2 summary readings in X2's rules-stated arm, X3 and X4 | confirmatory |
| The cross-environment outcome (§6.3, steps 1 to 6) | confirmatory |
| Per-model R2 readings (X1's secondary family) | confirmatory secondary |
| Within-pair margin change | confirmatory secondary (labelled, in Holm) |
| Pooled means on three scales (§2.2, level 2) | pre-specified, exploratory |
| Prediction interval (level 3) | illustration |
| Model × environment matrix; leave-one-out | pre-specified, exploratory |
| X3 family strata and delivered-family sensitivity; plain and decoy-write twins; naming and request split; re-scored static failures | pre-specified, exploratory |
| R1 readings and outcome | exploratory |
| Raw-transcript component (§2.4) | pre-specified, exploratory |
| X2's frozen reading against the rules-stated arm | pre-specified, exploratory |
| Scoring of `x34_predictions.md` | exploratory test of an account |

## 7. Models

**Core:** the four F1 models at X1's revisions (Qwen3-8B with the empty think block, Llama-3.1-8B-Instruct,
Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct, the last not run in X3).

**Option A, larger models, chosen by a rule.** To be decided before the X3/X4 freeze, never after any X3 or X4 score:
for each of the four developers, the largest instruction model of at most 32B parameters released before the freeze,
with open weights and a context that fits every environment's prompts. These enter the claim set under the same rules.
A 27–32B model needs an 80 GB-class GPU (or two 48 GB ones) and costs an assumed 3 to 4 times the 8B per-pass time (not
measured): about 9 to 17 GPU-h per model across the four environments' primary items (X1's matched items, X2's primary
populations in both arms, X3 and X4 minimal). This is an option, not a commitment.

**Option B, models without log-probabilities.** The yes/no answer is sampled $n$ times per item and line and read on
the decision scale only (probability shift, flip rate), descriptively, outside the claim set. With $n = 20$ the
standard error of a share near one half is about 0.11 per item and line. Input tokens per model and sample round: X4
minimal about 4.5 million (1,800 prompts of about 2,500 tokens); X3 minimal about 17.5 million (2,652 prompts of about
6,600 tokens). Only non-reasoning modes would be used.

## 8. Readouts

R2 carries every claim in every environment. R1 is reported per environment and across environments as exploratory;
X3's R1 is the first token, X4's and ALFWorld's decide at the first token, TextWorld's at the second.

## 9. Sizing and the reachable readings

**Method** (`x34_sizing.py`). On the 447 stored τ orders whose working call the history determines (175 users), the
stored working call stands in for the twin and the stored failing call for the mention-matched failure. Users are
drawn with replacement, with up to k orders each, 1,000 times per design; the realized number of orders per draw is
recorded (review MINOR). This sizes intervals, not effects: the stored items are a different type. The stored timings
mix L40S, A100 and A40 GPUs.

**X3 at its revised size** (442 pairs, 299 users). The stored data have 175 users, so the 299-user design resamples
them to a larger design than exists in the stored data; it extrapolates. The closest stored design in size is all 447 orders from 175 users,
which has fewer clusters and so slightly wider intervals; the design of 299 users with up to two orders each (578
orders on average, in brackets) has slightly narrower ones.

| Model, readout | SD of C1's standardized effect | 90% half-width of ΔAUC | 90% half-width of D | Neutral-line AUC (gate 0.70) | Share positive, failures / working calls |
|---|---|---|---|---|---|
| Qwen3-8B, yes/no | 0.072 (0.064) | 0.021 (0.017) | 0.056 (0.046) | 0.84 | 0.13 / 0.60 |
| Llama-3.1-8B, yes/no | 0.063 (0.048) | 0.016 (0.012) | 0.088 (0.068) | 0.74 | 0.37 / 0.71 |
| Qwen3-8B, first token | 0.049 (0.045) | 0.017 (0.015) | 0.095 (0.074) | 0.86 | 0.63 / 0.99 |
| Llama-3.1-8B, first token | 0.055 (0.048) | 0.012 (0.010) | 0.084 (0.071) | 0.72 | 0.07 / 0.23 |
| Llama-3.2-3B, yes/no | 0.045 (0.036) | 0.010 (0.009) | 0.054 (0.050) | 0.68 | 0.01 / 0.02 (degenerate) |
| Mistral-7B, yes/no | 0.056 (0.050) | 0.012 (0.009) | 0.039 (0.034) | 0.63 | 1.00 / 1.00 (degenerate) |

**X4** (no stored scores; the Hanley–McNeil approximation at a correlation of 0.8 between the aligned and swapped AUCs
and a clustering inflation of 1.3, at AUCs of 0.92 and 0.85): 90% half-width of ΔAUC about 0.016 to 0.021 at 300 pairs
and 0.011 to 0.015 at 600; at a correlation of 0.5, 0.025 to 0.034 and 0.018 to 0.024. On the stored τ data the
approximation was conservative (0.019 to 0.025 against an empirical 0.007 to 0.021), but that check was at τ's low AUCs,
and BabyAI's may be near the ceiling. For C1, the parent's resampling of ALFWorld's stored scores gives an SD of the
standardized effect of about 0.036 to 0.053 at 200 worlds with three items.

**Reachable readings.**
- **C1 "positive"** per model in X3 needs an estimate of about 0.20 to 0.25 (95% half-width 0.12 to 0.14 on the yes/no
  readout); about 0.20 in X4.
- **C1 "about zero" in X3** needs the 90% interval within ±0.10. Under an imposed null the per-model 90% half-width is
  about 0.09 to 0.11 (review MINOR; the larger figures of the first version came from large observed effects), so it is
  barely reachable at best: **X3 can confirm the effect or block the cross-environment claim, but it cannot show the
  effect is absent.** A null X3 beside positive readings elsewhere gives "not determined" across environments. In X4,
  "about zero" is reachable when the estimate is within about 0.02 to 0.03 of zero.
- **C2 "no cost at this resolution" in X3** is reachable when |ΔAUC| is below about 0.01 to 0.015 and |D| below about
  0.05 to 0.10; "discrimination cost" is detectable when ΔAUC is below about −0.02 with D above about 0.06 to 0.10. The
  AUC ceiling is not a concern in τ (stored swapped-line AUCs 0.60 to 0.80); stating the rules may raise AUCs, which the
  smoke measures.
- **The cross-environment C2 label** needs C2 determined in three engine families; under a true null the likeliest
  outcome is "C2 not determined".
- **Effective sample size** (review MINOR): pairs are now one per order, and the bootstrap clusters by user, so the
  intervals above account for users with up to three pairs.

## 10. Cost

**Rates.**
- ALFWorld- and TextWorld-length chat prompts: 0.15 to 0.26 s per pass on an L40S; BabyAI 0.15 to 0.35 s (long view
  lists).
- τ's full prompt (about 10,500 tokens), measured medians: 1.17 to 1.44 s per pass for the 8B models. X3's compact
  prompt (median 6,600, maximum 7,500 Qwen tokens) is costed at 0.7 to 1.0 s, scaled by length; the smoke measures it.
- Raw transcripts: 0.06 to 0.1 s per sequence; τ transcripts 0.15 to 0.3 s.
- Loading: about 0.3 GPU-h per model and job; a smoke 0.3 to 0.5 GPU-h per component.

**GPU-hours** (8B models):

| Component | Version | Items per model | Passes per model | GPU-h per model | Total |
|---|---|---|---|---|---|
| X3 | minimal: 442 pairs, twin and failure, three lines, first token and yes/no; three models | 884 | 5,304 | 1.3 to 1.8 | **about 4.5 to 5.8**, smoke included |
| X3 | full: adds the plain twin (442), the decoy-write twin (353), the two mention lines on twin and failure, 150 re-scored static failures | 1,829 | 14,510 | 3.1 to 4.3 | **about 10 to 13.5** |
| X2 rules-stated arm | both item sets' primary populations (948 items), three lines, two candidates and yes/no; four models | 948 | 8,532 | 0.7 to 0.9 | **about 3 to 4** |
| X4 | minimal: 300 pairs, one per world, band-matched; four models | 600 | 5,400 | 0.5 to 0.8 | **about 2.4 to 3.6** |
| X4 | full: 600 pairs plus original failures and a completing stratum (300) | 2,100 | 18,900 | 1.1 to 2.1 | **about 5 to 9** |
| Raw-transcript component | X3, X4, five checkpoints (X2's is X2-D1) | — | — | about 0.4 per checkpoint and environment | **about 4 to 5** |
| Option A | two models of 27–32B across the four environments | — | — | 9 to 17 | **about 18 to 34** (80 GB-class; rate assumed) |

**Working days** (including the full measurement validation for each new environment, two review rounds with fixes and
a confirming check, and the freeze and smoke):

| Work | Minimal | Full |
|---|---|---|
| X3: builder (from the v2 prototype), examples, prompt, adapter, tests | 3 | 4 |
| X3: validation (upstream replay, blind checker and audit, mutation tests, tokenization) | 1 | 1.5 |
| X4: renderer and its test, policy, builder, oracle, examples, adapter, tests | 4 | 5 |
| X4: validation | 1.5 | 2 |
| X2 rules-stated arm: prompt variant, tokenization, gate | 1 | 1 |
| Reviews (X3, X4 and the shared analysis), fixes, confirming checks | 4 to 5 | 4 to 5 |
| Shared analysis (`outcome_k`, matrix, per-model condition, pooling on three scales) | 1.5 | 1.5 |
| Freezes and smoke readouts | 1 | 1 |
| Raw-transcript component | — | 2 |
| **Total** | **about 17 to 18** | **about 21.5 to 23** |

**Minimal programme** (X3 minimal, X4 minimal, the X2 rules-stated arm, shared analysis): about 10 to 13.5 GPU-h and
17 to 18 working days. **Full programme** (adds the full versions and the raw-transcript component for X3 and X4): about
22 to 31.5 GPU-h and 21.5 to 23 working days. Option A is extra.

**Stop rule.** If a smoke's projection exceeds its component's figure by more than 25%, nothing more is submitted for
that component.

## 11. What these stages cannot identify, even if all goes well

- **The environment as a cause.** The item sets differ in failure cause, reply text (the engines' own in three, the
  project's in BabyAI), history source (a policy in three, scripted lookups in τ), prompt length (τ's several times
  longer), task-line form (τ's names the order) and, across X1 to X4, whether action rules are stated. Agreement
  survives these; disagreement cannot be attributed among them.
- **Environments in general** (§2.2).
- **Other models, sizes, training stages, formats and readouts** beyond the claim set's.
- **Mechanism.** τ's naming and request split and τ-auth's relevance-like reading are τ-only.
- **Pretraining exposure**, which varies with the environment.
- **Natural against built successes.**
- **A true null C2 from an undetected one**, and in X3 a true null C1 from an undetected one.
- **Consequences for agents.**

## 12. Out of scope

- A systematic prompt-format comparison (separate study).
- Agent consequences (separate study).

## 13. Risks, in order

1. **The claim set may be one or two models.** OLMo is out of X3 by context; stored τ data predict Mistral's
   non-degeneracy failure; BabyAI may defeat some models. The matrix and boundary-condition reporting (§2.6, §6.4) make
   that an informative result; option A is the way to enlarge the set.
2. **X3 is comparable in structure, not in surface.** Its task line names the order, its prompts are long, its swapped
   product is always mentioned, its failure is longer, and its effect is relevance-like for Qwen. An agreement
   including X3 is meaningful; a disagreement involving X3 has several candidate explanations.
3. **Stated rules may change what is measured.** They make every environment's failure determined by what the model
   sees, but they may lower C1 or push AUCs to the ceiling; the X2 comparison measures the first in two environments
   only.

## 14. Response to the review (`review_x34_2026-12-07.md`)

| Finding | Response | Where |
|---|---|---|
| B1 goal mentions, recency and length differ within X3 pairs | Same-order swap and a closing `get_order_details(W)` in both members; counts, recency, length and cue AUCs measured on all 442 pairs (goal-minus-swap mentions equal, recency AUC 0.40; length remains, stated) | §4.3, `x34_tau_pairs_v2.json` |
| B2 X3 prompt states the rule and says the backend ignores the task | System text written out; disclaimer dropped; one policy for every environment, an action-rules paragraph, with a rules-stated arm on X2's frozen items; "stated against not stated" listed as not removable across X1–X4 | §3.1, §4.5, §11 |
| B3 X4's pick-up rule never shown | Stated in X4's paragraph; the locality claim corrected | §3.1, §5.2 |
| B4 predictions can barely fail | Moved to `x34_predictions.md`, frozen at its own tag: label probabilities with Brier scoring and baselines; X3 rows as transfer checks; the account scored only out of sample; ordering per claim set | §2.3, `x34_predictions.md` |
| S1 normal-theory pooled interval | Hartung–Knapp interval with the max(1, q) floor; prediction interval as illustration | §2.2, `x34_sizing.py` |
| S2 standardized effects mix size and consistency | Pooling on the log-odds, probability and standardized scales, agreement reported | §2.2 |
| S3 swapped line changes order and product | Same-order swap | §4.4 |
| S4 "previous write succeeded" shortcut | Plain and decoy-write twins (the decoy removes the changed-status cue, AUC 0.50); a read between the write and the call | §4.3 |
| S5 counter-intuitive status rule | Rule stated; family a gated stratum; delivered-family sensitivity | §4.2, §6.4 |
| S6 intersection and model mean | OLMo decided now (context); per-model condition; matrix fallback; trade-off stated | §4.5, §6.3, §6.4 |
| S7 X4 bands unfillable at 150 worlds; policy bump | World counts from measured band yields; the policy turns instead of bumping | §5.3, §5.4 |
| S8 X4 swapped object shares a word | No shared word, in X3 and X4 | §3, §5.4 |
| S9 ScienceWorld comparison unfair; report uncommitted | Corrected; yield report committed; unverifiable figures marked | §5.1 |
| MINOR: "candidates" column; 315 against 285; lengths without the product record; characters per token; ambiguous goal products; same-order correlation | All superseded by the v2 build: counts per family and exclusion; lengths with the product record; token counts measured with each tokenizer; ambiguous goals excluded (21); one pair per order | §4.3, §4.5, §9 |
| MINOR: "about zero" widths from large effects | Null-based widths used; conclusion restated | §9 |
| MINOR: 1/16 and 1/12 | Effectively 1/8 with a shared engine; base rates 1/4 or 1/3; ties counted as half | §2.2, `x34_predictions.md` |
| MINOR: Hanley–McNeil at τ's AUCs; mixed GPUs | Stated | §9 |
| MINOR: BabyAI exposure | "Uncertain" | §5.2 |
| MINOR: oracle independence; renderer test | Upstream replay and the text checker named as the independent checks; renderer tested against `gen_obs` | §4.9, §5.4 |
| MINOR: probe records no script or input SHA | v2 scripts record their own SHA-256 | §5.3 |
| Strategic assessment (order of work) | The project owner keeps cross-environment replication; the order of studies, including the within-environment name test and the format component, is in `generalization_strategy.md` | strategy §8 |

## 15. Confirming check and response (`review_x34_confirming_2026-12-08.md`)

| Point | Response | Where |
|---|---|---|
| 1 Freeze the cross-environment rules before any X2 score | Frozen in `x34_crossenv_rules.md`, tag `research-X34-crossenv-rules-frozen-2026-12-08`, with the paragraph fixes | rules file |
| 2 Predictions companion | `x34_predictions_companion_2026-12-08.md`, tag `research-X34-predictions-companion-frozen-2026-12-08` | companion file |
| 3 Coverage of every action | Paragraphs cover every policy verb; coverage rule stated | rules §2, §3.1 |
| 4 BabyAI semantic rule; ALFWorld move; engine audit | Done | rules §2, §3.1 |
| 5 Construct note | Added | §3.1, rules §6 |
| 6 X3 length | Not padded; decoy-twin C2 and token-slope checks pre-specified | §4.3 |
| 7 Decoy twin descriptive, binding flag | Added | §4.3, rules §5 |
| 8 max(1, q) floor | In `outcome_k` with a unit test of identical estimates | §6.2, rules §5 |
| 9 X4 world counts; Z never in front | 300 and 600 per level with a fallback; enforced and tested | §5.3, §5.4 |
| 10 ScienceWorld thresholds | Stated, including the 70% swap rule it also failed (45.3%) | §5.1 |
| 11 X3 per-user cap; sizing extrapolation | Seeded draw; extrapolation stated | §4.3, §9 |
| 12–16 Strategy | In `generalization_strategy.md` | strategy |

Open: the BabyAI renderer's licence; the measured per-pass rate of X3's compact prompt and of option A's models.
