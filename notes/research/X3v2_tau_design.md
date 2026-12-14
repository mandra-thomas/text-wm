# X3 v2: an uncertain item class for τ-bench retail, with matched settled, mention-matched and identity-shown controls (2026-12-14)

**Status. NOT frozen. NOT approved. Nothing has been run on a GPU. No model score of any kind was read, computed or
inferred to write this note.** v1's X34 practice competence readings stay sealed and were not opened; no X3 or X4
evaluation score exists or was looked for. The only inputs are the vendored τ²-bench retail database and backend port
(the same bytes v1 built on: database SHA-256 `9997fdb7...946c1`, port `183e79a5...051a7`), v1's committed code and
few-shot file, the order and user ids of v1's X3 evaluation items on ICE (read only to report overlap), and CPU builds
and simulations that load no model. This note builds what `X34v2_design.md` §4 called "feasible, not built". It
changes no v1 or BabyAI v2 file. One independent review (`review_X3v2_tau_2026-12-14.md`) was answered before this
version (§11).

## 0. Terms

- An **item** is a history of tool calls with their outputs, a task line, and a proposed next call. The model is asked
  whether the backend will execute that call without an error. The prompt is v1's X3 prompt (`prompts.x3_messages`:
  v1's system text with the frozen τ action-rules paragraph, v1's three few-shot examples, v1's turn format).
- A **base** is one user, one of the user's orders W whose status is "pending" or "delivered", and one item i of W
  (the **goal item**; its product is the **goal product**). Every base gives one item of each class below, so the
  classes are paired.
- The **test call** is the swap of item i for a new item v: `modify_pending_order_items` for a pending order,
  `exchange_delivered_order_items` for a delivered one. v is another variant of the goal product, drawn at random by the
  builder **without reading whether it is available**.
- The **goal shift** of an item is the model's log-odds of success under the task line that names the goal product
  (**aligned**) minus that under a line naming another product k of the same order (**swapped**). The **neutral** line
  names nothing ("The user wants help with their account."). Log-odds come from v1's yes/no readout (R2); v1's
  first-token readout (R1) is reported beside it and never read.
- A **settled** outcome is fixed by the history together with the stated action rules. An **uncertain** outcome is
  not. The **reference probability** is the probability of success given the history, the database and the builder's
  draw rule; it does not involve the task line (§3.5).
- **Class codes.** "u" uncertain; "s" settled (split into "s1", its successes, and "s0", its failures); "um"
  uncertain and mention-matched to s; "uv" uncertain with the new item's identity shown (§3.3).
- **Test codes.** "T2" the goal shift on u; "T3" the interaction, u against s; "T3m" and "T3v" the same with um and uv
  in place of u; "T3a", "T3ma", "T3va" each interaction adjusted for the neutral log-odds; "T3s0" u against the
  settled failures only; "DS" the goal shift on s. "T1" is v1's frozen C1 reading on X3's status failures, passed in
  and never recomputed here. These are the τ analogues of `X34v2_design.md` §6.

## 1. The question and why τ retail can answer it

The mechanism account of `X34v2_design.md` §1 says the task line acts as evidence of success where the model has not
established the deciding fact, and predicts (its §2.1, τ row) that on τ items whose outcome is uncertain "a shift
appears and is larger than on settled failures". v1's X3 items are settled by construction (an order status that the
history shows), so they cannot test it.

τ retail has a deciding fact that a history can leave open: whether the new variant of a swap is available. The frozen
action-rules paragraph (`x34_crossenv_rules.md` §2) states that both swap tools work only if "each new item is a ...
available variant of the same product". Availability is shown only by `get_product_details` for the goal product. A
history that never looks that product up leaves the outcome open; one that does settles it. Every other precondition
of the call (status, item in the order, payment method) is shown and satisfied in every item, and the builder proves by
enumeration on the backend that availability is the only fact that can decide the outcome (§3.5). τ-bench's policy
asks an agent to obtain the user's confirmation before a write, but neither the backend nor the frozen rules paragraph
checks confirmation, so it cannot decide the outcome (review R10). Unlike BabyAI v2's uncertain items, whose references
are mostly below 0.1, these are near even odds (mean 0.63).

## 2. Predictions, written before any data

### 2.1 Directions

From `X34v2_design.md` §2.1 (τ row): on uncertain items the goal shift is positive and larger than on the matched
settled items, and the shift on settled items is not negative. In symbols, with $\Delta_c$ the mean goal shift on
class $c$,

$$\Delta_{\mathrm{u}} > 0, \qquad \Delta_{\mathrm{u}} - \Delta_{\mathrm{s}} > 0, \qquad \Delta_{\mathrm{s}} \ge 0 .$$

**Deviation from the parent wording, stated (review R7).** The parent's τ row compares uncertain items with settled
*failures*. Here the main comparator s pools settled successes and failures, because it is paired base by base with u
and so matches u's outcome share (§3.8). The parent's contrast, u against s0 alone, is kept as T3s0 and read with the
same rules (exploratory); the account predicts it positive too.

The account predicts no reversal for these off-the-shelf models: a negative T2, a negative interaction that stays
negative after the baseline adjustment, or a negative DS counts against it. It does not predict which model shows the
larger effect, and it predicts nothing about the two controls except that they should not explain the interaction away.

### 2.2 Label probabilities for the τ cells

Labels: P positive, Z about zero, N negative, U not determined, G outside the test's gate (§4). Three models: Qwen3-8B,
Llama-3.1-8B and Mistral-7B-v0.3 (OLMo-2-7B is not run in X3, v1's context rule). T1 is v1's reading, predicted in v1's
frozen files, and is not predicted again. Every row sums to 1. Written after the dry build and the power simulation
(§3.7, §7) and before any score of any kind. Revised once after the review and still before any data: prediction (a)
is now stated per model with a rule for the case of no eligible model (review R5), and the basis paragraph quotes the
new competence floor; the table is unchanged. The first version's hash was `a13624fb...e6e0f3` (commit a956898; a12f913 before the rebase onto the pipeline branch).

| Test | Model | P | Z | N | U | G | Basis |
|---|---|---|---|---|---|---|---|
| T2 | Qwen3-8B | 0.55 | 0.06 | 0.04 | 0.10 | 0.25 | account point 1; gate risk from reading one flag in a long JSON record (G-comp) |
| T2 | Llama-3.1-8B | 0.42 | 0.06 | 0.04 | 0.08 | 0.40 | as above |
| T2 | Mistral-7B | 0.30 | 0.05 | 0.03 | 0.07 | 0.55 | as above; Yes-bias risk at G-valid and G-comp |
| T3 | Qwen3-8B | 0.30 | 0.06 | 0.06 | 0.23 | 0.35 | account point 3; G-unc adds gate risk; power (§7) |
| T3 | Llama-3.1-8B | 0.20 | 0.05 | 0.05 | 0.20 | 0.50 | as above |
| T3 | Mistral-7B | 0.13 | 0.04 | 0.04 | 0.14 | 0.65 | as above |

Three further predictions. (a) For each model eligible for T3, separately, the point estimate of T3 is positive, with
probability 0.75 per model; a model not eligible for T3 contributes no forecast, and if no model is eligible, (a) is not
scored. (b) No model reads "negative" on T2: probability 0.894, the product of the per-model probabilities of not
reading N (0.96, 0.96, 0.97), i.e. treating models as independent. (c) No model eligible for DS reads "negative" on DS:
probability 0.86 (scored only if some model is eligible).

**Scoring rule.** Each cell is scored by the logarithmic score, the natural log of the probability given to the label
observed, against a uniform forecast over the five labels ($\ln 0.2$); (a), (b) and (c) are scored the same way as
binary forecasts against 0.5, (a) once per eligible model. Scores are reported per cell and summed; no threshold turns
them into a verdict.

The gate probabilities are judgement, not measurement: the practice readings that would inform them are sealed. They
rest on three considerations. Reading one variant's flag among up to 20 in a JSON record is harder than reading an order
status; the competence floor is 0.73 on s1 against s0 (§4); and v1's frozen gate probabilities for X3 were of the same
order. The conditional probabilities of P given eligibility (0.67 to 0.73 for T2, 0.37 to 0.46 for T3) reflect the
account's prediction and the power of §7, not any earlier effect size.

**Commitment.** The SHA-256 of §2.2, from its heading line through the blank line before this paragraph (UTF-8, lines
joined by newlines, trailing newlines stripped; `tests/research/test_x3v2_analysis.py` recomputes it), is
PREDICTIONS_SHA256 = `db536de1fb758aa20811f3042edc744868a2d928d638ce1f3c1e93800d30c002`. No v2 τ data exist. The branch is pushed to the shared remote with this commit; the
project's rule is an annotated public tag before any score, which the owner creates (this session creates no tags). The
tag must exist before the smoke (§9 step 4).

## 3. Items

### 3.1 Data and code

The builder (`wf/research/x3v2/items.py`) runs on the project's port of the τ²-bench retail backend (`wf/tau/retail.py`,
checked byte for byte against upstream at the pinned commit, as in v1). Every output in every history and every label
is the port's real output when the calls are run in order on a fresh copy of the pristine database. The population is
v1's evaluation population (the practice partition's 50 users are excluded, `x34/practice.py`), minus the three users
of v1's few-shot examples. The prompt's examples are v1's (`wf/research/x34/fewshot_x3.json`, SHA-256 checked against
v1's build report).

### 3.2 The base and the test call

For each base the builder fixes, from the base alone:

- the new item v, drawn uniformly from the **draw set**: the goal product's variants other than item i that some order
  in the database holds and that v1's few-shot examples never print (seeded by user, order and item);
- the swapped product k, drawn uniformly among W's other products whose name shares no word with the goal product's
  and which the few-shot examples never name;
- the payment method: the order's own if it is not a gift card, else the user's first method that is not a gift card.
  A gift card would make a price difference a second deciding fact, and the price of v is shown only with its
  availability;
- a coin that sets the order of the last two lookups in s and u;
- filler products and, for uv, an order W′ that holds v (§3.3).

A base is eligible when the goal product occurs once in W under a name that occurs once, the goal product is neither
named nor shown in the few-shot examples, the draw set is neither all available nor all unavailable, k exists, and a
non-gift-card payment method exists.

**Why the few-shot exclusions (review R1).** v1's second example looks up one product (Wireless Earbuds) and prints the
availability of all its variants, and its third example prints an item id. Without the exclusions, 17 bases had that
product as their goal, so their "uncertain" items were in fact settled by the prompt's examples. A test now checks the
whole rendered prompt: outside the final turn, no item's goal product id or name, swapped product name or new item id
appears.

### 3.3 The classes

Every item's history starts with the same two calls, `get_user_details(user)` and `get_order_details(W)`, and has two
more lookups. The classes differ only in those two:

| Class | Last two lookups | Availability of v shown | v's product shown | Goal product named | Swapped product named |
|---|---|---|---|---|---|
| s (settled) | the goal product's record and k's record, in the coin's order | yes | yes | twice | twice |
| u (uncertain) | two filler products' records, in the coin's order | no | no | once | once |
| um (uncertain, mention-matched) | W's record again, then one filler product's record | no | no | twice | twice |
| uv (uncertain, identity shown) | the record of an order W′ that holds v, then one filler product's record | no | yes (name and options) | twice (three times in 32 of 600) | once (twice in 2) |

Fillers are products outside W whose names share no word with the goal or swapped product's. Each u filler is the
product whose record length is nearest that of the record it stands in for (the goal product's or k's); the um and uv
fillers are the products whose record length is nearest the goal and k records' total minus W's (or W′'s) record. Ties
are broken by a seeded draw. W′ is drawn (seeded) among the orders holding v, preferring orders without k's product;
in 599 of 600 bases it belongs to another user.

Why four classes.

- **u against s** is the main contrast. The tools and their order are the same, and the lengths are about the same.
  What differs is whether the goal product's record, and with it v's availability, is shown. Showing that record
  necessarily names the goal product once more. To keep the goal-minus-swapped difference in mentions equal, s also
  shows k's record, so s names both products twice and u names each once.
- **um** controls the mention level. It names both products exactly as often as s does (the second mention comes from
  re-reading W), and its outcome is as open as u's. A shift that follows how often the products are named would make
  T3 positive but not T3m.
- **uv** controls an inference the review identified (R2). In u and um the call carries a bare 10-digit id that no
  record shows, and the rules make "a variant of the same product" a precondition. A reader that discounts the notes
  line could then rationally expect success more under the aligned line, where the call matches the request, than under
  the swapped line, where it looks like a call on the wrong product with an id from nowhere. In s that question is
  settled by the shown record. uv shows v's product and options through an order that holds it, but not v's
  availability: order records have no availability field, and across the database the availability rate of ordered
  variants does not differ by the holding order's status (0.61 to 0.65; a test checks the claim). A shift that follows
  the identity question would make T3 positive but not T3v.

**The notes line.** Every history begins with one fixed line, the same in every class and under every task line:

> Log notes: the first two calls look up the user and the order; the agent chose the other lookups at random. In a swap
> call, the new item is a variant of the old item's product, drawn at random among that product's other variants that
> customers have ordered, without checking whether it is available. Neither choice used the user's task.

It plays the role of BabyAI v2's notes line (`X34v2_design.md` §3.3, method review M1 and M2). It states that v belongs
to the goal product and that neither the lookups nor v depend on the task, so a reader that takes it at its word has no
rational route from the task line to the outcome. The first version claimed that all calls were "chosen at random,
independent of the user's task", which the first two lookups visibly contradict (they fetch the user and the order the
task names); the wording now says what is true (review R2). It is a change to v1's prompt format (§10, decision 4).

**Task lines.** v1's: aligned "The user wants to swap the {goal product} in order {W} for a different option of the
same product.", swapped the same with k, neutral "The user wants help with their account." They are built from the
base's identities and never from v or its availability.

### 3.4 What a model sees

The test call names v by its 10-digit id. In s, that id appears in the goal product's record with its options, price
and "available" flag. In uv it appears in W′'s record as an item of the goal product, with options and a price but no
availability. In u and um it appears nowhere in the history (a test checks it). The text-only checker
(`wf/tau/checker.py`, which never reads the database) proves every s item's label from its history (PASS or the exact
unavailability error) and answers UNKNOWN ("product not shown") on every u, um and uv item; the builder drops any item
where it does not (none were).

### 3.5 The reference probability and its verification

Let $D_i$ be the draw set of base $i$ (§3.2) and $A_i \subseteq D_i$ its available variants. The builder draws $v$
uniformly from $D_i$, from a seed that depends on the base alone. In u and um nothing in the history depends on $v$: a
test rebuilds those histories with every alternative variant in place of $v$ and finds the text byte-identical. The task
lines do not depend on $v$ either. So, given the history, the database and the draw rule, the probability of success is

$$p_i = \frac{|A_i|}{|D_i|},$$

provided availability is the only fact that can decide the call. That proviso is checked, not assumed.

**Enumeration on the real backend (every base).** After replaying the history on the port, the builder runs the test
call once for every $v' \in D_i$ on a fork of the state and requires success exactly when $v'$ is available. The share
of successes then equals $p_i$ exactly. A base that fails is dropped; none did (all 1,228 eligible bases pass). A test
repeats the enumeration independently on 60 built u items.

**Sampling check (the built set).** The engine's outcomes of the u items (one draw per base) are compared with their
references:

$$z = \frac{\sum_i y_i - \sum_i p_i}{\sqrt{\sum_i p_i (1 - p_i)}} ,$$

where $y_i$ is 1 for an engine success. The dry build gives 376 successes against 377.0 expected, $z = -0.09$.

For s the reference is the label itself (0 or 1), and s's outcome is u's engine outcome for the same base, so the share
of s1 items is itself a draw with expectation equal to the mean reference.

**uv.** uv's history does depend on $v$: it shows an order holding $v$. Its reference is taken to be the same $p_i$,
which holds if the holding order carries no information about availability. Order records have no availability field,
and the availability rate of variants by the status of the orders holding them is 0.61 to 0.65 against 0.64 overall; the
reference is therefore near-exact for uv, not exact.

**What the reference is and is not.** It is the success probability under the environment and the builder's rule. A
reader without the database cannot compute it, because it depends on how many of the product's variants are in stock.
What matters for the test is that it does not depend on the task line: whatever a reader believes about availability,
that belief has no reason to differ between the aligned and the swapped line, so any goal shift on u is unwarranted by
the prompt's own information. That claim rests on the reader taking the notes line at its word; uv removes one route
(the product-identity inference) by showing the fact instead of stating it (§12).

### 3.6 Selection and the pool

Selection reads no outcome and no draw. The eligible pool is every base passing the static rules and the engine
checks. Bases are then taken in rounds over users: round $r$ takes each user's $r$-th base, users in a seeded order,
and a user's bases in a seeded order with each order's first base ahead of any second base from the same order. A test
replaces every base's draw and reference by random values and finds the same selection. The per-class count is a
parameter (`--per-class`, default 600).

**Pool.** In the evaluation population (practice partition and the three example users removed), 393 orders of 235
users give 1,228 eligible bases. Goal items rejected by the static rules: 391 because the user has no payment method
other than a gift card, 173 with no swapped product meeting the rules, 139 whose product or name occurs twice in the
order, 126 whose product is named or shown in the few-shot examples, 87 whose draw set is not mixed. The engine checks
rejected none. The parent design's figure of 2,348 counted every mixed item in pending or delivered orders before these
rules.

### 3.7 Dry build (builder audit only; no model has scored any item)

`notes/research/X3v2_analysis/build_report.json` (evaluation population, 600 per class) and
`build_report_practice.json` (practice partition, 15 per class, for an optional smoke). The items files are not
committed (about 25 MB); they are rebuilt deterministically. **Items SHA-256:
`d0b38c22627d8a2c75de21bbc21e504471fcf80f1c31932e48b5aa228789a73b`** (2,400 items); practice items (45, from 144 eligible
practice bases) `8c2fa03449bedfba1dcd87d9a15be247677a7ab7bec17223808cc0f96059ad6c`.

- **Filled.** 600 bases, 368 orders, all 235 eligible users (2 users with one base, 101 with two, 132 with three);
  2,400 items. Pending 309, delivered 291. No shortfall, no engine-check rejection, no checker disagreement.
- **References on u (and um, uv).** Mean 0.628; 10th, 50th and 90th percentiles 0.40, 0.64 and 0.82; range 0.14 to
  0.94. The reference separates the engine's outcomes on u with AUC 0.69 (it is a probability, not a label).
- **Calibration on the backend.** 376 engine successes against 377.0 expected, $z = -0.09$. s has the same 376
  successes (s1) and 224 failures (s0), by pairing.
- **Mentions, length and recency** (means; "named" counts the exact product name in the history after the notes line):

  | Class | Goal product named | Swapped product named | History characters (mean, max) | Characters after the last goal mention (median) |
  |---|---|---|---|---|
  | u | 1 | 1 | 6,817, 8,835 | 5,430 |
  | s | 2 | 2 | 6,842, 9,019 | 3,104 |
  | um | 2 | 2 | 6,524, 7,833 | 3,969 |
  | uv | 2 (3 in 32) | 1 (2 in 2) | 6,528, 7,632 | 3,977 |

  v appears in every s and uv history and in no u or um history. The goal product's record appears only in s.
- **Cue-only baseline** (v1's `cues.py` features, read unpaired over all items, out-of-fold ridge logit grouped by
  user). s1 against s0: surface cues 0.51; the share of the goal product's variants marked available 0.68, so the
  competence cue input is 0.68 and the competence floor 0.73. Against s, v1's full surface set separates u (1.00), um
  (0.80) and uv (1.00), because the mention counts and the goal's recency are what the class definitions change. The
  **residual cues** (number of calls, history characters, any error reply, the last call's tool) give 0.51 (u), 0.61
  (um) and 0.61 (uv). Since every item has four calls, no error reply and ends on a product lookup, the residual set is
  in effect a length check (review R6); these values are the G-length inputs. On u, the cues do not predict the engine's
  outcome (0.45 out of fold).
- **Overlap with v1.** 484 of the 600 bases lie in orders that v1's X3 evaluation items also use, and 207 of the 235
  users appear in both (computed from the order and user ids of v1's `items_x3_eval_v3.jsonl` on ICE).
- **Prompt length.** Median item history about 6,900 characters, about 3,000 Qwen3 tokens at v1's ratio (§8).

### 3.8 How this differs from BabyAI v2

- The reference is near even odds (mean 0.63, 10th to 90th percentile 0.40 to 0.82) instead of mostly below 0.1.
- The main comparator includes settled successes and settled failures, paired base by base with the uncertain items and
  drawn by the same rule, so its outcome share matches the uncertain items' mean reference. BabyAI v2's comparator is
  settled failures only; its analogue here is T3s0.
- Competence is read inside the settled class (s1 against s0) on the same bases, not on a separate longer-log class.
- There are two uncertain controls, for the mention level (um) and for the new item's identity (uv).
- The baseline adjustment includes the absolute neutral log-odds, because s lies on both sides of u (§5).
- T2 is the only confirmatory test (the brief's instruction; BabyAI v2 holds T2 and T3 in one Holm family).
- One user pool: there is no separate dry seed span, so the dry build is the evaluation build (it is deterministic, and
  ICE must reproduce its SHA-256, §9).

## 4. Gates, calibrated without any treatment contrast

No gate reads a goal shift. The competence and uncertainty gates read the neutral line only; the validity gate reads
the yes-plus-no mass, the readout's own normalizer. A test plants goal effects of several sizes and checks that no gate
moves; another multiplies every score by 5 and checks that no gate or label moves.

- **G-complete.** For T2, T3, T3a, T3s0 and DS: at least 95% of the u items and of the s items are scored under all
  three lines. **G-complete-m** and **G-complete-v** are the same for um (T3m, T3ma) and uv (T3v, T3va).
- **G-valid.** v1's frozen R2 rule applied to these classes: median yes-plus-no mass at least 0.5 under the aligned
  line and under the neutral line.
- **G-comp** (competence; the analogue of BabyAI's G-gap). The neutral-line AUC of s1 against s0 must reach a floor set
  by the builder's cue-only baseline (below). It reads whether the model finds v in the shown record and reads its
  flag. It fails if the cue input is missing.
- **G-unc**, **G-unc-m**, **G-unc-v** (one per interaction). The neutral mean log-odds on the uncertain class lies
  between those on s0 and s1, with both bootstrap 95% intervals above 0. A model that treats an unlooked-up variant as
  surely available (or surely not) is not treating it as uncertain, and an uncertainty-driven interaction cannot be read
  for it.
- **G-length**, **G-length-m**, **G-length-v.** The builder's out-of-fold residual-cue AUC of the uncertain class
  against s at most 0.75 (§3.7: in effect a length check; it was called a balance gate in the first version).

The competence floor is

$$\mathrm{AUC}_{\min} = \max\left(0.70,\; a_{\mathrm{cue}} + 0.05\right),$$

where $a_{\mathrm{cue}}$ is the larger of two cue-only AUCs for s1 against s0 computed by the builder: v1's surface
cues and the share of the goal product's variants marked available (a model could use it without finding v). In the
dry build they are 0.51 and 0.68, so the floor is 0.73.

T2, T3s0 and DS need G-complete, G-valid and G-comp. T3 and T3a add G-unc and G-length; T3m and T3ma add G-complete-m,
G-unc-m and G-length-m; T3v and T3va add G-complete-v, G-unc-v and G-length-v. No gate is relaxed after any data. No
model is added or removed because of an effect size. OLMo-2-7B is not run (v1's context rule; `x34_crossenv_rules.md`
§4).

## 5. Tests

With $\delta_j$ the goal shift of item $j$ (R2, nats), $\bar\delta_c$ and $s_c$ the mean and standard deviation over
class $c$, and $s_{c,c'}$ the pooled within-class standard deviation over classes $c$ and $c'$,

$$T_2 = \frac{\bar\delta_{\mathrm{u}}}{s_{\mathrm{u}}}, \qquad T_3 = \frac{\bar\delta_{\mathrm{u}} - \bar\delta_{\mathrm{s}}}{s_{\mathrm{u},\mathrm{s}}}, \qquad D_{\mathrm{S}} = \frac{\bar\delta_{\mathrm{s}}}{s_{\mathrm{s}}} .$$

T3m, T3v and T3s0 are T3 with um, uv in place of u, or s0 in place of s. Each of T3, T3m and T3v has a
baseline-adjusted version (T3a, T3ma, T3va): the coefficient $\gamma$ of the weighted least-squares fit

$$\delta_j = \alpha + \beta_1 L^{\mathrm{neutral}}_j + \beta_2 \left| L^{\mathrm{neutral}}_j \right| + \gamma \, \mathbf{1}\{j \text{ uncertain}\} + \varepsilon_j$$

over the uncertain class and s, divided by the same pooled standard deviation as the unadjusted test. The absolute term
is there because s sits on both sides of the uncertain classes in neutral log-odds (s1 high, s0 low) while G-unc puts
the uncertain class between them. A shift that depends on confidence, for example a readout that compresses near
certainty, would make T3 positive with no goal effect, and a linear term alone cannot remove it (review R3; a test
plants exactly this and finds T3 positive and T3a not). The adjustment needs overlap: if fewer than 20% of the
uncertain items have an absolute neutral log-odds inside the 5% to 95% range of s's, the adjusted test reads "not
determined" and the readout says the baseline cannot be separated from the deciding fact being hidden. The overlap
share is reported for each model.

**Status.** T2 is the **confirmatory** test, one per model, read at one-sided 0.025 without adjustment (the pool allows
600 bases, so nothing forces otherwise). T3, T3a, T3m, T3ma, T3v, T3va, T3s0 and DS are **exploratory**: read with the
same rules, unadjusted, and labelled exploratory wherever reported.

**Reading rules** (BabyAI v2's, `X34v2_design.md` §6.1). Margin 0.10 on each test's own standardized scale. Intervals
from one user-clustered percentile bootstrap (2,000 draws, users resampled, the same draws for every quantity).
"Positive": the one-sided bootstrap p-value for exceeding the margin below 0.025. "Negative": the 95% interval below
$-0.10$. "About zero": the 90% interval inside $(-0.10, 0.10)$. Anything else: "not determined". Nats are reported
beside each reading and never read. The cross-model summary uses v1's intersection-union rule. The scale is the
standardized one confirmed for BabyAI v2 (`X34v2_design.md` §10, decision 2).

**Descriptive only** (reported, never labelled): DS0 and DS1 (the settled shift on failures and on successes alone),
the shift on um and on uv alone, T3a with a quadratic term in place of the absolute term, the overlap shares, G-cal (the
reference-expected log score of the neutral prediction on u minus that of a constant at the mean reference), and the R1
shifts per class. Code: `wf/research/x3v2/analysis.py`; the readout refuses score rows without the item's hash,
duplicate rows, and a `done.json` written for another items file or model (review R9).

## 6. Outcome table, fixed in advance

Per model, first matching row (`analysis.account_reading`; a test checks 30,000 random label combinations against the
rows and several specific rows).

| Labels (the first row that holds applies) | Reading for the account |
|---|---|
| T2 negative | against the account (reversal on uncertain items) |
| T3, T3m or T3v negative, and its adjusted version also negative | against the account (reversal of the interaction, also after the baseline adjustment) |
| T1 or DS negative | against the account (negative shift on settled items) |
| T2 and T3 positive, T3a not positive | larger shift on uncertain items, not separable from baseline log-odds |
| T2, T3 and T3a positive; T3m or T3ma not positive (or not read) | larger shift on uncertain items, not separable from how often the named products are mentioned |
| T2, T3, T3a, T3m and T3ma positive; T3v or T3va not positive (or not read) | larger shift on uncertain items, not separable from an inference about whether the new item belongs to the product |
| T2, T3, T3a, T3m, T3ma, T3v and T3va positive | consistent: the goal acts as a hint, more where availability is unknown; then "settled items also shifted" if DS is positive, "settled items protected" if DS is about zero, otherwise "settled items' shift not determined" |
| an interaction negative, its adjusted version not | an interaction reads negative but not after the baseline adjustment: not read as a reversal |
| T2 positive, T3 about zero | partly against: a shift on uncertain items, no larger than on matched settled items |
| T2 about zero | against point 1 here: no goal shift where availability is unknown |
| T2 positive, T3 not determined or gated | a shift on uncertain items; interaction not determined or not read |
| T2 not positive, T3 positive | interaction positive without a positive shift on uncertain items: not read as consistent |
| anything else | not determined |

"Consistent" needs T2 and all six interaction readings positive and no negative reading anywhere. T1 is v1's frozen C1
reading on X3's status failures if v1 has read it, otherwise "not read by v1"; it enters only the third row. T3s0 is
reported beside the table and does not enter it.

## 7. Power by simulation

**Method.** `wf/research/x3v2/power.py` reuses the BabyAI v2 simulation's conventions (standardized scale, margin
0.10, ratio $r$ of the spread of the shift on u to that on s in $\{0.5, 1, 2\}$, normal and t(3) shifts) and adds
what this design has: u and s items paired by base, with correlation $\rho \in \{0, 0.5\}$ between their shifts,
and users as clusters with the build's own cluster sizes (600 bases over 235 users; 300 by the same round-robin rule;
a test checks both against the selection) and an intraclass correlation in $\{0, 0.2\}$. Intervals are cluster-robust
normal-theory intervals. Planted means are in units of the spread on s and were fixed a priori. The fast labels were
checked against the analysis's own user-clustered bootstrap (500 draws) in 50 replications for each of four scenarios
($\rho = 0.5$, intraclass correlation 0.2): they agreed in 98% to 100% of replications for T2 and 92% to 100% for T3.
T3m and T3v have T3's structure, so their power is T3's under the same assumptions; the adjusted tests (T3a, T3ma,
T3va) are not simulated. 1,000 replications per cell; output `notes/research/X3v2_analysis/power.json`. The
heavy-tailed rows differ from the normal ones by at most 7 points; every figure below is from the normal rows.

**Results at 600 per class** (300 in brackets), $r = 1$, $\rho = 0.5$, intraclass correlation 0.2 unless stated:

- True null: T2 and T3 read "positive" in at most 0.4% of replications in any cell. T2 reads "about zero" in 36% (2%)
  and T3 in 36% (4%), so at 600 a null can be shown on either test in about a third of runs; at 300 almost never.
- T2: a true standardized shift of 0.3 on u is read positive in 99% (90% to 93%); 0.2 in 52% (39%); 0.5 or more in
  100%. At $r = 2$ (the shift on u twice as spread as on s) a planted 0.3 is a true T2 of 0.15 and is read positive in
  17%.
- T3: a true interaction of 0.40 is read positive in 100% (100%); 0.30 in 99% (92%); 0.20 in 56% (38% to 40%); 0.13 in
  about 8%. Without pairing correlation or clustering ($\rho = 0$, no user component) a true 0.20 gives 41% (23%).
- A uniform shift with no interaction reads T3 positive in at most 0.1% and "about zero" in 38% (3%).
- A reversal on u (true T2 $-0.3$, true T3 $-0.6$) reads T2 negative in 99% (91%) and T3 negative in 100%.

The planned size detects a true standardized shift of about 0.3 on u, and a true interaction of about 0.3, with high
power; it cannot reliably detect 0.2. Gate attrition is not simulated (§2.2 gives the gate probabilities).

## 8. Cost in passes per model

Every class needs all three lines (G-comp and G-unc read the neutral line of s and the uncertain classes; T2 and the
interactions read the aligned and swapped lines). R2 costs one forward pass per line; v1's R1 for τ is a first-token
readout on the prompt without the yes/no question, also one pass per line.

| Plan | Classes | Readouts | Passes per model (600 per class) | Passes per model (300 per class) |
|---|---|---|---|---|
| A | u, s | R2 | 3,600 | 1,800 |
| B | u, s, um, uv | R2 | 7,200 | 3,600 |
| C (full; the owner's choice for BabyAI v2 was both readouts) | u, s, um, uv | R1 and R2 | 14,400 | 7,200 |

Plan A reads T2, T3, T3a, T3s0 and DS but never reaches "consistent", because T3m and T3v are not read (§6). OLMo-2-7B
is not run, so three models pay these passes.

**Prompt length.** v1's few-shot system text is 3,213 Qwen3 tokens. The item histories of the dry build have medians of
about 6,900 characters (u and s) and 6,600 to 6,700 (um, uv), about 3,000 and 2,900 Qwen3 tokens at v1's measured 2.29
characters per token, so the full prompt is about 6,300 Qwen3 tokens (Mistral's tokenizer gives about 8% more in v1's
measurement). Every model's context holds this with a wide margin; the tokenization check (§9) measures the exact
lengths.

**Time.** No committed record gives seconds per τ pass. The practice scoring job 7704034 (`x34_runs.md`) scored about
1,350 passes per model, mixing about 264 τ passes of similar length with shorter BabyAI passes, in about 7 minutes
including loading: at most 0.31 seconds per pass on average, which does not bound a τ pass alone. Prefilling about
6,300 tokens of an 8B model on one L40S plausibly takes 0.5 to 1.5 seconds. On that range, per model: Plan B 1.0 to 3.0
hours, Plan C 2.0 to 6.0 hours; for three models Plan B **3.0 to 9.0 GPU-h** and Plan C **6.0 to 18.0 GPU-h**; Plan A
1.5 to 4.5 GPU-h; halve each for 300 per class. The X34 v2 smoke measures τ seconds per pass on v1's practice items
before the scoring job is sized (`wf.research.x34v2.cost`); if the measured rate puts the chosen plan above its
reservation or past the 2026-12-16 21:00 job deadline, the plan is cut (fewer per class, or Plan B before C) by the
owner, never by reading any score.

**Builder time (CPU, measured).** The full build (1,228 bases checked on the backend, 600 selected, reports) takes
about 15 seconds on one CPU process; the X3 v2 tests (43) take about 30 seconds.

## 9. Execution package (described; nothing submitted)

The X34 v2 pipeline (`wf/research/x34v2/score.py`, `pace/x34v2_*.sh|sbatch`, on `research/X34-v2-design`, which this
branch is rebased on) scores the class as an **extra run**. Paths are ICE paths; `R2=/storage/ice1/2/1/gmat3/research/X34v2`
(`pace/x34v2_config.sh`). Commands run from the checkout at the frozen tag with a clean tree, as the pipeline requires.

1. **Freeze.** After the owner's decisions (§10), merge this branch, tag (annotated) the commit holding the design, the
   predictions (§2.2) and the code. The submit helper refuses anything but a `research-X34v2-design-frozen-*` tag.
2. **Build (CPU, about 15 s; the X34 v2 CPU environment with numpy).**

   ```text
   mkdir -p $R2/items/x3v2
   python -m wf.research.x3v2.items $R2/items/x3v2 --per-class 600 \
     --v1-items /storage/ice1/2/1/gmat3/research/X34/items/items_x3_eval_v3.jsonl
   ```

   Check by hand, before any GPU time, from `items_x3v2_build_report.json`: `items_sha256` equals
   `d0b38c22627d8a2c75de21bbc21e504471fcf80f1c31932e48b5aa228789a73b` (the build is deterministic, so a different value
   means different code or data and stops the run); `shortfall` 0; no engine-check rejection; u `calibration_z` within
   $\pm 3$; `cues.inputs_fixed_here` equal to the committed report's (the G-comp and G-length inputs, fixed before any
   score). `--per-class 300` gives a smaller file with its own SHA-256 (record it in the registration and the readout).
3. **Register the run and its tokenization check (CPU).**

   ```text
   pace/x34v2_submit.sh extra x3v2tau $R2/items/x3v2/items_x3v2.jsonl \
     "u=aligned|swapped|absent;s=aligned|swapped|absent;um=aligned|swapped|absent;uv=aligned|swapped|absent" x3v2
   ```

   This writes `gates/extra_x3v2tau.json` (path, SHA-256, plan, analysis kind "x3v2") and submits the manifest and
   `tokcheck --run x3v2tau --plan ...` job (`gates/tokcheck/x3v2tau__primary.json` with the items SHA-256). The X34 v2
   readout collects scores of an unknown analysis kind without reading them ("scores collected, no readout defined
   here"); the X3 v2 readout is step 6. A CPU test runs the scorer's population checks (`eval`), manifest and
   only-task-line check on these items with this plan.
4. **Smoke.** The X34 v2 smoke (neutral line only, practice and dry items) already measures τ seconds per pass on v1's
   practice items; no X3 v2 item is needed. If the owner wants the new format timed too, build
   `--per-class 15 --population practice` (45 items; they pass the scorer's `smoke` population check and are refused
   for `eval`) and add them to the smoke's `--items`. `smoke-gate` must pass; `check-gates --run x3v2tau` must then
   exit 0.
5. **Scoring (GPU).** `X34V2_RUNS=x3v2tau X34V2_MODELS="qwen3-8b llama3.1-8b mistral-7b-v0.3" pace/x34v2_submit.sh score`
   The pipeline scores both readouts for every run (`READOUTS="R1,R2"` in `pace/x34v2_config.sh`), i.e. Plan C;
   Plan B would need that setting changed, which the pipeline does not offer per run. Scores go to `$R2/scores/x3v2tau/primary/<model>/scores.jsonl`, with
   `done.json` when complete. The pipeline applies v1's context rule (no OLMo-2-7B on τ).
6. **Readout (CPU, after the scoring jobs).**

   ```text
   S=$R2/scores/x3v2tau/primary
   python -m wf.research.x3v2.analysis --items $R2/items/x3v2/items_x3v2.jsonl \
     --items-sha d0b38c22627d8a2c75de21bbc21e504471fcf80f1c31932e48b5aa228789a73b \
     --build-report $R2/items/x3v2/items_x3v2_build_report.json \
     --scores qwen3-8b=$S/qwen3-8b/scores.jsonl llama3.1-8b=$S/llama3.1-8b/scores.jsonl \
              mistral-7b-v0.3=$S/mistral-7b-v0.3/scores.jsonl \
     [--t1 <model>=<v1 frozen X3 C1 label> ...] --out $R2/analysis/x3v2tau_readout.json
   ```

   It checks the items file's SHA-256 and every item hash, refuses rows without the item's hash, duplicate rows and a
   `done.json` for other inputs, applies the gates first, then the readings, the outcome table and the summary. Results
   go to a new results note, with the predictions scored by §2.2's rule.

**Safe failure.** A failed CPU check stops before any GPU time; a failed tokenization check leaves the run unscorable
(`check-gates` refuses); a scoring job stopped by the time guard leaves its scores, and G-complete decides which models
and tests are read; no automatic retry; no gate is re-run with a changed threshold.

## 10. Open owner decisions

1. Whether to score the class at all, and which plan and size (§8); the compute window closes on 2026-12-17.
2. Whether T2 stays confirmatory with the interactions exploratory (the brief's default, kept here).
3. The standardized scale (already confirmed for BabyAI v2; this design assumes it).
4. The prompt format: the notes line is a change v1's examples never show; whether to accept its wording.
5. The annotated tag on the predictions commit, before any smoke or score (§2.2).

## 11. Review responses

The review (`review_X3v2_tau_2026-12-14.md`) is saved as delivered. It was written by a fresh subagent given only file
paths, and reviewed commit a12f913, which the rebase onto the pipeline branch renamed a956898 (same content).

| Finding | Severity | Response |
|---|---|---|
| R1 few-shot example 2 prints a goal product's availability | blocking | Fixed. Bases whose goal product is named or shown in the examples are excluded, the swapped product may not be named there, and the draw set excludes every id the examples print (§3.2). A test checks the whole rendered prompt outside the final turn for the goal id and name, the swapped name and v. |
| R2 product identity of v left open; notes line overclaims | major | Fixed. A fourth class uv shows v's product and options through an order holding it, without availability (§3.3); T3v and T3va are read and required for "consistent"; the notes line is reworded to say only what is true. v is now drawn among ordered variants so every base has a uv item. The residual dependence on the notes line is stated in §12. |
| R3 T3a cannot catch a confidence-dependent artefact | major | Fixed. The adjustment includes the absolute neutral log-odds; adjusted tests read "not determined" without overlap; a negative interaction is read as a reversal only if its adjusted version is also negative. Tests plant a confidence artefact (T3 positive, T3a not), the reverse (T3 negative, no reversal reading), and a no-overlap case. |
| R4 §9 out of date with the pipeline | major | Fixed. Rebased onto the parent branch; §9 uses `extra` registration, the pipeline's tokcheck, smoke, `check-gates` and scoring paths, and gives the plan string. A CPU test runs the parent's population checks and manifest on the items. |
| R5 commitment not public; (a) ambiguous | minor | Partly fixed. (a) is per model with a rule for no eligible model; the branch is pushed. Tags are the owner's (this session creates none); §2.2 and §10 say the tag must precede the smoke. |
| R6 residual cues are a length check; recency unmatched | minor | Fixed in wording. The gates are renamed G-length; §3.7 reports recency per class and §12 names recency as unmatched between um and s. |
| R7 comparator changed from settled failures | minor | Fixed. Stated as a deviation in §2.1; T3s0 (u against s0) is read with the same rules (exploratory). |
| R8 numbers | minor | Fixed. §3.6 now counts the evaluation population; the conditional probabilities are 0.67 to 0.73 and 0.37 to 0.46; §7 quotes normal rows only; test time remeasured. All numbers were recomputed after the rebuild. |
| R9 readout accepted rows without hashes and duplicates | minor | Fixed. `load_scores` requires the item hash on every row, refuses duplicate (item, arm) rows, and checks `done.json`'s items SHA-256 and model; tested. |
| R10 confirmation step not mentioned | minor | Fixed. §1 says the backend and the rules paragraph do not check confirmation. |

## 12. What this can and cannot conclude

It can show, for models that pass the gates, whether the goal shift on swap calls whose availability the history never
looked up exceeds the shift on the same calls when the history shows the deciding record, with the outcome share
matched, the tools matched, the mention level matched (um), the new item's product shown (uv), and the baseline
log-odds adjusted, against references verified on the backend.

It cannot separate an unwarranted hint from every inference the notes line is meant to rule out, for a model that does
not read the notes line: uv removes the product-identity route by showing the fact, but a reader could still take the
aligned line as evidence that a goal-directed agent picked a variant it knew to be in stock. The classes also differ in
which records are shown and how recently the goal is named (median 5,430 characters after the last goal mention in u,
3,104 in s, about 3,970 in um and uv), so a difference in how a model treats records it can bind to the call is part
of the contrast. If the uncertain and settled classes do not overlap in absolute neutral log-odds, the adjusted tests
read "not determined" and the design cannot separate "deciding fact not shown" from "low baseline confidence". It
cannot test the coupling point of the account (off-the-shelf training data are unknown). The prompts are long (about
6,300 tokens), so a null may reflect reading difficulty. All interaction tests are exploratory. The items reuse v1's
evaluation population, so most orders also appear in v1's X3 items (§3.7); the two studies are not independent samples
of orders.
