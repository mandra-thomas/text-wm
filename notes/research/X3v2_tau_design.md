# X3 v2: an uncertain item class for τ-bench retail, with matched settled and mention-matched controls (2026-12-14)

**Status. NOT frozen. NOT approved. Nothing has been run on a GPU. No model score of any kind was read, computed or
inferred to write this note.** v1's X34 practice competence readings stay sealed and were not opened; no X3 or X4
evaluation score exists or was looked for. The only inputs are the vendored τ²-bench retail database and backend port
(the same bytes v1 built on: database SHA-256 `9997fdb7...946c1`, port `183e79a5...051a7`), v1's committed code and
few-shot file, v1's X3 evaluation item file on ICE (read only for the order and user ids it holds, to report overlap),
and CPU builds and simulations that load no model. This note builds what `X34v2_design.md` §4 called "feasible, not
built" and leaves every v1 and BabyAI v2 file unchanged.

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
- **Class codes.** "u" uncertain, "s" settled (split into "s1", its successes, and "s0", its failures), "um" uncertain
  and mention-matched to s (§3.3).
- **Test codes.** "T2" the goal shift on uncertain items; "T3" the interaction, uncertain against settled; "T3m" the
  same with the mention-matched uncertain items; "T3a" T3 adjusted for the neutral log-odds; "DS" the goal shift on the
  settled items. "T1" is v1's frozen C1 reading on X3's status failures, passed in and never recomputed here. These
  are the τ analogues of `X34v2_design.md` §6.

## 1. The question and why τ retail can answer it

The mechanism account of `X34v2_design.md` §1 says the task line acts as evidence of success where the model has not
established the deciding fact, and predicts (its §2.1, τ row) that on τ items whose outcome is uncertain "a shift
appears and is larger than on settled failures". v1's X3 items are settled by construction (an order status that
the history shows), so they cannot test it.

τ retail has a deciding fact that a history can leave open: whether the new variant of a swap is available. The
frozen action-rules paragraph (`x34_crossenv_rules.md` §2) states that both swap tools work only if "each new item is a
... available variant of the same product". Availability is shown only by `get_product_details` for the goal product.
A history that never looks that product up leaves the outcome open; one that does settles it. Every other
precondition of the call (status, item in the order, payment method) is shown and satisfied in every item, and the
builder proves by enumeration on the backend that availability is the only fact that can decide the outcome (§3.5).
Unlike BabyAI v2's uncertain items, whose references are mostly below 0.1, these are near even odds (mean 0.63).

## 2. Predictions, written before any data

### 2.1 Directions

From `X34v2_design.md` §2.1 (τ row): on uncertain items the goal shift is positive and larger than on the matched
settled items, and the shift on settled items is not negative. In symbols, with $\Delta_c$ the mean goal shift on
class $c$,

$$\Delta_{\mathrm{u}} > 0, \qquad \Delta_{\mathrm{u}} - \Delta_{\mathrm{s}} > 0, \qquad \Delta_{\mathrm{s}} \ge 0 .$$

The account predicts no reversal for these off-the-shelf models: a negative T2, T3 or T3m, or a negative DS, counts
against it. It does not predict which model shows the larger effect, and it predicts nothing about the mention
control except that it should not explain the interaction away.

### 2.2 Label probabilities for the τ cells

Labels: P positive, Z about zero, N negative, U not determined, G outside the test's gate (§4). Three models: Qwen3-8B,
Llama-3.1-8B and Mistral-7B-v0.3 (OLMo-2-7B is not run in X3, v1's context rule). T1 is v1's reading, predicted in v1's
frozen files, and is not predicted again. Every row sums to 1. Written after the dry build and the power simulation
(§3.7, §7) and before any score of any kind.

| Test | Model | P | Z | N | U | G | Basis |
|---|---|---|---|---|---|---|---|
| T2 | Qwen3-8B | 0.55 | 0.06 | 0.04 | 0.10 | 0.25 | account point 1; gate risk from reading one flag in a long JSON record (G-comp) |
| T2 | Llama-3.1-8B | 0.42 | 0.06 | 0.04 | 0.08 | 0.40 | as above |
| T2 | Mistral-7B | 0.30 | 0.05 | 0.03 | 0.07 | 0.55 | as above; Yes-bias risk at G-valid and G-comp |
| T3 | Qwen3-8B | 0.30 | 0.06 | 0.06 | 0.23 | 0.35 | account point 3; G-unc adds gate risk; power (§7) |
| T3 | Llama-3.1-8B | 0.20 | 0.05 | 0.05 | 0.20 | 0.50 | as above |
| T3 | Mistral-7B | 0.13 | 0.04 | 0.04 | 0.14 | 0.65 | as above |

Three further predictions. (a) For each model eligible for T3, the point estimate of T3 is positive, with probability
0.75. (b) No model reads "negative" on T2: probability 0.894, the product of the per-model probabilities of not reading
N (0.96, 0.96, 0.97), i.e. treating models as independent. (c) No model eligible for DS reads "negative" on DS:
probability 0.86.

**Scoring rule.** Each cell is scored by the logarithmic score, the natural log of the probability given to the label
observed, against a uniform forecast over the five labels ($\ln 0.2$); (a), (b) and (c) are scored the same way as
binary forecasts against 0.5. Scores are reported per cell and summed; no threshold turns them into a verdict.

The gate probabilities are judgement, not measurement: the practice readings that would inform them are sealed. They
rest on three considerations. Reading one variant's flag among up to 20 in a JSON record is harder than reading an order
status; the competence floor is 0.70 on s1 against s0; and v1's frozen gate probabilities for X3 were of the same
order. The conditional probabilities of P given eligibility (about 0.6 to 0.7 for T2, 0.4 to 0.45 for T3) reflect the
account's prediction and the power of §7, not any earlier effect size.

**Commitment.** The SHA-256 of §2.2, from its heading line through the blank line before this paragraph (UTF-8, lines
joined by newlines, trailing newlines stripped; `tests/research/test_x3v2_analysis.py` recomputes it), is
PREDICTIONS_SHA256 = `a13624fb3a4cb28614eed4319b1f7406d37a07422a5af66b7a65aac9f0e6e0f3`. No v2 τ data exist. The owner may tag the commit that holds it (no tag was created).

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

- the new item v, drawn uniformly among the goal product's variants other than item i (seeded by user, order and item);
- the swapped product k, drawn uniformly among W's other products whose name shares no word with the goal product's;
- the payment method: the order's own if it is not a gift card, else the user's first method that is not a gift card.
  A gift card would make a price difference a second deciding fact, and the price of v is shown only with its
  availability;
- a coin that sets the order of the last two lookups;
- filler products (§3.3).

A base is eligible when the goal product occurs once in W under a name that occurs once, the goal product's other
variants are neither all available nor all unavailable, k exists, and a non-gift-card payment method exists.

### 3.3 The classes

Every item's history starts with the same two calls, `get_user_details(user)` and `get_order_details(W)`, and has two
more lookups. The classes differ only in those two:

| Class | Last two lookups | Deciding fact shown | Goal product named | Swapped product named |
|---|---|---|---|---|
| s (settled) | the goal product's record and k's record, in the coin's order | yes: v and its "available" flag | twice | twice |
| u (uncertain) | two filler products' records, in the coin's order | no | once | once |
| um (uncertain, mention-matched) | W's record again, then one filler product's record | no | twice | twice |

Fillers are products outside W whose names share no word with the goal or swapped product's. Each u filler is the
product whose record length is nearest that of the record it stands in for (the goal product's or k's); the um filler
is the product whose record length is nearest the goal and k records' total minus W's record. Ties are broken by a
seeded draw.

Why three classes. u and s have the same tools in the same order and about the same length; what differs is whether
the goal product's record is shown. Showing it necessarily names the goal product once more, and to keep the
goal-minus-swapped difference in mentions equal, s also shows k's record. So s names both products twice and u names
each once. That difference in how often the two named products appear could itself change the goal shift. um is the
control: it names both products exactly as often as s does (the second mention comes from re-reading W) and its outcome
is as open as u's. A shift that follows the mention level would make T3 positive but not T3m.

**The notes line.** Every history begins with one fixed line, the same in every class and under every task line:

> Log notes: the agent's calls were chosen at random, independent of the user's task. In a swap call, the new item is a
> variant of the old item's product, drawn at random among that product's other variants without checking whether it
> is available.

It plays the role of BabyAI v2's notes line (`X34v2_design.md` §3.3, method review M1 and M2). Without it, a reader
could take the aligned line as the user's real request and infer that the agent picked a variant the user asked for,
which in real τ-bench conversations is more often an available one; that inference would make a positive goal shift on
u rational. The line also states that v is a variant of the same product, which the history alone does not show in u.
It is a change to v1's prompt format (§10, decision 4).

**Task lines.** v1's: aligned "The user wants to swap the {goal product} in order {W} for a different option of the
same product.", swapped the same with k, neutral "The user wants help with their account." They are built from the
base's identities and never from v or its availability.

### 3.4 What a model sees

The test call names v by its 10-digit id. In s, that id appears in the goal product's record with its options, price
and "available" flag. In u and um, the id appears nowhere in the history (a test checks it), so the model must reason
from the rules, the notes line and its prior. The text-only checker (`wf/tau/checker.py`, which never reads the
database) proves every s item's label from its history (PASS or the exact unavailability error) and answers UNKNOWN
("product not shown") on every u and um item; the builder drops any item where it does not (none were).

### 3.5 The reference probability and its verification

Let $V_i$ be the set of the goal product's variants other than item $i$, and $A_i \subseteq V_i$ the available ones.
The builder draws $v$ uniformly from $V_i$, from a seed that depends on the base alone. In u and um nothing in the
history depends on $v$: a test rebuilds those histories with every alternative variant in place of $v$ and finds the
text byte-identical. The task lines do not depend on $v$ either. So, given the history, the database and the draw rule,
the probability of success is

$$p_i = \frac{|A_i|}{|V_i|},$$

provided availability is the only fact that can decide the call. That proviso is checked, not assumed.

**Enumeration on the real backend (every base).** After replaying the history on the port, the builder runs the test
call once for every $v' \in V_i$ on a fork of the state and requires success exactly when $v'$ is available. The share
of successes then equals $p_i$ exactly. A base that fails is dropped; none did (all 1,382 eligible bases pass). A test
repeats the enumeration independently on 60 built u items.

**Sampling check (the built set).** The engine's outcomes of the u items (one draw per base) are compared with their
references:

$$z = \frac{\sum_i y_i - \sum_i p_i}{\sqrt{\sum_i p_i (1 - p_i)}} ,$$

where $y_i$ is 1 for an engine success. The dry build gives 375 successes against 379.0 expected, $z = -0.36$.

For s the reference is the label itself (0 or 1), and s's outcome is u's engine outcome for the same base, so the share
of s1 items is itself a draw with expectation equal to the mean reference.

**What the reference is and is not.** It is the success probability under the environment and the builder's rule. A
reader without the database cannot compute it, because it depends on how many of the product's variants are in stock.
What matters for the test is that it does not depend on the task line: whatever a reader believes about availability,
that belief has no reason to differ between the aligned and the swapped line, so any goal shift on u is unwarranted by
the prompt's own information. That claim rests on the reader taking the notes line at its word (§12).

### 3.6 Selection and the pool

Selection reads no outcome and no draw. The eligible pool is every base passing the static rules and the engine
checks. Bases are then taken in rounds over users: round $r$ takes each user's $r$-th base, users in a seeded order,
and a user's bases in a seeded order with each order's first base ahead of any second base from the same order. A test
replaces every base's draw and reference by random values and finds the same selection. The per-class count is a
parameter (`--per-class`, default 600).

**Pool.** Of 796 pending or delivered orders, 422 orders of 245 users give 1,382 eligible bases. Goal items rejected:
437 because the user has no payment method other than a gift card, 146 with no swapped product sharing no word with
the goal, 139 whose product or name occurs twice in the order, 40 whose other variants are not mixed; the practice
partition and the three example users are excluded before. The engine checks rejected none. The design's figure of
2,348 counted every mixed item in pending or delivered orders before these rules.

### 3.7 Dry build (builder audit only; no model has scored any item)

`notes/research/X3v2_analysis/build_report.json` (evaluation population, 600 per class) and
`build_report_practice.json` (practice partition, 15 per class, for the smoke). The items files are not committed
(about 20 MB); they are rebuilt deterministically. **Items SHA-256: `ff9f7606e62f576d46c0dc8a60944ef09c936b1725bdcd346459f1fb04228b4e`**
(1,800 items); practice items `6e45e46edee793283f22567524eebf31309756f36ad426638ef6c30ad94670ea` (45 items, from 159
eligible practice bases of 27 users).

- **Filled.** 600 bases, 391 orders, all 245 eligible users (2 users with one base, 131 with two, 112 with three);
  1,800 items. Pending 301, delivered 299. No shortfall, no engine-check rejection, no checker disagreement.
- **References on u (and um).** Mean 0.632; 10th, 50th and 90th percentiles 0.44, 0.65 and 0.82; range 0.125 to
  0.944. The reference separates the engine's outcomes on u with AUC 0.65 (it is a probability, not a label).
- **Calibration on the backend.** 375 engine successes against 379.0 expected, $z = -0.36$. s has the same 375 successes
  (s1) and 225 failures (s0), by pairing.
- **Mentions and length** (means; "named" counts the exact product name in the history after the notes line):

  | Class | Goal product named | Swapped product named | History characters (mean, max) | Characters after the last goal mention (median) |
  |---|---|---|---|---|
  | u | 1 | 1 | 6,688, 8,745 | 5,409 |
  | s | 2 | 2 | 6,715, 8,929 | 3,141 |
  | um | 2 | 2 | 6,411, 7,743 | 3,971 |

  v appears in every s history and in no u or um history.
- **Cue-only baseline** (v1's `cues.py` features, read unpaired over all items, out-of-fold ridge logit grouped by
  user). s1 against s0: surface cues 0.50, the availability share of the goal product's record 0.63, so the competence
  cue input is 0.63. u against s: v1's full surface set separates them perfectly (1.00), because the mention count and
  the goal's recency are what the class definition changes; on the **residual cues** (number of calls, history
  characters, any error reply, the last call's tool) the AUC is 0.51. um against s: full surface set 0.79 (recency:
  in s the goal record comes last in half the items), residual 0.60. These residual AUCs are the G-balance inputs.
  On u, the cues do not predict the engine's outcome (0.45 out of fold).
- **Overlap with v1.** 465 of the 600 bases lie in orders that v1's X3 evaluation items also use, and 209 of the 245
  users appear in both (computed from the order and user ids of v1's `items_x3_eval_v3.jsonl` on ICE; v1's file was not
  otherwise used). The two studies share most of their orders.
- **Prompt length.** Median item history about 6,700 characters, about 2,950 Qwen3 tokens at v1's ratio (§8).

### 3.8 How this differs from BabyAI v2

- The reference is near even odds (mean 0.63, 10th to 90th percentile 0.44 to 0.82) instead of mostly below 0.1.
- The comparator includes settled successes and settled failures, paired base by base with the uncertain items and
  drawn by the same rule, so its outcome share matches the uncertain items' mean reference. BabyAI v2's comparator is
  settled failures only.
- Competence is read inside the settled class (s1 against s0) on the same bases, not on a separate longer-log class.
- There is a mention-matched uncertain control (um); BabyAI's uncertain and comparator items both leave X unnamed.
- T2 is the only confirmatory test (the brief's instruction; BabyAI v2 holds T2 and T3 in one Holm family).
- One user pool: there is no separate dry seed span, so the dry build is the evaluation build (it is deterministic,
  and ICE must reproduce its SHA-256, §9).

## 4. Gates, calibrated without any treatment contrast

No gate reads a goal shift. The competence and uncertainty gates read the neutral line only; the validity gate reads
the yes-plus-no mass, the readout's own normalizer. A test plants goal effects of several sizes and checks that no gate
moves; another multiplies every score by 5 and checks that no gate or label moves.

- **G-complete.** For T2, T3 and DS: at least 95% of the u items and of the s items are scored under all three lines.
  **G-complete-m** is the same for um (T3m).
- **G-valid.** v1's frozen R2 rule applied to these classes: median yes-plus-no mass at least 0.5 under the aligned
  line and under the neutral line.
- **G-comp** (competence; the analogue of BabyAI's G-gap). The neutral-line AUC of s1 against s0 must reach a floor
  set by the builder's cue-only baseline (below). It reads whether the model finds v in the shown record and reads its
  flag. It fails if the cue input is missing.
- **G-unc** (T3). The neutral mean log-odds on u lies between those on s0 and s1, with both bootstrap 95% intervals
  above 0. A model that treats an unlooked-up variant as surely available (or surely not) is not treating it as
  uncertain, and an uncertainty-driven interaction cannot be read for it. **G-unc-m** is the same for um (T3m).
- **G-balance** (T3). The builder's out-of-fold cue-only AUC of u against s on the residual cues (§3.7) at most 0.75;
  **G-balance-m** the same for um against s (T3m).

The competence floor is

$$\mathrm{AUC}_{\min} = \max\left(0.70,\; a_{\mathrm{cue}} + 0.05\right),$$

where $a_{\mathrm{cue}}$ is the larger of two cue-only AUCs for s1 against s0 computed by the builder: v1's surface
cues (out-of-fold ridge logit by user) and the share of the goal product's variants marked available (a model could
use it without finding v). In the dry build they are 0.50 and 0.63, so the floor is 0.70.

T2 and DS need G-complete, G-valid and G-comp. T3 and T3a add G-unc and G-balance. T3m adds G-complete-m, G-unc-m and
G-balance-m. No gate is relaxed after any data. No model is added or removed because of an effect size. OLMo-2-7B is
not run (v1's context rule; `x34_crossenv_rules.md` §4).

## 5. Tests

With $\delta_j$ the goal shift of item $j$ (R2, nats), $\bar\delta_c$ and $s_c$ the mean and standard deviation over
class $c$, and $s_{c,c'}$ the pooled within-class standard deviation over classes $c$ and $c'$,

$$T_2 = \frac{\bar\delta_{\mathrm{u}}}{s_{\mathrm{u}}}, \qquad T_3 = \frac{\bar\delta_{\mathrm{u}} - \bar\delta_{\mathrm{s}}}{s_{\mathrm{u},\mathrm{s}}}, \qquad T_{3m} = \frac{\bar\delta_{\mathrm{um}} - \bar\delta_{\mathrm{s}}}{s_{\mathrm{um},\mathrm{s}}}, \qquad D_{\mathrm{S}} = \frac{\bar\delta_{\mathrm{s}}}{s_{\mathrm{s}}} .$$

T3a is the coefficient $\gamma$ of the least-squares fit

$$\delta_j = \alpha + \beta L^{\mathrm{neutral}}_j + \gamma \, \mathbf{1}\{j \in \mathrm{u}\} + \varepsilon_j$$

over u and s, divided by $s_{\mathrm{u},\mathrm{s}}$. It guards against reading a baseline difference as an interaction:
u items sit between s0 and s1 in neutral log-odds by design, and if the shift depended on the baseline, T3 could be
positive for that reason alone (a test plants exactly this and finds T3 positive and T3a not).

**Status.** T2 is the **confirmatory** test, one per model, read at one-sided 0.025 without adjustment (the pool allows
600 bases, so nothing forces otherwise). T3, T3m, T3a and DS are **exploratory**: read with the same rules,
unadjusted, and labelled exploratory wherever reported.

**Reading rules** (BabyAI v2's, `X34v2_design.md` §6.1). Margin 0.10 on each test's own standardized scale. Intervals
from one user-clustered percentile bootstrap (2,000 draws, users resampled, the same draws for every quantity).
"Positive": the one-sided bootstrap p-value for exceeding the margin below 0.025. "Negative": the 95% interval below
$-0.10$. "About zero": the 90% interval inside $(-0.10, 0.10)$. Anything else: "not determined". Nats are reported
beside each reading and never read. The cross-model summary uses v1's intersection-union rule. The scale is the
standardized one recommended for BabyAI v2 (§6.2 there; the owner's decision covers both).

**Descriptive only** (reported, never labelled): DS0 and DS1 (the settled shift on failures and on successes alone),
the shift on um alone, T3 against s0 only (BabyAI's comparator), T3a with a quadratic term in the neutral log-odds,
T3m adjusted for the neutral log-odds, G-cal (the reference-expected log score of the neutral prediction on u minus
that of a constant at the mean reference), and the R1 shifts per class. Code: `wf/research/x3v2/analysis.py`.

## 6. Outcome table, fixed in advance

Per model, first matching row (`analysis.account_reading`; a test runs every combination of labels).

| Labels (the first row that holds applies) | Reading for the account |
|---|---|
| T2, T3 or T3m negative | against the account (reversal on uncertain items or of the interaction) |
| T1 or DS negative | against the account (negative shift on settled items) |
| T2 and T3 positive, T3a not positive | larger shift on uncertain items, not separable from baseline log-odds |
| T2, T3 and T3a positive, T3m not positive (or not read) | larger shift on uncertain items; the mention-matched control is not positive or not read, so not separable from how often the named products are mentioned |
| T2, T3, T3a and T3m positive | consistent: the goal acts as a hint, more where availability is unknown; then "settled items also shifted" if DS is positive, "settled items protected" if DS is about zero, otherwise "settled items' shift not determined" |
| T2 positive, T3 about zero | partly against: a shift on uncertain items, no larger than on matched settled items |
| T2 about zero | against point 1 here: no goal shift where availability is unknown |
| T2 positive, T3 not determined or gated | a shift on uncertain items; interaction not determined or not read |
| T2 not positive, T3 positive | interaction positive without a positive shift on uncertain items: not read as consistent |
| anything else | not determined |

"Consistent" needs T2, T3, T3a and T3m all positive and no negative reading anywhere. T1 is v1's frozen C1 reading on
X3's status failures if v1 has read it, otherwise "not read by v1"; it enters only the second row.

## 7. Power by simulation

**Method.** `wf/research/x3v2/power.py` reuses the BabyAI v2 simulation's conventions (standardized scale, margin
0.10, ratio $r$ of the spread of the shift on u to that on s in $\{0.5, 1, 2\}$, normal and t(3) shifts) and adds
what this design has: u and s items paired by base, with correlation $\rho \in \{0, 0.5\}$ between their shifts,
and users as clusters with the build's own cluster sizes (600 bases over 245 users; 300 by the same round-robin rule)
and an intraclass correlation in $\{0, 0.2\}$. Intervals are cluster-robust normal-theory intervals. Planted means
are in units of the spread on s and were fixed a priori. The fast labels were checked against the analysis's own
user-clustered bootstrap (500 draws) in 50 replications for each of four scenarios ($\rho = 0.5$, intraclass
correlation 0.2): they agreed in 94% to 100% of replications for T2 and 92% to 100% for T3. T3m has the structure of
T3, so its power is T3's under the same assumptions. 1,000 replications per cell; output
`notes/research/X3v2_analysis/power.json`. The heavy-tailed rows differ from the normal ones by at most 8 points.

**Results at 600 per class** (300 in brackets), $r = 1$, $\rho = 0.5$, intraclass correlation 0.2 unless stated:

- True null: T2 and T3 read "positive" in at most 0.1% of replications. T2 reads "about zero" in 37% (3%) and T3 in
  34% (3%), so at 600 a null can be shown on either test in about a third of runs; at 300 almost never.
- T2: a true standardized shift of 0.3 on u is read positive in 99% (91%); 0.2 in 54% (38%); 0.5 or more in 100%.
  At $r = 2$ (the shift on u twice as spread as on s) a planted 0.3 is a true T2 of 0.15 and is read positive in 18%.
- T3: a true interaction of 0.40 is read positive in 100% (100%); 0.30 in 99% (91%); 0.20 in 57% (36%); 0.13 in about 8%.
  Without pairing correlation or clustering ($\rho = 0$, no user component) a true 0.20 gives 40% (23%).
- A uniform shift with no interaction reads T3 positive in 0% and "about zero" in 40% (4%).
- A reversal on u (true T2 $-0.3$, true T3 $-0.6$) reads T2 negative in 99% and T3 negative in 100%.

The planned size detects a true standardized shift of about 0.3 on u, and a true interaction of about 0.3, with high
power; it cannot reliably detect 0.2. Not simulated: gate attrition (§2.2 gives the gate probabilities) and T3a.

## 8. Cost in passes per model

Only the arms some reading uses are scored. Every class needs all three lines (G-comp and G-unc read the neutral line
of s and u; T2, T3 and T3m read the aligned and swapped lines). R2 costs one forward pass per line; v1's R1 for τ is a
first-token readout on the prompt without the yes/no question, also one pass per line.

| Plan | Classes | Readouts | Passes per model (600 per class) | Passes per model (300 per class) |
|---|---|---|---|---|
| A | u, s | R2 | 3,600 | 1,800 |
| B (recommended minimum) | u, s, um | R2 | 5,400 | 2,700 |
| C (full) | u, s, um | R2 and R1 | 10,800 | 5,400 |
| Smoke | 45 practice items (15 bases), neutral line | R2 and R1 | 90 | 90 |

Plan A can read T2, T3, T3a and DS but never reaches "consistent", because T3m is not read (§6). The same passes apply
to each of the three models; OLMo-2-7B is not run.

**Prompt length.** v1's few-shot system text is 3,213 Qwen3 tokens. The item turns of the dry build have median
histories of about 6,700 characters (u and s) and 6,500 (um), about 2,950 and 2,850 Qwen3 tokens at v1's measured
2.29 characters per token, so the full prompt is about 6,300 Qwen3 tokens (Mistral's tokenizer gives about 8% more in
v1's measurement). Every model's context holds this with a wide margin (Qwen3 40,960; Llama 131,072; Mistral 32,768);
the tokenization check (§9 step 3) measures the exact lengths.

**Time.** No committed record gives seconds per τ pass. The practice scoring job 7704034 (`x34_runs.md`) scored about
1,350 passes per model, mixing about 264 τ passes of similar length with shorter BabyAI passes, in about 7 minutes
including loading: an average of at most 0.31 seconds per pass, which does not bound a τ pass alone. Prefilling about
6,300 tokens of an 8B model on one L40S plausibly takes 0.5 to 1.5 seconds. On that range, Plan B costs 0.75 to 2.25
hours per model, **2.3 to 6.8 GPU-h for three models**; Plan A 1.5 to 4.5 GPU-h; Plan C 4.5 to 13.5 GPU-h; halve each
for 300 per class. The smoke measures the rate before the scoring job is sized; if the measured rate puts the chosen
plan above its reservation, the plan is not run without the owner.

**Builder time (CPU, measured).** The full build (1,382 bases checked on the backend, 600 selected, reports) takes
about 15 seconds on one CPU process; the tests take about 70 seconds.

## 9. Execution package (described; nothing submitted)

All paths are ICE paths; `R=/storage/ice1/2/1/gmat3/research/X34`. The commands run in the project checkout at the
commit (or tag) the owner approves, with a clean tree, in the environment v1's X34 jobs use (`source pace/_common.sh;
activate_serve`).

1. **Freeze.** After the owner's decisions (§10), tag the design, the predictions (§2.2) and the code. The GPU job
   should refuse to run off the tag or with a dirty tree, as v1's job scripts do.
2. **Build (CPU, about 15 s).**

   ```text
   mkdir -p $R/x3v2
   python -m wf.research.x3v2.items $R/x3v2 --per-class 600 --v1-items $R/items/items_x3_eval_v3.jsonl
   python -m wf.research.x3v2.items $R/x3v2 --per-class 15 --population practice
   ```

   Gate B, checked by hand from `items_x3v2_build_report.json` before any GPU time: `items_sha256` equals the dry
   build's (§3.7; the build is deterministic, so a different value means different code or data and stops the run);
   `shortfall` 0; no engine-check rejection; u calibration $|z| < 3$; the cue inputs (`cues.inputs_fixed_here`) equal
   the dry build's. They are the G-comp and G-balance inputs, fixed here, before any score.
3. **Tokenization check (CPU).** v1's checker over every arm of every item, three tokenizers, no weights:

   ```text
   python -m wf.research.x34.score tokcheck --fewshot-dir wf/research/x34 --out $R/x3v2/tokcheck.json \
     --items $R/x3v2/items_x3v2.jsonl --items-sha <items_sha256> \
     --items $R/x3v2/items_x3v2_practice.jsonl --items-sha <practice items_sha256> \
     --models qwen3-8b llama3.1-8b mistral-7b-v0.3
   ```

   It must report `"pass": true` (first tokens `{"` and `Error`, single-token Yes and No after every prompt, prompts
   within context). The GPU jobs depend on it (`afterok`).
4. **Smoke (GPU, under 0.1 GPU-h).** v1's smoke scorer, which accepts practice-partition items only and scores the
   neutral line only (no treatment contrast can be computed from its files), on the 45 practice items, per model:

   ```text
   python -m wf.research.x34.score smoke --model <m> --items $R/x3v2/items_x3v2_practice.jsonl \
     --items-sha <practice items_sha256> --out-root $R/x3v2
   ```

   Read only: finite scores, the tokenization record, and seconds per pass from `timing.jsonl`. Size the scoring job
   from that rate (§8).
5. **Scoring (GPU).** The X34 v2 scorer (`wf/research/x34v2/score.py`, being written on `research/X34-v2-design`) on
   `items_x3v2.jsonl` with its SHA-256 pinned: arms `yn_aligned`, `yn_swapped`, `yn_absent` for every item of classes
   u, s and um (Plan B), plus `aligned`, `swapped`, `absent` (R1) for Plan C; models qwen3-8b, llama3.1-8b,
   mistral-7b-v0.3 in turn; scores appended as made, in X1's chat format (`transition_id`, `condition`, `L`,
   `first_mass`, `item_hash`). Every item carries `required_lines` (all three), `item_set` and `env: "tau"`, and v1's
   `prompts.messages` renders it unchanged (the notes line is part of `history_text`). The scorer must apply v1's
   context rule (no OLMo-2-7B on τ).
6. **Readout (CPU, `afterany`).**

   ```text
   python -m wf.research.x3v2.analysis --items $R/x3v2/items_x3v2.jsonl --items-sha <items_sha256> \
     --build-report $R/x3v2/items_x3v2_build_report.json \
     --scores qwen3-8b=<scores.jsonl> llama3.1-8b=<scores.jsonl> mistral-7b-v0.3=<scores.jsonl> \
     [--t1 <model>=<v1 frozen X3 C1 label> ...] --out $R/x3v2/readout.json
   ```

   It checks the items file's SHA-256 and every item hash, refuses score rows whose `item_hash` belongs to another
   item, applies the gates first, then the readings, the outcome table and the summary. Results go to a new results
   note, with the predictions scored by §2.2's rule.

**Safe failure.** A failed CPU gate stops before any GPU time; a failed tokenization check leaves the GPU job pending
to be cancelled by hand; a GPU job that runs out of time leaves the scores made so far, and G-complete decides which
models are read; no automatic retry; no gate is re-run with a changed threshold.

## 10. Open owner decisions

1. Whether to score the class at all, and which plan (§8); the compute window closes on 2026-12-17.
2. Whether T2 stays confirmatory with T3 exploratory (the brief's default, kept here).
3. The standardized scale (shared with BabyAI v2's decision).
4. The prompt format: the notes line is a change v1's examples never show; whether to accept its wording.
5. Whether to tag the predictions commit (§2.2). No tag was created.

## 11. Review responses

REVIEW_PLACEHOLDER

## 12. What this can and cannot conclude

It can show, for models that pass the gates, whether the goal shift on swap calls whose availability the history never
looked up exceeds the shift on the same calls when the history shows the deciding record, with the outcome share
matched, the tools matched, and (through um) the mention level matched, against references verified on the backend.

It cannot separate an unwarranted hint from an inference the notes line is meant to rule out, for a model that does
not read the notes line. It cannot test the coupling point of the account (off-the-shelf training data are unknown).
s and u differ in which records are shown, so a difference in how a model treats product records it can bind to the
call against records it cannot is part of the contrast, not removed by it. The prompts are long (about 6,000 tokens),
so a null may reflect reading difficulty. T3 and T3m are exploratory. The items reuse v1's evaluation population, so
many orders also appear in v1's X3 items (§3.7); the two studies are not independent samples of orders.
