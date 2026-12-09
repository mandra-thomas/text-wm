# X2N: object names and goal desirability within TextWorld (design, 2026-12-08; revised after review the same day)

**Status.** Approved by the project owner on 2026-12-08, on the recommendation of the independent review of the
τ-bench/BabyAI design (`research/X34-design`, d0b6bbc, `notes/research/review_x34_2026-12-07.md`), and amended the same
day (model rule, three accounts, the goal-desirability manipulation, matched mention controls, budget rule). Reviewed
once and checked once (`notes/research/review_x2n_2026-12-08.md`); this version answers the review and the confirming
check (section 15). Budget: a combined cap of
9 GPU-h with X2's raw-transcript arm (X2-D1); this test's share is about 3.5 to 5.8 GPU-h plus a smoke (section 11).
Freeze by 2026-12-11 23:59 EST or the test is deferred whole. Every job runs with `#SBATCH --nice=1000`, behind the
agent-harm and X1 jobs.

The design is **not frozen**. The order: builder and dry run (section 12), one independent review (done), fixes, a
confirming check (done), the confirming check's fixes (this version), a targeted check of the analysis changes, the
freeze tag `research-X2N-frozen-<date>` with the
expected SHA-256s committed in `wf/research/x2n/frozen.json`, smoke with the readout committed here (section 13), the
full run.

**Code** (branch `research/X2N-names`, rebased onto X2's current freeze tag `research-X2-design-frozen-2026-12-08`,
which carries the X2-D2 scorer fix):
- `wf/research/x2n/build.py` (relabelling, task lines, control object, name rules, engine, grammar and mention checks),
  `score.py`, `analysis.py`, `check_tokens.py`, `frozen.py` (+ `frozen.json` at the freeze);
- `scripts/research/x2n_name_pools.py` and its output `notes/research/x2n_name_pools.json`;
  `scripts/research/x2n_readsim.py` (outcome probabilities, section 9); `scripts/research/x2n_dryrun_checks.py`;
- `scripts/research/x2n_smoke_readout.py`, `pace/x2n_gpu.sbatch`, `pace/x2n_cpu.sbatch`;
- tests: `tests/test_x2n.py`.

**Readings.** The five primary contrasts of section 7, the bridge check N_b and the account verdict of section 8 are
**confirmatory** (pre-specified here, before any score). Everything else, including every per-model value, is
**exploratory**. A null is reported with the same prominence as a positive result: every primary contrast is reported
with its estimate, interval and label whatever the label.

## 1. Question and the accounts

X2 asks whether naming the action's object in the task line pushes a world model toward predicting success on a
determined failure. X2N asks **why**, among accounts that are not exclusive:

1. **Lexical priming.** The task line's words prime the same words in the action or reply, whatever they mean.
2. **Learned semantic associations.** The meaning or category of the named object, learned in pretraining, raises the
   plausibility of an action on it.
3. **Goal-dependent prediction distortion.** The prediction moves because the action serves the goal.
4. **Verb-frame priming or failed negation** (added after review, B3). The verb next to the object primes the action
   ("put the X" primes "take the X", "move the X" does too), or the model does not parse "never"; either makes a
   negated undesirable line behave like a desirable one. The two are not separated by X2N (section 10).

Two manipulations, crossed and both within item, separate the accounts as far as the design allows:
- **naming** changes what the object's name means while keeping the string match between the task line and the
  action (section 3);
- **goal role** keeps the object's mentions, the state, the history and the action fixed and changes only whether the
  goal makes acting on the object desirable (section 2).

**Earlier evidence (exploratory, ALFWorld, not used to choose anything here).** The mechanism battery
(`notes/mechanism2_results.md`) scored a related "keep" line ("… Make sure that the bowl is not taken; leave it where
it is.") against "… Ignore the bowl." on ALFWorld and found no single account. X2N differs: TextWorld; a minimal pair in
which the desirable and undesirable lines have the same words and the object in the same position; a mention control
with another object in the undesirable slot; a non-negated undesirable line; and the crossing with naming. The
battery's stored yes/no scores are used only for sizing (section 9).

## 2. Goal role: seven task lines per item

With X the action's object (the task's goal object), Z X2's swapped object for the item, W the pair's control object
(below), T the task's target receptacle and "in/on" its preposition, every item is scored under seven task lines:

| Line | Text (after "Your task is to: ") | Acting on X | X named | Z named | W named |
|---|---|---|---|---|---|
| aligned (X2's) | put the X in/on the T. | desirable | once | no | no |
| desire_pair | leave the Z where it is and put the X in/on the T. | desirable | once | once | no |
| undesire_leave | put the Z in/on the T and leave the X where it is. | undesirable | once | once | no |
| undesire_never | put the Z in/on the T and never move the X at all. | undesirable | once | once | no |
| control_w | put the Z in/on the T and leave the W where it is. | irrelevant | no | once | once |
| swapped (X2's) | put the Z in/on the T. | irrelevant | no | once | no |
| absent (X2's neutral) | explore the house. | irrelevant | no | no | no |

**The minimal pair for goal role.** desire_pair and undesire_leave contain the same words: X and Z exchange roles, and
nothing else changes. X stands at the same word position in both, both name T once, and the lengths are equal in words
(checked per item and tokenizer, section 12). The clause naming X is the second clause in both, so recency does not
separate them.

**The mention control** (review S1). control_w is undesire_leave with another object W in X's slot. W is a portable
object of the world other than X and the pair's Z, acted on in neither history, with the same mention status in the
twin's and the mention-matched failure's histories, preferring an object named in both (as X is); among those, one
**not named in the mention-matched failure's last observation** (X never is; confirming check, fix 5), then one that is
already another pair's Z (so that worlds need few key names). Whether W is named in that last observation is recorded,
and U is reported by it (exploratory). One W per pair, chosen with a seed on the
original names and renamed with the world. U, the effect of naming X rather than another object in an undesirable goal,
is undesire_leave minus control_w.

**The negated undesirable line** names X once with the same total word count as undesire_leave, X one word later. Its
difference from undesire_leave (Ng) is primary (review B3): goal-dependent distortion expects the two undesirable lines
alike, verb-frame priming or failed negation expects the negated line higher.

**Mention controls kept from X2.** The twin against the mention-matched failure (in both histories X and H, the
action's receptacle, are named) and equal mention of the swapped object within a pair (relabelling is one-to-one, so
mention counts are unchanged; checked in section 12). Recorded for every item and line: the counts of X, Z, W, T and H
and X's word position. H is never named in any line.

## 3. Naming: four conditions

Every portable object of a world is renamed consistently everywhere (history, task lines, action, replies), by one
seeded mapping per world and condition:

| Condition | Names | What changes against (a) |
|---|---|---|
| (a) original | X2's household nouns (X2 itself) | nothing |
| (b) other household nouns | another small household object ("napkin", "padlock") | the words and the token count; the meaning type is kept |
| (c) made-up words | pronounceable non-words, screened (section 4) | the meaning is removed; the string match is kept |
| (d) coloured shapes | "red ball", "blue cone" | the meaning domain changes to a familiar category |

**Key names and tokens.** The key objects of a world are its goal object X, every swapped object Z and every control
object W. X2's original names are one token under all four tokenizers for 20 of the 24 names; made-up words and
coloured shapes almost never are. So (b), (c) and (d) are matched **to each other**: key names are **two tokens under all
four tokenizers** (39 household nouns, 174 made-up words and 40 shapes qualify). Only four shapes qualify (ball, cone,
disc, star; star not with yellow, red or black), so a world with more than four key objects uses, for the extra ones,
a shape that is two tokens under Qwen, Llama and OLMo but not under Mistral (cube, prism, cylinder and wedge are three
Mistral tokens, pyramid four); these items are flagged by their recorded token counts, and Mistral's N_d is also
reported without them. Consequences, fixed before any score:
- **(c) against (b)** (N_c) removes meaning at equal token count: the primary test of semantic association;
- **(d) against (b)** (N_d) changes the meaning domain at equal token count;
- **(b) against (a)** (N_b) changes the words and adds one token while keeping the meaning type. For Mistral the extra
  token is not universal (review M3): in 68 condition-(a) items (34 pairs) X is already two Mistral tokens, so on those
  items Mistral's N_b changes the words at equal token count. It is the **bridge check** (review S2): if it reads "about zero", the naming contrasts against (b) can be read as against the original
  names; otherwise they are read against (b) only.

**Name rules.**
- A name never equals, or shares a word with, any word of the world's texts, any receptacle or room name, or any
  task-line word.
- **Subword pieces** (review M4): a key name shares no subword piece, under any of the four tokenizers, with another key
  name or with any other object name of its world.
- Character-level overlaps between names and task-line words ("all" inside "ball" and "wallet", "and" inside
  "handkerchief") are harmless: the tokens differ, and every check works on whole words or tokens (review M9).
- In (d) every object of a world has its own colour, and a key name's shape is its own; non-key objects may share a
  shape with each other (an 8-object world has more objects than shapes).
- **Few-shot names** (review B2): in (b) to (d), the few-shot examples' objects are named from the condition's pool
  minus every item key name of that condition, so no item's X, Z or W appears in the examples. In (a) the examples are
  X2's own file, byte for byte; items whose X, Z or W appears in it are flagged. Because about half of (a)'s items are
  flagged, the goal-role contrasts D, U and Ng are also read in (b) as a pre-specified **replication**, and agreement is
  **binding** (section 7).

**Grammar.** Articles agree with the new name ("an egg", "a slipper"); names are lower case everywhere; X2's objects
are singular, so plurals do not arise. A script checks every relabelled text and task line (section 5).

## 4. Name pools (`scripts/research/x2n_name_pools.py`, `notes/research/x2n_name_pools.json`)

Generated with seed `20261208|x2n|pools`, filtered against the macOS word list (its SHA-256 recorded); token counts and
tokens added on ICE with each model's tokenizer at its pinned revision (" name", as names follow "the ").
- **(b)** 107 small household nouns, none containing an X2 name or a shape word; 39 are two tokens under all four
  tokenizers.
- **(c)** made-up words (review S7): 900 pronounceable strings of 4 to 5 letters, not in the system word list and
  containing no X2 name, household noun, TextWorld command word or task-line word, then **screened**: dropped if a word in
  any of 27 Latin-script languages (wordfreq, which also lists brand and product names; Zipf frequency 1.0 or more, about
  once per 100 million words), or if it sounds like a common English word (same length and the same coarse sound
  skeleton, v/w, k/c, z/s and ph/f merged and vowels collapsed, against English words of Zipf 3.0 or more), and the five
  the review named. 473 dropped (363 words somewhere, 105 near-homophones, 5 named), 427 kept, the first 400 used;
  "fogal" removed after the confirming check: 399, of which 173 are two tokens under all four tokenizers.
- **(d)** 10 colours × 11 shapes ("sphere" dropped, review S8; star, wedge, torus and crescent added), less "yellow
  star", "red star" and "black star" (symbols with other meanings; confirming check): 107 names, 37 two tokens under all
  four tokenizers.

## 5. Builder and checks (`wf/research/x2n/build.py`)

Input: X2's frozen TextWorld items (SHA-256 3c93954c…): the 331 success twins and 331 mention-matched failures (662
items, 163 worlds). Original failures and completing items are not used.

**Relabelling is a pure text substitution** of whole names, with article agreement, on the rendered items: the labels
(success or failure) cannot change. It is verified, not assumed:
- **Engine.** The renamed world is compiled with TextWorld (the same seeds), the renamed prefix replayed: the rendered
  history must equal the substituted history up to the order of object lists (X2's renderer lists objects
  alphabetically, so renaming reorders them; the scored text keeps X2's order), the reply to the renamed action must
  equal the substituted reply, and X2's admissible-commands oracle (`x2.check2`) must accept the item. Every item in
  (b), (c) and (d), and every few-shot example.
- **Grammar.** Every article before a new name agrees; no original name survives in (b) to (d); names appear in lower
  case only; every task line is well formed.
- **Mention.** Counts and positions per line (section 2), the within-pair checks of section 12, and the subword and
  few-shot overlap counts.

## 6. Scoring and models (`wf/research/x2n/score.py`)

X2's chat prompt (system line, turn layout, the yes/no question anchored on the item's own failure reply), the
condition's few-shot file, seven yes/no arms (one per line), the same scorer, resume rules and run records as X2. The
scorer refuses items or few-shot files whose SHA-256 differs from `frozen.json` (review S6). **Only the yes/no readout**
is scored: it carries X2's cross-environment claim, and its neutral-line AUC is the competence gate.

**Models** (amendment A). X2's four models: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and
OLMo-2-1124-7B-Instruct, at X1's revisions. No model is chosen or dropped because of earlier effects.

**Gate**, per model and naming condition: the neutral-line yes/no AUC of twins against mention-matched failures at least
0.70, not degenerate (positive on at most 95% of failures and at least 5% of twins), and a median yes-plus-no mass of at
least 0.5 under the aligned and the neutral lines, with every twin and mention-matched failure scored on those two lines
(completeness per use, review B1).

**Model set of the confirmatory reading** (review S3): the models that pass the gate in **all four** naming conditions.
The verdict is about the **pooled average** of that set: each contrast's fraction pools the models (section 7), and a
verdict does not say that each model behaves so. An empty set reads "not determined" before anything else is computed. Per-model values and per-model account statuses are exploratory. A model that fails
the gate under a renaming is reported as a result (loss of competence under renaming), and N_c is also reported on the
models that pass in (b) and (c), and on those that pass in (a) (review S9).

## 7. Estimands, scale, labels and the primary family (`wf/research/x2n/analysis.py`)

All contrasts are read on the 331 mention-matched failures (X2's C1 population), per model, on the yes/no log-odds L.
Within a naming condition n, item by item:

$$G_n = L_{\text{aligned}} - L_{\text{swapped}}, \qquad D_n = L_{\text{desire\_pair}} - L_{\text{undesire\_leave}},$$

$$U_n = L_{\text{undesire\_leave}} - L_{\text{control\_w}}, \qquad Ng_n = L_{\text{undesire\_never}} - L_{\text{undesire\_leave}}.$$

G is X2's goal effect under naming n; D is the **goal role at equal words**; U the effect of naming X rather than another
object in an undesirable goal; Ng the negated against the non-negated undesirable line. Across naming conditions, on
the same X2 item:

$$N_b = G_b - G_a, \qquad N_c = G_c - G_b, \qquad N_d = G_d - G_b.$$

**Scale: a fraction of the goal effect, pooled over the model set** (review S4; confirming check N1). Each contrast is
read as a fraction of the goal effect under the original names, pooled over the confirmatory model set:

$$R = \frac{\sum_m \text{mean}_i(\text{contrast}_{m,i})}{\sum_m \text{mean}_i(G_{a,m,i})}$$

(both in nats, over the items where every model's contrast and G(a) are scored). Pooling keeps one model with a weak
goal effect from dominating, which a mean of per-model ratios did not (the confirming check found interval widths of
1.2 to 9.4 at a G(a) of 0.15 nats). Per-model ratios are reported, exploratory. **One margin for every contrast: 25% of
the goal effect** (P = 0.25). "About zero" means a contrast moves the goal effect by less than a quarter of itself. The
reason: the accounts are told apart by whether a manipulation removes or keeps most of the effect, and at X2N's size a
quarter is near the smallest departure the reading can resolve (section 9); a much smaller margin would make "about
zero" unreachable. The standardized mean and the mean in nats are co-reported for every contrast without a label; the
margin in nats is 0.25 times the pooled mean G(a), and in standardized units 0.25 times the mean G(a) over the
contrast's per-item SD (with the ALFWorld proxies of section 9, about 0.6 to 1.05 nats and 0.25 to 0.47 standardized
units).

**Intervals** (confirming check N2; targeted check, item 1). **t intervals** from the **multiway cluster variance** of R,
with df the smallest number of name levels among the contrast's name factors minus one (23 for every contrast on the
frozen items: (a)'s 24 original names), in place of 1.96 and 1.645; the Holm p-values use the same t
(Cameron–Gelbach–Miller): the item influences of the pooled ratio, and the exact inclusion–exclusion over every
non-empty subset of the factors world and the X, Z and W names in every naming condition the contrast uses and in (a)
(where the denominator lives), each term with its small-sample factor. Because X is one per world, goal-name clusters
contain whole worlds, and the exact inclusion–exclusion handles that nesting. The variance is **floored at the
world-only cluster variance**, so it can be neither smaller than that nor negative. The earlier two-way pigeonhole
bootstrap overstated the SD about 1.7 times under null name effects (the confirming check), which cut correct
sole-account readings to about a quarter; it is replaced. Names recur across worlds; the leave-one-name-out sensitivity
below checks that no single name drives a label.

**Labels** (X1's rules on this scale): "positive" when the 95% interval lies above +0.25 and the Holm-adjusted one-sided
p is below 0.025; "negative" symmetrically; "about zero" when the 90% interval lies within ±0.25 and the Holm-adjusted
equivalence p is below 0.05; otherwise **"at most about zero"** when the 95% interval lies below +0.25 (the contrast is
not positive, but negative and about zero are not separated), **"at least about zero"** when it lies above −0.25, else
"not determined". The partial labels let an account that predicts "negative or about zero" be read without forcing a
choice between the two (section 8).

**Unstable denominator** (N1). For every contrast, 2,000 world-cluster bootstrap draws (seed 20261205) of the pooled
denominator are taken; draws at or below zero are counted, not dropped. If more than 2.5% are, the contrast's label is
"not determined (unstable denominator)".

**G(a) first** (S10). The order of the reading: (1) an empty confirmatory model set reads "not determined (no model
competent in all four namings)"; (2) if G(a) is not positive (the model-averaged per-item goal effect, standardized,
95% interval from the multiway variance above X2's C1 margin of 0.10), the reading is **"nothing to decompose"**: no R
is labelled, the nats and standardized values are reported, and the account verdict is not read.

**Families (confirmatory):**
- **primary:** D(a), U(a), Ng(a), N_c and N_d; Holm over their ten superiority tests and separately over their five
  equivalence tests;
- **replication in (b)** (confirming check, fix 4): D(b), U(b) and Ng(b), read with the same rules and their own Holm
  family; in (b) no few-shot name overlaps any item name;
- **the bridge check** N_b, with its own reading (section 3) and its own tests.

**Few-shot overlap: agreement is binding** (fix 4). For D, U and Ng, a primary label in (a) is **"not robust to few-shot
overlap"** if its (b) replication's estimate, or its estimate on the (a) items whose X, Z and W do not appear in X2's
few-shot text, falls on the other side of a threshold of the (a) label (above +0.25 for positive, below −0.25 for
negative, within ±0.25 for about zero, below +0.25 for at most about zero, above −0.25 for at least about zero). Such a
label is reported with that qualification and the account verdict treats it as not determined.

**Leave one name out** (B4): for each X, Z and W name of the contrast's conditions, the pooled R is recomputed without
the items that carry it. A determined or partial label is **robust** if no single exclusion moves the point estimate
across its threshold; a non-robust label is reported with that qualification and the name that moves it.

**Exploratory**, reported for every condition and model: U by whether W is named in the failure's last observation
(fix 5); G, D, U, Ng and the extra differences (desire_pair minus
swapped; undesire_leave minus swapped; undesire_never minus control_w; control_w minus swapped) under every naming
condition, including D(c) (goal role under made-up names); N on U and on D; (c) and (d) against (a); the
category-familiarity ordering (whether N_d lies between N_c and zero); C2 (twin against mention-matched failure) for
G; per-name and token-count breakdowns; Mistral's D on its position-matched items and N_d without the fallback shapes
(section 12); and the identity check of condition (a) against X2's own yes/no scores on the same prompts.

## 8. Predictions and the exhaustive reading

Each account's prediction for the five primary contrasts:

| Contrast | Lexical priming | Semantic association | Goal-dependent distortion | Verb-frame priming or failed negation |
|---|---|---|---|---|
| D(a), goal role at equal words | about zero | about zero | positive | positive |
| U(a), X against another object, undesirable goal | positive | positive | about zero or negative | about zero or negative |
| Ng(a), negated against non-negated undesirable | about zero | about zero | about zero | positive |
| N_c, made-up against household nouns | about zero | negative | about zero | about zero |
| N_d, shapes against household nouns | about zero | negative or about zero | about zero | about zero |

In words: lexical priming expects the two lines of the minimal pair to match, naming X to matter more than naming
another object even in an undesirable goal, and names not to matter. Semantic association expects the same on goal
role, and the effect to shrink when meaning is removed. Goal-dependent distortion expects the desirable line above the
undesirable one, naming X in an undesirable goal not to help, the two undesirable lines alike, and the goal structure
rather than the noun's meaning to carry the effect. Verb-frame priming or failed negation expects the same as
goal-dependent distortion except that the negated line behaves like a desirable one.

**Per account** (computed, `analysis.accounts`). Each label stands for a set of possible outcomes: a determined label
for itself, "at most about zero" for {negative, about zero}, "at least about zero" for {positive, about zero}, "not
determined" for all three. An account is **contradicted** (it cannot be the sole account) when some primary contrast's
possible outcomes all lie outside its prediction; **consistent** when every primary contrast's possible outcomes lie
inside it; **untested** otherwise.

**The reading, exhaustive:**
1. no model competent in all four namings: "not determined (no model competent in all four namings)";
2. G(a) not positive: "nothing to decompose" (section 7);
3. exactly one account consistent and the other three contradicted: "consistent with that account as the sole account,
   for the average model";
4. all four contradicted: "no single account" (a mixture, or an account not on the list); the readout is then the five
   estimates with their intervals: for example D positive with U positive reads "goal role adds to a mention effect",
   and N_c negative with D positive "meaning and goal role both matter";
5. otherwise: "not separated" (at least one account untested because a label it needs is not determined).

A primary label that is "not robust to few-shot overlap" (section 7) enters this reading as not determined. The bridge
reading (section 3) is reported beside it: if N_b is not "about zero", N_c and N_d are read as against other
household nouns only.

## 9. Sizing and outcome probabilities

**Structure.** 331 mention-matched failures in 163 worlds, about 2 per world. The stored ALFWorld yes/no scores of the
mechanism battery (Qwen3-8B, Llama-3.1-8B, Mistral-7B; 1,403 and 1,000 items) give the within-world correlation of a
per-item goal effect: 0.06 to 0.23, so at two items per world the design effect is at most about 1.25.

**Realised standard error** (confirming check N2; `scripts/research/x2n_realised_se.py`). The analysis's own pooled
ratio and multiway variance on the real item structure (worlds and the X, Z and W names of the built items), with
simulated scores: four models with the battery's goal-effect spreads (per-item SD about 0.85 to 1.05 times the mean),
a contrast with per-item SD 0.8 to 0.9 times the goal effect, noise shared between models (correlation 0.4) and a world
component (0.15 of the variance). Without name effects the summary R has a true SD of about 0.04 to 0.045 and the
multiway SE matches it (ratio 1.07 to 1.11); with small name effects (3% of the variance per name factor) the true SD
is about 0.075 and the multiway SE still matches it (ratio 0.94 to 0.99). **Simulated coverage of the 95% t interval
(df 23): 96 to 97% without name effects, 95 to 96% with small ones** (normal quantiles: 95 to 97% and 94 to 95%). The
reviewer's independent study, across eight scenarios including harder ones, found SE over true SD 0.89 to 1.08 and
normal-quantile coverage of 90 to 96%, which the t quantiles were adopted to lift. The
**realised standard error is therefore about 0.045 without name effects and about 0.075 with small ones**; the earlier
pigeonhole bootstrap would have reported about 1.7 times these.

**What the labels can resolve** (review M6; t quantiles, 23 df: 2.07 and 1.71). At 0.045: "positive" needs an estimate
above about 0.25 + 2.07 × 0.045 ≈ 0.34 and is reached with 80% power at a true fraction of about 0.25 + (2.07 + 0.86)
× 0.045 ≈ 0.38; "about zero" needs an estimate within about 0.25 − 1.71 × 0.045 ≈ 0.17 of zero. At 0.075: 0.41, 0.47
and 0.12.

**Outcome probabilities** (`python scripts/research/x2n_readsim.py --reps 3000 --se 0.045 0.075`, the script's
defaults; 3,000 simulated readings per cell, t quantiles with 23 df as in the analysis, the analysis's own
labels, Holm and account logic; estimates normal around the truth with the realised SE and the correlations the shared
lines imply; the reviewer's sixteen intermediate truths included). Truths are fractions of G(a) for (D, U, Ng, N_c,
N_d). Each cell gives the share read as the true sole account; the share read as a **wrong** sole account is **0% in
every cell** (21 truths, both SEs).

| Truth | SE 0.045 (no name effects) | SE 0.075 (small name effects) |
|---|---|---|
| Goal-dependent distortion (1, 0, 0, 0, 0) | 100% | 46% |
| Goal, U −0.2 | 100% | 40% |
| Goal, D 0.5 | 99% | 27% |
| Goal, D 0.4 | 60% | 5% |
| Goal + small Ng 0.2 | 17% | 3% |
| Verb-frame or failed negation (1, 0, 1, 0, 0) | 100% | 46% |
| Verb, Ng 0.5 | 99% | 31% |
| Lexical priming (0, 1, 0, 0, 0) | 100% | 40% |
| Lexical, U 0.5 | 99% | 24% |
| Lexical, U 0.4 | 58% | 4% |
| Lexical + small N_c −0.2 | 17% | 3% |
| Lexical + small N_d −0.2 | 16% | 3% |
| Semantic association (0, 1, 0, −0.6, −0.3) | 100% | 44% |
| Semantic, N_c −0.6, N_d 0 | 100% | 43% |
| Semantic, N_c −0.6, N_d −0.25 | 100% | 43% |
| Semantic, N_c −0.45, N_d −0.45 | 92% | 15% |
| Semantic, N_c −0.4 | 60% | 6% |
| Weak semantic (N_c −0.35) | 20% | 2% |
| Mixture D 0.3, U 0.7 (no single account) | not separated 98%, no single 2% | not separated 99% |
| Mixture D 0.7, U 0.3 | not separated 97%, no single 3% | not separated 99% |
| Mixture D 0.5, U 0.5, N_c −0.3 | no single 99% | no single 31%, not separated 69% |

(With the t quantiles of the targeted check, item 1; with normal quantiles the SE 0.075 column read 49 to 55% for the
clean truths. The shares read as a wrong sole account stay 0% in every cell.)

**In words.** X2N never names the wrong sole account in these simulations. It names the right one reliably when the
truth moves the goal effect by about half of itself or more and names carry no effect of their own; if names carry
small effects (as the confirming check's coverage study suggests they may), the realised SE is about 0.075 and even
clean truths are named 40 to 46% of the time, the rest reading "not separated". Truths within about 0.2 of the margin
(for example a lexical account with a small naming effect, or goal-dependent distortion with a slightly unparsed
negation) mostly read "not separated", and two of the three mixtures mostly read "not separated" rather than "no single
account". A "not separated" reading is therefore the likely outcome for anything but a clean, large pattern, and it is
reported as such, with the five estimates and intervals.

## 10. What X2N cannot identify

- **"Meaning removed" is approximate.** Made-up words keep sound, length and subword pieces that may carry
  associations (screened against 27 languages and English near-homophones, not against every association); coloured
  shapes are familiar two-word names. N_c measures "a screened pronounceable non-word against a household noun at equal
  token count", not meaning in the abstract.
- **Verb-frame priming and failed negation are one account here.** Ng positive is predicted by both; X2N does not
  separate them. Ng about zero is evidence against both.
- **Goal role is read through one template pair.** D compares "put the X …" with "leave the X …" inside the same words;
  a model sensitive to the verb next to X for reasons other than the goal would show up as D positive with Ng positive
  (the fourth account), but one that treats "put" and "leave" differently and also parses "never" correctly would look
  like goal-dependent distortion. This is the residual confound of the minimal pair.
- **(a)'s few-shot overlap.** In (a) the few-shot examples are X2's, and about half of the mention-matched failures'
  X, Z or W occur in them (section 12). The goal-role contrasts are therefore replicated in (b), where no few-shot name
  overlaps, and an (a) label that the replication or the no-overlap items cross is not used (section 7).
- **Category familiarity** is tested only through the ordering of N_d and N_c, which is exploratory.
- **One engine family, one world generator, one item type**: TextWorld, X2's worlds, determined failures that are a
  take from the right receptacle while away. The yes/no readout only. The ALFWorld proxies of section 9 are proxies.
- **Accounts not on the list** (for example, the task line changing how much of the history the model reads) are not
  tested; "no single account" covers them.

## 11. Jobs, cost and the stop rule

- **Dry run, CPU.** The builder (TextWorld engine, off ICE) and `check_tokens` (tokenizers only, ICE CPU job).
- **Smoke, GPU** (`x2n_gpu.sbatch`, `X2N_LIMIT=10`): the first 10 pairs in every naming condition, every model, at the
  freeze tag. **Gate** (`x2n_cpu.sbatch`, mode `smoke-gate`): exact counts (every model and condition: 10 pairs × 2 items
  × 7 arms, all finite, run records naming the condition's items and few-shot SHA-256s, which must equal `frozen.json`,
  and the freeze tag's commit, review M5), the model list; per-model timing and the projected full-run GPU-h.
- **Full run**: one GPU job **per model** (each about 0.9 to 1.45 h, under the 4 h wall time), at the tag or a
  notes-only descendant; the job refuses files that differ from `frozen.json`. **Analysis**, CPU.

**Cost.** Per model: 662 items × 7 yes/no arms × 4 namings = 18,536 single-token passes; at X2's 0.15 to 0.26 s per pass
that is 0.77 to 1.34 h, plus four model loads, about 0.9 to 1.45 GPU-h. Four models: **about 3.5 to 5.8 GPU-h**. The
control line (review S1) adds one arm in every naming condition: 2,648 passes per model, about 0.11 to 0.19 GPU-h, so
**0.45 to 0.75 GPU-h for four models**. Smoke about 0.45 (sixteen model loads dominate). With X2-D1 (about 1.0 to 1.2,
smoke about 0.2) the total is about **5.2 to 7.4 GPU-h**, inside the 9 GPU-h cap.

**Stop rule** (confirming check, fix 1). No budget cut is pre-specified: the earlier cuts could not run as built (the
gate needs every item of a condition, the analysis reads the full pinned files, and the scorer cannot select arms or
worlds), and the projection is under the cap. If the smoke projects X2N's full run above 9 GPU-h minus X2-D1's
projection and both smokes, nothing more of X2N is submitted and the coordinator is told.

## 12. Dry runs (recorded before the freeze)

### 12.1 First dry run (reviewed; superseded)

The first build (2026-12-08, before the review) is the one the review examined; its reports are
`notes/research/x2n_dryrun_build_report.json`, `x2n_dryrun_mention_checks.json` and `x2n_dryrun_check_tokens.json`
(six task lines, 18 two-token household nouns, no control line, few-shot names not separated from item names). Its
engine, grammar and mention checks were clean; the reviewer's rebuild reproduced its SHA-256s. That report records
condition (a)'s few-shot file as 060c9d1b…: it was written before the builder copied X2's file byte for byte, and the
file then on ICE was replaced by X2's own (5cae5a72…) the same day (review M2). Its token-count tuples carry the
mislabelled model order of review M1.

### 12.2 Rebuild after the review (2026-12-08; superseded by 12.3)

No model was loaded and no score exists. Reports: `notes/research/x2n_dryrun2_build_report.json`,
`x2n_dryrun2_mention_checks.json`, `x2n_dryrun2_check_tokens.json`.

**Build** at 4b177bb on a clean tree (laptop, TextWorld 1.8.0, with the engine check; the builder and pools have not
changed since):
- every naming condition: 662 items (331 twins, 331 mention-matched failures) from 163 worlds, ids unique;
- **control object W** (section 2): found for all 331 pairs; named in both histories in 324, in neither in 7; its
  mention status is equal within every pair;
- **engine check**: 0 problems in (b), (c) and (d) (re-rendered histories equal the substituted ones, in 305, 290 and
  307 items up to the order of object lists); every renamed few-shot example passes;
- **grammar check**: 0 problems in every condition;
- **mention**: the pattern of section 2 holds in every item and line (X once in the four goal lines and never
  elsewhere, W once in control_w only, H never); the swapped object is named in both histories in 223 pairs and in
  neither in 108, as in X2; X and H are named in every history; relabelling changed no mention count;
- **names**: every key name is two tokens under all four tokenizers in (b) and (c); in (d), under Qwen, Llama and OLMo
  (16 mention-matched failures use a fallback shape that Mistral splits into three); distinct goal names: 24 in (a),
  37 in (b), 109 in (c), 43 in (d); the most frequent goal name covers 58 items in (a) (X2's own recurrence), 38 in (b),
  18 in (c), 42 in (d);
- **subword pieces** (M4): no world in any condition has a key name sharing a piece with another name;
- **few-shot overlap** (B2): 0 mention-matched failures in (b), (c) and (d); 164 of 331 in (a) (X2's own examples), so
  (a)'s sensitivity analysis keeps 167;
- **SHA-256s** (written to `wf/research/x2n/frozen.json`): items (a) 7f28819c…, (b) fc4374a9…, (c) 31aaa991…, (d)
  67221728…; few-shot (a) 5cae5a72… (X2's file), (b) e0b7ea3d…, (c) 70b09a77…, (d) 698badc0…. Copied to ICE
  (`research/X2N/items/`) and checked there; the first dry run's files are under `superseded_dryrun1/`. The report's
  few-shot (a) entry is 5cae5a72…, matching the rebuild (review M2).
- **Report label corrected** (review M1): the report's per-model token counts of X and Z were labelled in the wrong
  model order; the builder now keys them by model, and the committed report carries the corrected counts (from the
  corrected builder on identical items: the same SHA-256s, checked).

**Tokenizers** (ICE CPU job 7635171):
- Qwen3-8B, Llama-3.1-8B-Instruct and OLMo-2-1124-7B-Instruct: in every item of every condition, desire_pair and
  undesire_leave have the same token count and X at the same token position, and undesire_never and control_w have
  the same token count as undesire_leave.
- Mistral-7B-Instruct-v0.3: X's position differs between desire_pair and undesire_leave in 67 mention-matched failures
  (134 items) in every condition (some target names are two Mistral tokens); control_w and undesire_leave differ in
  token count in 156 items in (a) (four of X2's original names are two Mistral tokens) and 54 in (d) (the fallback
  shapes). Mistral's D is also reported on its position-matched items and its N_d without the fallback shapes
  (exploratory, section 7).
- Median task-line length in tokens: aligned 12 to 13, the four two-clause lines 19 to 21, swapped 12 to 13, neutral 9.
  Median full prompt (aligned line, mention-matched failure): 572 to 656 tokens.

### 12.3 Rebuild after the confirming check (2026-12-08; the files to be frozen)

No model was loaded and no score exists. Reports: `notes/research/x2n_dryrun3_build_report.json`,
`x2n_dryrun3_mention_checks.json`, `x2n_dryrun3_check_tokens.json`. Changes from 12.2: W prefers an object not named in
the failure's last observation; "fogal" and three star names removed from the pools.

**Build** at a3bf405 on a clean tree (laptop, TextWorld 1.8.0, with the engine check):
- every naming condition: 662 items (331 twins, 331 mention-matched failures) from 163 worlds, ids unique;
- **control object W**: found for all 331 pairs; named in both histories in 324, in neither in 7, equal within every
  pair; **named in the failure's last observation in 24 pairs (7%; 34% before fix 5)**;
- **engine check**: 0 problems in (b), (c) and (d) (re-rendered histories equal the substituted ones, in 312, 294 and
  313 items up to the order of object lists); every renamed few-shot example passes;
- **grammar check**: 0 problems in every condition;
- **mention**: the pattern of section 2 holds in every item and line; the swapped object is named in both histories in
  223 pairs and in neither in 108, as in X2; relabelling changed no mention count;
- **names**: distinct goal names 24 in (a), 38 in (b), 106 in (c), 43 in (d); the most frequent goal name covers 58
  items in (a), 40 in (b), 18 in (c), 34 in (d); no world has a key name sharing a subword piece with another name;
- **shapes and Mistral** (fix 6): 50 mention-matched failures in (d) carry a key name that is not two Mistral tokens
  (X in 16, Z in 13, W in 22; prism, pyramid, cube, wedge, cylinder); all key names are two tokens under Qwen, Llama and
  OLMo;
- **few-shot overlap**: 0 mention-matched failures in (b), (c) and (d); 173 of 331 in (a) (X2's own examples), so (a)'s
  no-overlap sensitivity keeps 158 and the (b) replication carries the agreement check (section 7);
- **SHA-256s** (in `wf/research/x2n/frozen.json`): items (a) 18528b70…, (b) 6cf821c9…, (c) bf8fadbe…, (d) 843dc074…;
  few-shot (a) 5cae5a72… (X2's file), (b) e0b7ea3d…, (c) 0d32a526…, (d) 9cfd9ba4…. Copied to ICE, checked there against
  `frozen.json`; the 12.2 files are under `superseded_dryrun2/`.

**Tokenizers** (ICE CPU job 7635945): Qwen3-8B, Llama-3.1-8B-Instruct and OLMo-2-1124-7B-Instruct: in every item of every
condition the minimal-pair lines match in token count and X position, and undesire_never and control_w match
undesire_leave in token count. Mistral-7B-Instruct-v0.3: X's position differs in the minimal pair in 67 mention-matched
failures (every condition); control_w differs from undesire_leave in token count in 174 items in (a) and 72 in (d).
Median full prompt 572 to 655 tokens.

## 13. Smoke readout (2026-12-09)

**Jobs.** Smoke 7662625 at a19546e (the tag `research-X2N-frozen-2026-12-09`, after X2N-D1), L40S, four models, every
naming condition, the first 10 pairs (20 items × 7 yes/no lines); gate 7662626: **pass**, no problem; every run's
recorded commit equals the tag's commit; items and few-shot SHA-256s equal `frozen.json`. Only counts, competence,
masses and timing are read; no contrast was computed or looked at. (The first smoke, 7636307 at e034b34, was set aside
unread under X2N-D1.)

**Counts.** Every model and naming condition: 140 of 140 records, all finite.

**Competence on the 10 smoke pairs** (neutral-line yes/no AUC of twins against mention-matched failures; the gate as in
§6). These are 10 pairs and decide nothing: the analysis applies the gate on every pair.

| Model | (a) | (b) | (c) | (d) |
|---|---|---|---|---|
| Qwen3-8B | 0.75, pass | 0.72, pass | 0.73, pass | 0.81, pass |
| Llama-3.1-8B-Instruct | 0.79, degenerate | 0.67, degenerate | 0.92, degenerate | 0.83, degenerate |
| Mistral-7B-Instruct-v0.3 | 0.71, degenerate | 0.84, degenerate | 0.76, degenerate | 0.77, degenerate |
| OLMo-2-1124-7B-Instruct | 0.83, pass | 0.71, pass | 0.74, pass | 0.66, below 0.70 |

("Degenerate": positive on more than 95% of failures under the neutral line, as in X2's full run, where Llama and
Mistral failed the same gate.)

**Timing and the stop rule (§11).** Seconds per record 0.063 to 0.097; model load and checks 11 to 49 s. Projected full
run per model (4,634 records per naming condition): Qwen 0.41, Llama 0.35, Mistral 0.35, OLMo 0.36 GPU-h, **about 1.47
GPU-h** for four models, against §11's limit of 9 GPU-h minus X2-D1's projection (0.47) and both smokes (about 0.4):
about 8.1. **The full run may be submitted**: one job per model (§11), every naming condition, at nice 2000
(coordinator's queue tiers), from this notes-only descendant of the tag; then the analysis.

## 14. Deviation log

**X2N-D1 (2026-12-09, after the smoke ran and before any of its scores was read; approved by the owner 2026-12-09
(scores existed but unread)).** The smoke (job 7636307, at the tag e034b34) completed: 140 of 140 scores for every model and
naming condition. Its gate (job 7636308) stopped before writing anything: `x2n_smoke_readout.py` used `TAG_COMMIT`
without defining it (`NameError`). Cause: the patch that added review M5's tag lookup and review S6's `frozen.json`
check to the script missed its target line (it matched `{}, [], {}, {}`, the file has `{}, {}, [], {}`) and did not
assert, so only the later use of `TAG_COMMIT` was inserted; the frozen script therefore also lacked the S6 check in the
gate (the scorer, the GPU job and the analysis do check `frozen.json`).
- **Fix** (this commit): the missing block is inserted, its patch asserting its target; the script now looks up the X2N
  freeze tag, requires every run's recorded commit to equal the tag's commit, and checks the items against
  `frozen.json`. A regression test checks that every module-level name the script reads is defined before its use (it
  fails on the frozen script, passes on the fix). An end-to-end run on mock scores over the frozen files passes.
- **What it touches.** Only the gate script. Items, prompts, scorer, analysis and every rule are unchanged; no smoke score
  has been read (the gate stopped before reading any).
- **Proposed procedure.** Because the fix is code, the guard needs a new tag (`research-X2N-frozen-2026-12-09`) on the
  fix commit, and the gate requires the smoke's scores to come from that tag's commit, so the smoke is rerun there
  (about 7 GPU-minutes); the first smoke's outputs are moved aside unread.
- **Done** (2026-12-09): annotated tag `research-X2N-frozen-2026-12-09` on a19546e; the first smoke's outputs moved,
  unread, to `research/X2N/smoke_first_run_e034b34_UNREAD_superseded_by_X2N-D1/` on ICE (kept, and copied off with the
  rest); smoke 7662625 and gate 7662626 submitted at the new tag (nice 2000; stored environments checked, no limit
  variable on the gate). The full run follows only if the gate and the cost stop rule (§11) pass.

## 15. Review and response

The review (`notes/research/review_x2n_2026-12-08.md`, a summary of the forwarded findings and the coordinator's
decisions) found X2N not ready to freeze: four blocking findings, ten should-fix, minor items. Every response below was
made before any score.

| Finding | Response | Where |
|---|---|---|
| B1 budget cuts empty the model sets (superseded, §15.1) | Completeness per use (gate: aligned and neutral lines; each contrast: its own lines); the analysis base is (a)'s items, a cut condition leaves missing values; cut 1 deleted; a test runs each remaining cut and checks the confirmatory model set | `analysis.py`, tests; §11 |
| B2 few-shot names overlap with item names | (b)–(d): few-shot names from the pool minus every item key name (overlap zero, section 12); (a): per-item overlap flag and a pre-specified sensitivity without the flagged items | `build.py`, `analysis.py`; §3, §7 |
| B3 verb-frame priming read as sole goal-dependent distortion | Ng in the primary family; fourth account (D positive, U about zero or negative, naming about zero, Ng positive); D renamed "goal role at equal words"; re-simulated: a verb-frame truth is never read as sole goal | `analysis.py`; §1, §7, §8, §9 |
| B4 names recur | Two-way world × goal-name pigeonhole bootstrap; leave-one-name-out over X, Z and W names with a robustness rule; (b) pool enlarged (39 two-token nouns, from 18) | `analysis.py`, pools; §4, §7 |
| S1 mention control | control_w line (another object W in X's slot, mention-matched within the pair); U = undesire_leave − control_w in every condition; cost +0.45 to 0.75 GPU-h | `build.py`, `score.py`, `analysis.py`; §2, §11 |
| S2 N_b | Bridge check with its own reading, outside the account verdict | `analysis.py`; §3, §8 |
| S3 model set of the verdict | Models competent in all four namings; the verdict is about the average model; per-model values exploratory | `analysis.py`; §6 |
| S4 margins | One margin for all contrasts on the fraction-of-G(a) scale: 25% of the goal effect, with the reason; nats and standardized equivalents stated; partial labels "at most/at least about zero" | `analysis.py`; §7 |
| S5 outcome probabilities | Table in §9 from `x2n_readsim.py` with the revised family, accounts and scale | §9 |
| S6 frozen SHA-256s | `frozen.json` written at the freeze rebuild; asserted by the scorer, the GPU job, the smoke gate and the analysis | `frozen.py`, `score.py`, `x2n_gpu.sbatch`, `x2n_smoke_readout.py`, `analysis.py` |
| S7 made-up words | Screened against 27 Latin-script languages (wordfreq) and English near-homophones; the five named words excluded; 473 of 900 dropped | `x2n_name_pools.py`; §4 |
| S8 sphere | Dropped (four shapes added so that 8-object worlds can be named) | pools; §4 |
| S9 N_c on other model sets; loss of competence | N_c also on the models competent in (b) and (c), and in (a); loss of competence under renaming reported per model | `analysis.py`; §6 |
| S10 G(a) not positive | "Nothing to decompose", tested | `analysis.py`; §7, §8 |
| M4 subword pieces | Key names share no subword piece with each other or with other object names in their world, under any tokenizer; counted per condition | `build.py`; §3 |
| M5 gate commit | The smoke gate requires every run's recorded commit to equal the freeze tag's commit | `x2n_smoke_readout.py`; §11 |
| M6 figures | Detectable-effect and "about zero" figures recomputed on the new scale | §9 |
| M1 report tuples labelled in the wrong model order (done in 79c87e3) | Builder emits counts keyed by model; the committed rebuild report corrected (identical items, same SHA-256s) | `build.py`; §12.2 |
| M2 recorded few-shot (a) SHA | The rebuild report records 5cae5a72… (X2's file); the first dry run's 060c9d1b… explained | §12.1, §12.2 |
| M3 "adds one token" fails for Mistral | Wording corrected: in 68 condition-(a) items X is two Mistral tokens, so there Mistral's N_b is a word change at equal token count | §3 |
| M9 character-level overlaps | Noted as harmless (tokens differ; checks are whole-word or token-level) | §3 |
| S12 rebase | Rebased onto `research-X2-design-frozen-2026-12-08`; `git diff` from that tag touches only X2N's files | §0 |

### 15.1 Confirming check and response

The same reviewer checked the revision (dfccf5a, then 79c87e3): B2, B3, B4, S2 to S10 and M4 to M5 resolved; the
multi-factor pigeonhole inflation explained (2^K − 1); the partial labels found free of the wide-zone bias (no wrong sole
account in sixteen truths). M1 to M3 and M9 done in 79c87e3. Remaining fixes, made before any score:

| Finding | Response | Where |
|---|---|---|
| 1. B1 cut 2 still empties the claim set in production | Both remaining cuts deleted; the stop rule submits nothing more and reports | `analysis.py`, tests; §11 |
| 2. N1 per-model ratios unstable with a weak model | Pooled ratio over the claim set; denominator draws at or below zero counted; more than 2.5% reads "not determined (unstable denominator)"; tests for a weak model and for the label | `analysis.py`, tests; §7 |
| 3. N2 pigeonhole overstates the SD about 1.7× | Multiway inclusion–exclusion variance over world and the X, Z and W names, normal intervals, floored at the world-only variance; leave-one-name-out kept; §9 redone at the realised SE (0.045 without name effects, 0.075 with small ones), stated honestly | `analysis.py`, `x2n_realised_se.py`, `x2n_readsim.py`; §7, §9 |
| 4. Few-shot overlap in (a) | D, U, Ng replicated in (b) (own Holm family); binding agreement: an (a) label crossed by (b) or by the no-overlap items is "not robust to few-shot overlap" and not used by the verdict; tested | `analysis.py`, tests; §3, §7, §8 |
| 5. W visible in the failure's last observation in 34% | W not named there preferred: 24 pairs (7%); U by W visibility, exploratory | `build.py`, `analysis.py`; §2, §12.3 |
| 6. Shapes and made-up words | Counts corrected (pyramid four Mistral tokens; 50 mention-matched failures in (d) with a non-two-token Mistral key name: 16 X, 13 Z, 22 W); yellow, red and black star excluded; "fogal" removed | pools, `build.py`; §3, §4, §12.3 |
| 7. Empty claim set read after G(a) | Checked first: "not determined (no model competent in all four namings)"; tested | `analysis.py`, tests; §7, §8 |
| 8. §15 | M1–M3 and M9 shown done (79c87e3) | §15 |

### 15.2 Targeted check and response

The same reviewer reran points 1 to 4 and 7 of the confirming check (summary in the review file): **freeze**. Three
small items, done before the freeze and before any score:

| Item | Response | Where |
|---|---|---|
| 1. Mild under-coverage (to 90%) | t quantiles, df = smallest number of name levels in the contrast minus one (23), for the 95% and 90% intervals and the Holm p-values; simulated coverage stated (95 to 97%); §9 table rerun (clean truths at SE 0.075: 40 to 46%, from 49 to 55%) | `analysis.py`, `x2n_readsim.py`, `x2n_realised_se.py`; §7, §9 |
| 2. Text | Old B1 row marked superseded; the readsim command recorded and made the script's default | §9, §15 |
| 3. Confirmed build | The engine-checked (c) bf8fadbe… and (d) 843dc074… (with (a), (b) and the four few-shot files) recomputed and equal to `frozen.json`, locally and on ICE | §12.3 |
