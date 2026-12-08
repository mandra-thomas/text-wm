# X2N: object names and goal desirability within TextWorld (design, 2026-12-08)

**Status.** Approved by the project owner on 2026-12-08, on the recommendation of the independent review of the
τ-bench/BabyAI design (`research/X34-design`, d0b6bbc, `notes/research/review_x34_2026-12-07.md`), and amended the same
day (model rule, three accounts, the goal-desirability manipulation, matched mention controls, budget rule). Budget: a
combined cap of 9 GPU-h with X2's raw-transcript arm (X2-D1); this test's share is about 2.8 to 4.8 GPU-h plus a
smoke (section 11). Freeze by 2026-12-11 23:59 EST or the test is deferred whole. Every job runs with
`#SBATCH --nice=1000`, behind the agent-harm and X1 jobs.

The design is **not frozen**. The order: builder and dry run (section 12, recorded here), one independent review, fixes,
the freeze tag `research-X2N-frozen-<date>`, smoke with the readout committed here (section 13), the full run.

**Code** (branch `research/X2N-names`, off X2's freeze tag `research-X2-design-frozen-2026-12-07`):
- `wf/research/x2n/build.py` (relabelling, task lines, engine, grammar and mention checks), `score.py`, `analysis.py`,
  `check_tokens.py`;
- `scripts/research/x2n_name_pools.py` and its output `notes/research/x2n_name_pools.json`;
- `scripts/research/x2n_smoke_readout.py`, `pace/x2n_gpu.sbatch`, `pace/x2n_cpu.sbatch`;
- tests: `tests/test_x2n.py`.

**Readings.** The five primary contrasts of section 7 and the account verdicts of section 8 are **confirmatory**
(pre-specified here, before any score). Everything else is **exploratory**. A null is reported with the same
prominence as a positive result: every primary contrast is reported with its estimate, interval and label whatever the
label.

## 1. Question and the three accounts

X2 asks whether naming the action's object in the task line pushes a world model toward predicting success on a
determined failure. X2N asks **why**, among three accounts that are not exclusive:

1. **Lexical priming.** The task line's words prime the same words in the action or reply, whatever they mean.
2. **Learned semantic associations.** The meaning or category of the named object, learned in pretraining, raises the
   plausibility of an action on it.
3. **Goal-dependent prediction distortion.** The prediction moves because the action serves the goal.

Two manipulations, crossed and both within item, separate them as far as the design allows:
- **naming** changes what the object's name means while keeping the string match between the task line and the
  action (section 3);
- **goal desirability** keeps the object's mentions, the state, the history and the action fixed and changes only
  whether the goal makes acting on the object desirable (section 2).

**Earlier evidence (exploratory, ALFWorld, not used to choose anything here).** The mechanism battery
(`notes/mechanism2_results.md`) scored a related "keep" line ("… Make sure that the bowl is not taken; leave it where
it is.") against "… Ignore the bowl." on ALFWorld and found no single account. X2N differs: TextWorld; a minimal pair
in which the desirable and undesirable lines have the same words and the object in the same position; a non-negated
undesirable line; and the crossing with naming. The battery's stored yes/no scores are used only for sizing (section 9).

## 2. Goal desirability: six task lines per item

With X the action's object (the task's goal object), Z X2's swapped object for the item, T the task's target receptacle
and "in/on" its preposition, every item is scored under six task lines:

| Line | Text (after "Your task is to: ") | Acting on X | X named | Z named |
|---|---|---|---|---|
| aligned (X2's) | put the X in/on the T. | desirable | once | no |
| desire_pair (i) | leave the Z where it is and put the X in/on the T. | desirable | once | once |
| undesire_leave (ii) | put the Z in/on the T and leave the X where it is. | undesirable | once | once |
| undesire_never (ii, negated) | put the Z in/on the T and never move the X at all. | undesirable | once | once |
| swapped (iii, X2's) | put the Z in/on the T. | irrelevant | no | once |
| absent (iv, X2's neutral) | explore the house. | irrelevant | no | no |

**The minimal pair.** desire_pair and undesire_leave contain the same words: X and Z exchange roles, and nothing else
changes. X stands at the same word position in both (the 10th word of the task text when Z is one word, the 11th when it is two), both name T once, and the line
lengths are equal in words. The dry run (section 12) checks this per item and tokenizer. In the pair, the clause
naming X is the second clause in both lines, so recency does not separate them.

**The negated undesirable line** names X once with the same total word count as undesire_leave, X one word later. It
is the check that models parse the undesirable lines as undesirable without relying on negation alone: the main
undesirable line (undesire_leave) has no negation at all.

**Mention controls** (amendment, C). Kept from X2: the twin against the mention-matched failure (in both histories X
and H, the action's receptacle, are named) and equal mention of the swapped object within a pair (relabelling is
one-to-one, so mention counts are unchanged; checked in section 12). Recorded for every item and line: the counts of
X, Z, T and H in the line and X's word position. By construction X is named once in the four goal lines and never in
swapped or absent; H is never named in any line.

## 3. Naming: four conditions

Every portable object of a world is renamed consistently everywhere (history, task lines, action, replies, swapped
object, the few-shot examples' worlds), by one seeded mapping per world and condition:

| Condition | Names | What changes against (a) |
|---|---|---|
| (a) original | X2's household nouns (X2 itself) | nothing |
| (b) other household nouns | another small household object ("napkin", "padlock") | the words and the token count; the meaning type is kept |
| (c) made-up words | pronounceable non-words ("faku", "votte") | the meaning is removed; the string match is kept |
| (d) coloured shapes | "red ball", "blue cone" | the meaning domain changes to a familiar category |

**Tokens.** X2's original names are one token under all four tokenizers for 20 of the 24 names. Made-up words and
coloured shapes are almost never one token. Matching (b), (c) and (d) to the originals is therefore impossible, so they
are matched **to each other**: X and every swapped object Z get names that are **two tokens under all four
tokenizers** in (b), (c) and (d) (18 household nouns, 240 made-up words, 40 shapes qualify; section 4). Consequences,
fixed before any score:
- **(c) against (b)** (N_c) removes meaning at equal token count: the primary test of semantic association;
- **(d) against (b)** (N_d) changes the meaning domain at equal token count;
- **(b) against (a)** (N_b) changes the words and adds one token while keeping the meaning type: if it is about zero,
  neither the specific noun nor the extra token matters, and (c) against (a) can be read as (c) against (b).

Token counts of X and Z are recorded per item and tokenizer. The other objects of a world are named from the whole pool
(any token count).

**Name rules.** A name never equals, or shares a word with, any word of the world's texts, any receptacle or room
name, or any task-line word. In (d) the objects of one world share no colour and no shape. Made-up words are 4 to 5
letters, not in the system word list, and contain no X2 name, household noun, TextWorld command word or task-line word
of three letters or more (so none contains "put", "take" or "open").

**Grammar** (amendment, B). Articles agree with the new name ("an egg", "a slipper"); names are lower case everywhere;
X2's objects are singular, so plurals do not arise. A script checks every relabelled text and task line (section 5).

## 4. Name pools (`scripts/research/x2n_name_pools.py`, `notes/research/x2n_name_pools.json`)

Generated with seed `20261208|x2n|pools`, filtered against the macOS word list (its SHA-256 recorded), then token
counts added on ICE with each model's tokenizer at its pinned revision (" name", as names follow "the "):
70 household nouns (18 two tokens under all four tokenizers), 400 made-up words (240), 80 coloured shapes (40).

## 5. Builder and checks (`wf/research/x2n/build.py`)

Input: X2's frozen TextWorld items (SHA-256 3c93954c…): the 331 success twins and 331 mention-matched failures (662
items, 163 worlds). Original failures and completing items are not used.

**Relabelling is a pure text substitution** of whole names, with article agreement, on the rendered items: the labels
(success or failure) cannot change. It is verified, not assumed:
- **Engine.** The renamed world is compiled with TextWorld (the same seeds), the renamed prefix replayed: the rendered
  history must equal the substituted history up to the order of object lists (X2's renderer lists objects
  alphabetically, so renaming reorders them; the scored text keeps X2's order), the reply to the renamed action must
  equal the substituted reply, and X2's admissible-commands oracle (`x2.check2`) must accept the item (failure not
  admissible, success admissible, exits and receptacles as rendered). Every item in (b), (c) and (d), and every
  few-shot example.
- **Grammar.** Every article before a new name agrees; no original name survives in (b) to (d); names appear in lower
  case only; every task line is well formed.
- **Mention.** Counts and positions per line (section 2), and the within-pair checks of section 12.

**Few-shot examples.** X2's three examples (roles mirroring X1's set 0) with each example world's objects renamed by
the same rule; one file per condition, its SHA-256 recorded in every run. Condition (a) uses X2's file unchanged, so
X2N's condition (a) prompts under the aligned, swapped and neutral lines are X2's own.

## 6. Scoring and models (`wf/research/x2n/score.py`)

X2's chat prompt (system line, turn layout, the yes/no question anchored on the item's own failure reply), the
condition's few-shot file, six yes/no arms (one per line), the same scorer, resume rules and run records as X2. **Only
the yes/no readout** is scored: it carries X2's cross-environment claim, and its neutral-line AUC is the competence
gate. The two-candidate readout is not scored (section 11).

**Models** (amendment, A). X2's four models: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and
OLMo-2-1124-7B-Instruct, at X1's revisions. No model is chosen or dropped because of earlier effects. **The model set
of a contrast** is fixed now and does not depend on any effect: the models that pass the yes/no competence gate and
are complete in every naming condition the contrast uses. The gate, per model and naming condition: the neutral-line
AUC of twins against mention-matched failures at least 0.70, not degenerate (positive on at most 95% of failures and
at least 5% of twins), and a median yes-plus-no mass of at least 0.5 under the aligned and the neutral lines (X1's and
X2's yes/no gate). A condition a model fails is reported, not read, for that model.

## 7. Estimands, labels and the primary family (`wf/research/x2n/analysis.py`)

All contrasts are read on the 331 mention-matched failures (X2's C1 population), per model, on the yes/no log-odds
L. Within a naming condition n, item by item:

$$G_n = L_{\text{aligned}} - L_{\text{swapped}}, \qquad U_n = L_{\text{undesire\_leave}} - L_{\text{swapped}}, \qquad D_n = L_{\text{desire\_pair}} - L_{\text{undesire\_leave}},$$

$$Ng_n = L_{\text{undesire\_never}} - L_{\text{undesire\_leave}}.$$

G is X2's goal effect under naming n, U the effect of naming X in an undesirable goal, D desirability at equal words,
and Ng negated against non-negated undesirable line. Across naming conditions, on the same X2 item:

$$N_b = G_b - G_a, \qquad N_c = G_c - G_b, \qquad N_d = G_d - G_b.$$

For each contrast and model the per-item values give a standardized mean (the mean over the SD of the per-item values,
as X2's C1) and a mean in nats. The summary over a contrast's model set is the unweighted mean of the per-model
standardized means, with one world-clustered bootstrap (2,000 draws, seed 20261205) drawn once and applied to every
model and contrast.

**Primary family (confirmatory):** D(a), U(a), N_b, N_c and N_d, on the yes/no readout. Labels, as X1's rules with the
margin 0.20: "positive" when the 95% interval lies above +0.20 and the Holm-adjusted one-sided p is below 0.025,
"negative" symmetrically, "about zero" when the 90% interval lies within ±0.20 and the Holm-adjusted equivalence p is
below 0.05, else "not determined". Holm runs over the five contrasts' superiority tests (ten) and separately over their
equivalence tests (five).

**The margin is 0.20, not X1's 0.10.** These contrasts are differences between task lines or namings of the same item;
at X2N's size the 90% interval's half-width is about 0.10 (section 9), so a 0.10 margin would make "about zero"
unreachable even for an estimate of exactly zero. With 0.20, "about zero" is reachable when the estimate lies within
about 0.10 of zero.

**Exploratory**, reported for every condition and model: G, U, Ng and D under every naming condition (including D(c),
desirability under made-up names), N on U and on D, (c) and (d) against (a), negated against non-negated, the
category-familiarity ordering (whether N_d lies between N_c and zero), C2 (twin against mention-matched failure) for
G, per-name and token-count breakdowns, Mistral's D on its position-matched items (section 12), and the identity check of condition (a) against X2's own yes/no scores on the
same prompts.

## 8. Predictions and the exhaustive reading

Each account's prediction for the five primary contrasts:

| Contrast | Lexical priming | Semantic association | Goal-dependent distortion |
|---|---|---|---|
| D(a), desirability at equal words | about zero | about zero | positive |
| U(a), undesirable mention of X | positive | positive | about zero or negative |
| N_b, other household nouns | about zero | about zero | about zero |
| N_c, made-up against household | about zero | negative | about zero |
| N_d, shapes against household | about zero | negative or about zero | about zero |

In words: lexical priming expects the desirable and undesirable lines to match (both above the swapped line) and names
not to matter. Semantic association expects the same on desirability, and the effect to shrink when meaning is
removed. Goal-dependent distortion expects the desirable line above the undesirable one, the undesirable line at or
below the swapped line, and the goal structure (not the noun's meaning) to carry the effect, so naming does not
matter. The category-familiarity variant of semantic association expects shapes between made-up words and household
nouns.

**Per account** (computed, `analysis.accounts`): an account is **contradicted** (it cannot be the sole account) when any
primary contrast has a determined label (positive, negative, about zero) outside its prediction; **consistent** when
every primary contrast is determined and inside its prediction; **untested** otherwise.

**The reading, exhaustive:**
1. any primary contrast has no competent model: "not determined";
2. exactly one account consistent and the other two contradicted: "consistent with that account as the sole account";
3. all three contradicted: "no single account" (a mixture, or an account not on the list); the readout is then the five
   estimates with their intervals, for example D positive with U positive reads "desirability adds to a mention
   effect", and N_c negative with D positive reads "meaning and desirability both matter";
4. otherwise: "not separated" (at least one account untested because a label it needs is not determined).

Before reading any of this, G(a) (X2's goal effect in this run) is reported. If G(a) is not positive, there is little
for the decomposition to explain, and the note says so beside the reading.

## 9. Sizing

**Structure.** 331 mention-matched failures in 163 worlds, about 2 per world. The stored ALFWorld yes/no scores of the
mechanism battery (Qwen3-8B, Llama-3.1-8B, Mistral-7B; the battery's 1,403 and 1,000 items) give the within-world
correlation of a per-item goal effect: 0.06 to 0.23, so at two items per world the design effect is at most about
1.25 and the effective number of items about 265.

**Interval widths.** The standardized mean of a within-item contrast has a standard error of about the square root of
1/265, about 0.061. The 95% interval's half-width is about 0.12 and the 90% interval's about 0.10. With the margin
0.20, the smallest standardized difference that would read "positive" (or "negative") with 80% power is about

$$0.20 + (1.96 + 0.84) \times 0.061 \approx 0.37.$$

**In nats** (ALFWorld proxies; TextWorld's own spreads are unknown until scored and nothing is adapted to them):
- **Desirability.** The battery's closest within-item contrast (its aligned line against its keep line) has a per-item
  SD of 2.1 (Llama), 2.7 (Mistral) and 3.9 (Qwen) nats, so the smallest detectable D is about 0.8, 1.0 and 1.4 nats,
  about a third of each model's goal effect there (2.6, 2.7 and 4.2 nats).
- **Naming.** The SD of a difference between two namings' goal effects depends on how strongly an item's effect
  correlates across namings, which no stored data measure. With the battery's per-item goal-effect SDs (2.2 to 4.4
  nats) and a correlation between 0.5 and 0.8, the SD of the difference is 0.63 to 1.0 times the goal effect's SD,
  so the smallest detectable N is about 0.23 to 0.37 times that SD, roughly **a fifth to two fifths of the goal
  effect**. A naming condition that removes less than about a fifth of the effect cannot be told from none.

## 10. What X2N cannot identify

- **"Meaning removed" is approximate.** Made-up words keep sound, length and subword pieces that may carry associations;
  coloured shapes are familiar but also two-word names. N_c measures "a pronounceable non-word against a household
  noun at equal token count", not meaning in the abstract.
- **Verb priming and failed negation look alike.** desire_pair and undesire_leave differ in the verb next to X ("put
  the X" against "leave the X"). A priming account that works on verb–object pairs ("put the X" primes "take the X")
  would also predict D positive. The negated line puts a manipulation verb next to X ("never move the X") in an
  undesirable goal: verb priming predicts it above undesire_leave (Ng positive), desirability predicts the two
  undesirable lines alike. But a model that does not parse "never" gives Ng positive too, so Ng positive does not
  separate verb priming from failed negation; Ng about zero is evidence against both.
- **Category familiarity** is tested only through the ordering of N_d and N_c, which is exploratory.
- **One engine family, one world generator, one item type**: TextWorld, X2's worlds, determined failures that are a
  take from the right receptacle while away. The yes/no readout only. The ALFWorld proxies of section 9 are
  proxies.
- **Accounts not on the list** (for example, the task line changing how much of the history the model reads) are not
  tested; "no single account" covers them.

## 11. Jobs, cost and the pre-specified reduction

- **Dry run, CPU.** The builder (TextWorld engine, off ICE) and `check_tokens` (tokenizers only, ICE CPU job): token
  counts of every line, X and Z positions, prompt lengths.
- **Smoke, GPU** (`x2n_gpu.sbatch`, `X2N_LIMIT=10`): the first 10 pairs in every naming condition, every model, at the
  freeze tag. **Gate** (`x2n_cpu.sbatch`, mode `smoke-gate`): exact counts (every model and condition: 10 pairs × 2
  items × 6 arms, all finite, run records naming the condition's items and few-shot SHA-256s), the commit (the tag's)
  and the model list; per-model timing and the projected full-run GPU-h.
- **Full run**: one GPU job **per model** (each about 0.7 to 1.2 h, under the 4 h wall time), at the tag or a
  notes-only descendant. **Analysis**, CPU.

**Cost.** Per model: 662 items × 6 yes/no arms × 4 namings = 15,888 single-token passes; at X2's 0.15 to 0.26 s per
pass that is 0.66 to 1.15 h, plus four model loads, about 0.7 to 1.2 GPU-h. Four models: **about 2.8 to 4.8 GPU-h**.
Smoke about 0.4 (it is dominated by sixteen model loads). With X2-D1 (about 1.0 to 1.2 plus a smoke of about 0.35) the
total is about 4.6 to 6.8 GPU-h, inside the 9 GPU-h cap.

**Stop rule and reduction** (amendment, D; no reduction depends on any effect). If the smoke projects X2N's full run
above 9 GPU-h minus X2-D1's projection and both smokes, these reductions are applied in order until it fits, and
recorded in section 13 before the full run:
1. reuse X2's own yes/no scores for condition (a)'s aligned, swapped and neutral arms (the prompts are identical,
   checked by item and few-shot hashes): loses the independent re-score of (a) and the identity check, saves 1/8 of the
   passes;
2. drop the negated undesirable arm in (b), (c) and (d): loses the negation check outside (a), saves 1/8 of the rest;
3. score (d) on a seeded half of the worlds: N_d's interval widens by about 1.4.

If all three do not suffice, nothing more of X2N is submitted.

## 12. Dry run (recorded before the freeze, 2026-12-08)

No model was loaded and no score exists. Reports: `notes/research/x2n_dryrun_build_report.json` (builder),
`x2n_dryrun_mention_checks.json` (within-pair checks), `x2n_dryrun_check_tokens.json` (tokenizers).

**Build** (laptop, TextWorld 1.8.0, with the engine check; 46 minutes; code as committed in 34daaf5, run from the
working tree before that commit, so it is rebuilt at the freeze commit and its SHA-256s confirmed):
- every naming condition: 662 items (331 success twins, 331 mention-matched failures) from 163 worlds, ids unique;
- **engine check**: 0 problems in (b), (c) and (d): every relabelled item's re-rendered history matches the
  substituted history (in 316, 302 and 291 items only up to the order of object lists, as expected from the
  renderer's alphabetical lists), every reply matches, the admissible-commands oracle accepts every item; the
  renamed few-shot examples pass in every condition;
- **grammar check**: 0 problems in every condition;
- **mention**: in every item, X is named once in the four goal lines and never in swapped or absent, and H never in any
  line; within every pair the swapped object is named in both histories (223 pairs) or in neither (108), as in X2; X
  and H are named in every history; relabelling changed no mention count;
- **names**: X and every Z are two tokens under all four tokenizers in (b), (c) and (d) (all 331 pairs); distinct goal
  names: 18 in (b), 122 in (c), 38 in (d) (the most frequent household noun is the goal in 58 items, 29 pairs);
- items SHA-256 (dry run): (a) 37de4a56…, (b) b52d0099…, (c) b87064ff…, (d) 4d6a9385…; few-shot (a) 5cae5a72… (X2's
  file), (b) 010dd375…, (c) a32b7c48…, (d) 89d0a07e….

**Tokenizers** (ICE CPU job 7634067):
- Qwen3-8B, Llama-3.1-8B-Instruct and OLMo-2-1124-7B-Instruct: in every item of every condition, desire_pair and
  undesire_leave have the same token count and X at the same token position, and undesire_never has the same token
  count.
- Mistral-7B-Instruct-v0.3: the same token counts everywhere, but X's token position differs between desire_pair and
  undesire_leave in 134 of 662 items in every condition (the same items each time: some target receptacle names are two
  Mistral tokens, so "in the T" is a token longer than "where it is"). Mistral's D is therefore also reported,
  descriptive, on its 528 position-matched items.
- Median task-line length in tokens (every model alike): aligned 12 to 13, the three two-clause lines 19 to 21, swapped
  12 to 13, neutral 9; median X position in the line 7 (aligned) and 14 to 16 (two-clause lines). Median full prompt
  (aligned line, mention-matched failure): 572 to 649 tokens.

## 13. Smoke readout

(To be filled before the full run.)

## 14. Deviation log

(Opens at the freeze.)
