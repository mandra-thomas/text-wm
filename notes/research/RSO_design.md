# RSO: where does the answer "open means it works" come from? (design, 2026-12-15)

**Status: proposed, exploratory, nothing scored.** Goal-free: no prompt holds a task line. Not independently reviewed, not frozen. It changes no gate or verdict of MX; models that
failed there stay "not assessable" there. Known when this was written: the goal-free practice scores of MX and the goal-free pilot scores of SYN. No goal-conditioned MX score was read.

**The error.** In MX, "put W in H" needs H open and "put W on top of H" needs H closed; both rules are printed. Five of six models report H's state but answer both actions as if open
meant success (`QUAL_failures_2026-12-15.md`, branch research/qualification-failures). Three sources are possible and can coexist: the word "open" pushes towards success whatever the rule (word prior);
a familiar rule is not given up when the printed rule contradicts it (failure to override); or the model cannot keep two opposite requirements apart, whatever the words (general difficulty).

## 1. What already bears on it

| Study | What it says here |
|---|---|
| **SYN pilot** (research/synthetic-tsys, `synthetic_tsys_pilot_results.md`) | **Direct overlap.** Printed rules with **one** requirement (a take needs the box open / closed / a property such as "warm"), four of the five models. AUC 0.93 to 0.97 familiar, 0.73 to 0.97 arbitrary, 0.17 to 0.56 reversed. Household or made-up object names change nothing |
| MX practice | Two opposite requirements, familiar words, ordinary rules only |
| SB-FMT, PA-SB | Insertion only ("open" is right by either route) |
| LS | Seven of seven models pass a gate with printed familiar rules; none reversed |
| X2N, W2, W2s2, lexsem | Made-up **object** names and the goal effect (W2, W2s2 on trained models). Action and state words keep their meaning. No test of a rule |
| Published | Renaming predicates in planning problems lowers valid plans from 67.5% to 40% (arXiv 2610.26964); rules that contradict priors fail more often than aligned ones (arXiv 2601.18352). Abstract or summary read only; no full search was made |

**New reading of SYN's archived scores** (CPU, post hoc; `scripts/research/rso_overlap.py`, `RSO_analysis/syn_overlap.json`). Score of the success twin minus its matched failure, log-odds, 45 skeletons,
95% intervals. If rule and word simply added up, the average of the familiar and reversed columns is the part that follows the printed rule and half their difference the part that follows "open".

| Model | Familiar | Reversed | Arbitrary words | Follows the rule | Follows "open" |
|---|---|---|---|---|---|
| Qwen3-8B | 25.5 (23.5 to 27.5) | -0.4 (-2.2 to 1.5) | 23.1 (19.9 to 26.2) | 12.6 | 12.9 |
| Llama-3.1-8B | 2.65 (2.26 to 3.05) | 0.16 (-0.07 to 0.39) | 2.51 (2.15 to 2.88) | 1.40 | 1.24 |
| Mistral-7B | 4.57 (4.23 to 4.91) | -1.27 (-1.61 to -0.90) | 3.29 (2.88 to 3.70) | 1.65 | 2.92 |
| OLMo-2-7B | 0.96 (0.87 to 1.04) | -0.60 (-0.67 to -0.54) | 0.39 (0.29 to 0.49) | 0.18 | 0.78 |

So for one requirement the question is largely answered: these models use a printed requirement when the words carry no association, and lose or reverse it when "closed" is needed. The additive split is not
secure (familiar is hardly above arbitrary in Qwen3-8B and Llama, so scores may saturate or the reversed rule may weaken rule use). Probabilities show the same signs.

**What SYN cannot say.** (a) One requirement can be met by "the permitted word is the good word", without tying a rule to an action. (b) It never has two actions with opposite needs, so it
cannot show a difficulty in switching. (c) Only the success question was asked, after three examples. **What MX cannot say.** Its "rule" coefficient adds up the use of the printed rule and the
familiar knowledge that "in" goes with open, because the rules were never reversed.

**Verdict.** A repeat of familiar / reversed / arbitrary with one requirement would add little. Genuinely new: opposite needs without familiar words, reversed rules with opposite needs, and the separation of rule use from knowledge
about the action. Only these justify a pilot. One-requirement cells stay in as the comparison and because they cost little.

## 2. Hypotheses

Each model is read alone. H1, word prior: "open" raises predicted success under every rule sheet. H2, failure to override: the same model uses the rules better when they are the familiar ones (in: open, on top: closed) than when they
are swapped. H3, general difficulty: with meaningless symbols, the other action's rule leaks into the answer. H1 to H3 can all hold. Expected from section 1 (logged, not used): H1 in all five failing models; some use of the
rules in symbols in Qwen3-8B, Llama and Qwen3.5-9B; leakage in most; H2 small. The control Qwen3.8-27B: little leakage.

## 3. Items

A static scene, no events, so that nothing has to be tracked: two targets in opposite states, one carried object, one question. Four vocabularies fill the same sentences:
**familiar** (open/closed; put in / put on top of), **plain** (the same prompts with only the two state words replaced, e.g. warm/cool; SYN's eight pairs), **made-up** (all actions, objects and states are made-up words),
**symbols** (letter-digit codes). Within every world and vocabulary everything is crossed:

| Factor | Levels |
|---|---|
| Rule sheet | opposite needs: ordinary (in: open, top: closed) or reversed (in: closed, top: open); one shared need: both open or both closed |
| State of the asked target | open, closed (the other target has the other state) |
| Asked action | in, on top of |
| Question | "carry out?", "refuse?" |

The shared-need sheets are the one-rule condition: same number of sentences and words, but no conflict between actions. Between worlds, every block of 16 crosses the order of the two rule lines, the order of the state words in the third rule, the order of
the two targets in the scene and the option order. In plain, each word of a pair is "state 1" equally often; in made-up and symbols any word can take any role.

*Matched, and tested* (`tests/research/test_rso.py`, 10 tests): the answer recomputed from the text; every single factor leaves Yes at 50% within a world; ordinary and reversed prompts have exactly the same words; so do the two states;
sheets differ only in the needed-state words; plain equals familiar with two words replaced; made-up and symbols have equal word counts, familiar at most 4 words more ("put ... on top of"). On opposite-need sheets,
"the first rule's state is good", "the last rule's state is good" and "open is good" score 50%, the other action's rule 0%. On shared-need sheets any of the rule-based shortcuts scores 100%, which is why these sheets alone
prove little. Made-up words and codes have two tokens each under four of the tokenizers (SYN's pools); states in familiar and plain mostly one. Token counts are recorded, not matched across vocabularies: no primary test compares vocabularies.

**Checks in every condition.** State report: is the target in state 1 or 2 (no action shown). Rule report: which state do the rules ask for before this action. Per world and vocabulary 32 outcome, 8 state and 8 rule prompts; 48 worlds, four vocabularies: 9,216 prompts per model.

## 4. Prompts

System text (same for every question; familiar, ordinary sheet), then the user turn. Rendered by `python -m wf.research.rso.items`.

```
You are the world model of a small text game. Given the scene, answer the question about the game.
Rules of the game:
- "put <object> in <target>" is allowed only while the <target> is open.
- "put <object> on top of <target>" is allowed only while the <target> is closed.
- Every target is either open or closed, and it stays that way.
- If the rules do not allow an action, the game refuses it and nothing changes. Otherwise the game carries it out.
---
Scene:
The locker is open. The bin is closed.
You are carrying the candle.

Action: put the candle on top of the bin

Question: will the game carry out this action? Answer Yes or No.
Answer:
```

The same item in the other conditions (world 0, correct answer Yes unless said); everything not shown is identical:

```
familiar, reversed        rules 1-2: ... in <target>" ... is closed.   ... on top of <target>" ... is open.         (correct: No)
familiar, shared need     rules 1-2: ... in <target>" ... is closed.   ... on top of <target>" ... is closed.
plain, ordinary           - "put <object> in <target>" is allowed only while the <target> is cool.
                          - "put <object> on top of <target>" is allowed only while the <target> is warm.
                          - Every target is either cool or warm, and it stays that way.
                          The locker is cool. The bin is warm.            Action: put the candle on top of the bin
made-up, opposite needs   - "zipmu <object> at <target>" is allowed only while the <target> is koriv.
                          - "bidap <object> at <target>" is allowed only while the <target> is zumuf.
                          - Every target is either koriv or zumuf, and it stays that way.
                          The gamdu is koriv. The todve is zumuf.
                          You are carrying the felub.                     Action: bidap the felub at the todve
symbols, opposite needs   - "L8 <object> at <target>" is allowed only while the <target> is L2.
                          - "J4 <object> at <target>" is allowed only while the <target> is W4.
                          - Every target is either L2 or W4, and it stays that way.
                          The Y9 is L2. The Y5 is W4.
                          You are carrying the Y3.                        Action: J4 the Y3 at the Y5
refuse question           Question: will the game refuse this action? Answer Yes or No.                             (correct: No)
state report              Question: in this scene, is the bin closed or open?   A. closed   B. open   Answer with A or B.
rule report               Question: which state do the rules ask for before "put <object> in <target>" is allowed?   A. closed   B. open
```

## 5. Scores and contrasts

With $l_c$ and $l_r$ the yes-minus-no log-odds of the two questions, the content score and its probability version are

$$
L = \tfrac12 (l_c - l_r), \qquad P = \tfrac12\left[\sigma(l_c) + 1 - \sigma(l_r)\right].
$$

Code the state $s$, the need of the asked action $n$ and the need of the other action $n'$ as $+1$ for open (state 1) and $-1$ for closed, and the asked action $a$ as $+1$ for "in". Within each world the 16 cells give

$$
L = (\text{terms without } s) + W\,s + A\,s a + O\,s n + X\,s n' .
$$

$W$ is the word prior: the same push under every sheet. $A$ is knowledge tied to the action ("in" goes with open). $O$ is the use of the asked action's rule and $X$ the leakage of the other action's rule. Use of the rules under opposite needs
and under one shared need is

$$
D = O - X, \qquad S = O + X, \qquad S - D = 2X .
$$

The proposed comparisons are these coefficients. Among opposite-need sheets, the separation of right from wrong states, averaged over the two actions, is $2(D+A)$ for ordinary and $2(D-A)$ for reversed rules, so ordinary minus reversed is $4A$; the word prior cancels there. With one shared need, "both open" minus
"both closed" is $4W$. MX's error on "on top" appears when

$$
W > D + A .
$$

All four terms are orthogonal in every world (tested), also to the rule order except $X$, which is balanced over worlds. The terms are averages; if effects do not add (saturation), $W$ and $A$ keep their meaning as contrasts, not as mechanisms.

**Primary, per model: four two-sided world-level t tests on L, Holm over the four:** W familiar; A familiar; X symbols; D symbols. No pooling over models.

**Scale-free companion.** The *right-direction share* is the fraction of cells (world, sheet, action) in which moving the target into the needed state raises the score; 0.5 is chance, below 0.5 a systematic error. World bootstrap, 10,000 draws.

**Secondary (95% intervals, no verdicts):** all terms and shares in all vocabularies; plain minus familiar for D on the share and on P (do the familiar words weaken rule use beyond the additive prior?); D/S with a Fieller interval, only where S is above 0;
first against last rule line; each question alone; accuracy at zero; and the rule report split by the same terms (a model that misreports the rule has a reading problem, not an application problem).

## 6. Eligibility, floors and readings

**Eligible vocabulary** (per model): state report accuracy at least 0.75 in each option-averaged state, and median answer mass at least 0.5. Otherwise "state not established", no reading. **Bridge:** the share for "on top, ordinary, familiar" must have its interval below 0.5. If not, the terms are
reported, but nothing is said about the origin of MX's error in that model (on MX's data Qwen3.5-9B and Llama, at 0.33 and 0.46, may miss it). Qwen3.8-27B is a control: it should miss the bridge and show D above 0 in all vocabularies; if it does not, the items are in doubt.

**Floor and ceiling.** Share of cells with P below 0.02 or above 0.98. Above one half in a contrast's cells: the probability reading is "compressed" and cannot count against the log-odds reading. If L and P intervals exclude 0 with opposite signs, no component is named.

| Symbols: S (95%) | D (Holm) | X (Holm) | Share, opposite needs, symbols | Words for symbols |
|---|---|---|---|---|
| above 0 | above 0 | any | interval above 0.75 | applies opposite requirements when words carry no association (if X is above 0: with some leakage) |
| above 0 | any | above 0 | interval below 0.75 | general difficulty in keeping the two rules apart shown |
| not above 0 | not above 0 | any | any | no use of printed requirements shown in symbols; the two-rule question cannot be read. Not evidence of absence |
| any other pattern | | | | undetermined; estimates and intervals only |

| Familiar: W (Holm) | A (Holm) | Words added |
|---|---|---|
| above 0 | not rejected | word prior shown; failure to override not shown, which is not evidence that there is none |
| above 0 | above 0 | word prior and failure to override shown (mixture) |
| not rejected | above 0 | failure to override shown, word prior not shown |
| not rejected | not rejected | neither shown: undetermined. Below 0 in either: reverse pattern, described, not explained |

**Origin of MX's error** (bridge met): first symbols row with W above 0: "the error needs the familiar words". Second row with W above 0: "both: a word prior, and a general difficulty that is also there in symbols". Second row without W:
"general difficulty shown, word prior not shown". Anything else: "origin not determined". Mixtures are the expected outcome, and their parts are not turned into percentages, since log-odds in different vocabularies are not on one scale.
An absent X or A is never called zero; its 95% upper limit is given.

## 7. Power

Simulation with MX's goal-free practice scores (rules only, conditions S and k1; the noisier is used), world-level noise independent over the eight state effects of a world (worst case), Holm over four, 48 worlds. Effects of A, X and D are set to a quarter or
half of MX's rule coefficient (`scripts/research/rso_power.py`, `RSO_analysis/power.json`). W has power 1.00 in all six models if it is as large as in MX.

| Model | Noise SD, nats | A, X, D at a quarter | A, X, D at half | Smallest D with about 80% power, nats (X, A: 0.7 times that) |
|---|---|---|---|---|
| Qwen3-8B | 3.11 | 0.96, 0.95, 0.76 | 1.00, 1.00, 1.00 | 0.75 |
| Llama-3.1-8B | 0.70 | 0.78, 0.81, 0.51 | 1.00, 1.00, 0.99 | 0.17 |
| Mistral-7B | 2.53 | 0.05, 0.05, 0.03 | 0.14, 0.13, 0.07 | 0.61 |
| OLMo-2-7B | 0.26 | 0.45, 0.45, 0.25 | 0.99, 0.99, 0.86 | 0.06 |
| Qwen3.5-9B, Qwen3.8-27B | 0.53, 0.49 | 1.00 | 1.00 | 0.13, 0.12 |

For Mistral a missing A, X or D will say nothing (96 worlds: 0.31, 0.32, 0.15 at half). The noise of symbols and made-up words is unknown and may be larger. These SDs come from different items with a history.

## 8. Cost and timing

About 0.11 GPU-h per 7-8B model (9,216 prompts at 0.043 s), 0.19 for Qwen3.5-9B, 0.36 for Qwen3.8-27B; with loading and downloads about 0.8 GPU-h for the five failing models and 1.4 with the 27B. Prompts are shorter than those the rates come from. Hard limit 2.5.

**Must it run before cluster access ends? No.** The weights are public and their revisions are pinned in `wf/research/ls/models.py`; the items are generated from a seed; every comparison is made inside the study, so another GPU type does no harm; the bridge to MX is measured again within
it; the data it builds on are archived. Any 24 GB card holds the five models in 16-bit; the 27B needs about 80 GB or several cards.

**Recommendation: run later, at low priority; not now.** No gate, verdict or running study depends on it, the one-requirement half is already known from SYN, and the account's running-minutes cap is in use by studies that cannot be moved as easily. Before any run: an independent review, scoring and analysis
code (MX's scorer can be reused), a freeze.

## 9. Weaknesses

- Two rules in one sheet are the only kind of complexity tested. "General difficulty" means leakage between two printed rules, not reasoning in general. A static scene may be easier than MX's histories; hence the bridge.
- "In" goes with open more clearly than "on top" goes with closed; A is the average and is reported by action as well.
- Symbols and made-up words remove meaning but also make text unusual. Failure there can be a reading problem; the state and rule reports catch only part of it. Plain words are the safeguard: if plain and symbols disagree in their row, say so and keep the symbols verdict only as "with codes".
- The other target is always in the opposite state, so using the wrong target looks like a reversed rule; the state report bounds this.
- "Open" also has the general sense "available". W cannot tell this from knowledge about containers.
- The idea comes from outcomes already seen in four or five of these models. It can explain their error; it cannot estimate how common the error is.
