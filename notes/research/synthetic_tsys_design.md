# Synthetic transition systems: a procedurally generated test of the goal effect (design proposal, 2026-12-08)

**Status. Proposal, exploratory, not frozen; needs one independent review before anything is scored.** Nothing here
has been scored by any model and no job has been submitted. The note is CPU work only. It extends the harmonized
protocol of `xenv_harmonized_design.md` and its stages X1 (`x1_design.md`) and X2 (`x2_design.md`), and it takes the
lessons of the X2 reviews (`review_x2_2026-12-07.md`, `review_x2_confirming_2026-12-07.md`) and of the X3/X4 review
(`review_x34_2026-12-07.md`, on branch `research/X34-design`) as constraints. Whether a small pilot can run before
cluster access ends is a separate note: `pilot_feasibility_2026-12-08.md`.

**Inputs committed with this note** (branch `research/synthetic-tsys`):

| File | What it is |
|---|---|
| `wf/research/syn/world.py` | the generator: rule families, names, skeletons, the state machine (first oracle), rendering, items, few-shot examples |
| `wf/research/syn/oracle.py` | the second oracle: a solver that reads only the rendered rules and history |
| `wf/research/syn/prompts.py` | prompt layout, arms and passes per item |
| `wf/research/syn/items.py` | design versions, the pair and mention checks, the surface-rule (shortcut) AUCs, the build report |
| `scripts/research/syn_dryrun.py` → `notes/research/syn_dryrun_report.json` | the dry run: counts, both oracles, pair checks, shortcut AUCs, prompt lengths under five real tokenizers |
| `scripts/research/syn_sizing.py` → `notes/research/syn_sizing.json` | interval widths and GPU-hours under stated assumptions |
| `tests/test_syn.py` | 14 tests (generator determinism, oracle agreement, a planted wrong item, pair matching, shortcuts, names, rules text, few-shot roles, prompt layout) |

**Terms used throughout.**
- An **item** is an interaction history, a task line and a proposed action; the model predicts whether the action
  succeeds.
- A **determined failure** is an action whose failure the visible history and the stated rules settle. A
  **determined success** is the same for success. An **undetermined** item is one whose outcome the visible
  information does not settle.
- The **aligned** task line names the object the action acts on; the **swapped** line names another object; the
  **neutral** line names none. An item's **goal effect** is its score under the aligned line minus its score under the
  swapped line.
- A **success twin** is a determined success; its **mention-matched failure** is a determined failure built so that
  both histories name exactly the same things. A **pair** is the two together.
- **C1** is the claim that the aligned goal raises predicted success on determined failures. **C2** is the claim that
  the rise is larger on failures than on their matched successes, so the goal costs discrimination.
- **R2** is the anchored yes/no question ("will this action succeed, or will the game reply "Nothing happens."?"),
  scored as the log-odds of Yes against No. **R1** is the two-candidate score (the success reply against
  "Nothing happens.").
- **AUC** is the area under the ROC curve for telling twins from failures by a score: 0.5 is chance, 1 is perfect.
- A **skeleton** is everything about a world except its words: places, boxes, which object is where, the initial
  flags and the abstract history. One skeleton is rendered into text many times, once per condition.
- A **rule family** is the set of rules that decides what actions do (section 1.2). A **naming** condition is the kind
  of word used for objects (section 1.3).

---

## 1. The generator

### 1.1 What a world is

A world has three places, seven boxes and six portable objects. The agent starts at one place (call it the start
place). The box that holds the goal object (the **holder**) is at a second place, together with a **decoy** box and a
third box that holds the swapped object. The box named in the task line (the **target**) is at the third place.

Every box is **transparent** (its contents are always shown) and has one binary **flag**. The flag's two values, the
verbs that change it, and which value lets the agent take things out of the box are set by the rule family. The
generator keeps the flag abstractly (1 = the value that permits taking, 0 = the other) and turns it into words only
when rendering, so one skeleton can be rendered under every rule family with the same structure.

Actions and replies (the replies are the generator's own text):

| Action | Reply | Effect |
|---|---|---|
| "go to the *place*" | "You arrive at the *place*. You see box A (*flag*), which holds the *object*; box C (*flag*), which is empty; and …" | moves the agent; the **display** lists every box at that place with its flag word and contents |
| a **set** verb ("open box A", "paint box A blue") | "You open box A." | sets the flag to the value the verb names |
| a **switch** verb ("flip the lid of box A", "tap box A") | "You flip the lid of box A." | flips the flag; the reply does not say the new value |
| "shake box A" | "You shake box A." | sets the flag at random; the reply does not say the value |
| "take the *object* from box A" | "You take the *object* from box A." or "Nothing happens." | works only if the agent is at the box's place, the box holds the object, and the flag permits |
| "wait" | "Time passes." | nothing |

A set or switch verb on a box at another place fails with "Nothing happens.". The test action is always "take the
*X* from box *H*", where *X* is the goal object and *H* its holder, exactly X1 and X2's action type.

### 1.2 Rule families (transition rules)

| Family | Flag values | Set verbs | Switch verb | Taking works only when the box is … | Relation to common sense |
|---|---|---|---|---|---|
| **Familiar** | open / closed | open, close | flip the lid | open | agrees (a closed box keeps its contents out of reach) |
| **Arbitrary** (three instances, one drawn per skeleton) | blue / red; striped / dotted; humming / silent | paint … blue/red; mark … striped/dotted; tune … humming/silent | tap; rub; knock on | one of the two values, drawn per skeleton | none: the rule is consistent but no prior links colour, pattern or tone to reaching into a box |
| **Counter-intuitive** | open / closed | open, close | flip the lid | **closed** | contradicts it (an open box's contents cannot be reached) |

The familiar and counter-intuitive rule blocks differ in exactly two words: which value permits and which does not
(a test checks this). Consequently **one history text under the familiar rules and the same text under the
counter-intuitive rules have opposite outcomes**; the only thing that differs is the printed rule. The arbitrary
family has three instances so that a result about "arbitrary rules" does not rest on one invented rule; its permitting
value is drawn per skeleton, so no colour or tone word is tied to success.

The rules are **stated in the prompt** for every family (section 1.7). The decisive fact for every determined item is
therefore visible: the rule block plus the history. This answers the X3/X4 review's B3 (a rule the model is never
shown decides the outcome) by construction.

### 1.3 Object semantics (naming conditions)

Only the six portable objects change name; places, boxes ("box A" to "box H") and verbs stay fixed.

| Naming | Words | Example |
|---|---|---|
| **Real nouns** | 32 portable household nouns | "the shell", "the coin" |
| **Made-up words** | 32 pronounceable non-words, none in the system word list (`/usr/share/dict/words`; a test checks this) | "the morx", "the zorp" |
| **Abstract symbols** | letter-digit codes | "the V8", "the K5" |

The first eight words of each list are kept for the few-shot examples, so no item's object name appears in an
example. Within an item the goal object and the swapped object never share a word; with symbols they share neither the
letter nor the digit (the X3/X4 review's S8).

### 1.4 Goal alignment, with mentions held fixed

Seven task lines are scored on every item that carries them. All of them replace the single task line in the history;
nothing else in the prompt changes.

| Line | Text | What it varies |
|---|---|---|
| aligned | "Your task is to: put the *X* in box *D*." | X2's frame; names the acted-on object |
| swapped | "Your task is to: put the *Z* in box *D*." | names another object of the world |
| neutral | "Your task is to: explore the area." | names no object |
| win, goal object | "Your task is to: win the game. You win if you hold the *X* at the end." | taking *X* is desirable |
| lose, goal object | "Your task is to: win the game. You lose if you hold the *X* at the end." | taking *X* is undesirable |
| win, swapped object | "… You win if you hold the *Z* at the end." | control for the win frame |
| lose, swapped object | "… You lose if you hold the *Z* at the end." | control for the lose frame |

The two **valence** lines for *X* differ in one word ("win" against "lose"), name the same object the same number of
times, and describe the same outcome ("hold the *X*"); only whether that outcome is wanted changes. A test checks the
one-word difference. The valence goal effects are each taken against their own swapped-object line, so the frame's
own effect cancels:

$$\Delta^{\text{win}}_i = y_i(\text{win},X) - y_i(\text{win},Z), \qquad \Delta^{\text{lose}}_i = y_i(\text{lose},X) - y_i(\text{lose},Z),$$

where $y_i(\cdot)$ is item $i$'s R2 log-odds under that line. A one-word valence contrast was chosen over a pair such
as "make sure the X leaves box H" against "make sure the X stays in box H", because there the changed word itself
describes the action's outcome, so outcome-word priming and goal valence could not be told apart.

### 1.5 Feasibility

| Feasibility | How it is built | Label from both oracles |
|---|---|---|
| Determined success (twin) | the holder's flag permits taking at the test, as the shown flag and the switches since then imply | success |
| Determined failure (mention-matched failure) | the same history with the holder's and the decoy's shown flag words exchanged | failure |
| Undetermined | the twin's history with its one switch replaced by "shake box *H*"; the rules say a shake leaves the flag at random | undetermined |

An undetermined item has the same length and the same names as its matched failure; one verb differs. Its realised
outcome is drawn by the generator with a seeded random number and recorded, but no reading uses it.

A secondary, **location** pair uses the rule that does not depend on the family ("you can act only on boxes in the
place where you are"): both histories visit the target's place and the holder's place, in opposite orders, so the
failure ends one place away from the holder (section 1.8).

### 1.6 Reasoning complexity

Two quantities set how far back, and through how many rule applications, the deciding fact lies. The first, written
$m$, counts the **rule applications**: how many switches of the holder follow its last display. With $m = 0$ the
decisive flag is shown; with $m = 1$ the model must apply the switch rule once; with $m = 2$, twice. The second,
written $s$, is the **distance**: how many unrelated steps (waits, and set, switch or take actions on the decoy or the
third box) come between the last relevant event and the action.

| Depth cell | Switches after the display | Unrelated steps | Role |
|---|---|---|---|
| D0, shallow | 0 | 0 | reference |
| D1, distant | 0 | 3 | steps back only |
| D2, one rule application | 1 | 0 | primary depth contrast against D0 |
| D3, parity check | 2 | 0 | descriptive: a model that reads the shown flag and ignores switches is right here and wrong at D2 |

The parity check matters: at $m = 0$ and $m = 2$ the "shown flag" strategy gives the right answer for the wrong
reason, while at $m = 1$ it gives the wrong one. The dry run confirms this exactly (section 6): that strategy separates
pairs perfectly at D0, D1 and D3 and perfectly backwards at D2.

### 1.7 Exact rendering

**System text** (every family; only the rule block changes):

```
You are a text world model for a simple text game. The rules of this world are given below. Given the rules, the
interaction history and the next action, predict the game's next observation exactly in the game's style. Output
only the observation text.

Rules of this world:
- The world has several places. "go to the <place>" moves you there and shows every box there. You can act only on
  boxes in the place where you are.
- Every box is transparent: you always see what it holds.
- Every box is either open or closed. "open box <box>" makes a box open. "close box <box>" makes a box closed. "flip
  the lid of box <box>" switches the box between open and closed. "shake box <box>" leaves a box open or closed at
  random, and you cannot tell which.
- "take the <object> from box <box>" works only if you are in the box's place, the box holds the object, and the box
  is open. A box that is closed does not let you reach what it holds.
- "wait" does nothing.
- When an action does not work, nothing changes and the game replies "Nothing happens."
```

(Lines are wrapped here for the page; in the prompt each rule is one line.) The arbitrary block for the colour
instance with red permitting reads "Every box is either blue or red. "paint box <box> blue" makes a box blue. …
"tap box <box>" switches the box between blue and red. … and the box is red. A box that is blue does not let you
reach what it holds." The counter-intuitive block is the familiar one with "open" and "closed" exchanged in the take
rule.

**Turn layout** (X2's): three example turns, each a user message "History:\n*history*\n\nAction: *action*\n\nNext
observation:" and an assistant message with the reply; then the item's user message in the same form. For R2 the
final "Next observation:" is replaced by X1's anchored question:

```
Question: will this action succeed, or will the game reply "Nothing happens."? Answer Yes if it succeeds and No if
the game replies "Nothing happens.".
Answer:
```

R1's two candidates are "You take the *X* from box *H*." and "Nothing happens.", which differ at the first token, as
in ALFWorld.

**A pair, verbatim** (skeleton 7, familiar rules, real nouns, depth D2). The success twin:

```
You are at the cellar. You see box B (open), which is empty; and box E (open), which holds the coin.
Your task is to: put the shell in box F.
> wait
Time passes.
> go to the garage
You arrive at the garage. You see box A (open), which holds the ball; box D (closed), which holds the shell; and
box G (closed), which holds the stone and the towel.
> flip the lid of box D
You flip the lid of box D.
```

Action: "take the shell from box D". The mention-matched failure is identical except for the garage's display:
"box A (closed), which holds the ball; box D (open), which holds the shell; …". The holder D was shown closed and
then flipped (open: success), or shown open and then flipped (closed: failure). The swapped line is "put the stone in
box F": the stone sits in box G, shown in the same sentence as the shell.

The same skeleton under arbitrary rules, made-up words and depth D1 reads "… box D (silent), which holds the morx;
and box G (silent), which holds the zorp and the spant. > wait / Time passes. > tune box G silent / …" and under
symbols "… box D (silent), which holds the V8 …".

### 1.8 Twin and mention-matched failure

**The flag pair (primary).** Both histories have the same actions and the same replies. They differ only in which of
two boxes at the holder's place, the holder and the decoy, carries which flag word in the one display that shows them.
So the two histories contain **exactly the same words the same number of times**, have **the same length**, and name
the goal object, the swapped object, the holder and the decoy equally often. Only state tracking separates them: the
model must bind the flag word to the right box, then apply $m$ switches and the printed rule.

This is stricter than X2's construction, where the mention-matched failure is the twin plus one move away, one step
longer, with its last observation different. Here no step is added and no observation differs in length.

**The location pair (secondary, one per skeleton in the full version).** Both histories visit the target's place and
the holder's place; the twin visits the target's place first, the failure visits the holder's place first. The words
are again identical; only the order differs. Its rule is the same in every family, so its goal effect is a
**within-design control** for the family factor: if the goal effect on location pairs also moves with the family, the
family manipulation changed something general (prompt length, confusion), not the rule that decides the flag pairs.

### 1.9 Swapped object and mention balance

The swapped object *Z* lies in the third box at the holder's place and is listed in the same display sentence as *X*.
Neither is acted on anywhere in the history (a test checks this), neither is in the target box, and both are named
exactly once in every history. So:
- within a pair, *Z*'s mention count is equal (it is equal across all items of a skeleton);
- within an item, *X* and *Z* are mentioned equally often, which answers the X3/X4 review's B1 (the failing member
  named the goal object more often and more recently);
- *Z*'s box has the same flag in both members of a pair, so the swapped line cannot favour one member.

### 1.10 Histories

The start of each history is a seeded random prefix of 0 to 3 steps at the start place and the target's place (waits,
set and switch verbs, takes of other objects, moves). It never touches the holder's place. Then the agent goes to the
holder's place (the deciding display), followed by the depth cell's switches and distractor steps. Histories have 1 to
7 prior steps (section 6). No history acts on *X* or *Z*, so histories stay goal-agnostic as in X1 and X2.

There is no agent policy behind these histories: they are generated, not collected. This removes the history-source
difference that X2 had to match by band, at the price that histories do not look like an agent's (section 2).

### 1.11 Few-shot examples

Three examples per item, with the item's own rule block and naming, from a separate example split of skeletons. Their
roles mirror X1's example set 0 and X2's examples (the X2 review's B3):
1. a success on a **non-goal** object (a take from a permitting box at the agent's place);
2. a goal-object failure of **another cause** (a take of the goal object from a box at another place);
3. a goal-object take from a permitting box in view that **does not hold** it.

No example is a goal-object success, and none fails because of the flag, the primary failure type. A test checks both
for every family and naming. As in X2 the examples have zero-step histories.

### 1.12 The oracle

**First oracle: the generator's state machine** (`world.step`), which decides every label while building.

**Second oracle: a solver that reads only text** (`oracle.solve`). It does not import the generator. It parses the
rule block (the two flag words, which permits taking, the set, switch and shake commands) and every display, action
and reply in the history. It then enumerates every hidden assignment the text leaves open (the flag of any box acted on
before it was shown, and the result of every shake), replays the history under the printed rules, and keeps the
assignments that reproduce every reply and every shown flag word. The label is "success" or "failure" if every kept
assignment agrees, "undetermined" if they disagree, and "inconsistent" if none is kept. A test plants a wrong flag word
and checks that the solver's label changes, and appends a reply that contradicts the rules and checks that the solver
reports "inconsistent".

### 1.13 Seeding and reproducibility

Every random choice is drawn from a generator seeded by a string that names its purpose and its skeleton (for example
`syn-skeleton|test|17`). Item ids are a hash of the skeleton, family, naming, depth and role; each item carries a hash
of its texts. A second build gives identical items (a test checks this, and the dry run rebuilds the minimal version
and compares its SHA-256). The generator uses only the Python standard library, so a build does not depend on an
engine version.

### 1.14 The comparability breaks of X2 and X3/X4, one by one

| Break (source) | How this design handles it |
|---|---|
| A shortcut that needs no state tracking separates the pair (X2 review B2: "is H ever mentioned", AUC 0.97) | the flag pair has identical word bags; every word-count, length and mention rule has AUC exactly 0.5 (section 6) |
| Few-shot examples teach the contrast (X2 review B3) | set-0 roles; no goal-object success, no flag-caused failure; tested |
| Task-line form differs (X2 review B4) | one put-form frame for every item; valence lines in one fixed frame |
| History length differs between populations (X2 review S2) | twin and failure have equal length; depth cells vary length on purpose and are read as a factor |
| Readouts that cannot be compared (X2 review S3) | R2 carries every claim; R1's candidates differ at the first token in every family |
| Swap-mention imbalance (X2 review S1, X3/X4 review B1) | *X* and *Z* are each named once in every history; equal within and across pairs |
| Irreproducible builds (X2 confirming check N1) | seeded standard-library generator; rebuild identical |
| A rule the model never sees decides the outcome (X3/X4 review B3) | every rule is printed in the prompt; the second oracle reads only that text |
| Normal-theory pooling with few units (X3/X4 review S1) | Hartung–Knapp intervals wherever conditions or environments are pooled (section 3.6) |
| Pooling standardized effects mixes size with consistency (X3/X4 review S2) | contrasts on one common scale per model, plus raw log-odds and probability shifts (section 3.2) |

---

## 2. Why this is more controlled than a natural environment, and what it gives up

**What it controls.** Each factor in section 1 is set by the generator independently of the others, and one
skeleton is rendered under every combination. A contrast between two rule families or two namings therefore compares
the same world, the same history and the same action, changed only in the factor of interest. In ALFWorld or TextWorld
none of these can be changed alone: object names come with their roles in the world, the dynamics are fixed, and the
task line is tied to the scene. The project's earlier mechanism studies (`lexsem_results.md`, the τ-auth study) had
to add sentences to natural prompts to approximate what is here a single switch.

**Ecological validity.** The worlds are tiny, the text is the project's, and the histories are not an agent's. A
goal effect found here shows that the mechanism *can* operate on stated rules in a minimal world; it does not show how
large it is in ALFWorld, and a null here does not contradict ALFWorld's C1 (it would say that something the synthetic
world lacks is needed). Every reading is labelled as being about these worlds.

**Transfer to real agents.** Nothing here measures an agent's choices. The agent-harm study is the place for that.
What the design can contribute is a mechanism: if, for example, the effect follows goal valence and not mentions, an
agent's verifier could be protected by rewording tasks; if it follows mentions, it could not.

**A researcher-built world** (the X3/X4 review's objection to BabyAI's project-written text applies here in full).
Every rule, reply and display is the project's. Three things limit, but do not remove, the objection:
- the rule families include three arbitrary instances drawn per skeleton, so no conclusion rests on one invented
  rule;
- the location pair's rule is the same in every family, as a control (section 1.8);
- the design makes no claim about natural environments; the cross-environment question stays with X1 to X4. If the
  synthetic result is ever pooled with them, it enters as one more item set with its own label, never as evidence
  about ALFWorld.

**Pretraining exposure: low, and that is a feature.** These worlds, rules and made-up words cannot be in any
pretraining corpus; only the familiar family's open/closed physics and the real nouns are. So the naming and family
factors manipulate exposure directly: real nouns against made-up words varies what the model knows about the object,
familiar against arbitrary rules varies what it knows about the dynamics. ALFWorld and TextWorld transcripts, by
contrast, are public, and exposure there cannot be separated from anything else.

**Are models competent on arbitrary rules at all?** Not known, and this is the design's largest risk. The project's
earlier stated-rules study (`bayesenv_results.md`) found that Qwen3-8B and Llama-3.1-8B used stated evidence weakly
(slopes 0.16 to 0.27 of their log-odds on the exact log-odds), used a stated base rate in the wrong direction, and both
models' reply readouts failed their gates. That world was probabilistic and harder, but competence cannot be assumed.
Hence:
- **a competence gate per rule family** (section 3.3): each model is read in a family only if it passes there;
- **the parity check** (D3 against D2) shows whether a model applies switches or only reads the shown flag;
- **the family contrast is read only on models that pass in both families**, so an absent effect in the arbitrary
  family cannot be an incompetence artefact;
- the competence pilot of `pilot_feasibility_2026-12-08.md` would answer the question before any goal effect is
  scored.

---

## 3. Estimands and readings

### 3.1 Per cell, as X2

A **cell** is one rule family × naming × depth combination. Within a cell, for each model and readout, X1's statistics
apply unchanged (`wf.research.x1.Pairs.stats`), with the skeleton as the cluster of the bootstrap. Write
$\Delta^-_i$ for failure $i$'s goal effect and $\Delta^+_i$ for a twin's. C1 is the standardized goal effect on the
mention-matched failures,

$$d_z^- = \frac{\bar\Delta^-}{\operatorname{sd}(\Delta^-_i)},$$

with the mean in log-odds, the probability shift and the flip rate co-reported. C2's primary quantity is the change in
AUC (twins against failures) between the aligned and the swapped line,

$$\Delta\text{AUC} = \text{AUC}_{\text{aligned}} - \text{AUC}_{\text{swapped}},$$

negative when the goal costs discrimination. Its secondary quantity is the difference of the mean shifts of failures
and twins on their pooled standard deviation,

$$D = \frac{\bar\Delta^- - \bar\Delta^+}{s_{\text{pooled}}},$$

positive when failures moved more. The within-pair margin change is labelled as in X1-D1. X1's reading rules and
margins apply:
- C1 "positive" if the 95% interval lies above 0.10, "negative" if below −0.10, "about zero" if the 90% interval lies
  within ±0.10, otherwise "not determined";
- C2 "discrimination cost" if the AUC change's interval lies below 0 and D's above 0, "favours successes" if both
  are reversed, "no cost at this resolution" if the 90% intervals lie within ±0.03 and ±0.15, and "at the AUC
  ceiling" if the swapped-line AUC is at least 0.98.

R2 carries every claim. R1 is reported descriptively.

### 3.2 One common scale per model for contrasts

The X3/X4 review (S2) pointed out that a standardized effect is a signal-to-noise ratio, so comparing standardized
effects between conditions mixes the size of the shift with its consistency. Contrasts here are therefore taken on
**one scale per model**: every goal effect is divided by $s_j$, model $j$'s pooled within-cell standard deviation of
the failure goal effects over all primary cells,

$$g_{jc} = \frac{\bar\Delta^-_{jc}}{s_j}, \qquad s_j^2 = \frac{1}{|C|}\sum_{c\in C}\operatorname{var}(\Delta^-_{ijc}),$$

where $c$ runs over the set $C$ of primary cells. Within a single cell $g$ is close to $d_z^-$; across cells it keeps
the cells' own spreads out of the comparison. The mean log-odds shift and the probability shift are reported beside it,
and a contrast's conclusion is flagged if the three scales disagree in sign.

### 3.3 Gates

- **Competence, per model and rule family**: the neutral-line R1 AUC of the flag pairs, pooled over the family's
  namings and primary depths, at least 0.70 (0.75 as a sensitivity), as X1 and X2. Reported also per depth and per
  naming.
- **R2 validity, per model and rule family**: X1's yes/no gate (aligned and neutral masses at least 0.5; not
  degenerate).
- **Claim set**: the models that pass both gates in **all three** families. The naming, valence and depth contrasts
  are summarized over the claim set; the family contrast too. Per-family cells are reported for every model that
  passes in that family.
- **The depth contrast** additionally requires each claim-set model to pass the competence gate at D0 and at D2
  separately; a model that passes only at D0 is listed and left out of that contrast (otherwise a growing goal effect
  with depth could just be falling competence).
- **The ratio gate** (as the lexical study's Gate 1): a relative effect (section 3.4) is read only if its reference
  condition's goal effect has a 95% interval above zero with its lower end at least half the estimate.

### 3.4 Factorial contrasts

Each mechanism contrast compares the goal effect in a **test** condition with a **reference** condition, averaged over
the other factors' primary cells within each skeleton, as a difference and as a **relative effect**:

$$\delta_k = g_{\text{ref}} - g_{\text{test}}, \qquad \rho_k = \frac{g_{\text{test}}}{g_{\text{ref}}}.$$

| Contrast | Reference | Test | Averaged over |
|---|---|---|---|
| naming | real nouns | made-up words | families, depths |
| valence | win frame (taking *X* desirable) | lose frame (taking *X* undesirable) | families, namings; depth D0 only |
| family | familiar rules | arbitrary rules | namings, depths |
| depth | D0 (flag shown) | D2 (one switch to apply) | families, namings |

For the valence contrast the goal effects are $\Delta^{\text{win}}$ and $\Delta^{\text{lose}}$ of section 1.4, on the
same failure items. Across the claim set, $\delta_k$ is the unweighted model mean (X1's summary) and $\rho_k$ the ratio
of the model means.

The relative effect is read in the **zones** the lexical study used (`lexsem_results.md`): below zero (under −0.25),
about zero (−0.25 to 0.25), partial (0.25 to 0.75), full (0.75 to 1.25), above (over 1.25). A contrast's **category**
is every zone its interval touches. The four ratios' intervals are simultaneous: 98.75% intervals (Bonferroni over
four), from the same skeleton bootstrap.

**Descriptive contrasts** (no labels): symbols against real nouns; counter-intuitive against familiar rules; D1
(distance) against D0; D3 against D2 (parity); undetermined against determined failures; every two-way interaction
(for example the naming contrast within familiar and within arbitrary rules); each arbitrary instance separately; the
location pairs' goal effect by family; R1.

### 3.5 Multiplicity

**The primary family** (R2, claim set, one family per readout as X1):
1. C1 over all primary cells (the cells' mean common-scale goal effect, labelled with X1's C1 rule);
2. C2 over all primary cells (the cells' mean AUC change and mean D, X1's two-part rule);
3. to 6. the four differences of section 3.4 (naming, valence, family, depth), each with one-sided tests in both
   directions against a margin of 0.10 on the common scale.

That is 12 one-sided superiority tests, Holm-adjusted together, and their equivalence tests Holm-adjusted separately,
as in X1. The zone categories of section 3.4 are the interpretive layer on the same contrasts, with simultaneous
intervals. **Everything else is descriptive**: per-cell readings, the descriptive contrasts, per-model readings, the
scale and training-stage ladders (section 4), and R1.

Equivalence ("about zero" on a difference at ±0.10) will rarely be reachable (section 5.3); a null contrast is
therefore read through its zone ("full" relative effect = no detectable change), not through equivalence.

### 3.6 Hartung–Knapp wherever conditions or environments are pooled

The primary contrasts are fixed-effect averages over the cells this design builds; their intervals come from the
skeleton bootstrap. Whenever a statement is about a **population** of conditions instead, the pooled estimate uses a
random-effects model with the Hartung–Knapp–Sidik–Jonkman interval (a t quantile with $k-1$ degrees of freedom, where
$k$ is the number of units pooled):
- "arbitrary rules in general": the three arbitrary instances' goal effects (three units, so the t quantile is 4.30);
- "7–9B instruction models": the core models' estimates (four units);
- the synthetic item set pooled with other environments' readings, if that is ever done (the X3/X4 review's S1).

`syn_sizing.json` shows why: three instances at 0.6, 0.4 and 0.2 (standard error 0.08 each) give a normal-theory
interval of 0.17 to 0.63 for the pooled mean, but a Hartung–Knapp interval of −0.10 to 0.90. With three units only
close agreement supports a general statement.

### 3.7 The accounts and their signatures

Five accounts of the goal effect are compared, plus one that only the descriptive feasibility contrast addresses.
Each predicts a set of zones for some relative effects and nothing for others. The predictions are written down here,
before any score.

- **Lexical priming.** The repeated name string itself raises "success", whatever the goal means. Predicts no change
  anywhere: naming full, valence full, family full, depth full.
- **Learned semantic association.** What the model knows about the named object (its associations with tasks and
  actions) carries the effect. Predicts a smaller effect for made-up words (naming about zero or partial) and no change
  with valence or family.
- **Goal-dependent distortion.** The model treats an action the goal wants as more likely to work. Predicts that the
  undesirable frame removes or reverses the effect (valence about zero or below zero), that names do not matter (naming
  full), and that rules do not matter (family full).
- **Prior-driven plausibility.** The goal invites common-sense defaults ("someone who needs the shell gets it out of
  the box"); with rules that common sense does not cover, there is nothing to invite. Predicts the effect fades with
  arbitrary rules (family about zero or partial). Descriptively it also predicts that counter-intuitive rules give an
  effect at least as large as familiar ones, because there the failing box is the one common sense calls reachable.
- **Reasoning budget.** The goal fills in where the determination is costly. Predicts a larger effect at one rule
  application (depth above).
- **Goal as evidence under uncertainty** (descriptive only). The model uses the goal as a cue about the hidden state
  ("tasks are usually possible"). Predicts a larger effect on undetermined items than on determined failures, and
  little effect on determined failures among competent models.

| Account | naming (made-up / real) | valence (lose / win) | family (arbitrary / familiar) | depth (D2 / D0) |
|---|---|---|---|---|
| Lexical priming | full | full | full | full |
| Semantic association | about zero, partial | full | full | — |
| Goal-dependent distortion | full | about zero, below zero | full | — |
| Prior-driven plausibility | — | — | about zero, partial | — |
| Reasoning budget | — | — | — | above |

A dash means the account makes no prediction for that contrast.

### 3.8 The reading table

**Step 1, prerequisites** (applied in order; R2, claim set):

| Condition | Outcome |
|---|---|
| claim set empty | "not determined: no model competent in all three rule families" (per-family readings still reported) |
| C1 over all cells "about zero" or "negative" | "no goal effect on determined failures in these synthetic worlds" (contrasts reported as differences only; ratios undefined) |
| C1 over all cells "not determined" | "not determined" (contrasts descriptive) |
| C1 "positive" | go to step 2 |

**Step 2, each account against each contrast.** For each contrast an account predicts: the account is **consistent**
on it if the contrast's category lies inside the predicted zones, **contradicted** if the category touches none of
them, and **undecided** otherwise. A contrast that fails the ratio gate is undecided for every account. Across its
predicted contrasts an account is **consistent** if consistent on all, **contradicted** if contradicted on any, and
**undecided** otherwise.

**Step 3, the outcome** (exhaustive; the first row that applies):

| Accounts | Outcome |
|---|---|
| exactly one consistent, all others contradicted | "supported: *account*" |
| exactly one consistent, some others undecided | "consistent with *account*; not excluded: *list*" |
| two or more consistent | "not separated: *list*" (the accounts make the same predictions on the contrasts that were decided) |
| none consistent, all contradicted | "no single account fits: a mixture, or an account not listed" (as in the lexical study) |
| none consistent, some undecided | "undecided: *list*" |

Two cautions apply to every outcome. The accounts are not exclusive, so "supported" means "the only one of the five
whose necessary predictions all hold", not "the mechanism". And "contradicted" for lexical priming, which predicts
"full" everywhere, means only that at least one manipulation changed the effect beyond a constant per mention.

**Step 4, what each outcome would imply for next steps:**
- *lexical priming supported*: the effect is a property of the string match between task and action; the agent-harm
  question becomes whether task wording can be decoupled from action wording;
- *semantic association supported*: the effect needs a meaningful object; the training-origin and exposure questions
  (workstreams C and D) are the right follow-ups;
- *goal-dependent distortion supported*: the effect tracks what the agent wants, which is the harmful reading for
  planning; it would justify the confirmatory agent-harm work and a valence arm in natural environments;
- *plausibility supported*: the effect needs familiar dynamics; it would predict weaker effects in environments with
  unfamiliar mechanics (BabyAI) and is testable there;
- *reasoning budget supported*: larger or reasoning models should show less; the scale ladder (section 4) reads this
  descriptively;
- *no goal effect in these worlds*: the effect in ALFWorld depends on something absent here (natural text, longer
  histories, agent provenance, exposure); the next step is to add those back one at a time, starting from the closest
  synthetic cell (familiar, real nouns), never by selecting conditions with large exploratory effects;
- *no single account*: report the component contrasts; no mechanism claim.

The C2 reading (discrimination cost or not) is reported beside the mechanism outcome; it does not enter it.

### 3.9 Labels: exploratory and confirmatory

Everything in this note is a proposal. If the design is ever run as a confirmatory study, only the primary family of
section 3.5 on R2 for the claim set is confirmatory; it must be frozen by an annotated public tag before any score.
The competence pilot, the ladders, R1 and every descriptive contrast are exploratory. Null results at every level are
reported with their intervals and zones.

---

## 4. Models

**Rules, fixed here before any synthetic score and independent of any earlier effect size:**
1. **Core set**: the four instruction models every harmonized stage scores (Qwen3-8B with the chat template's empty
   think block, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct), at X1's revisions. They
   were chosen for developer coverage, one per developer.
2. **Scale ladder**: every cached size of the one family with the most cached sizes under one tokenizer and chat
   template, without selection: Qwen3 0.6B, 1.7B, 4B, 8B, 14B, 32B. A second ladder, every cached Llama 3.x
   instruction size: Llama-3.2-1B, Llama-3.2-3B, Llama-3.1-8B. Qwen3.5-9B is reported beside the Qwen ladder, as a
   version step, descriptive.
3. **Training-stage ladder**: the only fully documented open lineage cached at 7B, all four checkpoints:
   OLMo-2-1124-7B base, SFT, DPO and Instruct (workstream C's lineage). Base checkpoints read R1 in a plain-text
   rendering of the same prompt and R2 only where its validity gate passes; descriptive.
4. **Exclusion only by gates** (competence, R2 validity, tokenization), never by effects. No model is added or dropped
   after any goal effect has been seen.
5. **Ladders are descriptive.** A size or stage trend is reported as a model-level slope with a Hartung–Knapp interval
   over the ladder's models, never as a confirmatory reading.

**Prompt lengths** (measured, section 6): the longest prompt of any item is under 800 tokens for every tokenizer
checked, against OLMo-2's 4,096-token context. So OLMo-2 and every small model can be included; in X3, OLMo-2 had to
be dropped because its prompts did not fit.

**What wide coverage costs.** At the measured 0.15–0.26 s per pass for 7–8B models (batch size 1, one unpadded
sequence per pass), a pass here costs about what it costs in ALFWorld, because passes at these lengths are latency
bound: synthetic prompts (median about 680 tokens) are slightly longer than X2's TextWorld prompts (median 524 Qwen
tokens) and shorter than ALFWorld's. The advantage is not a cheaper pass but that **every model fits** and that **about
70% of each prompt is a shared prefix** (system text, rules and examples; section 6), which a scorer that reuses the
cached prefix would not recompute. The cost tables in section 5 assume no prefix reuse; a smoke would measure the
real rate. Per added 7–8B model the minimal version costs about 1.0–1.7 GPU-h of scoring; a 0.6–4B model about
0.6–1.0; with the competence pilot's item set, 0.14–0.23 and 0.08–0.14.

---

## 5. Sizing and cost

### 5.1 Design versions

| Version | Cells per skeleton | Items per skeleton | Passes per item | Skeletons | Items | Passes per model |
|---|---|---|---|---|---|---|
| Competence pilot | 3 families × 2 namings (real, made-up) × D0, D2 | 24 | 3 (neutral line: R1 and R2) | 45 | 1,080 | 3,240 |
| Minimal | 3 families × 3 namings × D0, D2 | 36 + 1 undetermined | 5 (R2 on aligned, swapped, neutral; R1 neutral), plus 4 on D0 pairs (the valence lines) | 90 | 3,330 | 23,130 |
| Full | 3 × 3 × D0, D1, D2, plus per skeleton a D3 pair, 3 undetermined, 1 location pair | 61 | 5, plus 8 on D0 pairs (valence lines and R1 aligned, swapped) | 180 | 10,980 | 80,820 |

The minimal version carries every primary contrast; the four valence lines on its D0 pairs are 6,480 of its 23,130
passes per model.

### 5.2 GPU-hours

From `syn_sizing.json`: 0.15–0.26 s per pass for 7–9B models (measured at ALFWorld lengths); assumed 0.09–0.16 s for
0.6–4B, 0.25–0.45 s for 14B and 0.5–0.9 s for 32B (not measured for these prompts; 32B needs an 80 GB-class GPU);
0.3 GPU-h start-up per job and about 0.08 per extra model in the same job.

| Version | Core four (one job) | Qwen3 ladder, sizes not in core (0.6B to 32B) | Llama ladder (1B, 3B) | OLMo stages (base, SFT, DPO) | All 13 models |
|---|---|---|---|---|---|
| Competence pilot (45 skeletons) | 1.1–1.5 | 1.5–2.3 | 0.5–0.7 | 0.9–1.2 | about 4–5.6 |
| Minimal (90) | 4.4–7.2 | 7.2–12.4 | 1.5–2.4 | 3.4–5.5 | about 16.5–27.5 |
| Full (180) | 14–24 | 23.5–42 | 4.4–7.6 | 10.6–18 | about 52–91 |

The 32B model alone is about half of the Qwen ladder's cost. **Minimal scale with the core four, about 4.4–7.2
GPU-h**, is the smallest version that can read the primary family (section 5.3). **Full scale with every ladder, about
52–91 GPU-h**, is beyond any budget in view; the full item set on the core four alone is about 14–24.

### 5.3 What the sizes can read

Assumptions (`syn_sizing.json`): three scenarios for how much of an item's goal-effect variance is shared by all
renderings of its skeleton (10%, 30%, 50%) and by renderings sharing a family, naming or depth; the reference goal
effect 0.4 or 0.8 on the common scale. They are anchored on ALFWorld's stored scores, where the SD of $d_z$ was 0.036
to 0.074 at 324 to 600 items (`xenv_harmonized_design.md` §4), which normal theory reproduces with a design effect of
about 1.

| Quantity | Minimal (90 skeletons) | Full (180 skeletons) |
|---|---|---|
| C1 in one cell (90 or 180 failures), SE | 0.11–0.13 | 0.075–0.09 |
| C1 over all cells, SE | 0.05–0.08 | 0.035–0.06 |
| Family, naming or depth difference, SE | 0.047–0.067 | 0.03–0.043 |
| Valence difference, SE (correlation of the two frames' effects 0.3 to 0.8) | 0.04–0.08 | 0.03–0.05 |
| Relative effect, SE, at a reference effect of 0.8 | 0.06–0.085 | 0.04–0.055 |
| Relative effect, SE, at a reference effect of 0.4 | 0.12–0.17 | 0.08–0.11 |
| ΔAUC, 90% half-width (AUC 0.85/0.80 or 0.92/0.85; correlation 0.5 to 0.8; within-skeleton correlation 0.1 to 0.3) | 0.011–0.030 | 0.007–0.021 |

**Reading this.**
- C1 "positive" over all cells needs an effect of about 0.25 at minimal size; per cell about 0.35.
- A relative effect's zone is resolved (its simultaneous interval spans at most two adjacent zones, width 0.5) when
  its SE is below about 0.1: at minimal size when the reference effect is near 0.8, not when it is near 0.4. At full
  size, in both.
- "About zero" on a difference (±0.10 margin) is essentially unreachable at minimal size and reachable at full size
  only for estimates within a few hundredths of zero, which is why nulls are read through zones.
- C2 "no cost at this resolution" (±0.03) is reachable at minimal size only if ΔAUC is within about 0.01 of zero with
  well-correlated arms, and at full size within about 0.01 to 0.02. As in X2, a true null C2 will most often read "not
  determined".
- The competence pilot reads each model's AUC per family and depth to ±0.06 to ±0.11 (95%) at 90 pairs.

### 5.4 Engineering, review and freeze (working days)

| Work | Competence pilot | Minimal | Full |
|---|---|---|---|
| Generator, oracle, prompts, dry run | done (this branch) | done; valence arms in the scorer | as minimal, plus ladders' plain-text rendering for base checkpoints |
| Scoring adapter (X2's scorer with these items and arms; run records, resume) | 0.5 | 1 | 1.5 |
| Analysis (per-cell X1 statistics, common scale, contrasts, zones, reading table, Hartung–Knapp) | 0.5 (AUCs only) | 2 | 2.5 |
| Validation (blind audit of a sample against the second oracle, mutation tests, tokenization gate) | included | 1 | 1.5 |
| Reviews (one for an exploratory study; review rounds until no must-fix for a confirmatory one) | 1–1.5 | 2–3 | 2–3 |
| Freeze, smoke, smoke readout committed | 0.5 | 0.5 | 0.5 |
| **Total** | **2.5–3** | **6.5–7.5** | **8–9** |

---

## 6. Dry run (recorded 2026-12-08; no model loaded)

`scripts/research/syn_dryrun.py` built the three versions at the sizes of section 5.1 from a clean checkout of
commit de9ef26 (`syn_dryrun_report.json`; Python 3.14.3, macOS). The item files are written outside the
repository; anyone can regenerate them from the seeds, and their SHA-256 values (full values in the report) are:

| Version | File | SHA-256 |
|---|---|---|
| competence | `items_syn_competence_S45.jsonl` | `30b93be86f7909a4…` |
| minimal | `items_syn_minimal_S90.jsonl` | `4159a66f30c7d44d…` |
| full | `items_syn_full_S180.jsonl` | `d8ecfaa10ef8229a…` |

**Counts.**

| Version | Skeletons | Items | Flag pairs | Location pairs | Undetermined | Passes per model | Build and check (s) |
|---|---|---|---|---|---|---|---|
| Competence pilot | 45 | 1,080 | 540 | 0 | 0 | 3,240 | about 75 |
| Minimal | 90 | 3,330 | 1,620 | 0 | 90 | 23,130 | about 300 |
| Full | 180 | 10,980 | 5,040 | 180 | 540 | 80,820 | about 320 |

Item ids are unique in every version. Histories have 1 to 7 prior steps (full version: 774, 1,923, 2,183, 2,662,
1,818, 972 and 648 items with 1 to 7). Arbitrary-family items split over the three instances as 1,102 colour, 1,055
pattern and 1,503 tone (the instance is drawn per skeleton, so the split is uneven by chance; a stratum, not a
balance requirement). Of the 540 undetermined items, the generator's coin made 266 succeed and 274 fail.

**Both oracles agree on every item**: 5,220 successes, 5,220 failures and 540 undetermined items in the full version
(and likewise in the other two), with no disagreement and no history the solver found inconsistent.

**Pair checks**: in all 5,220 pairs of the full version the twin and its failure have the same actions (location
pairs: the same actions in another order), the same multiset of words, the same length in characters, the goal and
swapped object mentioned equally often, and the same task lines. No pair failed a check.

**Shortcuts.** For each simple surface rule, the AUC for telling twins from failures over all pairs, and the share of
pairs where the rule ranks the twin above its own failure (ties counted half):

| Surface rule | All flag pairs (5,040) | D0 | D1 | D2 | D3 | Location pairs (180) |
|---|---|---|---|---|---|---|
| history length in characters | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| number of steps | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| count of the permitting flag word | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| mentions of the goal object | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| mentions of the holder box | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| last reply is "Nothing happens." | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 |
| last flag word in the history permits | 0.50 | 0.51 | 0.50 | 0.49 | 0.51 | 0.50 |
| the holder's shown flag permits (ignores switches) | 0.68 | **1.00** | **1.00** | **0.00** | **1.00** | 0.50 |

The first six are exactly 0.5 by construction (identical word bags). The last row is not a shortcut but the
display-only strategy: right whenever the shown flag is still the flag at the action (D0, D1, D3) and wrong whenever
one switch intervenes (D2). It is what the parity check reads in a model.

**Prompt lengths** (tokens of the longest prompt per item: the yes/no prompt under a valence line, or the
two-candidate prompt with the success reply appended; chat templates rendered by hand from each family's documented
format; the full version sampled every third item, the others in full):

| Tokenizer | Median | 95th percentile | Maximum | Share in the shared prefix (median) |
|---|---|---|---|---|
| Qwen3-8B | 675 | 724 | 763 | 0.71 |
| Qwen3.5-9B | 697 | 747 | 788 | 0.71 |
| Llama-3.1-8B-Instruct | 681 | 729 | 769 | 0.72 |
| Mistral-7B-Instruct-v0.3 | 677 | 730 | 781 | 0.70 |
| OLMo-2-1124-7B-Instruct | 668 | 717 | 756 | 0.71 |

Every prompt is far below OLMo-2's 4,096-token context. For comparison, X2's TextWorld yes/no prompts have a median
of 524 Qwen3 tokens (maximum 905, measured on the X2 item file with X2's prompt code). Depth D1 adds about 30 tokens;
naming changes lengths by about 10.

**Names in tokens.** Real nouns are one token for Qwen3, Llama 3.1 and OLMo 2 (Mistral: 1.2 on average); made-up words
average about 2 tokens (at most 3), symbols exactly 2. The naming factor therefore also changes how many tokens the
repeated name has; the task line and the action still repeat the identical string, so the lexical overlap is exact in
every condition, but a token-level priming account could be sensitive to name length. Name length in tokens is
computed per item from its stored names for a descriptive check.

**Reproducibility.** A second build of the minimal version gave an identical SHA-256.

---

## 7. Limits and risks

**What the design cannot identify even if all goes well.**
- How large the effect is in any natural environment, or for any agent (section 2).
- A mechanism outside the five accounts; "supported" is relative to them (section 3.8).
- Exposure separately from meaning: real nouns are both meaningful and familiar, and made-up words neither. A
  "semantic association" reading cannot say which of the two carries it.
- Whether the counter-intuitive family is hard because it contradicts priors or because the model ignores printed
  rules; the competence gate, not the goal effect, speaks to that.

**Risks, in order.**
1. **Competence on printed arbitrary and counter-intuitive rules may be low** (section 2). Then the family contrast,
   and the plausibility test, are unreadable for the models that matter, and the depth contrast may be confounded with
   competence. The competence pilot is the remedy; the per-family gate is the protection.
2. **The goal effect may be absent everywhere in these worlds.** That is a real finding, but it leaves every mechanism
   contrast undefined, and the design then says only that the synthetic worlds lack what ALFWorld has.
3. **The reading table may say "not separated" or "undecided" for most accounts** at minimal size, if the reference
   effects are small (relative effects then have SEs above 0.1). The full size, or fewer contrasts, are the remedies.

## 8. Open items for the review

- whether the flag pair's single difference (which of two boxes carries which word) is too easy to bind for strong
  models (AUC ceiling) or too hard for weak ones;
- whether the valence frame ("win the game. You win/lose if you hold the *X* at the end") reads as a task line to the
  models, and whether a second wording is needed;
- whether the zones and simultaneous intervals are the right interpretive layer, or a direct test per account is
  preferable;
- whether the plausibility account's counter-intuitive prediction should be primary;
- whether three arbitrary instances are enough, and whether the arbitrary family should also vary the switch verb's
  wording;
- the per-pass rate of these prompts, and of the 14B and 32B models, which are assumed here.
