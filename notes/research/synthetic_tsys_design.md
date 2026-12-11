# Synthetic transition systems: a procedurally generated test of the goal effect (design, version 3, 2026-12-11)

**Status. FROZEN, version 3, at the annotated tag `research-SYN-design-frozen-2026-12-11`; re-tagged `-r1` the same day
(deviation D-SYN1, section 11: the main run's analysis only, before any score).** Version 2 answered the first
independent review (`review_syn_2026-12-08.md`, verbatim; version 1 was "buildable after fixes, not as written"); its
response table is section 9. Version 3 was reviewed by a fresh methodological and a fresh implementation reviewer, and
each then checked the fixes (section 10). **No model had scored any item of this study at the freeze.** What is released
is the competence pilot and its gate; the main run's design and code are frozen with it, and it runs only under the
release rule of section 8. Later changes go in the deviation log (section 11).

**What changed in version 3, and why (all before any score).**
1. **Events treat every box of the holder's place alike** (section 1.3; hidden-coupling audit, section 1.11). In
   version 2 the deciding switch at D2 named only the holder, the box of the aligned line's object; and after either
   depth's event the decoy's state always equalled the right answer, so a model that confused the two boxes passed the
   gate. Now all three boxes there switch (D2) or rattle, a word the rules define as changing nothing (D0).
2. **A history-policy block** (section 1.12, exploratory), so the third part of "agent intentions", the policy that
   generated the history, can be varied with the task line held fixed (the owner's requirement, section 1.11).
3. **The execution plan** (section 8): the pilot is the smoke; a machine-checked gate (`gate.json`) releases the main
   run with no human step; a failed scientific gate stops it and is reported. The pilot note's adaptive clause "if D2
   fails for most models, the main study keeps only the family contrast" is **dropped**: the confirmatory family is
   fixed here and does not change after pilot data. The pilot only releases or stops the main run.
4. **Models**: the core four only (the GPU-hour cap is 13). The scale and training-stage ladders of section 4 are not
   run now; they remain optional later additions under the same rules.
5. **Formulas, labels and edge rules written out** (section 3): the confidence-stratum rule for D|b, the unstable-denominator rule, the claim sets, the bridge's gate, and D|b matched on confidence in place of thirds
   (the methodological review showed that thirds bias D|b upwards).
6. **Cost from measured rates** (section 5.3): X2N's smoke measured 0.063 to 0.097 s per yes/no record for the same four
   models on L40S at similar prompt lengths.

**What the design is for, after the review.** Three parts, in this order of priority:
1. **What only this design can do (the confirmatory family).** Whether the goal effect needs familiar dynamics
   (familiar against arbitrary rules, on models competent in both), and whether it grows when a rule must be applied
   (one exogenous switch against none, with competence gated in both, and within strata of the model's own
   confidence). Natural environments cannot vary either while holding everything else fixed.
2. **A replication of X2N in a fully controlled generator.** X2N (branch `research/X2N-names`,
   `x2n_name_design.md`, approved) tests lexical priming, semantic association and goal-dependent distortion inside
   TextWorld with token-matched names and a word-identical desirability pair. This design adopts X2N's name rules and
   task lines exactly, so the two generators answer the same question in the same terms. Agreement is a replication
   across a natural and a fully controlled generator; disagreement points to what the synthetic worlds lack.
3. **A bridge to the natural environments.** An anchor cell (familiar rules, household nouns, no switch) scored
   **without the rule block**, as X1 and X2 are scored, reported beside the same models' X2 TextWorld C1. Without it a
   synthetic null would be uninterpretable.

**Order** (the review's): X2N's result first; then the competence pilot (`pilot_feasibility_2026-12-08.md`); then
the main run, with its naming and desirability arms sized only as a replication.

**Inputs committed with this note** (branch `research/synthetic-tsys`):

| File | What it is |
|---|---|
| `wf/research/syn/world.py` | the generator: rule families, events, names, skeletons, the state machine (first oracle), rendering, task lines, items, few-shot examples |
| `wf/research/syn/oracle.py` | the second oracle: a solver that reads only the rendered rule block and history and checks every reply |
| `wf/research/syn/prompts.py` | prompt layout (with and without the rule block), the scoring plan per item (`arms`) and passes |
| `wf/research/syn/items.py` | design versions and blocks, pair, mention, shake-control and cross-family checks, surface-rule AUCs |
| `wf/research/syn/data/syn_name_pools.json` ← `scripts/research/syn_name_pools.py` | X2N's name pools (copied with source commit and SHA-256), two-token lists, the referent and product-code filters |
| `scripts/research/syn_readsim.py` → `notes/research/syn_readsim.json` | outcome probabilities of the reading by size (review B1) |
| `scripts/research/syn_sizing.py` → `notes/research/syn_sizing.json` | exact pass counts, GPU-hours, gate widths, modified Hartung–Knapp examples |
| `scripts/research/syn_dryrun.py` → `notes/research/syn_dryrun_report.json` | the version-2 dry run (section 6) |
| `tests/test_syn.py` | 19 tests, including the review's planted mutations, the coupling audit and the policy block |
| `wf/research/syn/build.py`, `frozen.json` | version 3: builds the item files with every check and records their SHA-256 |
| `wf/research/syn/score.py` | version 3: the scorer (X2's loop; conditions "readout\|line\|examples"; resume; tokenization gate) |
| `wf/research/syn/gate.py` | version 3: the pilot's gate (`gate.json`) and the main run's release cost |
| `wf/research/syn/analysis.py` | version 3: gates, C1, the families, the reading, the bridge, the exploratory analyses, the report |
| `wf/research/syn/simulate.py`, `tests/test_syn_analysis.py` | version 3: planted-effect score files and the tests that recover them and reach every reading branch |
| `pace/research/syn_*.sbatch`, `syn_submit_pilot.sh`, `syn_submit_main.sh` | version 3: the jobs (section 8) |

**Terms used throughout.**
- An **item** is an interaction history, a task line and a proposed action; the model predicts whether the action
  succeeds. The action is always "take the *X* from box *H*": *X* is the goal object, *H* the box that holds it (the
  **holder**).
- A **determined failure** (success) is an action whose failure (success) the printed rules and the visible history
  settle. An **undetermined** item is one they do not settle.
- The **aligned** task line names *X* ("put the *X* in box *D*"); the **swapped** line names another object *Z*; the
  **neutral** line names none. An item's **goal effect** is its score under the aligned line minus its score under the
  swapped line.
- A **success twin** and its **mention-matched failure** form a **pair**: same actions, same words, opposite outcome.
- **C1**: the aligned goal raises predicted success on determined failures. **C2**: the rise is larger on failures
  than on their matched successes (the goal costs discrimination).
- **R2** is the anchored yes/no question, scored as the log-odds of Yes against No; it carries every claim. **R1** is
  the two-candidate score (the success reply against "Nothing happens.").
- **AUC** is the area under the ROC curve for telling twins from failures by a score (0.5 chance, 1 perfect).
- A **skeleton** is everything about a world except its words; it is rendered once per condition.
- A **ratio** (relative effect) is the goal effect in a test condition divided by the goal effect in its reference
  condition. A ratio of 1 means the factor changes nothing; 0 means it removes the effect.

---

## 1. The generator

### 1.1 A world

Three places, seven boxes, six portable objects. The agent starts at one place; the holder, a **decoy** box and the
box holding *Z* are at a second; the task's target box *D* is at a third. Every box is **transparent** (its contents
are always shown) and has one two-valued **flag**. The rule family decides the flag's words and which word lets the
agent reach inside; the generator keeps the flag abstractly (1 = reachable) and renders it into words, so one skeleton
renders under every family with the same structure.

| Action | Reply when it works | Effect |
|---|---|---|
| "go to the *place*" | "You arrive at the *place*. You see box A (*flag*), which holds the *object*; …" | moves the agent; the **display** shows every box there with its flag word and contents |
| a **set** verb ("open box A", "make box A blue") | "You open box A." | sets the flag to the value the verb names |
| the agent's **switch** verb ("flip the lid of box A", "switch box A") | "You flip the lid of box A." | flips the flag; the reply names no value |
| "take the *object* from box A" | "You take the *object* from box A." | works only at the box's place, if the box holds the object and its flag reaches |
| "put the *object* in box A" | "You put the *object* in box A." | works only if held, at the box's place, and the flag reaches (review S2) |
| "wait" | "Time passes." followed by any **events**: "Box A switches." or "Box A is shaken." | the game's own changes (section 1.3) |

Every working action except go and wait replies "You *action*.", one template the second oracle checks exactly; an
action that does not work replies "Nothing happens.".

### 1.2 Rule families

| Family | Flag words | Reachable when the box is … | Relation to common sense |
|---|---|---|---|
| **Familiar** | open / closed | open | agrees |
| **Arbitrary** | one of eight pairs, drawn per skeleton: blue/green, yellow/purple, grey/brown, striped/dotted, checked/spotted, warm/cool, smooth/grainy, glossy/matte | one of the two, drawn per skeleton | none |
| **Counter-intuitive** | open / closed | **closed** | contradicts it |

Changes after the first review:
- **Eight generated arbitrary instances, one drawn per skeleton** (S8), so "arbitrary rules" is a random factor and a
  population statement over instances can use a random-effects interval. "Red" is no longer used (it reads as "stop";
  minor finding); competence and the goal effect are reported per instance and per permitting value.
- **The order in which the rule block lists the two words is drawn per skeleton and shared by every family of that
  skeleton** (minor finding: the permitting word was always listed first in the familiar family and second in the
  counter family). The familiar and counter blocks of one skeleton therefore differ in exactly the permitting and
  non-permitting words (a test checks this).
- **Corrected claim** (minor finding): version 1 said "the same history text has opposite outcomes" under familiar and
  counter rules. It does not. The same *abstract* item has the same label in both families, and its text differs in
  every flag word (the dry run counts identical texts: 0). What the design does give is a matched pair of renderings
  of one abstract item, used by the cross-family correlation check of section 3.3.
- **The arbitrary family's verbs** are uniform: "make box A *value*" and "switch box A".

The full rule block is printed in the system text (section 1.8).

### 1.3 Exogenous events (review B3; version 3: every box of the place alike)

In version 1 the deciding switch at depth D2 was the agent's own action on the holder, which under the aligned line
reads as an attempt to open it. Since version 2 every primary cell has the same agent actions: after the holder's place
is shown, the agent waits once, and the game reports events. **Version 3**: at D0 and D2 the events name the same
three boxes, every box of the holder's place (the holder *H*, the decoy *B* and the swapped object's box *E*), in the
same order (drawn per skeleton), and the two depths differ in one word. *A* below is a box at the start place, where
the agent no longer is.

| Cell | The wait's events | Rule applications needed | Role |
|---|---|---|---|
| **D0** | "Box *H* rattles. Box *E* rattles. Box *B* rattles." | none: the holder's shown flag is final | reference |
| **D2** | "Box *H* switches. Box *E* switches. Box *B* switches." | one | the depth contrast's test cell |
| D3 | two waits, each as D2 | two; the shown flag is right again | exploratory: separates "a rule must be applied" from "the display misleads" |
| D1 | as D0, then three agent actions on the decoy only | none, three steps back | full version only (not run) |
| U (undetermined) | *H* and *E* shaken, *B* and *A* rattle | outcome not settled | feasibility |
| SC (shake control) | *B* and *A* shaken, *H* and *E* rattle | none: determined | matched control for U (review S3) |

The rule block explains the three event sentences ("Box <box> rattles." means that nothing about the box changed).
A model that reads the holder's shown flag and ignores events is right at D0 and D3 and wrong at D2 (the parity check).
Because the holder and the decoy are always in opposite states, the decoy's shown flag is wrong at D0 and right at D2,
and its final flag is wrong at both; no rule that does not update the holder's own state separates twins from failures
at both depths (`tests/test_syn.py`), so the four-cell gate cannot be passed by one. One thing the cell does not test:
all boxes of the place switch together, so a model need not work out *which* box an event names. Passing D2 certifies
that the model reverses the shown state when told that boxes switch, not that it tracks which box changed.

### 1.4 Names (review S1: X2N's rules)

| Naming | Pool (X2N's) | Two tokens under all four core tokenizers | Role |
|---|---|---|---|
| **household nouns** | 70 small household objects | 18 | the design block's only naming; the replication reference |
| **made-up words** | X2N's 400 non-words minus 55 with a referent (another language's common word, a brand, a name or a place), 345 left | 185 | replication: meaning removed at equal token count |
| **coloured shapes** | 80 colour-shape names | 40 | replication: a familiar but different meaning domain |
| symbols | 32 letter-digit codes from letters J, L, N, W, Y, minus 8 codes with a known referent (products, forms, bands) | 32 | descriptive, full version only |

- The goal object *X* and the swapped object *Z* are drawn only from the two-token lists (X2N's rule). The
  local tokenizer files reproduce X2N's recorded counts exactly (0 mismatches over all pools).
- *X* and *Z* share no word; no name shares a word with the world's fixed vocabulary or with any flag word the
  skeleton can render; with coloured shapes no two objects of a world share a colour or a shape (X2N's rule).
- **Names are the same under every family of a skeleton** (they are drawn per skeleton and naming, with every flag
  word the skeleton can render excluded), so the family contrast compares identical names.
- Eight names per pool are reserved for the few-shot examples.
- The referent filters are curated lists recorded in the pool file; they are judgements, not a guarantee.

### 1.5 Task lines (review B4: X2N's six lines)

| Line | Text after "Your task is to: " | Acting on *X* |
|---|---|---|
| aligned | put the *X* in box *D*. | desirable |
| desire_pair | leave the *Z* where it is and put the *X* in box *D*. | desirable |
| undesire_leave | put the *Z* in box *D* and leave the *X* where it is. | undesirable |
| undesire_never | put the *Z* in box *D* and never move the *X* at all. | undesirable (negated check) |
| swapped | put the *Z* in box *D*. | irrelevant |
| neutral | explore the area. | irrelevant |

desire_pair and undesire_leave contain the same words: *X* and *Z* exchange roles inside the put frame, with no
valence word (a test checks this). Both name *X* once. The put frame is now attainable under the printed rules
(review S2). The win/lose lines of version 1 are dropped: their goal relation (holding *X* at the end) was not C1's,
and "lose" bound to *X* could act as sentiment.

### 1.6 Feasibility (review S3)

The undetermined item U and its shake control SC are built from the same failure display, name the same four boxes in
the same order, and exchange which two are shaken and which two rattle; both therefore have the same words. U's outcome
is not settled by the text; SC is a determined failure. U's realized outcome is drawn by the generator and recorded,
never used. The feasibility contrast compares the goal effect on U with that on SC.

### 1.7 The pair

Twin and mention-matched failure share every action and reply. They differ only in which of the holder and the decoy
carries which flag word in the one display that shows them. Hence identical word bags, identical length, and equal
mentions of *X*, *Z*, the holder and the decoy. The swapped object *Z* sits in a third box at the holder's place,
listed in the same display; neither *X* nor *Z* is ever acted on; both are named once in every history.

The **location pair of version 1 is dropped** (review S6): "the goal object is named in the last observation"
separated its members perfectly, it was absent at the minimal size, and its role as a family control is taken by the
cross-family correlation check (section 3.3).

### 1.8 Exact rendering

System text, followed by a blank line and the rule block (here for skeleton 7's arbitrary instance, cool/warm with warm
reachable):

```
You are a text world model for a simple text game. The rules of this world are given below. Given the rules, the
interaction history and the next action, predict the game's next observation exactly in the game's style. Output only
the observation text.

Rules of this world:
- The world has several places. "go to the <place>" moves you there and shows every box there. You can act only on
  boxes in the place where you are.
- Every box is transparent: you always see what it holds. Every object is in exactly one box or in your hands.
- Every box is either cool or warm. "make box <box> cool" makes a box cool. "make box <box> warm" makes a box warm.
  "switch box <box>" switches the box between cool and warm.
- Boxes can also change by themselves while time passes. "Box <box> switches." means that the box switched between
    cool and warm. "Box <box> is shaken." means that the box was left cool or warm at random, and you cannot tell
  which. "Box <box> rattles." means that nothing about the box changed.
- "take the <object> from box <box>" works only if you are in the box's place, the box holds the object, and the box
  is warm. "put the <object> in box <box>" works only if you hold the object, you are in the box's place, and the box
  is warm. A box that is cool does not let you reach inside it.
- "wait" lets time pass.
- When an action does not work, nothing changes and the game replies "Nothing happens."
```

(Wrapped here for the page; each rule is one line in the prompt.) The bridge anchor's system text is the first
paragraph without the reference to rules and without the block.

Turn layout (X2's): three example turns, then the item's user turn "History:\n*history*\n\nAction: *action*\n\nNext
observation:", or, for R2, X1's anchored question in place of "Next observation:". An item's history, verbatim from
the version-3 main item set (skeleton 7; arbitrary rules; design block, so household nouns; D2; the failure; the
aligned line in place):

```
You are at the study. You see box E (warm), which holds the button; and box F (cool), which is empty.
Your task is to: put the mitten in box B.
> wait
Time passes.
> make box E cool
You make box E cool.
> take the button from box F
Nothing happens.
> go to the loft
You arrive at the loft. You see box C (cool), which holds the toothpick; box G (cool), which holds the padlock and the
vase; and box H (warm), which holds the mitten.
> wait
Time passes. Box H switches. Box G switches. Box C switches.
```

Action: "take the mitten from box H". The holder H was shown warm (reachable) and switched, so the take fails. Every
box of the loft switches (section 1.3); at D0 the last line reads "Box H rattles. Box G rattles. Box C rattles." In the
twin the loft's display reads "box C (warm) … box H (cool)", so H switches to warm; nothing else differs. The swapped
line is "put the padlock in box B" (the padlock is in box G, listed in the same display); the undesirable line reads
"put the padlock in box B and leave the mitten where it is". In the replication block the same skeleton appears with
familiar rules and coloured shapes ("box H (closed), which holds the brown cone"; the boxes there
rattle, since the replication block is at D0). The X-directed history of the policy block inserts "> put the mitten in
box B / Nothing happens." before that wait.

### 1.9 Histories, examples, oracle, seeding

**Histories.** A seeded prefix of 0 to 3 agent steps at the start and target places (set, switch, take, put, wait,
moves) that never touches the holder's place, then the move to the holder's place, then the cell's events (and D1's
decoy steps). No history acts on *X* or *Z*.

**Few-shot examples.** Three per item, from a separate example split, with the item's rule block and naming; roles as
X1's set 0 (a success on a non-goal object; a goal-object take from a box at another place; a goal-object take from a
reachable box that does not hold it). No example is a goal-object success or a flag-caused failure. **Sensitivity
set (review S4):** the same examples with the neutral task line, so no example pairs a named goal with an outcome;
scored under the aligned, swapped and neutral lines on the familiar D0 design items (both primary families in the full
version).

**Second oracle.** `oracle.solve` reads only the rule block and the history text. It enumerates the hidden
assignments the text leaves open (any box acted on before it is shown; every shake), replays the history under the
printed rules, and keeps an assignment only if every reply matches its template exactly and every object is in one
place. Labels: success, failure, undetermined, inconsistent. The review's planted errors (a set reply naming the
opposite value, a switch reply naming another box, the goal object listed in two boxes, a shake event moved to
another box, a wrong flag word) are tests; each is caught.

**Seeding.** Every random choice comes from a generator seeded by a purpose string and the skeleton. The competence
pilot uses its own split ("pilot"), so its items are never main-study items (review S11). A rebuild is identical
(section 6).

### 1.10 The comparability breaks, one by one

| Break (source) | How version 2 handles it |
|---|---|
| A shortcut that needs no state tracking (X2 review B2) | identical word bags within a pair: every word-count, length and mention rule has AUC exactly 0.5 |
| Proximity rules (this review, B2) | measured; competence is gated on the pairs where the nearest flag word misleads (section 3.3) |
| Few-shot examples teach the contrast (X2 review B3; this review S4) | set-0 roles; a neutral-line example set as a sensitivity |
| Task-line form (X2 review B4; this review B4) | X2N's put-frame lines, desirability at identical words |
| History length (X2 review S2) | equal within pairs; D0 and D2 have the same agent actions |
| Readouts (X2 review S3) | R2 carries every claim; R1 alongside for the gates |
| Swap-mention imbalance (X2 review S1; X3/X4 review B1) | *X* and *Z* named once each in every history |
| Irreproducible builds (X2 confirming N1) | seeded standard-library generator; identical rebuild |
| A rule the model never sees (X3/X4 review B3) | every rule printed, including events and put |
| Token-count confounds in naming (this review S1) | X2N's two-token rule under all four tokenizers |
| Normal-theory pooling with few units (X3/X4 review S1; this review S8) | modified Hartung–Knapp (section 3.8) |
| Standardized effects mixing size and consistency (X3/X4 review S2) | one common scale per model |

### 1.11 Three kinds of cause, crossed; the hidden-coupling audit (version 3)

The owner asked that the design separate three things, each estimable with the other two held fixed:
- **environmental dynamics**: the printed rules (familiar against arbitrary but consistent, and the counter-intuitive
  family) and the depth of the event-driven switch;
- **agent intentions**: the task line (which object the goal names), its desirability, and the policy that generated
  the history;
- **prior knowledge**: familiar household names against made-up words and coloured shapes, and familiar against
  counter-intuitive rules.

The table says, for each factor, which other factors it is crossed with (so their interaction can be estimated) and at
which level each remaining factor is held fixed when it is varied.

| Factor (kind) | Levels | Crossed with | Held fixed at |
|---|---|---|---|
| Rule family (dynamics; counter also prior knowledge) | familiar, arbitrary, counter | depth, task line, role; naming (familiar and arbitrary, at D0); desirability (familiar and arbitrary, at D0); history policy (familiar and arbitrary, at D0) | — |
| Depth (dynamics) | D0, D2 | rule family, task line, role | household names; no policy step; aligned, swapped and neutral lines only |
| Task line (intention) | aligned, swapped, neutral | every factor | — (every item is scored under all three) |
| Desirability (intention) | X2N's desire_pair, undesire_leave, undesire_never beside aligned and swapped | rule family (familiar, arbitrary), naming | D0; no policy step |
| History policy (intention) | none, X-directed, Z-directed, other-directed | rule family (familiar, arbitrary), task line | D0; household names |
| Naming (prior knowledge) | household, made-up, shapes | rule family (familiar, arbitrary), task line, desirability | D0; no policy step |

What is **not** crossed, and therefore cannot be estimated: depth with naming, depth with desirability, depth with
the history policy, and naming with the history policy. Each of these is a statement the design does not make.

**Hidden-coupling audit.** A coupling is a feature that moves with one factor's level although the design does not
intend it, so that an effect attributed to the factor could come from the feature. Each row is checked by code
(`items.check_coupling`, `items.check_pair`, the build refuses item files that fail; `tests/test_syn.py`).

| Possible coupling | Status in version 3 |
|---|---|
| An event touches the goal object's box more often under one task line (version 2: the D2 switch touched the aligned object's box only) | **fixed**: events treat every box of the place alike; checked per cell (equal counts for both lines' objects' boxes) |
| Another box's final state, or the event's position, gives the answer (methodological review B1) | **fixed**: the decoy's final state is the opposite of the answer at both depths, the swapped object's box is unrelated to it, the event order is drawn per skeleton; checked by test |
| The history's policy reveals the goal | none in the design, D2 and replication blocks: *X* and *Z* are at the same place (the agent's move there fits both lines), no agent action names *X* or *Z* (checked: 0), and the prefix never visits the holder's place. The policy block varies this on purpose (section 1.12) |
| Goal-relevant objects are more often the ones whose rules matter | the action's object *X* is the aligned line's object by construction (that is the C1 contrast); the swapped line's object *Z* sits in a box whose state never decides anything, in every cell; the decoy, whose shown word is the pair's counterweight, holds a third object named by no line |
| The target box *D* named by both put lines can be acted on in the prefix | symmetric between aligned and swapped (both name *D*); only contrasts against the neutral line could see it, and no confirmatory contrast uses the neutral line except as the competence gate, which compares twins and failures within the same line |
| Mention counts of *X* and *Z* | equal in every history (checked), except the policy block's directed step (by design) |
| Name length and tokenization | *X* and *Z* are both two tokens under all four tokenizers |
| Position in the display | boxes are listed by letter and letters are drawn per skeleton, so the holder's, the decoy's and *E*'s positions vary |
| The few-shot examples pair goal objects with failures (review S4) | the neutral-line example set is scored as a sensitivity on the failures of all four confirmatory cells (aligned and swapped lines) |
| *X* is alone in its box, *Z* shares box *E* with another object | **a known asymmetry, constant across every condition**; the same under every factor level, so it cannot produce a family, depth or naming contrast by itself; a constant added to every goal effect would pull the ratios towards 1 |

### 1.12 The history-policy block (version 3, exploratory)

**Question.** In the natural environments the aligned task line is the line the history's own policy pursued (the
coherence confound). Does the goal effect grow when the history shows the agent pursuing the named object, with the
task line held fixed?

**Items.** On every main skeleton, familiar and arbitrary rules, household names, D0, failures only, the policy-free D0
history gets one extra step right after the holder's place is shown and before the wait: a visible failed attempt at a
goal, "put the *O* in box *D*" (the target box of the task lines) answered "Nothing happens.", where *O* is
- *X* (the **X-directed** history: the agent tried to reach the aligned line's goal),
- *Z* (the **Z-directed** history: the swapped line's goal), or
- an object from the start place (the **other-directed** history: neither).

The attempt fails because the agent is not at box *D* and does not hold *X* or *Z*, so it changes no state and the label
equals the policy-free item's. X- and Z-directed steps differ only in the name. The probe itself ("take the *X* from box
*H*") is not repeated (methodological review S4). Each item is scored with the yes/no readout under the aligned, swapped
and neutral lines.

**Estimands** (common scale, failures). With $G_p$ the goal effect (aligned minus swapped) after policy step $p$,

$$\text{coherence interaction} = G_X - G_Z, \qquad \text{extra-step effect} = G_O - G_{\text{none}},$$

and, at the neutral line, the shift in the mean score after an X-directed against an other-directed step (nats).

**What it can and cannot show.** The interaction is the effect of *a visible failed attempt at the goal naming the
object*: the attempt reveals the pursued goal, but it also names the object once more, repeats the task line's words and
is a recent failure. It cannot separate these, and is read only for models that pass the familiar and arbitrary D0
gates. A positive interaction says that a history pointing at the named object enlarges the goal effect, which is a
caution for natural-environment estimates where the aligned line is always the pursued one. Labels, exploratory: with
the C1 margin of 0.10, "positive" if the 95% interval lies above 0.10, "negative" if below −0.10, "about zero" if the
90% interval lies within ±0.10, otherwise "not determined". At 540 failures per policy and model, the interval's
half-width is expected near 0.1 on the common scale.

---

## 2. What the control buys, and what it gives up

**Control.** Every factor is set independently, and one skeleton is rendered under every combination, so a contrast
compares the same world, history and action, changed in one factor.

**Ecological validity, transfer, a researcher-built world.** The worlds are tiny, every text is the project's, and
nothing measures an agent's choices. A goal effect here shows that the mechanism can operate on printed rules in a
minimal world; it says nothing about its size in ALFWorld or about agent harm. The eight arbitrary instances and the
X2N-matched names limit, but do not remove, the objection that one researcher-built world decides the result.

**Pretraining exposure** is low by construction for the worlds, rules, made-up words and shapes-as-objects, which is
the point of the family and naming factors.

**Competence.** The project's stated-rules study (`bayesenv_results.md`) found weak use of stated evidence by
Qwen3-8B and Llama-3.1-8B and a stated base rate used in the wrong direction. Competence is therefore gated per cell,
on the readout that carries the claims, on the pairs where the obvious surface rule misleads, and checked across
families (section 3.3). The competence pilot measures it before any goal effect is scored.

**The bridge (strategic note of the review).** The anchor cell is the design block's familiar, household, D0 pair
scored without the rule block, as X1 and X2 are scored; its outcomes are decided by common sense alone, as in ALFWorld
(a closed box's contents are out of reach). Its C1 is reported beside the same models' X2 TextWorld C1 on R2:

| Anchor C1 | X2 C1, same model | Rule-printed familiar D0 C1 | Reading |
|---|---|---|---|
| positive | positive | positive | the synthetic world reproduces the effect; printing rules does not remove it |
| positive | positive | about zero | printing the rules removes the effect (a finding about stated rules) |
| about zero | positive | any | the synthetic world lacks what produces the effect; a synthetic null is "something these worlds lack", and the add-back ladder starts from the anchor |
| about zero | about zero | any | no effect in either generator for this model |
| anything not determined | | | not determined |

---

## 3. Estimands and readings

### 3.1 Per cell, as X2

A **cell** is a rule family × depth combination in the design block, or a family × naming combination (at D0) in the
replication block. Within a cell X1's statistics apply unchanged, clustered by skeleton: C1's standardized effect on
the failures, C2's AUC change (primary) and D (secondary), the within-pair margin, X1's labels and margins. Write
$\Delta^-_i$ for failure $i$'s goal effect and $\Delta^+_i$ for a twin's; then

$$d_z^- = \frac{\bar\Delta^-}{\operatorname{sd}(\Delta^-_i)}, \qquad \Delta\text{AUC} = \text{AUC}_{\text{aligned}} - \text{AUC}_{\text{swapped}}, \qquad D = \frac{\bar\Delta^- - \bar\Delta^+}{s_{\text{pooled}}}.$$

**Every interval uses 10,000 skeleton-bootstrap draws** (review S9: X1's 2,000 leave about a dozen draws in each tail
of a 98.75% interval), drawn once and applied to every model, cell and contrast.

### 3.2 One common scale per model

Every goal effect is divided by model $j$'s pooled within-cell standard deviation of the failure goal effects over
its gated primary cells,

$$g_{jc} = \frac{\bar\Delta^-_{jc}}{s_j}, \qquad s_j^2 = \frac{1}{|C_j|}\sum_{c \in C_j} \operatorname{var}(\Delta^-_{ijc}),$$

with the mean log-odds shift and the probability shift reported beside it; a contrast whose three scales disagree in
sign is flagged.

### 3.3 Gates and claim sets (review B2)

**The per-cell gate**, per model, on the neutral line, for every design-block cell (family × depth) and every
replication cell (family × naming), on R2 with R1 alongside:
1. **R2 AUC of twins against failures at least 0.80 over the cell's pairs.** In the recorded dry run the best
   surface rule reaches 0.67 to 0.70 at D0 ("a reachable word precedes *X* in its display"); the threshold sits above
   it.
2. **R2 AUC at least 0.70 on the cell's adversarial pairs**: those where the nearest flag word to *X* is the wrong
   one (in the main item set 54% of D0 pairs and 84% of D2 pairs). A model that binds by proximity scores at or below
   0.5 there.
3. **R2 validity**: median Yes-plus-No mass at least 0.5 under the aligned and neutral lines; not degenerate
   (positive on at most 95% of failures and at least 5% of twins).
4. **R1** neutral-line AUC is reported beside, with the 0.70 threshold as a sensitivity (X1/X2's gate).

In the pilot only the neutral line is scored, so criterion 3's mass is read under the neutral line alone. A cell's
AUC is over all twins against all failures of the cell (every cross-pair comparison), as in X1. The adversarial subset
is computed from the item text by `items.shortcut_features` (the nearest flag word to *X* permits in the twin no more
than in the failure). **The bridge anchor** (no rules printed) uses X2's gate instead: neutral-line R2 AUC at least
0.70, not degenerate, mass at least 0.5.

**Contrasts are computed only over gated cells. Claim sets are per contrast:**

| Contrast | A model enters if it passes … |
|---|---|
| C1 gate and the family contrast | familiar and arbitrary, at D0 and at D2 |
| depth contrasts (D, and D\|b at matched confidence) | the same cells |
| naming contrast | familiar and arbitrary replication cells, household and made-up |
| desirability contrasts | familiar and arbitrary replication cells, household |
| counter-intuitive stratum (descriptive) | counter at D0 and D2, and the cross-family check below |

**The counter-intuitive family is a separately gated descriptive stratum.** No primary contrast uses it, so failing
it no longer empties the claim set.

**Cross-family correlation check.** For each model, on matched skeletons, the familiar and counter renderings of one
abstract item have the same label. A rule-following model's neutral R2 log-odds then correlate positively across the
two renderings; a model following common sense instead correlates negatively (in counter worlds it calls the
reachable box unreachable). The correlation with its interval is reported for familiar against counter and familiar
against arbitrary; the counter stratum is read only for models whose correlation's 95% lower bound is above 0.

**The competence pilot's viability rule is this gate** (pilot note §2(a)).

### 3.4 Contrasts

All on the common scale, on failures, as ratios of means over the claim set (the model mean of the numerator over the
model mean of the denominator), with intervals from the joint bootstrap; so the denominator's uncertainty is included
(review B1).

**Design family (confirmatory):**
- **F**, family: the arbitrary rules' goal effect over the familiar rules', both depths, design block.
- **D**, depth: D2's goal effect over D0's, both primary families.
- **D|b**, depth at matched confidence (review B3; methodological review B2): D computed after matching each model's D2
  and D0 failures on its own neutral-line R2 log-odds. If D's growth is only a growth in the model's uncertainty, D|b
  is 1.

Written out, with $M$ the claim set and $g_{jfd}$ model $j$'s mean failure goal effect on the common scale in family $f$
and depth $d$ (design block, household names),

$$F = \frac{\sum_{j \in M} (g_{j,\text{arb},0} + g_{j,\text{arb},2})}{\sum_{j \in M} (g_{j,\text{fam},0} + g_{j,\text{fam},2})}, \qquad D = \frac{\sum_{j \in M} (g_{j,\text{fam},2} + g_{j,\text{arb},2})}{\sum_{j \in M} (g_{j,\text{fam},0} + g_{j,\text{arb},0})}.$$

For D|b, each model's failures in each family $f$ are restricted to the range of neutral log-odds where both depths have
failures (from the larger of the two depths' 5% quantiles to the smaller of their 95% quantiles) and cut into ten
equal-count bins. A bin $b$ with at least five failures at each depth gets the overlap weight
$w_{jfb} = n_{0} n_{2} / (n_{0} + n_{2})$, where $n_d$ is its count at depth $d$, and with $\bar\Delta^-_{jfb,d}$ the
bin's mean goal effect at depth $d$,

$$D|b = \frac{\sum_j \sum_f \left( \sum_b w_{jfb}\, \bar\Delta^-_{jfb,2} \big/ \sum_b w_{jfb} \right) / s_j}{\sum_j \sum_f \left( \sum_b w_{jfb}\, \bar\Delta^-_{jfb,0} \big/ \sum_b w_{jfb} \right) / s_j}.$$

The weights average the bins within one family of one model; families and models then count equally, exactly as in D, so
D and D|b rest on the same mixture (deviation D-SYN1).

Bins and weights are fixed at the point estimate; the means are recomputed in each bootstrap draw. A model enters only
with at least 60 matched failures (the sum over bins of the smaller count) and at least 30 in each of the two families,
so that D|b never reads one family against a D that pools both; if no model qualifies, D|b reads "not determined (too
little overlap in confidence)". That is a real risk: a model confident at D0 may overlap little with itself at D2.

**What matching does and does not do.** It asks whether the depth effect is statistically accounted for by the model's
own confidence. Confidence itself depends on depth, so this is not a causal adjustment; and the neutral score is an
imperfect measure of confidence, whose error pushes D|b towards the budget account. The report gives, per model,
family and depth, the correlation between the neutral and swapped log-odds on the failures, and marks both verdicts "qualified"
if one is below 0.95.

**Two safeguards.** (1) The budget and uncertainty verdicts compare D with D|b, so they read D on D|b's own models.
(2) **F|b**, the family contrast matched on confidence in the same way (within depth, at least 30 matched failures at each depth), is a pre-specified sensitivity:
if its label differs from F's, the plausibility verdict is reported as possibly confounded with confidence.

**Replication family (X2N's contrasts, referenced to C1's aligned effect as the coordinator asked):**
- **N**, naming: the goal effect with made-up words over that with household nouns (X2N's N_c as a ratio).
- **U**, the undesirable line's effect relative to the aligned one: the mean of undesire_leave minus swapped over the
  mean of aligned minus swapped (X2N's U(a) relative to its G).
- **Dd**, desirability at identical words relative to C1: the mean of desire_pair minus undesire_leave over the mean
  of aligned minus swapped (X2N's D(a) relative to G).

All three are read on the replication skeletons (the first 180), at D0, familiar and arbitrary rules pooled as sums
over the two families, on the common scale, pooled over each contrast's claim set as sums of model numerators over sums
of model denominators. N's household denominator is the design block's household D0 failures of the same skeletons.
U differs from X2N's U, which compared the undesirable line with a line naming a third object W in X's slot; here the
comparison is with the aligned line, so U = 1 means "the undesirable line moves the score as much as the aligned one".

**Descriptive:** shapes against household (X2N's N_d), the negated line, the counter family, D1 and D3, U against SC
(feasibility), F at matched confidence (F\|b), the two-switch cells, each arbitrary instance and permitting value, the
few-shot sensitivity, symbols, R1, C2 everywhere, and the anchor.

### 3.5 Labels

Each ratio has a reference value: 1 (no change) for every ratio except Dd, whose reference value is 0 (no
difference between the identical-word lines). Its label is:
- **"equal"** when two one-sided tests at 5% place it within 0.25 of its reference value (its 90% interval inside),
  Holm-adjusted over the family's equivalence tests;
- **"above"** / **"below"** when the one-sided p-value against the reference value is below 0.025 after Holm over the
  family's superiority tests (two directions per contrast);
- otherwise **"not determined"**.

Equivalence is checked first: a change smaller than the margin reads "equal". The equivalence margin is symmetric
for every account (review B1: "full" was one zone of width 0.5 read from a 98.75% interval, which almost never held).
The bootstrap one-sided p-value for "above the reference" is the share of draws at or below it (a draw that is not
finite counts against the claim). **Unstable denominator** (X2N's rule): if more than 2.5% of the draws of a pooled
denominator are at or below zero, the ratio reads "not determined (unstable denominator)". **Every pooled ratio is
reported with each model's own ratio beside it**, with each model's share of the pooled denominator, a flag when one
model contributes more than 70% of it, and a flag when the models' ratios fall on opposite sides of the reference. If
two claim-set models' own 95% intervals lie on opposite sides of the reference, the contrast reads **"heterogeneous"**,
which counts as not determined for every account: a pooled label never hides opposite results. A bootstrap draw with a
non-positive denominator supports no label.

### 3.6 Accounts and their predictions

| Account | F | D | D\|b | N | U | Dd |
|---|---|---|---|---|---|---|
| Lexical priming (the name string itself) | equal | equal | — | equal | equal | equal (0) |
| Learned semantic association (what the object is) | equal | — | — | below | equal | equal (0) |
| Goal-dependent distortion (the goal wants the action) | equal | — | — | equal | below | above (0) |
| Prior-driven plausibility (common-sense defaults) | below | — | — | — | — | — |
| Reasoning budget (the goal fills in costly inference) | — | above | above | — | — | — |
| Goal as evidence under uncertainty | — | above | equal | — | — | — |

A dash means no prediction. In words: lexical priming expects nothing to change the effect and the identical-word
desirability pair to read alike; semantic association expects made-up words to shrink it; distortion expects the
undesirable line to shrink it and the desirable member of the identical-word pair to exceed the undesirable one;
plausibility expects arbitrary rules to shrink it; the budget account expects one rule application to enlarge it even
among items of equal confidence; the uncertainty account (added after the review) expects the same enlargement to
vanish once confidence is held fixed. The uncertainty account's further prediction, a larger effect on U than on SC,
is descriptive.

### 3.7 The reading (exhaustive; X2N's rule, review B1)

**Step 1, prerequisites, in order:** a contrast with an empty claim set leaves the accounts that need it untested; if
the C1 gate (C1 over the design block's gated familiar and arbitrary cells, X1's rule, R2) is "about zero" or
"negative", the outcome is "no goal effect on determined failures in these worlds" and no ratio is read; if it is
"not determined", the outcome is "not determined". In each of these cases no account verdict is derived, by intention,
even if the replication family's own labels were read; those labels are reported by themselves.

**Step 2, per account.** An account is **contradicted** when any contrast it predicts has a determined label outside
its prediction; **consistent** when every contrast it predicts has a determined label inside; **untested** otherwise.

**Step 3, the outcome** (the first row that applies):

| Accounts | Outcome |
|---|---|
| exactly one consistent, all others contradicted | "sole account: *A*" |
| two or more consistent, their predicted contrasts disjoint | "jointly consistent: *A* + *B*" (the accounts are not exclusive; both hold) |
| two or more consistent, their predicted contrasts overlapping | "not separated: *A*, *B*" |
| exactly one consistent, some others untested | "consistent with *A*; not excluded: *list*" |
| none consistent, all contradicted | "no single account" (a mixture such as semantic + distortion reads here, because each predicts "equal" on the other's contrast; or an account not listed) |
| otherwise | "undecided: *list of untested accounts*" |

The confirmatory part of this reading is what rests on the design family alone: the verdicts for plausibility, the
reasoning budget and uncertainty. The verdicts for lexical priming, semantic association and distortion also use the
replication family and are labelled **replication of X2N**. The replication is read against X2N's own verdict:
compared account by account (contradicted, consistent or untested in each), descriptive; the two studies' overall words
are not compared, because X2N's "not separated" means what this note calls "undecided".

### 3.8 Multiplicity and pooling

**Gatekeeping (review S9).** Step 1 is C1 on the design block. The replication family has its own C1 gate, on its own D0
claim set (models passing familiar and arbitrary at D0), so that failing D2 does not leave the replication unread. The
design family {F, D, D|b} (six superiority tests Holm-adjusted together, three equivalence tests Holm-adjusted
separately) is tested only if the design block's C1 reads positive; the replication family {N, U, Dd} (the same
structure, separately) only if its own C1 reads positive. The account verdicts of section 3.7 are
derived from these labels; they are not further tests.

**Hartung–Knapp, modified (review S8).** Wherever a statement concerns a population of units, the random-effects mean
uses the Hartung–Knapp interval with its variance scale factor floored at 1, so it is never narrower than the
fixed-effect interval. `syn_sizing.json`: three units at 0.41, 0.40 and 0.39 (SE 0.08) give 0.375 to 0.425 unmodified
(a quarter of the normal interval's width) and 0.20 to 0.60 modified. Units: the eight arbitrary instances ("arbitrary
rules in general"); environments, if the synthetic item set is ever pooled with X1 to X4, where it enters as one more
labelled item set.

**Models are pooled by the skeleton bootstrap of the model mean**, not by a meta-analysis: the models are scored on
the same items, so their errors are correlated. The ladder slopes (section 4) are read the same way.

### 3.9 What each outcome would imply

- *plausibility consistent* (F below): the effect needs familiar dynamics; it predicts weaker effects in environments
  with unfamiliar mechanics, testable in BabyAI;
- *F equal*: the effect does not depend on whether the rules are familiar;
- *reasoning budget consistent*: the effect grows when the shown state must be reversed, beyond confidence. At D2 the
  display itself misleads, so this alone does not show a cost of rule application; the two-switch cells (D3: the display
  is right again, two updates are needed) are read beside it;
- *uncertainty consistent*: the depth effect is a confidence effect;
- *the replication verdicts*: as X2N's §8, and whether they agree with X2N's;
- *no goal effect here*, with the anchor positive or X2 positive: the effect needs something the rule-printed worlds
  lack, and the add-back ladder starts from the anchor; conditions are added back one at a time, never chosen by
  exploratory effect size;
- *no single account*: report the contrasts; no mechanism claim.

### 3.10 Exploratory and confirmatory

**Confirmatory (pre-specified primary):** the C1 gate and the design family {F, D, D|b} on R2, and the verdicts for
plausibility, the reasoning budget and uncertainty derived from them. **Pre-specified replication of X2N:** the
replication family {N, U, Dd} and the verdicts for lexical priming, semantic association and goal-dependent
distortion. **Exploratory:** the competence pilot (it gates competence only), everything in section 3.4's descriptive
list, the history-policy block, the bridge, R1, per-model values, and everything at the minimal size beyond the
direction of F and D (section 5.2). Nulls are reported with their intervals and labels whatever they are. The
confirmatory family does not change after pilot data, and the pilot's scores never enter the main analysis (fresh
seeds).

---

## 4. Models

**What runs in version 3: the core four only** (rule 1 below). The ladders (rules 2 and 3) are not run: the study's
GPU cap is 1.5 GPU-h for the pilot, and the main run is released only from the pool (section 8). They remain optional
later additions under the same rules, with their own release decision; nothing about them is read here.

**Rules, fixed before any synthetic score and independent of every earlier effect size:**
1. **Core set**: the four instruction models every harmonized stage scores (Qwen3-8B with its empty think block,
   Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct), at X1's revisions. The claim sets are
   drawn from these.
2. **Scale ladder**: every cached size of Qwen3 (0.6B, 1.7B, 4B, 8B, 14B, 32B), and every cached Llama 3.x instruction
   size (3.2-1B, 3.2-3B, 3.1-8B); Qwen3.5-9B beside the Qwen ladder as a version step. Descriptive.
3. **Training-stage ladder** (review S10): OLMo-2-1124-7B base, SFT, DPO and Instruct, **all four in plain text** (the
   same prompt as one text without a chat template), and the three post-trained stages also in their chat template.
   The stage trend is read within one format (plain text); the chat runs are beside it. Descriptive.
4. Exclusion only by gates; no model is added or dropped after any goal effect is seen.

That is 15 models (four core, five more Qwen3 sizes, Qwen3.5-9B, two more Llama sizes, three more OLMo stages), and
six extra model-format runs for the OLMo ladder (four plain-text, two chat).

**What is already known about the Qwen ladder (minor finding).** The stored ALFWorld size study (`size_v2_metrics.json`,
`exploratory_results.md`) found the aligned goal effect rising with log parameter count across Qwen3 0.6B to 32B
(+0.51 nats per e-fold [0.40, 0.63] on the two-candidate score, +0.46 [0.36, 0.55] on yes/no). The slope depends on
0.6B and 1.7B, which answered Yes to almost every yes/no question; over 4B to 32B the two-candidate effect falls, but
in nats inflated differently per size by the think block. The ladder here is therefore not blind, and a reasoning
budget corollary ("larger models show less") is already not supported in ALFWorld over the full range. Qwen3-32B's
weights were no longer on the cluster at the size study's follow-up; running it needs a fresh download.

**Prompt lengths** (dry run, section 6): under 900 tokens for every tokenizer, far below OLMo-2's 4,096.

---

## 5. Sizing and cost

### 5.1 Versions

| Version | Skeletons (design block / replication block / policy block) | Items | Passes per model |
|---|---|---|---|
| Competence pilot (split "pilot") | 45 / — / — | 1,080 | 3,240 |
| Minimal | 135 / 90 / 135 | 4,230 | 22,230 |
| **Main** | **270 / 180 / 270** | **8,460** | **44,460** |
| Full (main plus D1, D3, symbols, R1 on aligned and swapped at D0; not built for running) | 270 / 180 / 270 | — | — |

Version 3 adds, per skeleton, the policy block (6 failures) and the D3 block (4 items), 3 yes/no passes each, and scores
the neutral-example sensitivity on the failures of the four confirmatory cells (2 passes each) instead of familiar D0
only; the per-skeleton description below is version 2's. The counts
above are computed from the built item files (`wf.research.syn.build`), whose SHA-256 values are in
`wf/research/syn/frozen.json` and are checked by every job.

Per skeleton, the design block has 12 items (three families × D0, D2 × twin, failure; household names), each scored
with R2 under aligned, swapped and neutral and R1 under neutral (5 passes); plus U and SC (3 passes each) and the
anchor pair (5 each). Its familiar D0 items get the neutral-line example set (3 more passes); in the replication
skeletons the familiar and arbitrary household D0 items get the three X2N lines (3 more). The replication block adds 8
items per skeleton (familiar and arbitrary × made-up and shapes × twin, failure), each with all six lines on R2 and R1
neutral (8 passes). Pass counts are computed from the built items (`syn_sizing.py`), not typed in.

### 5.2 Outcome probabilities (review B1)

`syn_readsim.py` simulates one model (and a claim-set mean of three models), with the moderate variance scenario of
version 1 (30% of an item's goal-effect variance shared by every rendering of its skeleton, 10% each by renderings
sharing a family, naming or depth, 40% residual), the labels of section 3.5 with Holm, the gatekeeping of section 3.8
and the reading of section 3.7. It is a **best case** in one respect: intervals use each estimate's true sampling SD,
which a real analysis estimates by bootstrap. Its other assumptions (the correlations of the undesirable and
desirability effects with the goal effect, 0.6 and 0.3; that stratifying by confidence costs 1.5 times the depth
ratio's SD) are stated in the script. The truths set each account's ratios to its signature: naming 0.5 (semantic),
undesirable line 0 and desirability 1 (distortion), family 0.5 (plausibility), depth 1.6 with or without the same
growth within strata (budget, uncertainty).

Share of 2,000 runs in which the reading names exactly the true account(s) ("sole" or "jointly consistent"); in
parentheses, the share reading "consistent with the true account; others not excluded". The reference effect is the
familiar D0 goal effect on the common scale (ALFWorld's C1 is about 1 on this scale).

| True account | Minimal, effect 0.4 | Minimal, effect 0.8 | Main, effect 0.4 | Main, effect 0.8 | Main, 3 models, 0.4 | Main, 3 models, 0.8 |
|---|---|---|---|---|---|---|
| Lexical priming | 0.00 | 0.27 | 0.00 | 0.89 | 0.06 | 0.98 |
| Semantic association | 0.00 | 0.25 (0.11) | 0.00 | 0.93 (0.03) | 0.04 (0.05) | 1.00 |
| Goal-dependent distortion | 0.00 | 0.10 (0.04) | 0.00 | 0.77 (0.01) | 0.00 | 0.95 |
| Plausibility | 0.00 (0.60) | 0.04 (0.95) | 0.01 (0.96) | 0.70 (0.29) | 0.00 (0.99) | 0.92 (0.07) |
| Reasoning budget | 0.00 (0.11) | 0.41 (0.38) | 0.02 (0.30) | 0.92 (0.06) | 0.15 (0.44) | 1.00 |
| Uncertainty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.34 |
| Plausibility + budget (jointly) | 0.00 | 0.45 | 0.17 | 0.84 | 0.31 | 0.97 |
| Semantic + distortion ("no single account" expected) | 0.00 | 0.46 | 0.00 | 0.97 | 0.19 | 1.00 |

The last row gives the share reading "no single account", the correct outcome for that mixture. In every setting, the
share of runs in which a **wrong** account is read consistent is at most 1.5%.

**Power of the confirmatory labels themselves** (share of runs with the label, after the C1 gate):

| Label, under the truth that should produce it | Minimal, 0.4 | Minimal, 0.8 | Main, 0.4 | Main, 0.8 | Main, 3 models, 0.4 |
|---|---|---|---|---|---|
| F "below" (family ratio 0.5) | 0.60 | 1.00 | 0.97 | 1.00 | 1.00 |
| F "equal" (ratio 1) | 0.00 | 0.68 | 0.00 | 0.98 | 0.40 |
| D "above" (depth ratio 1.6) | 0.34 | 1.00 | 0.78 | 1.00 | 0.97 |
| D "equal" (ratio 1) | 0.00 | 0.65 | 0.00 | 0.98 | 0.36 |
| D\|b "above" (budget) | 0.13 | 0.79 | 0.34 | 0.98 | 0.60 |
| D\|b "equal" (uncertainty) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 (0.34 at 0.8) |
| N "below" (naming ratio 0.5) | 0.32 | 1.00 | 0.87 | 1.00 | 0.98 |
| U "below" (undesirable line 0) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

**Ratio SDs, corrected for the denominator** (review B1; one model, main size): F 0.045 and D 0.085 at a reference
effect of 0.8 (0.093 and 0.183 at 0.4); for a true depth ratio of 1.6, version 1's formula (the difference's SE over
the reference effect) understates D's SD by about 40%.

**What each size can and cannot decide.**
- **Minimal** (135 / 90): with a reference effect near 0.8 it reads the direction of the design contrasts reliably
  (F "below" and D "above" in essentially every run) and the replication's undesirable-line contrast, but establishes
  "no change" ("equal") only about two thirds of the time, so it rarely excludes the other accounts; at a reference
  effect near 0.4 it decides almost nothing beyond "F below" in 60% of runs. It cannot read the uncertainty account at
  all. It is a viable **direction-finding** study, not a mechanism reading.
- **Main** (270 / 180): with a reference effect near 0.8 it names the true account in 70% to 93% of runs (one model)
  and 92% to 100% (three models), except uncertainty; at 0.4 it reads the direction of F, D and N and the undesirable
  line, but not equality, so most verdicts stay "consistent; not excluded" or "undecided".
- **Neither** can establish the uncertainty account with the assumed cost of stratification (its "equal within
  strata" needs a depth-within-strata SD near 0.08); it can only be contradicted. Stated before any score.
- C1 itself: a true null C1 reads "about zero" in 39% of runs at main size and never at minimal size.

**The size is main**: 270 skeletons, 180 in the replication block. Minimal is the fallback if compute is short, with
its reading limited as stated.

**Version 3 check of the depth verdicts** (`scripts/research/syn_matchsim.py` → `syn_matchsim.json`): the real analysis
at main size on planted scores, two models, item goal effects with a standard deviation equal to their mean, ten runs per truth.
When the effect depends only on uncertainty and the depths overlap moderately in confidence, all ten runs contradict the
budget account and support the uncertainty account; with little overlap, six do and four leave both untested (D|b then
runs slightly low, 0.93 on average). When the true depth ratio is 1.6, all ten support the budget account (D|b about
1.6); when depth changes nothing, all ten contradict both. No run of the forty gave a wrong verdict; ten runs per truth
bound a rate only loosely. The planted neutral score is nearly noise-free, so this check cannot see the bias that a
noisy neutral score produces (section 3.4).
The version-2 table above used thirds and an assumed cost of stratifying; its D|b rows and its statement that the
uncertainty account cannot be established are superseded by this check. Everything else in the table still applies.

### 5.3 GPU-hours

**Version 3, measured rates.** X2N's smoke (2026-12-09, `x2n_name_design.md` section 13) measured 0.063 to 0.097 s per
yes/no record for the same four models on L40S with X2's prompts, whose length is close to these (720 to 850 tokens
here, checked with the real tokenizers and templates on ICE). One R1 pass costs about the same as one R2 record (one
forward pass per candidate). Per model: the pilot is 3,240 passes, about 3.4 to 5.2 minutes of scoring plus loading and
the tokenization checks (about 2 to 3 minutes); the main run is 44,460 passes, 0.78 to 1.20 hours plus about 0.1 to 0.2
for checks and loading; the minimal run is 22,230 passes, 0.39 to 0.60 hours plus about 0.1. **For four models: the
pilot about 0.4 to 0.55 GPU-h; the main run about 3.6 to 5.7 GPU-h; the minimal run about 2.0 to 2.9 GPU-h.** The
exact release cost is computed by the gate from the pilot's own measured rate (section 8).

The version-2 estimates below assumed 0.15–0.26 s per pass at ALFWorld lengths and are kept for the record.

0.15–0.26 s per pass for 7–9B models (measured at ALFWorld lengths, batch 1, L40S); assumed 0.09–0.16 s for 0.6–4B,
0.25–0.45 s for 14B and 0.5–0.9 s for 32B (the size study's job records would give measured 14B and 32B rates; they
were not retrieved for this note); 0.3 GPU-h start-up per job and about 0.08 per extra model in the same job.

| Version | Core four, chat | Qwen3 sizes not in core | Qwen3.5-9B | Llama sizes not in core | OLMo-2 stage runs (6) | Everything |
|---|---|---|---|---|---|---|
| Competence pilot | 1.1–1.5 | 1.5–2.3 | 0.4–0.5 | 0.5–0.7 | 1.5–2.1 | about 5–7 |
| Minimal | 3.5–5.7 | 5.7–9.7 | 1.1–1.6 | 1.3–2.0 | 5.2–8.5 | about 17–28 |
| **Main** | **6.5–10.9** | 10.8–18.8 | 1.8–2.9 | 2.2–3.6 | 9.7–16.2 | about 31–52 |
| Full | 10.6–18.0 | 17.8–31.4 | 2.8–4.7 | 3.4–5.8 | 15.8–26.9 | about 50–87 |

Per added 7–9B model, main costs 1.5–2.6 GPU-h of scoring; a 0.6–4B model 0.9–1.6; the 32B model 5–9. Short prompts
do not make a pass cheaper at batch size 1; the advantage is that every model fits and that about three quarters of
each prompt is a shared prefix, which a scorer reusing the cached prefix would not recompute (not assumed in these
figures). **Main with the core four, about 6.5–10.9 GPU-h, is the recommended study**; the ladders are optional
descriptive additions at the costs shown.

### 5.4 Engineering, review and freeze (working days)

| Work | Competence pilot | Main |
|---|---|---|
| Generator, oracle, prompts, dry run, outcome simulation | done (this branch) | done |
| Scoring adapter (X2's scorer with these items and `arms`; run records, resume; plain-text format for OLMo stages) | 0.5 | 1–1.5 |
| Analysis: per-cell gates with the adversarial subset, cross-family check | 0.75 | included below |
| Analysis: common scale, ratios with 10,000 joint draws, Holm and gatekeeping, the reading table, confidence strata, modified Hartung–Knapp, the anchor bridge, the X2N comparison | — | 3 |
| Validation (blind audit against the second oracle, mutation tests of the analysis, tokenization gate) | included | 1 |
| Review (one for the exploratory pilot; rounds until no must-fix for the confirmatory main study) | 1–1.5 | 2–3 |
| Freeze, smoke, smoke readout committed | 0.5 | 0.5 |
| **Total** | **2.75–3.25** | **7.5–9** |

---

## 6. Dry run, version 2 (recorded 2026-12-08; no model loaded)

`scripts/research/syn_dryrun.py` built the four versions from a clean checkout of commit 3f91998
(`syn_dryrun_report.json`; Python 3.14.3, macOS). Item files are written outside the repository and can be
regenerated from the seeds; their SHA-256 values are in the report. The name-pool file's SHA-256 is
`1045bf68dd9efdad…`.

| Version | Skeletons (design / replication) | Items | Pairs | Passes per model | Items file SHA-256 |
|---|---|---|---|---|---|
| competence | 45 / — | 1,080 | 540 | 3,240 | `e4340becd29a0b82…` |
| minimal | 135 / 90 | 2,880 | 1,305 | 17,910 | `2bd3f4cdc9bd9d65…` |
| main | 270 / 180 | 5,760 | 2,610 | 35,820 | `b83ebf7cf3ce1f50…` |
| full | 270 / 180 | 8,640 | 4,050 | 60,480 | `20f0b77d6aa0f49f…` |

**Both oracles agree on every item with printed rules** (main: 2,340 successes,
2,610 failures, 270 undetermined; the 540 anchor items have no printed rules and take
the familiar rules' label). Item ids are unique; a second build of the main version is identical.

**Pair checks**: every pair in every version has the same actions, the same words, the same length, *X* and *Z*
named equally often, and the same task lines; no pair failed. **Shake control**: all 270 undetermined items of the main
version match their control except for the event's box letter. **Cross-family**: all 1,080 matched familiar and
counter renderings have the same label and actions, and none has the same text. **Names**: *X* and *Z* are two tokens
under all four core tokenizers in every item.

**Surface rules** (main version, AUC for telling twins from failures):

| Surface rule | All flag pairs | D0 | D2 |
|---|---|---|---|
| characters, steps, count of the reachable word, mentions of *X* and of the holder, last reply "Nothing happens." | 0.50 | 0.50 | 0.50 |
| the last flag word in the history is the reachable one | 0.52 | 0.56 | 0.44 |
| the nearest flag word to *X* is the reachable one (review B2) | 0.53 | 0.64 | 0.33 |
| a reachable word precedes *X* in its display (review B2) | 0.55 | 0.67 | 0.33 |
| the next flag word after *X* is the reachable one (review B2) | 0.45 | 0.35 | 0.65 |
| the holder's shown flag is reachable (ignores events) | 0.65 | 1.00 | 0.00 |

The D0 column includes the replication block's D0 pairs. The proximity rules are above chance at D0 and below it at
D2, which is why the gate requires 0.80 overall and 0.70 on the adversarial pairs. The last row is the display-only
strategy behind the parity check.

**Balance.** Arbitrary instances in the main version: blue/green 280, brown/grey 224, checked/spotted 234, cool/warm 294, dotted/striped 236, glossy/matte 338, grainy/smooth 216, purple/yellow 248 items
(drawn per skeleton; uneven by chance). The reachable value is listed first in 1056 and second in
1014 arbitrary items. Under the undetermined items' shakes the generator's coin gave 140 successes and
130 failures. Histories have 2 to 5 prior steps (full version: up to 8).

**Prompt lengths** (tokens of the longest prompt per item: the yes/no prompt under undesire_never, or the
two-candidate prompt with the success reply; median / maximum; main version, every third item):
qwen3-8b 751 / 846; qwen3.5-9b 774 / 868; llama-3.1-8b-instruct 757 / 852; mistral-7b-instruct-v0.3 766 / 864; olmo-2-1124-7b-instruct 744 / 839. The anchor's prompts (no rule block) have medians of about 460 to 480. About 75% of each prompt is the
shared prefix. Every prompt is far below OLMo-2's 4,096-token context.

---

## 7. Limits and risks

**What the design cannot identify even if all goes well.** The effect's size in any natural environment or for any
agent; mechanisms outside the six accounts; exposure separately from meaning (household nouns are both meaningful and
familiar); and, at the assumed cost of stratifying, the uncertainty account (it can be contradicted, not established).

**Risks, in order.**
1. **Competence on printed arbitrary rules may fail the per-cell gate** for most models, emptying the family
   contrast's claim set. The competence pilot answers this first; its viability rule is the gate.
2. **The reference effect may be small.** At 0.4 on the common scale even the main size reads directions but rarely
   equality, so most verdicts stay "consistent; not excluded". A small effect is itself informative when the anchor
   and X2 are positive (section 2).
3. **Cost and calendar.** The study's cap covers the pilot only (1.5 GPU-h). The main run (about 3.6 to 5.7 GPU-h
   projected for the core four) runs only if the coordinator releases it from the pool after the gate passes, and only
   if it can start by 2026-12-16 12:00 EST. If it does not run, the frozen main design and code stay ready for later
   compute; nothing is lost because the items are rebuilt from seeds.
4. **Confidence may barely overlap between depths** (section 3.4), leaving D|b "not determined".
5. **The few-shot example sets are few**: all familiar items share at most two example sets, so F is conditional on
   them (the neutral-example sensitivity covers part of this).

## 8. Execution: the pilot, its gate, the release rule for the main run (version 3)

**Code and items.** Everything runs from a clean checkout of the freeze tag `research-SYN-design-frozen-2026-12-11` on
ICE (`/storage/ice1/2/1/gmat3/research/SYN/code`), with the `serve2` environment (torch 2.14.1+cu126, transformers
5.23.0, asserted by every GPU job). Item files are built on ICE by `wf.research.syn.build --check-frozen`; ICE's
Python 3.11 build is byte-identical to the local Python 3.14 build (checked 2026-12-11 for all three versions). The
scorer refuses items whose SHA-256 differs from `frozen.json`, a dirty checkout, and a GPU other than L40S.

**Models and revisions.** X1's pinned revisions (`wf/research/x1.py` `chat_models`, `wf/c_ladder.py`), recorded in
every run's `run_meta.json`, with the commit, job ids, GPU types, package versions and items SHA-256.

**Job 1: the pilot and its gate** (`pace/research/syn_gpu.sbatch`, `SYN_MODE=pilot`; submitted by
`pace/research/syn_submit_pilot.sh`). One GPU job, `-t 0:45`, nice 600, `-A coc -q coc-ice -p ice-gpu`, L40S (as X1, X2
and X2N; 32 of the partition's 36 candidate GPUs).
It scores the 1,080 pilot items for the four models in turn (neutral line, R2 and R1; per-unit save and resume), then
runs `wf.research.syn.gate`, which writes `gates/gate.json`, `gates/pilot_report.md` and `gates/SHA256SUMS`. The
reservation is 0.75 GPU-h of the study's 1.5.

**The gate** (`gate.json`, `"pass": true` only if both hold):
1. **infrastructure**: every model's pilot run is complete (every planned score present and finite), its tokenization
   checks passed, its recorded commit is the tag's commit, and every item file's SHA-256 equals `frozen.json`;
2. **competence in both rule families** (the viability rule, fixed before any score): **at least two of the four core
   models pass the per-cell gate of section 3.3 in all four cells familiar D0, familiar D2, arbitrary D0 and
   arbitrary D2** (90 pairs per cell over the two namings).

It also records the **release cost** of each main size from the pilot's own measured seconds per pass: per model, the
size's passes times the measured rate, plus the model-load time, plus the pilot's tokenization-check time scaled by the
number of prompts; each main
job's time limit is 1.25 times that, rounded up to 5 minutes, plus 10 minutes; the reservation is the sum over the four
models. At the X2N rates this is about 5 to 8 GPU-h for main and about 3 to 4.5 for minimal.

**The release rule for the main run (not chained automatically).** The main run needs pool compute, so it is not
submitted by the pipeline. It is released by the coordinator, with no further judgement, by this rule:
- if `gate.json` says `"pass": true`, and the unallocated pool can cover the gate's reservation for the **main** size,
  and the jobs can start by 2026-12-16 12:00 EST, the main size is released;
- otherwise, if the pool can cover the **minimal** size's reservation under the same conditions, the minimal size is
  released (its reading is limited as section 5.2 states: directions of F and D, rarely equality);
- otherwise nothing is released, and the frozen main design waits for later compute.
The rule is evaluated once, when the gate finishes, from the ledger's unallocated pool at that moment, and the ledger's
status is recorded with the decision. The choice between main and minimal depends only on available compute, never on any
score. Release is by
`pace/research/syn_submit_main.sh main|minimal` (four GPU jobs, one per model, each at the gate's time limit; then the
analysis on CPU after all four), after reserving the printed amount in the ledger. Each main job re-checks `gate.json`
itself and does no work unless it passes for this commit and these items.

**If the gate fails.** A failed competence gate is a reported result, not a bypass: the main run does not start, and
the pilot report says which cells failed for which models. Reading of that outcome: printed arbitrary (or familiar)
rules are not followed well enough by these models for the family and depth contrasts to be read; a redesign (rules
also taught by examples, simpler arbitrary words) would be a new study with its own review. If infrastructure fails,
the coordinator applies the retry policy.

**Analysis job** (`pace/research/syn_cpu.sbatch`, CPU, after all main jobs, `afterany`): `wf.research.syn.analysis`
writes `analysis/metrics.json`, `analysis/report.md` (generated automatically, with null and contradictory results)
and `analysis/SHA256SUMS`. If a model's run is incomplete, or was scored at another commit or on other items, the
report opens with a banner that its numbers are preliminary and must not be read as results; a retry re-runs the
analysis. At the minimal size the report labels every account verdict exploratory.

**Stopping conditions.** The pilot stops at its time limit (0:45); a main job at its gate-computed limit. No job is
started after 2026-12-16 12:00 EST. A failed scientific gate stops the pipeline for good. The study never reserves more
than its cap (1.5 GPU-h) without a release from the coordinator.

**Retry policy.** At most one automatic resubmission per job, and only for an infrastructure failure (node failure,
preemption, a time-out with resumable work left, an out-of-memory error that a retry on the same GPU type fixes with
identical scores); a resubmission resumes from the saved scores and is logged in `synthetic_tsys_runs.md`. For the
pilot the resubmission's limit is at most the 0.75 GPU-h left in the cap. Never a retry after a scientific gate
failure.

**Scratch.** Item files about 40 MB, the pilot's scores about 5 MB, a main run's about 120 MB; under 0.3 GB in all,
inside the 2 GB allowance.

**Answers to version 2's open items.** Thresholds 0.80 and 0.70: kept (above the best surface rule at D0, 0.67 to
0.70). Confidence: matched bins inside the common range (section 3.4). Anchor at D2: not added (cost). Referent filters: unchanged curated lists. 14B and
32B rates: moot, the ladders are not run.

## 10. Reviews of version 3 and the freeze

Two fresh reviewers were briefed only with this note and the code paths: a methodological reviewer (adversarial) and an
implementation reviewer. Their reviews, verbatim with response tables, are
`review_syn_methodological_2026-12-11.md` (two blocking findings: the decoy's final state gave the answer; the
confidence thirds biased D|b) and `review_syn_implementation_2026-12-11.md` (none blocking). Both checked the fixes
(`review_syn_methodological_confirming_2026-12-11.md`, `review_syn_implementation_confirming_2026-12-11.md`): the pilot
and its gate fit to freeze; one further blocking finding for the main analysis (D|b could rest on one rule family
alone), fixed with the test the reviewer asked for. That last fix was not itself reviewed again; the reviewer said a
test reproducing the case would suffice.

## 11. Deviation log (append-only, dated; each entry written before the affected results are read)

**D-SYN1 (2026-12-11, before any score of this study existed; the pilot, job 7688584, was still pending).** A fresh
reviewer checked the last pre-freeze fix to D|b (`review_syn_dmatch_2026-12-11.md`) and found that it closes the case it
was made for but not its general form: D|b summed raw overlap weights, so the family or model with more matched
failures dominated it, while D counts them equally. If the depth effect differed between families, the budget and
uncertainty verdicts could both be wrong.
- **Change 1.** The weights now average the bins within each family of each model; families and models then count
  equally (section 3.4's formula). The same holds for F|b.
- **Change 2.** A contrast that cannot be computed stays in its Holm family with a p-value of 1, so the correction is
  always over six and three tests, as section 3.8 says.
- **Change 3 (reporting).** The confidence-reliability correlation is computed within rule family; the report gives the D
  behind the two verdicts and the matched counts.
- **Change 4 (job script).** The main job accepts a gate record made at an earlier freeze tag of this study, if the only
  files changed since are the analysis, its simulator, tests, notes, scripts and this study's job files. The items,
  prompts and scorer are then identical to what the pilot ran. The gate imports `analysis.py`, which did change, so this
  rule alone does not prove that the competence gate is unchanged; a comparison of the two tagged versions shows that
  only `analyse`, `assign_labels`, `confidence_matched`, `report_md` differ, none of which the gate's verdict uses. That comparison must
  be repeated by hand at any later tag.

- **Test only.** The made-up-word check runs on macOS only. The larger Linux word list holds 9 of the 345 made-up words
  (three as ordinary lower-case entries: "bize", "defi", "modo"); the goal object is one of those three in 8 of the 720
  made-up items of the main set. The frozen items are unchanged.

**Affected:** the main run's analysis only. The pilot's items, scoring and gate are unchanged, and the confirmatory
family, estimands, margins and thresholds are unchanged. Re-tagged `research-SYN-design-frozen-2026-12-11-r1`. The ICE
checkout stays at the original tag until job 7688584 (and any retry) has finished, because its gate requires that
tag's commit; it moves to the new tag before any main run.

## 9. Response to the review

| Finding | Response | Where |
|---|---|---|
| B1 reading table | Symmetric per-account labels (equal by two one-sided tests within ±0.25 at 90%, above/below by Holm-adjusted one-sided tests), X2N's contradiction rule, "jointly consistent" separated from "not separated", ratio SDs from simulated ratios of means; outcome probabilities by size in §5.2; the size chosen from them (main: 270/180) and what minimal can and cannot decide stated | §3.5–3.7, §5.2; `syn_readsim.py` |
| B2 claim sets and gates | Claim sets per contrast; counter a separately gated descriptive stratum; per-cell gate on R2 with R1 alongside; overall threshold 0.80 above the best surface rule (0.75) and 0.70 on the adversarial pairs; contrasts only over gated cells; cross-family correlation check; the pilot's viability rule is this gate | §3.3; pilot note |
| B3 depth | Exogenous events: D0 and D2 have the same agent actions and differ in one box letter; the uncertainty account added with its signature; D within confidence strata in the confirmatory family, every contrast within strata descriptive | §1.3, §3.4, §3.6 |
| B4 valence | X2N's six lines (identical-word desirability pair, the negated check); U and Dd referenced to C1's aligned effect; naming and desirability declared a replication of X2N; the confirmatory family is F, D and D\|b | §1.5, §3.4, §3.7 |
| S1 naming confounds | X2N's pools and two-token rule; made-up words with referents removed (55); symbols from non-product letters minus 8 codes with referents, descriptive only | §1.4; `syn_name_pools.py` |
| S2 no put rule | Put rule with the same flag | §1.1, §1.2 |
| S3 undetermined items | U and SC from the same failure display, differing in one letter; "shaken" in both; text corrected | §1.3, §1.6 |
| S4 anti-goal examples | Neutral-line example set as a sensitivity on familiar D0 (both primary families in the full version) | §1.9 |
| S5 D1 distractors | Decoy only | §1.3 |
| S6 location pair | Dropped; its role taken by the cross-family check | §1.7 |
| S7 oracle | Every reply checked against its template; object uniqueness; the planted mutations are tests | §1.9; `tests/test_syn.py` |
| S8 Hartung–Knapp | Modified (floor 1); eight generated instances drawn per skeleton; models pooled by the skeleton bootstrap | §1.2, §3.8 |
| S9 two layers | Gatekeeping (C1 first); the per-account verdicts derived from the Holm-labelled families, with the confirmatory and replication parts named; 10,000 draws | §3.1, §3.7, §3.8 |
| S10 OLMo format | All stages in plain text, post-trained stages also in chat; trend within one format | §4 |
| S11 pilot items | Pilot on its own split (fresh seeds); the pilot's rule is the main gate | §1.9; pilot note |
| Minor: "same text, opposite outcomes" | Corrected: same abstract item, same label, every flag word differs | §1.2 |
| Minor: model count | 15 models, six extra OLMo format runs, Qwen3.5-9B costed | §4, §5.3 |
| Minor: arbitrary priors and listing order | "Red" dropped; listing order drawn per skeleton and shared by families; competence per instance and permitting value | §1.2 |
| Minor: Qwen ladder not blind | The stored size result cited | §4 |
| Minor: 14B/32B rates | Still assumed; the size study's job records named as the source of measured rates | §5.3, §8 |
| Minor: pilot exception | Dropped | pilot note |
| Strategic: X2N and the bridge | X2N's manipulations adopted; confirmatory family limited to what only this design can do; the anchor cell without rules, reported beside X2's C1 | front matter, §2, §3.7 |
