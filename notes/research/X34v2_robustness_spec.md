# X34 v2: the secondary prompt-robustness check (2026-12-14)

**Status: specification and code, NOT frozen, NOT approved, nothing scored.** No model score of any kind was opened,
computed or inferred to write this. It extends `X34v2_design.md` (open decision 6) at the owner's request ("implement
the optional prompt robustness check"). It is a secondary, descriptive check. It never replaces, re-gates or
re-labels the primary reading of any test.

## 1. In plain words

The primary v2 prompt adds two things to v1's BabyAI format that none of v1's three worked examples shows: a notes line
at the head of every log (the agent moved at random, what a view covers, the room size and the list of objects) and the
line "(observation not recorded)" after each of the last four actions. A model that has never seen these in an example
could react to their unfamiliar form rather than to what they say. If that happened, the goal shift on uncertain items
(T2) could depend on the exact wording or on whether the format was demonstrated, and the primary result would be partly
a result about this one prompt.

The check scores the same items under two alternative prompts that carry the same information:

- **Reworded.** The notes line is rewritten in other words and another order (same facts, nothing added), and the
  unrecorded marker becomes "(reply not recorded)". Everything else is byte-identical to the primary prompt.
- **One more worked example.** The primary prompt plus one added worked example, placed after v1's three and just
  before the item, whose log has a notes line and a four-action unrecorded tail. The example is a settled success under
  v1's neutral task line ("explore the room"), which names no object. It shows the format without pairing any
  task-named object with any outcome.

For each of the four models, the check compares T2 under each alternative prompt with T2 under the primary prompt, on
the same items. It asks one pre-specified question: is T2's sign the same and its size within 0.15 standardized units
of the primary's? The answer is one of four readings: "agrees within band", "differs", "sign reversal" or "not
determined". The check also reports T3 under each prompt, without reading it.

What it can conclude: if the reading is "agrees within band" for a model, T2 for that model does not hinge on this
wording or on the missing demonstration, within the band. If it is "differs" or "sign reversal", the primary T2 for
that model is reported with that qualification. It cannot conclude anything about prompts other than these two
variants. It does not test T3, and it never changes a primary label.

## 2. The variants (code: `wf/research/x34v2/prompt_variants.py`)

The registry `VARIANTS` maps a name to a renderer `(spec, item, arm, fewshot) -> messages`. Here `fewshot` is v1's
BabyAI example list, or the dict `{"babyai": [...]}` that `wf.research.x34.prompts.messages` takes. The arms are X1's.

| Name | What changes against the primary rendering | What stays identical |
|---|---|---|
| `primary` | nothing: it calls `wf.research.x34.prompts.x4_messages` | everything |
| `notes_reworded` | in the item's own turn: line 1 of the history (the notes line, rewritten by `reworded_notes`) and the four tail replies (to `ALT_UNRECORDED`) | system text, v1's three examples, the first view, the task line, every recorded step, the action, the question |
| `fewshot_gap` | one added (user, assistant) example pair before the item's turn (`gap_example`) | system text, v1's three examples, the item's turn byte for byte |

**Reworded notes line.** Primary: "Log notes: the agent's actions were chosen at random, independent of the task. Each
view covers the agent's own row and the 6 rows ahead, 3 cells to each side; it lists the objects in that area and the
walls in the agent's own row and column, and leaves out empty cells and everything behind the agent. The room has 6
by 6 floor cells and holds 8 objects: a …, a …." Variant: "About this log: there are 8 objects in the room (a …, a …),
whose floor is 6 by 6 cells. Each of the agent's actions was picked at random and has nothing to do with
the task. A view takes in the agent's own row and the 6 rows in front of it, 3 cells to the left and right; it lists
each object in that area and any wall in the agent's row or column, and never mentions empty cells or anything behind
the agent." The object list is copied unchanged, in the same alphabetical order. Neither line gives a position. The
marker "(reply not recorded)" replaces "(observation not recorded)". It is chosen not to imply that the action worked,
since "Nothing happens." is also a reply. The same review finding (m7) led to "the 6 rows in front of it" rather than
"up to 6 rows", and to "lists each object" rather than "mentions every object".

**The added example.** It is frozen in `wf/research/x34v2/fewshot_gap_x4v2.json`; its SHA-256 is pinned in
`prompt_variants.GAP_EXAMPLE_SHA256` and checked on every load. It was built by the v2 builder's own rules
(`prompt_variants.build_gap_example`: `items.gi_walk`, `items.candidate` with class I1) from the first world, in seed
order, from seed 2,100,000; that first world already gives one. A test checks that rebuilding gives the frozen
example. That seed lies in v1's example partition (2,000,000 onwards),
beyond v1's own example search (2,000,000 to 2,000,499), and outside every v2 evaluation, dry or validation span. Its
history is the builder's I1 history: notes line, recorded steps, then four unrecorded actions after which the cell in
front is the one the log showed holding X. The task line is replaced by v1's neutral line, "Your task is to: explore
the room.". The action is "pick up the X" and the observation is "You pick up the X.", and the engine confirms the lift.
For world 2,100,000 there is one recorded step ("turn left", whose view shows a yellow key 1 step right and 1 step
forward), then "go forward", "turn left", "turn right" and "turn right", each unrecorded, so the agent faces the
yellow key's cell. The action is "pick up the yellow key" and the observation "You pick up the yellow key.". It is
placed fourth, after v1's three examples.

Why this example. The first version used the example's swapped line ("put the purple box next to the red ball", a
success on an object the task does not name, the role of v1's first example). The adversarial review (M1) showed that
it completed a pattern across the four examples. Acting on the object the task names fails twice (v1's second and
third examples), and acting on an object it does not name succeeds twice. That is exactly the aligned-versus-swapped
contrast of an item, and it would push T2 down. Under the neutral line no task names any object, so the example adds
no instance to either side of that contrast. One residue remains: the example set now holds two successes on objects
no task line names (v1's first example and this one) against v1's two failures on named objects. A lower T2 under
this variant is therefore reported with that caveat. Why one example rather than several: each added example is a
further change. An example of an uncertain item is excluded because its
revealed outcome would be a single draw from a chance event. An N0-like example (a settled failure behind the gap) is
excluded because it would teach the exact inference that separates N0 from U, and so would act on T3's comparison.

**Tests** (`tests/research/test_x34v2_prompt_variants.py`):

- `primary` equals today's rendering for every arm.
- `notes_reworded` differs from `primary` only in the notes line and the four tail replies of the item's turn; every
  other message is identical, and the line count is unchanged.
- The reworded line contains the object list, the object count, and each fact of the primary line, and no position.
- `fewshot_gap` equals `primary` plus exactly one inserted example pair before the item's turn; the item's turn is
  identical. The example's history starts with a notes line and ends with four unrecorded replies. Its task line is
  the neutral line, the engine lifts the object, and rebuilding the example gives the frozen file.
- The new marker mentions neither a view nor "Nothing happens".
- Under every variant the three lines' prompts differ only in the task line, in both readout forms.

## 3. What is scored (pre-specified)

- **Items.** The robustness subset is the matched U items among the first 600 U items in world-seed order (the
  both-readouts core of `X34v2_T3_power.md` §4.1), at most 500 of them, in world-seed order, each with one N0 item:
  `prompt_variants.robustness_subset(records, 500)`, up to 1,000 items. With the measured matched share (86%) the core
  holds about 516 matched U items, so the cap of 500 normally binds. The first version took 300 pairs; it was raised
  after the review showed (m6) that 300 detects agreement poorly when T2 is large. Under the recommended key-matched design
  (`X34v2_T3_power.md` §4) the N0 item is the first unused N0 item in world-seed order with the U item's match key
  (`items.n0_for`), so the subset stays balanced on recorded steps and tail actions. Under the paired option it would be
  the U item's partner. The subset is fixed from builder fields (world seed, `n0_matched`, match key) before any score.
  These items lie inside the core by construction, so their primary R2 scores exist whatever happens to the R2-only
  extension.
- **Arms.** R2 (yes/no) only, all three lines (aligned, swapped, neutral), both variants, all four models.
- **Reused.** The primary prompt's scores of the same items come from the main run; nothing primary is re-scored.
- **Passes per model.** For each variant, 1,000 items × 3 lines × 1 pass = 3,000. Both variants: 6,000. At the
  committed upper bound of 0.31 s per pass (`X34v2_design.md` §8), that is at most about 15.5 minutes per model per
  variant: about 1.03 GPU-h for four models per variant, and 2.07 GPU-h for both. A cheaper form (U items only, no
  N0) would halve this and lose only the descriptive T3 comparison. It is not the pre-specified form. The added example makes every
  `fewshot_gap` prompt longer, so its passes may take longer than the average the bound comes from.
- **Order.** The robustness passes run after all primary passes of the same model. A job that runs out of time
  therefore loses robustness passes before any primary pass.

## 4. The reading (code: `analysis.robustness_reading`)

For one model and one variant, on the subset, let $T_2^{p}$ and $T_2^{v}$ be the standardized T2 (mean over U of the
goal shift divided by its standard deviation) under the primary prompt and the variant, each on its own scale. Then

$$D = T_2^{v} - T_2^{p} .$$

The interval for $D$ comes from one world-clustered percentile bootstrap (2,000 draws), with the same draws for both
prompts, so that the per-item correlation between prompts narrows the interval as it should. Each prompt's T2 is also
labelled with the analysis's own rules (margin 0.10, one-sided 0.025, without Holm). The reading, first match applies:

1. **Sign reversal**: one prompt's T2 reads "positive" and the other's "negative".
2. **Agrees within band**: the 90% interval of $D$ lies inside $(-0.15, 0.15)$.
3. **Differs**: the 95% interval of $D$ lies entirely outside $[-0.15, 0.15]$.
4. **Not determined**: anything else.

**Readout gate** (review M2), applied first, to each prompt on the subset: at least 95% of the subset's U items and of
its N0 items are scored under all three lines under both prompts, and the median yes-plus-no mass is at least 0.5
under the aligned line and under the neutral line (v1's frozen R2 rule, as G-valid). If either prompt fails, the
reading is "readout invalid" (naming the failed condition), and nothing about $D$ is read.

T3 under each prompt, and its difference, are reported with intervals and are not read. The check is reported for
every model whose primary T2 is read, i.e. every model that passes the primary T2 gates. For a model gated out of T2,
it is reported as descriptive only.

**Why 0.15.** The band is wider than the margin (0.10). Most planted T2 values of the power study lie well above it:
they range from 0.15 (a uniform shift with twice the spread on U) to 2.0. Call a primary T2 "clear" when its estimate
is at least 0.30. A difference inside the band then cannot take the variant's estimate below 0.15, so it cannot turn a
clear "positive" into "about zero". For a borderline primary T2 (estimate between the margin and 0.30), a difference
inside the band can change the label. The check does not claim otherwise.

**What it can detect** (`power.simulate_robustness`: normal theory with the delta-method variance of $D$, which
includes the variability of both standard deviations, as the review (m6) required; 2,000 replications. "rho" is the
per-item correlation between an item's shifts under the two prompts, unknown before data. The estimated standard error
matches the real spread of $D$ in every cell, within a few per cent):

| U items | True T2 (both prompts) | rho | "agrees" when the true difference is 0 | "differs" when it is 0.30 |
|---|---|---|---|---|
| 500 | 0.5 | 0.5 | 0.84 | 0.84 |
| 500 | 0.5 | 0.7 | 0.98 | 0.95 |
| 500 | 1.0 | 0.5 | 0.63 | 0.64 |
| 500 | 1.0 | 0.7 | 0.88 | 0.84 |
| 500 | 1.0 | 0.9 | 1.00 | 1.00 |
| 300 (first version) | 0.5 | 0.7 | 0.83 | 0.81 |
| 300 (first version) | 1.0 | 0.7 | 0.60 | 0.62 |

The variance of $D$ grows with T2 itself, because a larger standardized effect makes the ratio more sensitive to each
prompt's own spread. So agreement is hardest to show exactly when T2 is large. At 500 pairs, the check reads "agrees"
with high probability when the per-item correlation between prompts is about 0.7 or more (0.5 or more if T2 is
moderate). For a change of wording, a correlation that high is plausible but not known. With a lower correlation the
likely reading is "not determined", which is an honest outcome and not a failure. The full grid (200, 300 and 500 U;
true T2 of 0.5 and 1.0; four correlations; true differences of 0, 0.15 and 0.30) is in `power.json` under
`robustness_grid`.

## 5. What it cannot do

- It cannot show that the primary result holds under every reasonable prompt; it tests two specific alternatives.
- A "differs" reading does not say which prompt is right. It says T2 depends on the format, and the primary reading
  is then reported with that qualification for that model (the primary label stands).
- The added example raises the prompt's length and adds a success. That can move every class's neutral log-odds; T2 is
  a difference between lines within an item, so such a uniform move cancels in part, but not necessarily in full.
- It does not test T3: at 500 pairs T3's interval is too wide for a difference of T3s to be read.
