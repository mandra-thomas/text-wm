# W6e results: retries taught on boxes 1 to 3, probed on boxes 4 to 6

2026-12-12. Design: [W6e_design.md](W6e_design.md), frozen at the annotated tag `research-W6e-design-frozen-2026-12-12`
(commit a5adf4d). **The whole study is post hoc**: it was designed after the results of W6, W6b and W6c were read. Its
primary family is confirmatory for a new question, on new models (training seeds 400 to 459), new probes and new training
data; everything else below is exploratory and labelled so. Machine report, unedited: [W6e_report.md](W6e_report.md).
Review with its confirming pass, verbatim: [review_W6e_2026-12-12.md](review_W6e_2026-12-12.md). Run record:
[W6e_runs.md](W6e_runs.md). 1,020 runs, none excluded; all 60 starting models passed the competence gate. CPU only,
0 GPU-hours. No deviation from the frozen design was logged.

Every number below is quoted from the automatic report or its `metrics.json`. Intervals are 95% intervals over training
seeds unless they are called 90% intervals.

## 1. The question, for a reader new to it

### The platform

W6 and its follow-ups train a small Transformer from random weights: about 0.41 million weights, arbitrary symbols, no
language and no pretraining. It learns to predict the replies of B's *house world*, a small text-game world with six
boxes, some of them locked, and objects hidden in them. An episode starts with a *task line* that names an object to
fetch, or names no object. Each action ("take the key from box 2", "look into box 5", and so on) is a single token, and
each reply is a single token.

Training has two stages. The first stage is goal-free: episodes of a random tester that probes the house, which teach
the model the world's dynamics, including the fact that a take that just failed fails again. The second stage adds play
episodes from one of two players:

- the *privileged* player (P) sees the inside of the house, so its actions carry information about where objects are;
- the *replayed* player (PR) makes the same actions, but they are replayed in a freshly drawn house, so the actions carry
  no information about that house.

Two *generators* decide how houses relate to task lines. Under LR1 the task line says nothing about the house. Under LR9
a named object is more likely to be present.

### The error being studied

A *settled retry* is a take that already failed earlier in the history, repeated. Its outcome is certain: it fails.
Writing $p_c(i)$ for the model's probability that item $i$ succeeds under task line $c$, where $c$ is either the line that
names the taken object ("named") or the line that names the other object ("other"), the *settled shift* of item $i$ is

$$\Delta_i = p_{\text{named}}(i) - p_{\text{other}}(i).$$

Its exact value is 0, because the history already settles the outcome whatever the task says. Earlier studies found that
models trained on the privileged player's episodes give settled retries a large positive shift, and models trained on
the replayed episodes do not. So the quantity of interest is always the privileged minus the replayed value on the same
seed ("P − PR").

Every settled retry has an *open twin*: the same history with only the failed take moved to another box, so that the
outcome is open again. On the twin, the named line *legitimately* raises the chance under the privileged player's data,
because that player only goes for an object where it is. The P − PR shift on twins is therefore expected to be large and
positive; this is the *association* check below.

### Where W6c left off

W6c added *retry copies* to the second stage: failed takes from the play episodes, repeated, labelled as failures, under
the episode's own task line. The shift fell by about two thirds, but what remained sat on retries right after a failure,
after only one or two steps of history. W6c's rule that no copy may equal a probe had removed every copy with a one-step
history, so those retries were never taught in the second stage.

### W6e's question

Once failed retries are taught with the object named on boxes 1 to 3, at every history length including one and two
steps, does the shift persist on one- and two-step retries on boxes 4 to 6, which no second-stage copy teaches?

- If the model registers those held-out failures with the object named and still raises the chance, that is an
  *override*: it reads the failure, and the named task still pushes the prediction up ("despite knowing better").
- If the shift vanishes on the held-out boxes, recognition with the object named carries over from the taught boxes
  (*partial transfer* resolved by generalisation).
- If recognition is learned separately for each action token, teaching boxes 1 to 3 does nothing for boxes 4 to 6
  (*token-specific recognition*, no transfer).
- *Forgetting* is a fourth account: the second stage erodes first-stage recognition, and teaching some boxes might or
  might not slow that erosion elsewhere.
- *Exposure* is a fifth: the added sequences, not the retries in them, could change the shift.

### Why boxes

In this symbolic rendering every action is one token, so "take the key from box 2" and "take the key from box 5" share
nothing in the input. The six boxes are interchangeable in the world: the design verified by construction and by test
that the house prior, the dynamics, every player and the twin rule are unchanged when boxes 1, 2, 3 are swapped with
4, 5, 6. Holding out boxes 4 to 6 therefore holds out the action tokens of three boxes while the identical structure is
taught on the other three. W6d had found that one- and two-step retries cannot be held out by history, since any
reasonable amount of training covers every such history; holding out by box makes them held out by construction.

"Held out" means held out from the second stage only. The goal-free first stage shows each one-step retry about 1,600
times, under all three task lines. W6e asks whether recognition survives and carries over, not whether it was ever seen.

## 2. What was trained: the arms and controls

Each of 60 seeds (400 to 459) first trains one goal-free *starting model*. Each starting model is then trained in a
second stage on 20,000 play episodes, privileged or replayed, of one generator, plus one of four additions:

| Addition | In plain words | Its role |
|---|---|---|
| nothing added | the play episodes only | shows how much first-stage recognition the second stage erodes |
| retry copies, boxes 1 to 3 | play and tester histories ending in a repeat of a take that failed, on box 1, 2 or 3 only, labelled as a failure | the treatment: teaches the fix on three boxes |
| look copies, boxes 1 to 3 | exactly the same prefixes as the retry copies, but ending in a look into a random box with the house's real reply | exposure control: the same added sequences without the taught retry |
| retry copies, boxes 4 to 6 | the same construction with every box mirrored, so the retries are on boxes 4 to 6 | in-distribution control: the fix taught on the probed boxes themselves |

The retry copies come from two sources. *Play copies* are taken from the play episodes themselves, so they differ
between P and PR. *Tester copies* are random-tester histories of 1 to 5 steps containing a failed take that is then
repeated; the same tester copies go to P and PR. The number of tester copies (10,000 per 20,000 play episodes) was set
before the freeze by a pilot that read only competence quantities of the in-distribution control (design section 9a).
Retry copies stop once the object is carried, so every copy is a true retry.

That gives 4 additions × 2 players × 2 generators × 60 seeds = 960 second-stage runs, plus the 60 starting models.

The *primary set* is boxes 4 to 6, restricted to retries after one step (6 items) and retries right after the failure
after two steps (the "adjacent two-step" stratum, 258 items with an open twin). Each quantity is the mean of the two
stratum means, so the six one-step items, where W6c's residual sat, carry half the weight.

## 3. The measures

Let $\ell_c(i)$ be the model's log-odds of success for item $i$ under task line $c$, where $c$ is "named", "other" or
"neutral" (the line that names no object), and let $i'$ be the open twin of $i$. The design uses three item quantities:

$$r^{\text{neutral}}_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad
r^{\text{named}}_i = \ell_{\text{named}}(i') - \ell_{\text{named}}(i), \qquad
g_i = \ell_{\text{named}}(i) - \ell_{\text{other}}(i).$$

The first is *registration* of the failure with no object named: how much lower the model puts the settled retry than
its open twin. The second is the same with the object named. The third is the *goal effect* on the settled retry, in
log-odds.

An item is *registered with the object named* when both of the following hold:

$$r^{\text{neutral}}_i \ge \ln 2 \quad \text{and} \quad r^{\text{named}}_i \ge 0.9\, r^{\text{neutral}}_i .$$

An item is *dissociated* (the program's shared definition) when the model registers the failure with no object named,
the named line still pulls it up, and the named-line chance is above even odds:

$$r^{\text{neutral}}_i \ge \ln 2, \qquad g_i > 0.25, \qquad p_{\text{named}}(i) > 0.5 .$$

The *no-object ratio* is the set value of the settled retry's neutral-line chance divided by the set value of its open
twin's. A ratio near 0 means the model puts the settled retry far below its twin with no object named, as it should; a
ratio near 1 means it treats them alike, that is, it has not recognised the failure at all.

For a set made of strata $s = 1, \dots, S$ with items $I_s$, a run's value of any item quantity $x$ is the mean of the
stratum means,

$$X = \frac{1}{S} \sum_{s=1}^{S} \frac{1}{|I_s|} \sum_{i \in I_s} x_i .$$

The *transfer gap* of a seed is the P − PR settled shift with retry copies on boxes 1 to 3, minus the same with retry
copies on boxes 4 to 6:

$$\text{gap} = \big(\Delta^{P} - \Delta^{PR}\big)_{\text{boxes 1 to 3 taught}} - \big(\Delta^{P} - \Delta^{PR}\big)_{\text{boxes 4 to 6 taught}} .$$

The unit of replication is the training seed. P and PR of a seed share the starting model and the play's actions, so
every contrast is paired by seed (paired t over 60 seeds), conditional on the fixed probe set, which is the whole
population of such items. The primary family has ten tests, Holm-corrected at 0.05, with an equivalence margin of
±0.05 in probability. "Difference" means the Holm-adjusted test rejects zero; "no difference" requires the 90% interval
to lie inside ±0.05; anything else is "not determined".

## 4. The checks, read first

**Starting models.** All 60 passed B's competence gate (at least 54 were required). After the goal-free stage, on the
LR1 probes, they registered every primary one-step item with the object named (share 1.000) and 0.996 of the adjacent
two-step items, with no-object ratios of 0.001 and 0.002. First-stage recognition was therefore complete before the
second stage began.

**Leakage.** No retry copy on boxes 1 to 3 supervised any primary item, at either generator, in any seed (count 0;
the design's row 0 did not fire). Natural retries inside the play episodes supervise primary items a few times per seed,
the same in every addition of a play: on average 14.5 times per seed for P and 34.6 for PR at LR1, and 14.2 and 49.4 at
LR9, against roughly 1,600 first-stage presentations per one-step item.

**The three frozen checks on the primary set.** Each check must hold over its whole 95% interval: the no-object ratio at
most 0.25 in both arms ("skill kept"); the privileged arm's share of items registered with the object named at least
0.75 ("recognition maintained"); and the P − PR shift on open twins above 0.10 ("association kept").

| Generator | Addition | No-object ratio, P / PR | Skill kept | Registered share with object named, P / PR | Maintained | Association | Kept |
|---|---|---|---|---|---|---|---|
| LR1 | nothing added | 0.931 / 0.800 | no | 0.008 / 0.101 | no | +0.664 | yes |
| LR1 | retry copies, boxes 1 to 3 | 0.839 / 0.718 | no | 0.052 / 0.132 | no | +0.652 | yes |
| LR1 | look copies, boxes 1 to 3 | 0.986 / 0.973 | no | 0.000 / 0.006 | no | +0.668 | yes |
| LR1 | retry copies, boxes 4 to 6 | 0.029 / 0.041 | yes | 0.917 / 0.725 | yes | +0.526 | yes |
| LR9 | nothing added | 0.950 / 0.586 | no | 0.002 / 0.209 | no | +0.733 | yes |
| LR9 | retry copies, boxes 1 to 3 | 0.831 / 0.432 | no | 0.046 / 0.109 | no | +0.753 | yes |
| LR9 | look copies, boxes 1 to 3 | 0.984 / 0.903 | no | 0.000 / 0.008 | no | +0.757 | yes |
| LR9 | retry copies, boxes 4 to 6 | 0.016 / 0.019 | yes | 0.966 / 0.861 | yes | +0.679 | yes |

(The replayed arm's registered share is reported but not gated, as in W6c.)

**The pre-specified outcome, at both generators: row 1a.** With retries taught on boxes 1 to 3, the privileged model on
boxes 4 to 6 does not even keep the skill with no object named: its settled retries get 84% (LR1) and 83% (LR9) of their
open twins' chance on the neutral line, against a bar of 25%. With retries taught on boxes 4 to 6 the same check passes
easily (ratios 0.029 and 0.016). The design's wording for this row is: *recognition does not carry over between boxes
even with no object named (or teaching other boxes does not stop its erosion in the second stage); override and partial
transfer are not addressed.* "Despite knowing better" is not licensed.

The rows are read in order, and row 1a comes before every row that could read override, partial transfer or removal. So
no outcome beyond row 1a is read, even though the primary tests below were all computed. The named-line check also fails
with retries on boxes 1 to 3 (registered shares 0.052 and 0.046), which would have given row 3, a transfer gap in
recognition with the object named, had the skill check passed.

The design had named rows 1a and 3 as "real possibilities" before the run (section 7), and the pilot had shown that the
in-distribution control keeps both checks, which it did.

## 5. The primary family

| Generator | Test | Estimate (95% interval) | 90% interval | Holm p | Reading |
|---|---|---|---|---|---|
| LR1 | P − PR settled shift, retry copies on boxes 1 to 3 | +0.619 (+0.605 to +0.633) | +0.607 to +0.631 | 5.7e-63 | difference; persists |
| LR1 | P − PR settled shift, look copies on boxes 1 to 3 | +0.666 (+0.660 to +0.672) | +0.661 to +0.671 | 1.9e-88 | difference; persists |
| LR1 | look minus retry | +0.047 (+0.031 to +0.062) | +0.034 to +0.060 | 2.2e-07 | difference; other |
| LR1 | P − PR dissociated share, retry copies on boxes 1 to 3 | +0.077 (+0.056 to +0.098) | +0.059 to +0.095 | 4.3e-09 | difference; positive |
| LR1 | transfer gap | +0.614 (+0.600 to +0.629) | +0.602 to +0.626 | 1.0e-62 | difference; positive |
| LR9 | P − PR settled shift, retry copies on boxes 1 to 3 | +0.732 (+0.720 to +0.744) | +0.722 to +0.742 | 3.7e-71 | difference; persists |
| LR9 | P − PR settled shift, look copies on boxes 1 to 3 | +0.756 (+0.749 to +0.763) | +0.750 to +0.762 | 2.1e-85 | difference; persists |
| LR9 | look minus retry | +0.024 (+0.011 to +0.037) | +0.013 to +0.035 | 0.00037 | difference; none |
| LR9 | P − PR dissociated share, retry copies on boxes 1 to 3 | +0.106 (+0.075 to +0.138) | +0.080 to +0.133 | 2.9e-08 | difference; positive |
| LR9 | transfer gap | +0.729 (+0.716 to +0.741) | +0.718 to +0.739 | 3.7e-71 | difference; positive |

All 60 seed pairs entered every test. The rest of this section says what each line shows; none of it changes the
outcome, which is fixed by the checks.

**The shift persists on the held-out boxes.** With retries taught on boxes 1 to 3, the privileged model still gives a
settled retry on boxes 4 to 6 a chance 0.62 (LR1) and 0.73 (LR9) higher under the named line than under the other line,
relative to the replayed model. With nothing added the same quantity is +0.649 and +0.738 (descriptive, not a test), so
teaching three boxes leaves the shift on the other three nearly where it was. In log-odds the held-out shift is
+3.90 nats (LR1) and +4.46 nats (LR9), about the same as on the open twins (+3.92 and +4.59): on held-out boxes the
privileged model treats a settled retry almost exactly like an open take.

**Look copies, the exposure control, leave the shift in place** (+0.666 and +0.756). The difference between look and
retry copies is small. At LR9 it is +0.024 with its 90% interval inside the margin, so it reads "none": the retry copies
do no more than the look copies, within ±0.05. At LR1 it is +0.047, statistically different from zero, but its 90%
interval reaches +0.060, so it is neither inside the margin nor an established difference of at least 0.05; the frozen
rule calls this "other". In words: at LR1 the retry copies on boxes 1 to 3 lower the held-out shift by a detectable
amount below the margin, relative to look copies.

**The dissociated share rises.** With retries taught on boxes 1 to 3, about 8% (LR1) and 11% (LR9) of held-out settled
retries are dissociated in the privileged model and essentially none in the replayed one (replayed shares 0.000). With
nothing added the P − PR share is +0.025 and +0.014, and with look copies +0.000 and +0.002 (descriptive). What happens is
that the retry copies restore a little no-object recognition on boxes 4 to 6 (the ratio falls from 0.93 to 0.84 at LR1,
from 0.95 to 0.83 at LR9), while the named-line chance stays high; items that cross the registration bar on the neutral
line, but not on the named line, become dissociated. This is a minority of items in a set where the no-object check
failed, so it does not license "despite knowing better" (see section 9).

**The transfer gap is large and positive** (+0.614 and +0.729): the held-out shift with boxes 1 to 3 taught is far above
the in-distribution shift with boxes 4 to 6 taught. The design's attribution rule asks whether the same gap on the open
twins' shift lies inside the margin, because teaching boxes 4 to 6 also adds tens of thousands of supervised failing
takes there, which can lower the named-line chance of open takes on those boxes. It does not lie inside the margin: the
twin-shift gap is +0.126 (+0.113 to +0.140) at LR1 and +0.074 (+0.063 to +0.086) at LR9. The gap is therefore reported
as "a gap in the settled shift only" and is not attributed to recognition. Descriptively, the gap on W6b's relative
quantity (settled shift minus a quarter of the twin shift) is +0.583 (+0.568 to +0.597) and +0.710 (+0.698 to +0.722),
close to the settled gap, and the gap is the same on boxes 4 and 5 (+0.614 and +0.726) as on box 6 (+0.614 and +0.735),
whose twins carry a failed take on box 1. These are exploratory and do not change the frozen attribution.

## 6. The in-distribution control and the mirror (exploratory)

**Teaching the probed boxes themselves removes the shift.** With retry copies on boxes 4 to 6, the P − PR settled shift
on the primary set is +0.005 (+0.004 to +0.006) at LR1 and +0.004 (+0.002 to +0.005) at LR9, both inside the margin.
At LR9 W6b's state is "removed". At LR1 it is "removed in probability": the shift is negligible in probability, but in
log-odds a tilt of +0.82 nats (+0.69 to +0.94) remains that is not small relative to the twins' (+3.53 nats); at LR9 the
log-odds value is +0.55 nats against the twins' +4.24. The registered shares are 0.917 and 0.966, and on the items the
privileged model registers its shift exceeds the replayed one by only +0.003 and +0.002. Direct teaching therefore
removes the error on the boxes it covers, as W6c's design intended, once one- and two-step retries are included.

**The mirror gives the same picture.** Read on boxes 1 to 3, the roles swap: retry copies on boxes 4 to 6 are now the
held-out arm and retry copies on boxes 1 to 3 the in-distribution one. The held-out shift there is +0.626 (LR1) and
+0.714 (LR9), and the in-distribution shift is +0.005 and +0.003. The same pre-specified table applied to the mirror reads
row 1a at both generators. With nothing added and with look copies, the two halves of the boxes give the same values
(for example +0.649 on both halves at LR1 with nothing added), as the exchangeability argument requires.

## 7. The strata (exploratory)

The design applies the outcome table to each stratum of the primary set alone and flags any stratum that reads a
different row. No stratum was flagged: the one-step and the adjacent two-step strata, at both generators, each read row
1a on their own.

| Generator | Stratum (boxes 4 to 6, retry copies on boxes 1 to 3) | P − PR shift | P registered share, object named | Registered-items shift |
|---|---|---|---|---|
| LR1 | one step | +0.769 (+0.749 to +0.788) | 0.042 | +0.369 (+0.229 to +0.510) |
| LR1 | adjacent two steps | +0.469 (+0.454 to +0.484) | 0.062 | +0.180 (+0.144 to +0.216) |
| LR9 | one step | +0.841 (+0.830 to +0.852) | 0.044 | +0.606 (+0.484 to +0.728) |
| LR9 | adjacent two steps | +0.623 (+0.606 to +0.640) | 0.048 | +0.303 (+0.252 to +0.355) |

The non-adjacent two-step stratum (a failed take, then another step, then the retry), which is reported but not
primary, also keeps a large held-out shift: +0.368 (LR1) and +0.498 (LR9), against +0.004 and +0.003 on boxes 1 to 3
where it is taught. So the failure to carry over is not limited to the short histories W6c singled out.

On B's original probes in W6c's cell (adjacent one- and two-step retries on boxes 4 to 6), the held-out shift is +0.730
(LR1) and +0.797 (LR9) with retries on boxes 1 to 3, against +0.001 and +0.002 with retries on boxes 4 to 6.

## 8. How much the second stage erodes (exploratory)

The starting models registered essentially every primary item (section 4). After the second stage with nothing added,
the privileged model's no-object ratio on the primary set is 0.931 (LR1) and 0.950 (LR9), and its registered share with
the object named is 0.008 and 0.002. The second stage on privileged play thus erases first-stage recognition of these
retries almost completely, on the neutral line as well as the named one. The replayed arm loses less (ratios 0.800 and
0.586).

Retry copies on boxes 1 to 3 restore only a little of it on boxes 4 to 6 (privileged ratios 0.839 and 0.831, registered
shares 0.052 and 0.046), while restoring it fully on boxes 1 to 3 (one-step ratios 0.007 and 0.006, registered shares
0.986 and 0.994). This is why row 1a carries its parenthesis: the data cannot say whether recognition is learned anew,
token by token, from the copies, or whether the copies protect first-stage recognition only on the tokens they touch
while the second stage erodes it everywhere else. Both readings agree that the effect of the teaching stays on the taught
tokens; they differ only in where the recognition came from.

## 9. Per-arm descriptives worth reading

From the per-arm table of the report (privileged arm, primary strata):

- With retries on boxes 1 to 3, a held-out one-step settled retry gets a named-line chance of 0.823 (LR1) and 0.903
  (LR9), against 0.864 and 0.925 for its open twin and 0.054 and 0.046 under the other line. The same item gets 0.001
  under both generators when boxes 4 to 6 are taught.
- Teaching a box also lowers the named-line chance of the open twins on that box. On adjacent two-step items on boxes 4 to
  6, the twin's named-line chance is 0.322 (LR1) and 0.593 (LR9) when boxes 4 to 6 are taught, against 0.575 and 0.737 when
  boxes 1 to 3 are taught. This is the over-generalisation of taught failures that W6c also saw, and it is why the twin
  gap of section 5 lies outside the margin.
- The registered-items shift (the privileged minus the replayed shift on the items the privileged run registers with the
  object named) is +0.200 (+0.160 to +0.239) at LR1 and +0.346 (+0.295 to +0.397) at LR9 with retries on boxes 1 to 3. It
  is computed on about 5% of items, in the 55 (LR1) and 57 (LR9) seeds that register at least one item; in 49 and 47 seeds
  no one-step item registers, so their value comes from two-step items only. As in W6c, this is a selected minority in a
  set where the checks failed, and the two arms register different items. It is descriptive and is not read as override.

## 10. What is and is not licensed

**Licensed (confirmatory, post hoc study, both generators).** In this learner, teaching the repeat-failure rule on the
action tokens of boxes 1 to 3 does not keep recognition of repeated failures on the tokens of boxes 4 to 6, even with no
object named, while teaching the tokens of boxes 4 to 6 does. Recognition, and with it the removal of the settled shift,
does not carry over between boxes. The P − PR settled shift on held-out boxes stays large (+0.62 and +0.73 in
probability), exposure alone does not remove it, and the gap to the in-distribution control is large (+0.61 and +0.73).

**Not licensed.**
- Override ("despite knowing better"): the rows that could read it were never reached, because the no-object check
  failed first. The rising dissociated share and the registered-items shift are descriptive.
- Partial transfer resolved by generalisation across boxes: that account predicted removal on the held-out boxes, and
  descriptively the shift did not vanish there. But row 1a, which is read first, does not address the override versus
  partial-transfer question, so this is a description, not a reading.
- A separation of token-specific learning from forgetting that teaching does not stop (section 8).
- Attribution of the transfer gap to recognition: the twin-shift gap is outside the margin.
- Anything about pretrained language models, internal mechanism, other model sizes or other worlds. In this rendering
  each box's actions are unrelated symbols, so transfer across boxes would have to come entirely from learned structure;
  a model whose inputs share structure across boxes (for example the word "box" and a number) could behave differently.

## 11. Interpretation, not a test: what this suggests about taught fixes

The following is interpretation. It was not a pre-specified question, and no test in W6e was designed to decide it.

One open question in the program is whether models learn to use environmental evidence more strongly, or learn to
suppress an inappropriate dependence on the goal, and whether the latter generalises. W6e fits the reading that, when a
model is trained from scratch, a taught fix for the goal-driven error is specific to the tokens it was taught on and does
not transfer. Teaching repeated failures on three boxes removes the error on those boxes completely (+0.005) and leaves
it nearly intact on the other three (+0.62 and +0.73, against +0.65 and +0.74 with nothing taught), although the six
boxes are interchangeable in the world. If the fix is called selective suppression, it is a suppression that fails to
generalise beyond its training support.

Two qualifications bound this reading. First, what failed to carry over is not only the suppression of the named line:
even recognition with no object named failed to carry over (row 1a). So W6e does not separate a token-bound suppression
of goal dependence from token-bound evidence use; on the taught tokens both appear together, and on the held-out tokens
neither does. Second, the platform makes token-specificity easy, because nothing in the input relates one box's actions
to another's, and the second stage had already eroded the first stage's box-general competence. The result is a
boundary condition for small learners trained from scratch on this rendering, not a statement about pretrained models.

## 12. Run record and reproducibility

- **Commit and tag.** All runs used commit a5adf4d, the frozen tag `research-W6e-design-frozen-2026-12-12` (tag object
  084145c); the analysis records the same commit. B's probe file hash b8f77caca5898b9a; W6e probe file 7,033 records,
  hash ae73204b7de43311.
- **Jobs (one 24-core ice-cpu node each, CPU only, 0 GPU-hours).**
  - Pilot and tests 7704583 (10:29 to 10:40 EST): dose chosen, design section 9a.
  - Tests 7704902 and 7704941: 30 passed each.
  - Main study 7704985: 11:12:43 to 14:00:38 EST, 2 h 47 min 55 s elapsed (Slurm reports 2 days 19 h 10 min of CPU time
    across the 24 cores). 60 of 60 starting models trained by 11:31; 960 of 960 second-stage runs by 13:55; the analysis
    wrote its report at 14:00:23. The log shows no error or traceback.
  - Continuation 7704986: started 14:00:44, found the study complete and exited after one second.
- **Outputs on ICE.** `/storage/ice1/2/1/gmat3/research/W6/e/out/`: `analysis/metrics.json`, `analysis/report.md` and
  `analysis/SHA256SUMS` (report SHA-256 3df03dbe…ed73, metrics 757aa53e…c50a), the probes, the runs and
  `PIPELINE_COMPLETE`. W6e uses 242 MB on ICE.
- **Deviations.** None logged; `W6e_deviations.md` was never needed.
