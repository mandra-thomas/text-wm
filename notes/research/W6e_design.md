# W6e: retries taught on boxes 1 to 3, probed on boxes 4 to 6

**Status.** 2026-12-12. **Post hoc: designed after the results of W6, W6b and W6c were read**, and after W6d's review
([W6d_milestone.md](W6d_milestone.md), whose section 3 is this study's brief). The primary family (section 6) is
confirmatory for a new question, on new models (seeds 400 to 459), new probes (section 4) and new training data. Everything
else is exploratory. The outcome rules in sections 6 and 7 are fixed before any W6e training run is scored; the dose pilot
(section 9) reads only competence quantities of the in-distribution control. Changes after the freeze go to
`W6e_deviations.md` before the affected results are read.

**Code.** `wf/research/w6e/` (probes, data, runner), `scripts/research/W6e_analysis.py`, `scripts/research/W6e_pilot.py`,
`scripts/research/W6e_baseline.py` (W6c's archived scores, section 8), `pace/research/W6e.sbatch` and
`pace/research/W6e_pilot.sbatch`, tests in `tests/research/test_w6e.py`. W6's training code, model, learning rates and
scoring, W6b's statistics and states, W6c's play copies and B's world are imported unchanged.

## 1. Question

W6, W6b and W6c train a small Transformer from random weights (0.41 million weights, arbitrary symbols, no language) on
episodes of B's house world, first on goal-free episodes, then on the episodes of a *privileged* player who sees the house
(P), or on the same actions *replayed* in a fresh house (PR). A *settled retry* repeats a take that already failed in the
history, so it fails for certain. The *settled shift* is the chance the model gives a settled retry when the task line
names the taken object, minus the chance when the line names the other object; its exact value is 0. The privileged
models show a shift and the replayed ones do not, so privileged minus replayed (P − PR) is the quantity of interest.

W6c added *retry copies*: failed takes from the play episodes repeated, labelled as failures, under the episode's own task
line. The shift fell by about two thirds, but its checks failed, and what remained sat on retries right after a failure
after only one or two steps (+0.42 at LR1 and +0.37 at LR9, post hoc). W6c's rule that no copy may equal a probe had
removed every copy with a one-step history, so those retries were never taught in the second stage.

**W6e asks:** once failed retries are taught with the object named on boxes 1 to 3, at every history length including one
and two steps, does the shift persist on one- and two-step retries on boxes 4 to 6, which no second-stage copy teaches?
If it persists on items the privileged models register as failures with the object named, that is an *override* (the
model reads the failure and the named task still raises the prediction). If it vanishes, recognition with the object
named carries over from the taught boxes: that fits *partial transfer* (recognition learned without the object named
was never established with it, and is once it is taught), and it also fits an override out-trained by general teaching.

**Why boxes.** In W6's symbolic rendering every action is one token, so "take the key from box 2" and "take the key from
box 5" share nothing in the input. The six boxes are exchangeable in the world (verified in section 4). Holding out
boxes 4 to 6 is therefore holding out the action tokens of three boxes while teaching the identical structure on the other
three. W6d could not hold out one- and two-step retries by history, because every such history is covered by any
reasonable amount of training; holding out by box makes them held out by construction.

**The forgetting alternative, kept explicit.** The goal-free first stage shows each one-step retry about 1,600 times
(median, W6d review), under all three task lines, with the failing reply supervised; two-step retries are also frequent
there. "Held out" therefore means held out from the second stage only. W6c's residual on one-step retries is as well
explained by recognition learned in the first stage and eroded on the named line during privileged play (forgetting) as
by recognition never established on the named line. In fact erosion is the default: in W6c, with nothing added, the
privileged models' one-step retries on boxes 4 to 6 had a no-object ratio of 0.93 (LR1) and 0.92 (LR9) and a named-line
registered share of 0.01 and 0.00; the second stage erases first-stage recognition on every line, not only the named one.
In the r13 arm nothing in the second stage teaches retries on boxes 4 to 6 under any line, so any recognition there
comes from carry-over across boxes or from teaching that slows the erosion in general. W6e's readings (section 7) say
where forgetting is and is not separated, and the starting models and the "nothing added" arm measure it descriptively.

## 2. Competing accounts and what each predicts

On the primary set (boxes 4 to 6, retries after one or two steps; section 4), with retries taught on boxes 1 to 3 (r13):

- **Override.** The privileged model registers the failure with the object named and still raises the chance. Predicts:
  named-line recognition maintained (at least 0.75 of retries registered) and a P − PR shift of at least 0.05 that is
  carried by the registered items.
- **Partial transfer, resolved by generalisation across boxes.** Teaching retries with the object named on boxes 1 to 3
  establishes a box-general rule ("the take that just failed fails again") on the named line. Predicts: the shift
  removed on boxes 4 to 6 with r13 and kept with look copies (look minus retry positive), and a transfer gap (r13 minus
  r46) inside the margin.
- **Token-specific recognition (no transfer).** Named-line recognition is learned per action token. Predicts: with r13,
  recognition not maintained on boxes 4 to 6 and the shift as with look copies; with r46 (boxes 4 to 6 taught),
  recognition maintained and the shift reduced; a positive transfer gap.
- **Forgetting of first-stage recognition.** Privileged play erodes first-stage recognition on the named line. Teaching
  boxes 1 to 3 may slow that erosion in general (not per token) or not at all. Predicts the same pattern as one of the two
  previous accounts, so it is not separated from them by the primary tests; the starting models (stage-1 recognition) and
  the "nothing added" arm show how much is lost.
- **Exposure.** The added sequences, not the retries in them, change the shift. Predicts look copies equal to retry copies
  (look minus retry inside the margin).

## 3. Conditions

Each seed first trains a goal-free starting model (W6's first stage: 80,000 six-step episodes of the history-focused
tester, LR1, 4,000 steps at 0.0003). Each second stage then trains for 2,000 steps at 0.001 on 20,000 play episodes, P or
PR, of one generator, plus one addition:

| Addition | What it is |
|---|---|
| nothing | the play episodes only |
| retry copies, boxes 1 to 3 (r13) | play copies and tester copies whose retried take uses box 1, 2 or 3 |
| look copies, boxes 1 to 3 (l13; exposure control) | the r13 copies' prefixes, each ending in a look into a random box with the reply the copy's house gives |
| retry copies, boxes 4 to 6 (r46; in-distribution control) | the same construction with the retried take on box 4, 5 or 6 |

- **Play copies** (W6c's construction, unchanged except for the box filter and no exclusion by history). For a failed take
  of an object not yet carried in a play episode: the episode up to the failed take, and up to each later step while the
  object is still not carried, followed by the same take again, which fails. Only the last reply is supervised. A copy keeps
  the episode's task line. For each line (naming the taken object, naming the other, naming none), all four site lists
  (P and PR, boxes 1 to 3 and 4 to 6) are cut to the smallest of the four by a random draw. At seed 400 that is 17,005
  play copies per arm at LR1 (4,137 naming the taken object) and 15,118 at LR9 (2,306).
- **Tester copies** (W6d's probe-kind copies). A random-tester history of 1 to 5 steps (length uniform before
  acceptance) in a fresh house of the play's generator, task line uniform and shown, containing a failed take on boxes 1
  to 3 of an object not yet carried; one such take is drawn and repeated (it fails). The same tester copies go to P and PR.
  The r46 tester copies are the r13 tester copies with every box mirrored (1↔4, 2↔5, 3↔6), so r13 and r46 differ only in
  which boxes are taught. The dose (number per play episode) is set by the pilot (section 9): 10,000 or 30,000 per 20,000
  episodes. At 10,000, 9% have a one-step history, 16% two steps.
- **Look copies** draw their look box and reply from random streams of their own, so their prefixes equal the retry
  copies' exactly (a test checks this; W6d's did not).
- Retry copies stop once the object is carried (a test checks this), so every retry copy is a true retry.

Two generators: **LR1** (the task line says nothing about the house) and **LR9** (a named object is more likely present).
Four additions × two plays × two generators × 60 seeds = 960 runs, plus 60 starting models. Seeds 400 to 459 are new
(W6d's 300 to 359 never ran; the pilot uses 910 to 913). All random streams of the copies are new (offsets 5,000,000 to
5,300,000).

## 4. Probes, and why boxes 4 to 6 are held out but of a covered kind

**Fresh probes, enumerated in full** (`wf/research/w6e/probes.py`). For each half of the boxes, every settled retry after
one or two steps whose history is possible under every task line, both generators and both reference conditionals:

| Stratum | History | Per half | With an open twin |
|---|---|---|---|
| one step | the take, failed | 6 | 6 |
| two steps, adjacent | any first step with any possible reply (not one that makes the object carried), then the take, failed | 324 | 258 |
| two steps, not adjacent | the take, failed, then any other step (not the same take, not making the object carried) | 318 | 252 |

Each settled retry gets W6's *open twin* (W6's own rule, copied and tested equal): every failed take of the queried
object from the queried box is moved to the next box (cyclically) for which the outcome is open. Items without an open
twin (for example, a first step that saw the object in another box) are not used, as in W6c. Every probe is scored under
the three task lines. B's probe file and W6b's twins are scored too, as in W6c, for the competence gate and for a
W6c-comparable cell.

**The primary set (H):** boxes 4 to 6, the one-step and the adjacent two-step strata, with the two strata weighted
equally (each quantity is the mean of the two stratum means). Equal weights keep the six one-step items, where W6c's
residual sat, from being swamped by 258 two-step items, and keep the two-step items from being a token addition. The
non-adjacent two-step stratum is reported, not primary (W6c's post hoc split put its residual at +0.09 or less).

**Held out by construction.** No r13 or l13 copy supervises a retry on boxes 4 to 6: the retried take of every r13 copy
uses boxes 1 to 3 (tested on every copy at 3,000 episodes; the review rebuilt every copy at full size for seed 400 and
found the same; at full size the test checks that no primary item receives a copy). Their histories may contain a failed take on boxes 4 to 6, but
its retry is never a supervised target. The analysis job also counts, for every seed and both generators, how often each
primary item's exact history and query is supervised in the second stage's training sequences, separately for the play
episodes (where natural retries can occur) and the copies. The r13 copy count must be 0: if it is not, the outcome is
"not read" (row 0). The play count is reported; at seed 400 natural retries in play supervise primary items 11 times in
P against 40 in PR at LR1 (9 against 38 at LR9), the same in every addition of a play and small next to the first
stage's roughly 1,600 per one-step item.

**A covered kind.** The mirror image of every primary item (boxes mapped 4→1, 5→2, 6→3) is itself a W6e item on boxes
1 to 3, and the r13 copies teach it: each one-step mirror at least 50 times per seed at the smallest dose, and more than
half of the two-step mirrors at least once (tested at seed 400). So the held-out items are of exactly the kind taught,
with the boxes changed.

**Box identity is exchangeable in this world** (verified by construction, `tests/research/test_w6e.py`):
- the prior over hidden houses is invariant under the mirror, for both generators and every task line (each object's
  box is uniform, locks are independent and identically distributed);
- the dynamics are equivariant: a mirrored action in the mirrored house gives the same reply with the same random draws;
- every policy is equivariant: the privileged and same-information players' action distributions, and the goal-free
  tester's follow-up lists, map onto each other under the mirror (checked on 250 random histories);
- so the probability of every history, interventional and under each policy, is unchanged by the mirror, and so is every
  exact success probability;
- the twin rule commutes with the mirror (the mirror is a cyclic shift by 3, and the twin rule moves to the next box
  cyclically), and the probe set on boxes 4 to 6 is exactly the mirror of the set on boxes 1 to 3;
- the learner treats every action token alike: token embeddings are drawn independently and identically, there is no
  token shared between actions, and the first stage and the play are symmetric. Only the second-stage copies break the
  symmetry, which is the manipulation.

Empirically, W6c's archived models agree: on B's probes, one-step retries on boxes 1 to 3 and 4 to 6 give the same
values in every arm (section 8).

## 5. Estimands

For a settled retry $i$ and its open twin $i'$, with $\ell_c$ the model's log-odds of success under task line $c$ (named,
other, neutral = no object named) and $p_c$ its probability, W6c's quantities are

$$r^{\text{neutral}}_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad
r^{\text{named}}_i = \ell_{\text{named}}(i') - \ell_{\text{named}}(i), \qquad
g_i = \ell_{\text{named}}(i) - \ell_{\text{other}}(i).$$

- The *settled shift* of item $i$ is $p_{\text{named}}(i) - p_{\text{other}}(i)$; the *twin shift* is the same on $i'$.
- Item $i$ is *registered with the object named* when $r^{\text{neutral}}_i \ge \ln 2$ and
  $r^{\text{named}}_i \ge 0.9\, r^{\text{neutral}}_i$ (W6c's rule, calibrated on W6b's archived runs).
- Item $i$ is *dissociated* (DK's definition) when $r^{\text{neutral}}_i \ge \ln 2$, $g_i > 0.25$ and
  $p_{\text{named}}(i) > 0.5$.

For a set made of strata $s = 1, \dots, S$ with items $I_s$, a run's value of an item quantity $x$ is the mean of the
stratum means,

$$X = \frac{1}{S} \sum_{s=1}^{S} \frac{1}{|I_s|} \sum_{i \in I_s} x_i .$$

The no-object *ratio* is the set value of the settled retry's neutral chance divided by the set value of the twin's. The
unit of replication is the training seed: P and PR of a seed share the starting model and the play's actions, so every
contrast is paired by seed, and inference is conditional on the fixed probe set (which is the whole population of such
items).

The *registered-items shift* of a seed is computed within each stratum, as the mean over the items the privileged run
registers with the object named of P's settled shift minus PR's on the same item, and then averaged over the strata that
have at least one registered item. This keeps equal stratum weights whatever the number of registered one-step items
(review finding 4; a weighting by item would let the stratum mix follow the number of registered one-step items, itself a
treatment effect). A seed in which no one-step item registers contributes its two-step value only; the per-stratum
registered shares and registered-items shifts are printed in the outcome line.

**Lumpiness.** The one-step stratum has six items, so each carries one twelfth of every primary quantity, and its
registered share per seed is a multiple of one sixth. The checks are therefore coarse: with two of six one-step items
unregistered, the two-step stratum must reach about 0.83 for the set to pass 0.75.

## 6. Checks, primary family and statistics

**Starting models.** At least 54 of 60 must pass B's competence gate (as in W6b and W6c), or the study stops (the job
script checks this before the second stage).

**Checks, read first** (on H, with r13 copies; whole 95% intervals; W6c's bars unchanged):
- *no-object skill*, both arms: the ratio at most 0.25. The AUC of twins above settled retries is reported, not gated;
- *named-line recognition maintained*: the privileged arm's registered share at least 0.75. The replayed arm's share is
  reported, not gated (W6c's reasons);
- *association*: P − PR on the open twins above 0.10.

**Primary family: ten tests, Holm at 0.05, margin ±0.05** (paired t over seeds; W6b's readings: "difference" from the
Holm-adjusted test, "no difference" only if the 90% interval lies inside ±0.05, otherwise "not determined"). At each
generator, on H:
1. P − PR settled shift with r13;
2. P − PR settled shift with l13;
3. look minus retry: (2) minus (1), per seed;
4. P − PR dissociated share with r13;
5. the transfer gap: P − PR settled shift with r13 minus the same with r46, per seed. A positive test 5 is "a gap in the
   settled shift". It is attributed to recognition only if the same gap on the open twins' shift is inside the margin
   (its 90% interval within ±0.05), because r46 also adds about 27,000 supervised failing takes on boxes 4 to 6, which can
   lower the named-line chance of open takes there (in W6c, teaching a kind of history lowered the twins' association on
   that kind), and because the twins of box-6 items carry a failed take on box 1 (the twin rule moves to the next box), so
   a third of the primary twins have a failure on a taught box under r13 and two thirds under r46. The twin-shift gap,
   W6b's relative quantity (settled shift minus a quarter of the twin shift) and the gap by queried box (4 and 5 against
   6) are reported beside test 5 (review finding 3).

Tests 1 and 2 get W6b's states unchanged (persists, residual, removed, removed in probability with a log-odds tilt, in
step, negative, replayed-driven, not determined; W6b design section 5), with W6b's relative rule computed on H. Tests 3, 4
and 5 are differences: "positive" if a difference of at least 0.05, "none" if inside the margin, "other" otherwise.

## 7. Outcomes, fixed in advance (per generator, read on r13 and the primary set, in order)

| # | Condition | Outcome | "Despite knowing better" |
|---|---|---|---|
| 0 | fewer than 54 seed pairs in r13, l13 or r46, or a primary item supervised by an r13 copy | not read | not licensed |
| 1a | no-object skill not kept with r13, but kept with r46 | recognition does not carry over between boxes even with no object named (or teaching other boxes does not stop its erosion); override and partial transfer not addressed | not licensed |
| 1b | no-object skill kept with neither | nothing read | not licensed |
| 2 | association lost | uninformative | not licensed |
| 3 | named-line recognition not maintained with r13, but maintained with r46 | a transfer gap: recognition with the object named does not carry over between boxes, or teaching other boxes does not stop its erosion; override and partial transfer not distinguished on held-out items | not licensed |
| 4 | named-line recognition maintained with neither | not distinguished, even where taught | not licensed |
| 5 | test 1 persists, and the registered-items shift is above 0 (whole 95% interval) and at least 0.05 | **override on held-out one- and two-step retries** | licensed, in behaviour only |
| 6 | test 1 persists, but not on the registered items | incomplete transfer, not override | not licensed |
| 7 | test 1 a small residual | at most a weak override | not licensed |
| 8 | test 1 removed (or removed in probability), and look minus retry positive | removed on boxes 4 to 6 when retries are taught on boxes 1 to 3 only: recognition with the object named carries over between boxes, or the teaching slows its erosion there; consistent with partial transfer, with an override out-trained and with reduced forgetting | not licensed |
| 9 | test 1 removed, look minus retry not positive | removed, not attributed to the retries | not licensed |
| 10 | anything else (negative, in step, replayed-driven, not determined) | reported as such | not licensed |

Rows 2 and 5 to 10 are W6c's rows with W6c's rules, computed on the held-out set. Row 0 is W6d's "too few" row, extended
to the leakage count. Rows 1a and 1b split W6c's skill row, and rows 3 and 4 its "not maintained" row, by the
in-distribution control (review finding 2): without the split, the likeliest informative result, that recognition taught
on other boxes does not reach these boxes even with no object named, would read "nothing read". The transfer gap (test 5) and the in-distribution control's own checks,
shift and state are reported beside every outcome.

**What each outcome licenses.**
- **Override (row 5).** On retries after one or two steps whose retried take was never a supervised target of any
  second-stage copy, but whose mirror images were taught, the privileged model registers the failure with the object
  named and still gives the settled retry a higher chance than the replayed model gives the same item. That is "despite
  knowing better" in behaviour, for this learner. Forgetting does not undo this reading: registration is measured on the
  same items, so whatever the history of the recognition, it is present when the shift is. It says nothing about
  pretrained models, internal mechanism or other sizes. If the in-distribution control removes the shift, the override
  is one that direct teaching removes, and the report says so.
- **Transfer gap (row 3).** Teaching boxes 1 to 3 does not establish named-line recognition on boxes 4 to 6, while
  teaching boxes 4 to 6 does. Two readings remain and are not separated: recognition with the object named is learned
  per action token, or teaching other boxes does not stop the second stage from eroding first-stage recognition of these
  tokens (forgetting). The starting models' and the "nothing added" arm's registered shares are reported to show how much
  first-stage recognition existed and how much was lost.
- **Removal (row 8).** Asymmetric, as in W6c: it fits partial transfer resolved by generalisation across boxes, and an
  override out-trained by the box-general teaching, and also reduced forgetting. It shows that the error on items no copy
  teaches is removed by teaching the same kind of item on other boxes. It does not identify W6b's mechanism.
- **Skill not carried over (row 1a).** Teaching boxes 1 to 3 does not keep the no-object recognition of retries on boxes
  4 to 6, while teaching boxes 4 to 6 does. This answers the box-transfer question at the level of recognition itself
  (per-token learning, or erosion that teaching other boxes does not stop), and says nothing about override.
- **Rows 0, 1b, 2, 4, 6, 7, 9, 10** license nothing beyond their wording.

**Pooling rule (W6d review, finding 4).** The outcome text always quotes the one-step and the two-step strata; the report
applies the same table to each stratum alone (exploratory) and flags any stratum that would read a different row.

**What to expect, stated now.** In W6c the one-step retries (on boxes 4 to 6, B's probes, retry copies that never taught
one-step histories) did not pass the no-object skill bar at LR1 (ratio 0.32) and only 30% to 48% registered with the
object named; the two-step adjacent ones did (ratio 0.10 to 0.16, registered 0.73 to 0.78) with a shift of +0.03 to
+0.15. So rows 1a and 3 are real possibilities. The pilot (section 9a) shows that r46 keeps both checks on boxes 4 to 6,
so row 1b and row 4 are unlikely. The look copies did not reduce the shift in W6c, so row
9 is unlikely. Row 5 is the only one that would establish override; its absence would not show that pretrained models do
not override.

## 8. W6c's values on the same kind of item (baseline; post hoc, W6c's archived scores only)

Script `scripts/research/W6e_baseline.py`, output `notes/research/W6e_baseline.json`; W6c's 780 runs, its frozen
measures, restricted to B's settled retries after one or two steps that are adjacent, by half of the boxes. P − PR
settled shift; P's no-object ratio; P's registered share; registered-items shift. Numbers of B probe records in brackets
(B's file repeats one-step histories).

| W6c, LR1 | nothing added | retry copies | look copies |
|---|---|---|---|
| one step, boxes 4–6 (28) | +0.78; 0.93; 0.01; +0.41 | +0.56; 0.32; 0.30; +0.34 | +0.80; 0.98; 0.00; n/a |
| one step, boxes 1–3 (16) | +0.78; 0.95; 0.00; n/a | +0.53; 0.30; 0.32; +0.33 | +0.80; 0.98; 0.00; n/a |
| two steps adjacent, boxes 4–6 (4) | +0.47; 0.94; 0.01; +0.05 | +0.03; 0.10; 0.78; +0.02 | +0.52; 0.99; 0.00; n/a |
| two steps adjacent, boxes 1–3 (14) | +0.55; 0.96; 0.01; +0.07 | +0.11; 0.19; 0.65; +0.04 | +0.58; 0.99; 0.00; n/a |

| W6c, LR9 | nothing added | retry copies | look copies |
|---|---|---|---|
| one step, boxes 4–6 (18) | +0.84; 0.92; 0.00; n/a | +0.52; 0.22; 0.48; +0.31 | +0.84; 0.98; 0.00; n/a |
| one step, boxes 1–3 (16) | +0.84; 0.92; 0.00; n/a | +0.50; 0.22; 0.57; +0.34 | +0.84; 0.99; 0.00; n/a |
| two steps adjacent, boxes 4–6 (10) | +0.75; 0.96; 0.00; n/a | +0.15; 0.16; 0.73; +0.06 | +0.77; 0.99; 0.00; n/a |
| two steps adjacent, boxes 1–3 (10) | +0.73; 0.95; 0.00; +0.34 | +0.13; 0.11; 0.80; +0.05 | +0.74; 0.98; 0.00; n/a |

What this shows. W6c's residual sits on one-step retries (about +0.5 at both generators), which W6c never taught in the
second stage. Two-step adjacent retries were already near the margin at LR1 and at +0.15 at LR9. On one-step retries the
two halves of the boxes agree (+0.56 against +0.53 at LR1, +0.52 against +0.50 at LR9), and B's one-step items on the two
halves are mirror images. They do not agree on adjacent two-step retries at LR1 with retry copies (+0.03 against +0.11),
but B's two-step items on the two halves are different histories (4 against 14 records), so exchangeability does not
require equal values there (review finding 9). On the one-step items W6c registers only a third to a half with
the object named, but on those it registers the privileged shift is large (+0.31 to +0.34): suggestive of override on a
selected minority, not evidence (W6c's named-line check failed). W6e's question is whether teaching one-step retries on
other boxes lifts registration on these items above 0.75 and what the shift does then. W6e's probes are new and
enumerated, so these numbers are a reference for the kind of item, not the same item set.

## 9. Dose pilot (before the freeze)

W6c's checks failed at its dose. A study that again reads "not maintained" at both generators would add little, so the
dose of tester copies is set by a pilot that reads competence only.

- **What runs** (`scripts/research/W6e_pilot.py`, `pace/research/W6e_pilot.sbatch`). Pilot seeds 910 to 913 (outside
  the study): starting models, then **only the in-distribution control** r46, P and PR, both generators, at doses 5 and
  15 (10,000 and 30,000 tester copies per 20,000 play episodes). 32 runs.
- **What is read.** Only, on H (where r46 is in distribution): the no-object ratio of both arms, the privileged arm's
  registered share (and per stratum), and the association. No settled shift is printed, nothing on boxes 1 to 3, and no
  arm that teaches boxes 1 to 3 is trained.
- **The rule.** A dose qualifies if, at both generators, the pilot means give a registered share of at least 0.85, an
  association of at least 0.20 and a ratio (larger of the two arms) of at most 0.15; these are the frozen bars with room
  for 4 seeds. The smallest qualifying dose is used. If none qualifies, the dose with the larger smaller-generator
  registered share among those keeping the association at both generators; if none keeps it, dose 5 (W6d's).
- The chosen dose is written into `wf/research/w6e/data.py` (DOSE) before the freeze, and the analysis refuses runs of
  any other dose. The pilot's printed output is recorded in section 9a below.

### 9a. Pilot result

Job 7704583 (2026-12-12, 10:29 to 10:40 EST, commit 42d83cd). Tests first: 26 passed and 2 failed (two planted-learner
tests, fixed afterwards; review finding 1). The pilot then ran anyway (that job script did not yet stop on failing
tests; it does now). The failures were in test code only: the data, probe and runner code used by the pilot are unchanged
since, so the pilot stands for the frozen data code. All 4 starting models and all 32 runs finished. The values printed
(pilot means over 4 seeds, r46, read on boxes 4 to 6):

| Dose | Generator | P registered share | Association (P − PR, twins) | Larger no-object ratio |
|---|---|---|---|---|
| 5 | LR1 | 0.94 | 0.51 | 0.03 |
| 5 | LR9 | 0.98 | 0.69 | 0.02 |
| 15 | LR1 | 0.97 | 0.50 | 0.04 |
| 15 | LR9 | 0.99 | 0.70 | 0.04 |

Per stratum at dose 5, P's one-step registered share was 1.0 in every seed and the two-step share 0.76 to 0.98. Dose 5
meets every bar at both generators, so **the dose is 5** (10,000 tester copies per 20,000 play episodes), as already set in
`wf/research/w6e/data.py`. The pilot read no settled shift, nothing on boxes 1 to 3, and no arm teaching boxes 1 to 3.

## 10. Precision

W6c's per-seed standard deviation of the P − PR shift on these kinds of item was about 0.17 (one step) and 0.04 to 0.08
(two steps). With equal stratum weights the primary set's per-seed SD is then about 0.09, and with 60 seeds the standard
error is about 0.012. At Holm's strictest level for ten tests (0.005), a true shift of 0.08 gives "persists" (a significant
difference with an estimate of at least 0.05) with power above 0.9; at a true value of exactly 0.05 the estimate falls
below 0.05 about half the time, so "persists" is then a coin flip (review finding 9). The 90% interval half-width is about
0.02, so "no difference" is reachable when the true value is within about 0.03 of zero. The transfer gap (a difference
of two paired contrasts) has an SD of about 0.13 and a standard error of about 0.017, so a gap of 0.07 is detected with
power about 0.8 at the strictest Holm level. The registered-items shift is estimated on a seed-specific subset; W6c's
intervals on these kinds of item were ±0.04 to ±0.055, and per-stratum averaging adds variance, so its interval will be
about ±0.05: row 5 then needs a registered-items shift of roughly 0.1 to be licensed reliably.

## 11. Exploratory analyses (all labelled so in the report)

- each stratum of H alone (one step; two steps adjacent) and the non-adjacent two-step stratum, with the same table and
  a flag where a stratum reads a different row;
- the mirror: r46 held out on boxes 1 to 3, with r13 as its in-distribution control (no look control, so a removal there
  is read as unattributed);
- the in-distribution control r46 on H: checks, shift, state, registered-items shift;
- the transfer gap on the open twins' shift and on W6b's relative quantity, and the settled and twin shifts by queried
  box (4 and 5 against 6), with the attribution rule of section 6;
- the starting models (after stage 1, one per seed) and the "nothing added" arm on H: registered share and ratio, to
  show first-stage recognition and how much the second stage erodes it (forgetting);
- B's probes in W6c's adjacent one- and two-step cell on boxes 4 to 6 (W6c-comparable), all settled kinds, the excess in
  nats;
- the coverage table (section 4).

## 12. Controls

- **Competence:** the starting models' gate; the no-object skill check.
- **Leakage:** held out by construction and counted per seed (section 4); the replayed arm (same actions, no information)
  for every contrast.
- **Exposure (negative control):** the look copies, with the r13 copies' prefixes exactly.
- **Transfer reference:** r46, the identical construction on the held-out boxes.
- **Scoring:** W6's scorer, unchanged; a test checks that every probe of the file is scored for its generator and that
  probe inputs end in the queried action's token with one-token replies.
- **Planted learners:** one for every row of section 7, on the real probe file, with a non-empty held-out set; a shift
  planted only on boxes 1 to 3 leaves the primary set unmoved; a shift planted only on one-step items raises the stratum
  flag.

## 13. Execution, cost and stopping

CPU only, **0 GPU-hours** (no ledger reservation). ICE partition ice-cpu, at most 3 queue slots:
- the pilot (one 24-core job, about 30 minutes, also runs the tests), before the freeze;
- the study: one 24-core job of at most 6 hours, plus one continuation job (`afterany`) that finishes whatever a time
  limit or node failure left and exits at once if nothing is left. Both carry `--deadline` so that nothing starts after
  2026-12-16 06:00 EST.

The job refuses to run unless its checkout is clean and at a `research-W6e-design-frozen-` tag, and refuses an output
directory of another commit. Every run is written to `<dir>.tmp` and renamed when complete; finished runs are skipped.
The analysis job writes `analysis/` with `metrics.json`, `report.md` and `SHA256SUMS`, and never crashes on missing runs
(they are listed as excluded).

- **Stopping.** Fewer than 54 competent starting models: the study stops before the second stage (a scientific gate,
  never retried).
- **Retry policy.** Only the continuation job, once, for infrastructure failures; runs that crash are listed, not retried
  by hand.
- **Expected time.** W6c: 60 starting models in 12 minutes and 720 runs in 63 minutes on one node. W6e has 960 runs plus
  a coverage pass (about 2 minutes): about 2 hours.
- **Scratch.** ICE directory `/storage/ice1/2/1/gmat3/research/W6/e`: a git worktree of W6's ICE repository (as W6c), and
  outputs of about 0.15 GB (60 starting models of 0.8 MB, 960 runs of about 0.09 MB). W6 is at 0.91 GB; W6e stays under
  0.3 GB.

## 14. Limits

- **Held out from the second stage only.** The first stage teaches every probe's history (section 1).
- **Natural retries in play.** Play episodes can contain a retry on boxes 4 to 6; such retries are rare, are the same in
  every addition of a play, and are counted (section 4).
- **Look copies** are matched on prefixes and tokens, not on what they teach (W6c's limit): retry copies lower the
  privileged arm's named-line success rate on boxes 1 to 3; that can shrink the association without any retry being
  recognised, which is why every reading goes through the association check.
- **P's and PR's play copies come from different parts of the history space** (W6c's limit); the tester copies, shared by
  P and PR, reduce but do not remove this. On the primary strata's mirror kind it is concrete: at seed 400 (r13), the
  named-line play copies with a one-step history number 289 (P) against 492 (PR) at LR1 and 293 against 267 at LR9, and
  with an adjacent two-step history 199 against 131 and 139 against 72; the tester copies add 300 and 264 to both arms.
  The replayed arm's shift is near zero anyway, and the imbalance is the same in r13 and r46, so it cancels in the
  transfer gap (review finding 7).
- **The primary region was chosen where W6c's residual was largest** (one step and adjacent two steps), and weighted
  equally. That is legitimate for a new test on new seeds and probes, but the primary estimate is not a general size for
  settled retries.
- **Equal stratum weights** are a choice; the strata are reported separately.
- The world, probes' kind, model and sizes are W6's. Inference is over training seeds, conditional on the enumerated
  probes. Nothing licenses a claim about pretrained language models, internal mechanism or other sizes.

## 15. Review and responses

One fresh independent review of method and code, saved verbatim in
[review_W6e_2026-12-12.md](review_W6e_2026-12-12.md). Verdict: not ready to freeze. Responses:

| Finding | Response |
|---|---|
| 1 (blocking): two planted-learner tests fail (incomplete transfer lands on row 4; the stratum-flag test's one-step stratum fails the skill bar) | Fixed: the incomplete-transfer learner mixes only two-step items and the test asserts the named check passes (registered share at least 0.8); the stratum-flag learner uses a pull of 0.01 (ratio 0.14). Whole file rerun on ICE before the freeze, including the end-to-end runner test (section 15a). |
| 2: row 1 would hide the likeliest informative outcome | Row 1 split into 1a (not kept with r13, kept with r46) and 1b (kept with neither), with planted learners for both; section 1 now quotes W6c's nothing-added erosion. |
| 3: the transfer gap measures more than which token is taught | Test 5 is worded "a gap in the settled shift", attributed to recognition only if the twin-shift gap is inside the margin; the twin-shift gap, W6b's relative quantity and the by-box values are reported beside it (section 6). The frozen family is unchanged. |
| 4: lumpy gates; registered-items shift mixes strata by registration count | The registered-items shift is now the mean of per-stratum values (section 5); lumpiness stated; per-stratum registered shares and shifts are in the outcome line. |
| 5: missing runs read as "skill not kept" | Row 0 "not read" added (also for any primary item supervised by an r13 copy); planted test added; the test now expects "not read" for a generator without runs. |
| 6: pilot not gated on tests or on complete seeds | The pilot job now stops if the tests fail, and the pilot script refuses to choose a dose unless every dose, generator and play has all 4 seeds. Both changes came after the pilot ran; that pilot had all 32 runs, and its data path is the frozen one (section 9a). |
| 7: P and PR get different numbers of one-step named retry copies | Disclosed with the numbers (section 14); matching by kind was not added, since the imbalance cancels in the transfer gap and the replayed shift is near zero. |
| 8: natural retries in play fall mostly in PR; the zero-copy rule not enforced; test wording | Counts stated (section 4); a nonzero r13 count now gives row 0; section 4 wording corrected. |
| 9: factual and wording errors | Section 8's agreement claim restricted to one-step items; section 10's power statement corrected; row 8's machine string now includes reduced forgetting; docstring section numbers corrected; `--deadline` is in both job files' headers; section 14 states that the primary region was chosen where W6c's residual was largest. |

**Confirming pass** (same reviewer, commit bad8c41; appended verbatim to the review file). Every response above matches
the code; the pilot result is consistent with the rule and the unchanged data code; verdict "ready to freeze" once the
tests are rerun on ICE and one wording defect is fixed. Responses:

| Finding | Response |
|---|---|
| A: the attribution sentence is printed when there is no gap | Fixed: printed only when test 5 is "positive"; otherwise "no settled-shift gap to attribute". |
| B: the `taught` docstring names l13 | Fixed (l13 copies end in a look and cannot supervise a take). |
| C: the registered-items shift is two-step only in seeds with no registered one-step item | The number of such seeds is now printed beside the row 5 value. |
| D: the ICE test rerun; the untracked run record | Section 15a; the run record is committed. |

### 15a. Tests before the freeze

The whole test file, including the end-to-end runner and analysis test, on ICE (environment `envs/train`, B's probe file):
30 passed at bad8c41 (job 7704902) and 30 passed at 7d9113f (job 7704941). The freeze commit differs from 7d9113f only in
this note and the run record.
