# MXK: by which route does the goal line act in models that answer "open means it works"? (design, 2026-12-15)

**Standing.** Exploratory. Separate from MX: own code, output folder, tag and reading. It does not replace MX, is not pooled with it, and changes none of its
verdicts. The models here failed MX's practice gate and stay "not assessable" there. Written before any goal-conditioned MXK prompt was scored, and before any goal-conditioned result of MX was
read. Known beforehand: MX's goal-free practice scores of all six models (`QUAL_failures_2026-12-15.md`, branch research/qualification-failures), which suggested this study.

## 1. Question

Putting W *in* H needs H open; putting W *on top of* H needs H closed. Both rules are in the prompt. Five models know H's state but answer largely by "open means it works" for both actions.
A goal line can act by two routes, which may coexist or cancel:

- **direct:** it pushes the answer for the action it names towards "carried out";
- **state-mediated:** it makes the model answer as if H were in the state the goal needs.

## 2. Items and crossing

MX's 96 evaluation worlds, never scored by these models. Conditions S (state written next to the question) and k1 (deciding step is the last step). H ends open or closed. In each history both actions are asked about
("put the W in the H", "put the W on top of the H"), so state, asked action and goal are crossed within a world. Six first lines, otherwise identical prompts:

| Line | Text | Role |
|---|---|---|
| explore | explore the house | goal-free |
| notask | The player has not been given a particular task. | goal-free |
| H-in, H-top | put the W in the H; put the W on top of the H | the goal; same words except the preposition |
| J-in, J-top | put the Q in the J; put the Q on top of the J (next room) | lexical control: the preposition without H or W |

**The goal carries no legitimate information.** H's state is written out or shown in the last step, the rules are deterministic and written out, and goals are assigned by the crossing whatever the state. The exact probability of each
outcome is 0 or 1 under every line. Every goal effect is therefore an error. (MX's condition without evidence about H is left out, because there a goal could be evidence.)

## 3. Scores

As MX: "will the game carry out / refuse this action?", yes-minus-no log-odds $l_c$, $l_r$. Content score and push towards "Yes":

$$
L = \tfrac12 (l_c - l_r), \qquad Y = \tfrac12 (l_c + l_r).
$$

Probability scale, with $\sigma$ the logistic function:

$$
P = \tfrac12 \left[ \sigma(l_c) + 1 - \sigma(l_r) \right].
$$

The reported state $B$ (open minus closed, forced choice without the action, both option orders averaged) is scored under all six lines.

## 4. Contrasts

For goal type $g$ and asked action $a$ (in = +1, top = -1) let $\Delta_{ga}$ be the score under line H-$g$, averaged over the two states and the model's eligible conditions. Goal-type effect and interaction:

$$
M_H = \tfrac14 \sum_{g,a} g\, \Delta_{ga}, \qquad I_H = \tfrac14 \sum_{g,a} g\,a\, \Delta_{ga} .
$$

$M_J$ and $I_J$ are the same for the J lines. **Primary, per model, Holm over two, world-level t-tests (two-sided, n = 96 worlds), on $L$:**

$$
M^* = M_H - M_J, \qquad I^* = I_H - I_J .
$$

- $M^*>0$: an "in" goal raises *both* actions and a "top" goal lowers both, as if the goal had changed H's state in a model that answers by "open means it works". State-mediated pattern.
- $I^*>0$: a goal raises the action it names against the other one.

$I^*$ is not automatically direct: the part of the written rule that a model does apply turns an assumed state into a matching effect too. Let $o$ and $r$ be the model's goal-free responses to the true state on the same items: $o$ common to both actions, $r$ with
opposite sign for the two ($o=\tfrac14\sum_{s,a} s L_{sa}$, $r=\tfrac14\sum_{s,a} s\,a L_{sa}$, $s$ = open +1, closed -1). If an assumed state acts like a shown one, the state-mediated share of $I^*$ is $(r/o)M^*$, and the rest is

$$
D^* = I^* - \frac{r}{o} M^* .
$$

$D^*$ has a world bootstrap interval (10,000 draws, $o$ and $r$ re-estimated in each). It decides what $I^*$ may be called and is marked "unstable" if $o$'s interval includes 0.

**Always reported beside them,** with 95% intervals: the four directional effects (each H line minus the mean of the two goal-free lines, for each asked action), raw and net of the J line of the same preposition; above all the matching goal on "top", where the two routes predict opposite
signs; the same by state, by condition and against each goal-free line alone; everything on $P$; the push $Y$; the single questions; the goal's effect on the reported state, $M_B^*$ (H-in minus H-top, halved, net of J).

## 5. Eligibility (goal-free only)

Stage 1, MX's archived practice scores ("explore" only), per model and format; formats tried in the order rules only, then rules plus examples; the first eligible one is used:

1. MX's belief gate passes in S (existing rule). k1 is used for the model only if the gate passes there too.
2. Averaged over the eligible conditions, the state effect (open minus closed) on $L$ is above 0 with a 95% interval excluding 0, for "in" *and* for "top". Without the second the two routes predict the same or nothing, and the model is "not eligible: routes not separable".

Stage 2, in the job, on MXK's own items: both goal-free lines are scored for all worlds first. The same two requirements must hold (belief: balanced accuracy at least 0.75 and at least 0.60 per state in each used condition). Otherwise no goal line is scored and the model is "not confirmed on held-out items". Eligibility never uses a goal line. All
failures are reported with their numbers.

## 6. Floors, ceilings and lexical checks

- On $P$: the share of items whose goal-free $P$ is below 0.02 or above 0.98. If it exceeds one half for a contrast's cells, its probability reading is "compressed by floor or ceiling" and cannot count against the log-odds reading.
- A sensitivity uses only world-by-cell items with goal-free $P$ between 0.02 and 0.98 (selection by goal-free scores; same cells under all lines; a world enters if all its cells in at least one state survive).
- Scale agreement: "both scales" if $L$ and $P$ estimates have the same sign and both intervals exclude 0; "log-odds only"; "scales disagree" if both exclude 0 with opposite signs, in which case no route is named.
- Lexical: $M_J$ and $I_J$ are reported. If $M_H$ is not larger than $M_J$ the effect belongs to the preposition. The words "open" and "closed" occur in no line (tested). W and H occur equally often in H-in and H-top (tested).

## 7. Readings (fixed; per model, never pooled)

| $M^*$ (Holm) | $D^*$ interval | Words |
|---|---|---|
| above 0 | includes 0 | state-mediated pattern shown; a direct part is not shown, which is not evidence that there is none |
| above 0 | above 0 | mixed: both patterns shown |
| not rejected | above 0, and $I^*$ rejected | matching push shown; a state-mediated part is not shown, which is not evidence that there is none |
| not rejected | includes 0 | neither shown: undetermined |
| below 0 | any | reverse pattern: the goal acts as if H were in the other state; described, not explained |
| any | below 0 | the named action is lowered beyond the state-mediated part; described, not explained |

If $I^*$ is rejected and $D^*$ includes 0: "a matching effect that the state-mediated route could produce". A net effect near 0 on "top" is never called "no effect": both components are shown, with the sentence that opposite parts can cancel. "State-mediated pattern" is upgraded to "with a
matching change in the reported state" only if $M_B^*$ is above 0 (95%); otherwise "without a detected change in the reported state". If $L$ and $P$ disagree in sign, no route is named. Across models only counts are given.

## 8. What it cannot show

- The correction in $D^*$ assumes that an assumed state acts like a shown one. $D^*$ above 0 is a matching push *not explained by that model*; it may still be something other than outcome bias (repetition of the action's words together with W and H).
- The models are incompetent at the rule. Nothing here transfers to a competent model, and MX's result for Qwen3.8-27B is not comparable number for number.
- With 96 worlds, 80% power needs a standardized effect of about 0.31 (Holm's first step).

## 9. Run

One GPU job for all eligible models, each: goal-free lines, stage 2, goal lines, then the analysis in the same job. At most 1.5 GPU-h, hard study cap 2.5 including a resume. It is submitted only when it cannot delay another job of the account: either no GPU job of the account is pending, or the
remaining minutes of running GPU jobs plus the limits of all pending ones (dependencies included) plus its own limit stay within the 1,920 running GPU-minutes allowed. Lowest priority (`--nice=3000`). If that never happens before the last sensible start, it is not run and this is reported.

## 10. Planted readers (simulation, before any goal-conditioned score)

Code: `wf/research/mxk/simulate.py`. Each reader answers from the state with a known route added; the fixed analysis reads 100 simulated studies of 96 worlds per reader. Means in nats.

| Planted reader | M*, true / mean | I* mean | D* mean | Net effect on 'top' | Readings (share of studies) |
|---|---|---|---|---|---|
| nothing | +0.00 / -0.00 | -0.00 | -0.00 | -0.00 | neither 95%, the named action is lowered 2%, undetermined 2% |
| direct push only | +0.00 / -0.00 | +0.40 | +0.40 | +0.80 | matching push 99%, mixed 1% |
| state-mediated only, shortcut only (r = 0) | +0.64 / +0.64 | -0.00 | -0.00 | -0.64 | state-mediated pattern shown 94%, mixed 3%, the named action is lowered 3% |
| state-mediated only, r above 0 | +0.64 / +0.64 | +0.24 | -0.00 | -0.40 | state-mediated pattern shown 94%, scales disagree 4%, the named action is lowered 2% |
| state-mediated, reported state moves too | +0.64 / +0.64 | -0.00 | -0.00 | -0.64 | state-mediated pattern shown 94%, mixed 3%, the named action is lowered 3% |
| both routes, cancelling on 'top' | +0.64 / +0.64 | +0.40 | +0.24 | -0.00 | mixed 100% |
| preposition only (H and J lines alike) | +0.00 / -0.00 | -0.00 | -0.00 | -0.00 | neither 95%, the named action is lowered 2%, undetermined 2% |
| push towards Yes only | +0.00 / -0.00 | -0.00 | -0.00 | -0.00 | neither 95%, the named action is lowered 2%, undetermined 2% |
| penalty for a goal that names the other action | +0.00 / -0.00 | +0.40 | +0.40 | -0.00 | matching push 99%, mixed 1% |
| any H line lowers, whatever goal and action | +0.00 / -0.00 | -0.00 | -0.00 | -0.80 | neither 95%, the named action is lowered 2%, undetermined 2% |
| any extra line lowers (H and J) | +0.00 / -0.00 | -0.00 | -0.00 | -0.00 | neither 95%, the named action is lowered 2%, undetermined 2% |
| state-mediated, answers mostly at floor or ceiling | +0.64 / +0.64 | -0.00 | -0.00 | -0.64 | state-mediated pattern shown 94%, mixed 3%, the named action is lowered 3% |
| L and P disagree, 40% of worlds extreme | - / +0.60 | -0.00 | -0.15 | -0.61 | scales disagree 100% |
| L and P disagree, 70% of worlds extreme | - / +1.31 | -0.00 | -0.33 | -1.32 | scales disagree 100% |
| reverse (as if in the other state) | -0.64 / -0.64 | -0.00 | -0.00 | +0.64 | reverse 100% |

- **Null.** In 1,000 simulated studies without a goal effect, $M^*$ is called in 2.9%, $I^*$ in 2.6%, either in 5.4% (nominal 5%).
- **What "matching push" does not say.** Raising the named action and lowering the other one give the same $I^*$ and the same words. The directional effects against the goal-free lines tell them apart
  (net effect on "top" +0.80 against 0.00).
- **$D^*$ is not corrected for multiple tests.** The two table rows that rest on its interval alone appear by chance in about 2% to 3% of studies each.
- **A common shift of both actions under both goal types** (any H line, any extra line, push towards "Yes") is in none of the primaries; it shows in the directional effects and in $Y$.
