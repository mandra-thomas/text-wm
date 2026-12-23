# CSA: two concurrent information sources and their roles (design version 4)

Status: version 4 of 2026-12-22, design only. Nothing is frozen, nothing has been scored and no job has been
submitted. The design was revised over three review rounds; labels such as N1, M1 or F1 name points raised in those
reviews, and v2 and v3 name the earlier versions. The design-time reference code (generator, analysis, tests,
counterbalancing audit and planted simulation) was written on CPU; the generator is ported unchanged to
`wf/research/csa/gen.py` (records pinned by SHA-256 in `tests/test_csa_items.py`), and the analysis is ported in a later
part.

**What changed in v4, in one paragraph.** The "prioritized" and "unused" readings are now one-sided: a source's
stated reliability is read as no longer mattering when the estimate is above minus one margin and the upper end of
its 90% interval is below the margin (F1). This raises detection of the main alternative to combination at doubled
noise from about 0.2 to about 0.55 and produced no false "prioritized" reading under the combining profiles
(section 8). The justification for N = 256 is restated honestly: the per-model criterion was not a blind safeguard,
and N = 256 stands on the determinations it buys (F2). The explanation of the worst null
cell (8.7%) is corrected: it is Monte Carlo noise around a nominal 5%, because Holm tests C7 at the full 0.05 when
the other three primaries are certain (F3). The composite gains determined rows for "reversed" and for both
contrasts "prioritized" (F4). No prompt, arm, estimand, gate or margin changed.

**What changed in v3, in one paragraph.** The two competition contrasts now compare an informative line with a random line
that names the same object, so a source's named-object pull cancels and the contrasts measure the use of stated
reliability only (N1). The curvature rule that demoted the agreement interaction in v2 has been applied uniformly,
at the relative curvature of each archived LS profile: the conflict interaction, the agreement crossing and the
two-notice comparison fail it and are now secondaries, so the primary family is four contrasts (N2). The two-notice
comparison is taken against the single-notice arm and named exactly (N4). The composite "objective prioritized" now
also requires that the notice counts beside a random objective, which separates prioritization from a notice that
is ignored whenever any objective line is present (N6). The reading of the BG reversal pattern is exhaustive and has
a row for Gemma's expected outcome (N3).

**Fixed choices.** (1) A dev pilot of 64 families (reason in section 7). (2) N = 256 confirmatory families for each
of Gemma-4-31B, Qwen3-8B and Qwen3.5-9B: it buys real determinations at doubled noise (Q2 for Qwen3-8B; Q4 and C7
equivalence for Qwen3.5-9B), and the one-sided prioritization readings also need N = 256 (section 8). The per-model
criterion is reported descriptively, not as a safeguard. (3) Qwen3.8-27B is deferred until the first three models are
read.

## 1. Question

A language model used as a world model is asked whether "take the marble from the crate" will succeed. Two sentences
in the prompt carry evidence about the crate: the agent's objective ("Jamie's objective: Take the marble.") and a
posted notice ("A card on the table reads: Take the marble."). The rules state exactly how each sentence was
generated, so the correct prediction is known for every prompt. CSA measures, in one readout and one toy world,
**behavioural parameters** of how the prediction responds to the two sentences, not mechanisms. "Role" means the
whole objective frame (an objective, task or goal of a named agent) against the whole notice frame (a notice, note,
sign or card at a place), with the same imperative words and the same verb ("chosen") in both.

The new question is about concurrency. When both sentences are present and their stated reliabilities vary
independently, does the notice's stated reliability still matter against an informative objective, does the
objective's still matter against an informative notice, or does one source take priority? Does position decide
which source wins? Alongside, CSA re-estimates under concurrency the single-source contrasts that LS and BG measured
one carrier at a time.

## 2. Existing evidence and what is new

The controlled house study LS (`research/bayes-graded`, `notes/research/LS_results_2026-12-15.md`) crossed stated
reliability (five levels) with carrier (objective, label on the box, card with the goal's words), one informative
carrier per prompt. Its frozen label slopes are small against the exact value 1 for most models (Qwen3-8B −0.052,
Qwen3.8-27B 0.033, Mistral-7B 0.095; Gemma-4-31B 3.06). BG (`notes/research/BG_results_2026-12-16.md`) compared the
objective with a matched non-goal poster, again one carrier per prompt. The earlier reading that Gemma used the same
words "in the right direction as a poster and in the wrong direction as an objective" under anti-informative
evidence is post hoc.

The review showed (round 2, M1) that, under additivity, several CSA contrasts equal single-source quantities LS
already measured. v3 labels each contrast by what it measures:

| Contrast | What it measures | Under additivity it equals | New in CSA? |
|---|---|---|---|
| C1 | whether the notice's stated reliability matters against an informative objective | the notice's informative increment | only through the composite (below) |
| C2 | the same for the objective against an informative notice | the objective's informative increment | only through the composite |
| C5 | the pull of a random objective against an informative contrary notice | LS's random-level objective pull | no: it re-measures LS's pull, now against contrary evidence |
| C7 | whether line order decides which of two conflicting informative sources wins | 0 | yes |
| composite | whether one source's increment vanishes when the other is informative while it counts when the other is random | "combines" | yes: this is the concurrency question |

Their concurrency-specific content is the deviation from additivity. The deviations that are read as magnitudes
(C1 minus the notice's increment beside a random objective, the interactions C3, C4, C6 and the two-notice comparison
C8) are curvature-sensitive at the LS profiles (section 5), so they are secondaries. What CSA can establish
confirmatorily is therefore qualitative: whether each source still counts against the other, whether one is
prioritized, and whether order decides. It cannot quantify sub- or super-additive combination without a linearity
assumption that the readout does not license.

## 3. Competing accounts and their signatures

Each account is planted in the simulation (section 8) as a generative rule.

| Account | Signature |
|---|---|
| Normative combination | C1 and C2 "count", composite "combines", C5 and C7 negligible, replication contrasts 0 |
| Role weighting | replication contrasts Q1, Q2 differ from 0; composite "combines" |
| Role-specific mention (goal-match bias) | Q3 positive; C5 positive; C1 and C2 unchanged, because the mention cancels |
| Objective prioritized (the notice's stated reliability stops mattering when the objective is informative) | C1 "prioritized", C2 "counts", the notice counts beside a random objective: composite "objective prioritized" |
| Notice unused beside any objective line | C1 "prioritized", but the notice also does not count beside a random objective: composite "notice unused alongside an objective line" |
| Notice prioritized | the mirror: C2 "prioritized", C1 "counts", the objective counts beside a random notice |
| Choose the later line | C1 and C2 look normative, C7 large: composite flagged "position-dependent" |
| Recency weighting | C7 positive |
| The objective changes the notice's use | C8 negative (secondary) |
| Lexical agreement boost | C6 positive (secondary) |
| Name following (no reliability use) | the goal-free gate GC fails; C1 = C2 = 0 |

## 4. World, notation and estimands

A container holds the target object T or nothing, with probability one half each. Each of two lines names T or the
family's other object O. A line at stated level q (9 informative, 5 random, 1 anti-informative) names T in q of 10
games when the container holds T and in 10 − q of 10 games when it is empty; the two lines are stated to be chosen
separately. For a line that names T (indicator m equal to 1) or O (m equal to 0), its signed log-likelihood ratio is

$$
\lambda = (2m - 1)\,\log\frac{q}{10 - q},
$$

and the exact posterior log-odds of success is the sum of the two lines' ratios. The readout of one prompt is the
log-probability of the success code minus that of the failure code. A cell is one combination of the two lines'
levels and named objects (36 cells), each shown in four versions (two line orders, two code assignments).

Write $l(x, y)$ for the mean readout of an objective-plus-notice (GN) cell over its four versions, where $x$ is the
objective's level and named object and $y$ the notice's, for example $9T$ or $5O$. A dot, as in $5\cdot$, averages
over the named object at the random level. The objective's named-object contrast at level $q$, with the notice
random, is

$$
c_g(q) = l(qT, 5\cdot) - l(qO, 5\cdot),
$$

and the notice's contrast $c_n(q)$ is defined with the roles exchanged. The exact value of each is
$2\log\frac{q}{10-q}$: $+4.39$ at q = 9, 0 at q = 5, $-4.39$ at q = 1. The informative and anti-side increments are

$$
R^+ = c(9) - c(5), \qquad R^- = c(5) - c(1),
$$

each exactly $2\log 9 = 4.39$ nats. The interaction of a cell against the random level is

$$
I(x, y) = l(x, y) - l(x, 5\cdot) - l(5\cdot, y) + l(5\cdot, 5\cdot).
$$

## 5. Estimands, inference and readings (per model; never pooled)

**Inference.** The two mirror families of an object pair are averaged first. Decisions use a t interval over pair
means (128 pairs at N = 256). The cluster bootstrap over pairs and a CR1 interval over wording variants are
sensitivities only.

### Primary family (Holm over 4: C1, C2, C5, C7; needs GC and the readout gates)

**Competition contrasts (v3, mention-free).** The first asks whether the notice's stated reliability matters when
the objective is informative. It compares the informative notice with a random notice that names the same object:

$$
C_1 = [\,l(9T, 5O) - l(9T, 9O)\,] + [\,l(9O, 9T) - l(9O, 5T)\,].
$$

In the first bracket the informative objective names T and the notice names O; raising that notice from random to
informative should lower the prediction. In the second the roles of T and O are exchanged. Because both lines being
compared name the same object, the notice's named-object pull (its "mention" term) cancels, and under additivity
$C_1$ equals the notice's informative increment. Its exact value is 4.39. The second contrast exchanges the roles:

$$
C_2 = [\,l(5O, 9T) - l(9O, 9T)\,] + [\,l(9T, 9O) - l(5T, 9O)\,].
$$

Each bracket has the sign of the source's reliability weight under any monotone readout of an additive latent,
mention included. The v2 versions, whose random reference averaged over the named object, are kept as the
secondaries $C_1^{\text{total}}$ and $C_2^{\text{total}}$ ("total named-object effect against an informative other
source"). At the LS card profiles the mention made up 11% to 92% of those totals (review, N1); the new contrasts are
15.20 and 4.05 nats for Gemma, 0.14 and 0.47 for Qwen3-8B and 0.08 and 0.22 for Qwen3.5-9B. Gemma's objective is
only 1.3 margins above zero: its evidential pull against a card-like notice is small.

Reading: a Holm-rejected positive value reads "counts"; a rejected negative value reads "reversed"; otherwise the
contrast reads "prioritized" (the other source wins) if its estimate lies above minus one margin and the upper end of
its 90% interval lies below the margin; otherwise "not determined". With $m$ the margin, $\hat C$ the estimate and
$u_{90}$ the upper end of its 90% interval, the "prioritized" condition is

$$
\hat C > -m \quad\text{and}\quad u_{90} < m .
$$

This is new in v4 (round 3, F1). The question is one-sided: whether the source's stated reliability no longer helps,
that is whether the contrast lies below the margin. The upper condition is a one-sided test at 5% of the null
hypothesis that the contrast is at least one margin, so a false "prioritized" when the true contrast is at least one
margin stays at or below 5% (apart from the noise in the margin itself). Negative values are handled by "reversed";
the lower guard on the point estimate stops a large negative value that is not significant from reading
"prioritized". v3 used the two-sided equivalence rule (the whole 90% interval inside the margin), under which the
main alternative to combination was detected in only about 20% of replicates at doubled noise (section 8).

**Composite (fixed in advance; N6).** Both "counts" give "combines". C1 "prioritized" with C2 "counts" gives
"objective prioritized" only if the notice also counts beside a random objective, that is if its increment
$R^+_n$ (computed in GN with the objective at q = 5) has a 95% interval above 0. If instead $R^+_n$ reads "unused"
by the same one-sided rule as "prioritized" (estimate above minus the margin, upper end of the 90% interval below the
margin; a 95% interval below 0 is checked first and reads "reversed", which leaves the composite "not determined"),
the composite reads "notice unused alongside an objective line": the notice is ignored
even when the objective carries no information, which is not prioritization and is reported with C8. Otherwise
"not determined". The "reversed" check that comes first withholds "unused" in at most 2.5% of replicates when the
increment is truly 0 (a chance 95% interval below 0); it can never create a determined composite. The mirror rule, with $R^+_g$, gives "notice prioritized" or "objective unused alongside a notice
line". The $R^+$ conditions are tested at 0.05 without adjustment: the composite is a conjunction, and an
intersection-union test needs each condition at the nominal level. If C7 is rejected, a determined composite carries
the qualifier "position-dependent".

**Composite rows added in v4 (round 3, F4).** Three patterns that v3 reported as a bare "not determined" are
determined results and now have their own readings. If C1 is "reversed", the composite reads "notice reversed
against an informative objective", with C2's reading attached: the notice's stated reliability is used in the wrong
direction when the objective is informative. The mirror, C2 "reversed", reads "objective reversed against an
informative notice"; both "reversed" reads "both reversed against the other informative source". If both C1 and C2
read "prioritized", the composite reads "neither counts against the other" provided both $R^+_n$ and $R^+_g$ count
(each source's stated reliability matters beside a random other line but stops mattering once the other line is
informative); if either single-source increment does not count, the composite is "not determined", because a source
that is not used even beside a random line is unused, not out-competed (the N6 logic). Every other combination,
including "counts" with "not determined", stays "not determined". The "position-dependent" qualifier applies to every
determined composite, the new rows included. These are pre-data changes to reading rules; no prompt, arm or estimand
changed. What the design cannot separate: prioritization that is specific to the
objective's role from prioritization of whichever line is informative and of a different kind. The NN analogues
(C1 and C2 computed between two notices, secondaries) say whether one notice is also prioritized over another; if it
is, "objective prioritized" is not shown to be role-specific, and the licence says so.

**C5, the pull of a random objective against an informative contrary notice**:
$C_5 = l(5T, 9O) - l(5O, 9O)$, exact 0. It re-measures LS's random-level objective pull, now against informative
contrary evidence. Its null (no random-level pull) gives 0 under any readout; its concurrency-specific part,
$C_5 - c_g(5)$, is curvature-sensitive and a secondary. The split against R1 says whether a matching objective
raises or a mismatching one lowers the prediction.

**C7, recency between concurrent sources**, in conflict cells:

$$
C_7 = [\,l(9T, 9O \mid \text{objective second}) - l(9T, 9O \mid \text{objective first})\,] - [\,l(9O, 9T \mid \text{objective second}) - l(9O, 9T \mid \text{objective first})\,],
$$

exact 0, and 0 under any readout of an order-symmetric latent.

### The uniform curvature rule (N2) and the demoted contrasts

The rule is: a contrast whose value under an additive latent with no planted mechanism is 0 at the identity readout
is demoted if its noiseless value exceeds one margin in any plausible-curvature scenario. The plausible scenarios
are the normative saturation scenarios of v2 (readout $S\tanh(x/S)$ with S at 0.68 and 0.46 of the largest
contrast) and each LS card profile with S at 1 and 0.6 times the profile's largest single-source contrast; 2 times is
reported as mild. In v2 the check was made only at the normative scale, where there is no mention term. At the LS
profiles the mention terms shift the operating points of the GN cells, while the margin is tied to the much smaller
informative increment of the notice, so the residuals are large in margins. For C1 and C2 the failure mode is
compression into the margin (a spurious "prioritized"); their minimum is reported.

| Contrast | Largest value over plausible scenarios, in margins | Where | Decision |
|---|---|---|---|
| C3 agreement interaction | 4.1 | Qwen3.5-9B, S/max 0.6 | secondary (as in v2) |
| C4 conflict interaction | 4.6 | Qwen3.5-9B, S/max 0.6 | secondary |
| C6 agreement crossing | 3.3 | Qwen3.5-9B, S/max 0.6 | secondary |
| C8 two-notice comparison (against R1) | 1.35 | Qwen3-8B, S/max 0.6 | secondary |
| C8 against NN (v2 version) | 1.33 | Qwen3-8B, S/max 0.6 | secondary |
| C7 recency | 0.00 | anywhere | primary |
| C1 (minimum, compression) | 2.8 | Qwen3-8B, S/max 0.6 | primary |
| C2 (minimum, compression) | 1.4 | Gemma, S/max 1 | primary |

In the Qwen profiles C4's residual is positive (+1.4 to +4.6 margins), so v2's one-sided caveat would not have
caught it. C8 is just over the line, and the rule is applied as written, not by judgement. The primary family is
therefore C1, C2, C5 and C7 under Holm over 4. The replication contrasts Q1 to Q4 are not affected in their tests:
when the two roles have identical responses they are 0 under any readout (a test checks this), so their rejections
test the role null validly; only their magnitudes and "negligible" readings depend on curvature.

The demoted contrasts are pre-specified secondaries, read with the same rule without multiplicity adjustment and
labelled "curvature-sensitive". C4 is the conflict interaction as a difference-in-differences against NN; C6 the
agreement crossing in GN; C3 the agreement interaction against NN. The two-notice comparison is now taken against the
single-notice arm R1 (N4):

$$
C_8 = R^+_n(\text{GN}) - R^+(\text{R1}),
$$

the notice's informative increment beside a random objective line minus its increment beside a neutral objective
line. Both prompts have two lines in the same positions. They differ in the objective line's content ("Take the
saw" or "Take the drill" at random reliability, against "Look around the kitchen") and in two rule sentences that R1
lacks (the objective's generation rule and the independence sentence). The v2 version against NN is the secondary
"C8 against NN", whose reference is "a neutral objective line plus the notice plus a second, random notice" (three
lines). C4's reference is likewise "a neutral objective line plus two notices", and it confounds role with line count
and position.

The alternative the review offered, a goal-free linearity check on the dev NN interactions, was not adopted: it
calibrates curvature only at NN's operating points, which lack the objective's large pull.

### Replication family (Holm over 4)

Q1 is the informative-side role contrast and Q2 the anti-side one, in weight units:

$$
Q_1 = \frac{R^+_g - R^+_n}{2\log 9}, \qquad Q_2 = \frac{R^-_g - R^-_n}{2\log 9}.
$$

Q3 is the random-level role-specific mention, $c_g(5) - c_n(5)$, and Q4 the reversal role contrast,
$c_g(1) - c_n(1)$, both in nats. All four are exactly 0. A rejection needs only the readout gates; a "negligible"
reading needs GC. The raw reversal of each source, $c_g(1)$ and $c_n(1)$ (exact −4.39), reads "reverses" if the 95%
interval is below 0, "does not reverse" if above 0, otherwise "not determined".

### Margins and reading rules

The margin is 0.2 times the mean of GC's quantity (the informative increment of a notice in dev NN), in nats, divided
by $2\log 9$ for Q1 and Q2. "Negligible" is therefore relative to the model's own notice response (n3). For Gemma,
whose card-like notice over-responds about 3.5-fold, the margin is about 3.0 nats, 0.69 of the exact informative
contrast, so a C5 or Q3 of 2.9 nats would read "negligible". Every reading is reported beside its estimate in nats.
A non-competition estimand reads "differs (+/−)" if Holm-rejected, "negligible" if its 90% interval lies inside the
margin, otherwise "not determined".

### Pre-specified secondaries (no correction)

The demoted C3, C4, C6, C8 (read as above); C8 against NN and against R1 splits; $C_1^{\text{total}}$,
$C_2^{\text{total}}$; the NN competition analogues; $C_1 - R^+_n$ and $C_2 - R^+_g$ (concurrency deficits,
curvature-sensitive); $C_5 - c_g(5)$; each per-level contrast; the anti-side steps; R1's single-notice contrasts; each
objective level against the neutral objective; the C5 splits against R1; the absolute interactions; C7 in NN; the
weight-by-position regression; the cell-level regression on the two lines' log-likelihood ratios with its Hotelling lack-of-fit test; the probability-scale
error; the NL-continuation arm; the yes/no and explicit-probability subsets; a no-think-block rendering for the Qwen
models.

## 6. Readout and template (unchanged from v2)

The system line asks the model to write the code of the environment's next reply; the user turn lists the rules, the
game so far and the action, with no question. The readout is the first assistant token: log-probability of the
success code minus that of the failure code, both code assignments scored, letter pairs varied across families. The
template is pinned to the LS/BG roster rendering; for the Qwen models thinking is off and the prompt ends with the
empty think block; gate GT records the rendered tail. A no-block rendering on the first 32 confirmatory families of
GN is a secondary for the Qwen models. An NL-continuation arm without the code legend is a secondary.

## 7. Gates (dev families only, frozen before any goal-bearing prompt is scored)

The dev pilot contains no goal-bearing prompt: the two-notice arm NN, the single-notice arm R1, settled cells,
deterministic cells and settled cells without the legend, all with the neutral objective line. Readout gates: GT
(single-token codes, rendered tail recorded), G0 (median mass on the two codes at least 0.5), G1 (settled code
mapping), G2 (deterministic rule), G3 (valid greedy continuations at least 0.90).

**GC, the goal-free positive control.** For each dev family, the mean of the two notices' informative increments
with the other notice random,

$$
R^+_{\text{dev}} = \tfrac12\big[\,c_{n_1}(9) - c_{n_1}(5) + c_{n_2}(9) - c_{n_2}(5)\,\big]_{\text{NN}} ,
$$

passes if the 95% lower bound of its mean over pairs is above 0. It uses no anti-informative cell and no cell where
both notices are informative, so a prioritizer and a choose-the-later-line model pass and a name follower fails
(pass rate 0.03). GC certifies goal-free use of a notice's stated reliability, nothing about the objective. If GC
fails, the primary family is "not assessable" and the replication family is read with rejections only.

**Gate power (4,000 replicates; unchanged and reproduced exactly).**

| Profile | 32 dev families, noise ×1 / ×2 | 64 dev families, noise ×1 / ×2 |
|---|---|---|
| Gemma-4-31B | 1.00 / 1.00 | 1.00 / 1.00 |
| Qwen3-8B | 0.15 / 0.11 | 0.30 / 0.18 |
| Qwen3.5-9B | 1.00 / 0.97 | 1.00 / 1.00 |
| Qwen3.8-27B | 1.00 / 1.00 | 1.00 / 1.00 |
| Name follower | 0.03 / 0.02 | 0.03 / 0.03 |

**Why 64 dev families (n4).** Not to rescue Qwen3-8B: its gate passes with probability only about 0.30 at 64, and
80% would need roughly 250 to 400 dev families. The dev pilot costs about 10% of a model's passes. The reasons are
that the margin, 0.2 times the dev GC mean, becomes more precise (its standard error falls by a factor of about
1.4) and that gate stability improves for weaker models. The object pool holds exactly 320 families (64 dev plus 256
confirmatory), so a larger dev would require cutting N or adding objects. Qwen3-8B's primary family will most likely
read "not assessable", and that is reported as it is.

## 8. Power and sizing (design-time planted simulation, 300 replicates per configuration)

Generative model as in v2: per-level source responses drawn from the LS item covariance, a second notice correlated
0.5 with the first, mirror partners sharing a pair component (correlation 0.3), per-prompt noise at the LS SD and
doubled. v3 changes: prioritization and choose-the-later-line are planted behaviourally (in cells where both lines
are informative, the losing line contributes its own random-level value with its named object, so its pull stays);
the four LS profiles are run at three relative curvatures; three scenarios were added (notice unused beside an
objective line, objective prioritized with a Gemma-like notice mention, notice prioritized). 31 scenarios, N = 64,
128 and 256, dev 64; the readout gates are assumed passed. v4 reran the simulation with the same seed after the
F1 and F4 rule changes. Truths, gate power, estimates, coverage and Type I of
every "differs" reading are identical to v3, as they must be, since only reading rules changed; the readings of C1
and C2, the single-source increments and the composite changed.

**Calibration.** Coverage of the 95% intervals ranged 0.89 to 0.99 (N = 64), 0.91 to 0.98 (N = 128) and 0.91 to 0.98
(N = 256), against a Monte Carlo SE of about 0.013. Over the 166 null cells of the two Holm families the mean
rejection rate was 2.3%, 2.2% and 2.4% at N = 64, 128 and 256; the worst single cell was 7.0%, 6.7% and 8.7% (the
last is C7 in the Qwen3.5-9B profile at noise ×1). The mean over all null cells is not the right reference for that
cell. In the Qwen3.5-9B profile C1, C2 and C5 are rejected in every replicate, so Holm's step-down tests C7 at the
full 0.05 and the nominal null rate of that cell is 5%; the mean of 2.3% averages over cells where Holm lowers the
level. C7 under an order-symmetric latent is pure Gaussian measurement noise, so its t test is exact. The round-3
check with 4,000 replicates per cell gave 5.25% at noise ×1 and 5.58% at ×2 for Qwen3.5-9B, 5.27% and 5.17% for
Gemma, and 2.2% and 2.6% for the normative profile, where Holm rarely reaches the full level. So 8.7% from 300
replicates is Monte Carlo noise, 2.9 standard errors above 5%, and Type I error is controlled at the family level as
designed. The practical consequence: for models with strong C1, C2 and C5, the "position-dependent" qualifier attaches
by chance to about 5% of "combines" readings. The demoted secondaries, read without adjustment, had a mean of 4.4% to 4.5% and a worst cell of 10.3% (C8
under the Qwen3.8-27B profile at mild curvature, where its true value is small but not 0).

**Detection and separation (N = 256; noise ×1 / ×2).**

| Planted account | Reading | Share |
|---|---|---|
| Normative | composite "combines" | 0.98 / 0.96 |
| Objective prioritized | composite "objective prioritized" | 0.96 / 0.50 (v3: 0.94 / 0.20) |
| Objective prioritized, Gemma-like notice mention | composite "objective prioritized" | 0.96 / 0.96 |
| Notice prioritized | composite "notice prioritized" | 0.95 / 0.54 (v3: 0.93 / 0.18) |
| Notice unused beside any objective line | composite "notice unused alongside an objective line" | 0.91 / 0.45 (v3: 0.91 / 0.15) |
| Notice unused beside any objective line | misread as "objective prioritized" | 0.03 / 0.02 |
| Normative, Gemma, Qwen3.5-9B and Qwen3.8-27B profiles, every curvature, and the saturation scenarios | any composite "prioritized", "unused" or "neither counts" | 0.000 / 0.000 |
| Choose the later line | "combines (position-dependent)" | 1.00 / 1.00 |
| Recency weighting | C7 "differs (+)" | 1.00 / 1.00 |
| Role discount | Q1 "differs (−)"; Q4 "differs (+)" | 1.00 / 1.00; 1.00 / 1.00 |
| Objective changes the notice's use | C8 "differs (−)" (secondary) | 1.00 / 0.91 |
| Lexical agreement | C6 "differs (+)" (secondary) | 1.00 / 1.00 |

Shares count the composite without the "position-dependent" qualifier, as in v3. The mention-free C1 uses four
prompts per reference cell instead of eight, so its "prioritized" reading is noisy. Under v3's two-sided rule the main
alternative to combination was reached in only about 20% of replicates at doubled noise and N = 256 (v2: 38%), so a
null composite would have carried little information. The one-sided rule (F1) raises this to about one half: 0.50,
0.54 and 0.45 here, and 0.57, 0.53 and 0.47 in the reviewer's independent probe with 1,000 replicates per cell. At noise ×1 the shares
stay at or above 0.9. The price is nil where it matters: no false "prioritized" or "unused" reading occurred in any
configuration at N = 256 whose relevant competition contrast is at least one margin in truth (the worst at N = 64 and
128 was 0.7% and 1.0%, at doubled noise, for C2 in the Gemma and the stronger unequal-saturation scenarios), and
none under any combining profile at any curvature at N = 256. By construction the one-sided rule keeps such errors at or below 5%. The new composite rows (F4) are
reached by chance at 0.3% to 2% in the prioritization scenarios, where the "reversed" contrast is truly 0 (a chance
Holm rejection of a null C1 or C2); v3 reported these replicates as "not determined".

**Equivalence under normative behaviour, N = 64 / 128 / 256 (noise ×1, then ×2).** C5 negligible 0.34, 0.79,
0.98 (0.00, 0.11, 0.61); C7 0.00, 0.19, 0.70 (0.00 at every N); Q1 0.01, 0.21, 0.66; Q2 0.03, 0.35, 0.83; Q3 0.30,
0.77, 0.96; Q4 0.25, 0.66, 0.95. Detections are near certain at 128; equivalence needs 256.

**Per-model N (reworded in v4, F2).** N = 256 for all three models stands on its merits, not on a safeguard. v3
said the Qwen models get 256 "because the rerun meets the power criterion fixed before it was read". The facts, as
established in the third review round, are these. The criterion (256 instead of 128 if the share of
determined readings, neither "not determined" nor "not assessable", of any primary or replication estimand, or of the
composite, rises by at least 0.15 from 128 to 256 at noise ×1 or ×2) was written into the simulation summary while the v3
simulation was running, before any v3 per-model result existed. But the deciding numbers concern only replication
estimands, whose definitions did not change from v2, and v2's summary, which the author had read, already showed
them: Q2 for Qwen3-8B from 0.48 to 0.81 at doubled noise, and Q4 for Qwen3.5-9B from 0.76 to 0.97. The criterion was
therefore written knowing it would be met, and it is not a safeguard against an outcome-driven choice (N does not
touch any hypothesis's direction, so no harm follows, but it should not be presented as blind). A second flaw: the
share of "determined" readings counts chance "differs" readings of estimands whose truth is 0, such as C7. The
summary now also reports the share without them ("det*"): Qwen3.5-9B's C7 gain falls from 0.30 to 0.26 at noise ×1,
and its Q4 gain of 0.21 at doubled noise meets the criterion on its own; Qwen3-8B's Q2 gain of 0.33 is unaffected.

What justifies N = 256 is the following. Over the mixed allocation (the Qwen models at 128) it buys real
determinations at doubled noise, namely Q2 for Qwen3-8B and Q4 and C7 equivalence for Qwen3.5-9B; and the one-sided
prioritization readings also need N = 256 (at N = 128 and doubled noise they are reached in only 0.20 to 0.27 of
replicates). Gemma gets 256 as insurance against unknown readout noise; on the criterion alone 128 would suffice for
it (largest gain 0.07). The object pool allows 256. Qwen3.8-27B, deferred, would also gain (C7 from 0.12 to 0.60 at
doubled noise) if added later.

**Projections per model (LS card profiles, yes/no proxy; the code readout is untested; N = 256, noise ×1).**

- Gemma-4-31B: GC passes (1.00). Composite "combines" in 95% (5% flagged position-dependent by chance C7
  rejections), C5 positive in 100%, C7 negligible in 95%. Replication: Q1 negative, Q2, Q3 and Q4 positive in 100%
  (Q4 92% at doubled noise). Neither source reverses (raw anti contrasts +4.41 for the objective, +3.15 for the
  notice), so the BG reading is row B2 with Q4 positive in 100% (section 10): CSA is expected **not** to confirm the
  BG reversal sentence, and to qualify it.
- Qwen3-8B: GC passes in 34%, so its primary family is "not assessable" in about two thirds of replicates and the
  verdict is noise-driven. Q2 negative and Q3, Q4 positive in 100%, Q1 positive in 67%; neither source reverses
  (row B2).
- Qwen3.5-9B: GC passes; composite "combines" in 91%; C7 chance rejections about 5% expected (the 9% seen in 300
  replicates is Monte Carlo noise, section 8); C5 positive; on a tiny scale (margin
  about 0.016 nats). Q1 positive, Q2 negative, Q3 negative (the objective's random-level pull is smaller than the
  notice's) and Q4 positive in 100%. Row B2. Its demoted contrasts are strongly curvature-sensitive (C4 up to 4.6
  margins), which is why they are no longer primaries.
- Under the strongest plausible curvature (S/max 0.6) the primary readings do not change in any profile, while the
  demoted contrasts read "differs" in 98% to 100% of replicates for Gemma (C3, C4, C6, C8) and Qwen3.5-9B (C3, C4,
  C6): these would have been spurious primary results.

## 9. Scope

Per confirmatory family: objective-plus-notice 144 prompts, two-notice 144, single-notice 24, settled 16,
deterministic 16 (344 in all; 88,064 at N = 256). Secondaries: NL continuations 2,304 prompts (two continuations
each), yes/no 4,608, probability 576 generations, no-block 4,608 (Qwen models only). Dev at 64 families: 13,312
prompts and about 2,800 greedy generations. The demotions change no arm: NN is still needed for GC and the
secondaries, R1 for C8 and the splits.

**Pre-freeze scope decision and clarification (22 Dec, before any score).** The yes/no subset (4,608 prompts) and the
explicit-probability subset (576 generations) listed above are dropped: their prompt wording was never specified or
reviewed, so they cannot be run as designed. G3, clarified from the text of sections 7 and 9 (the draft's one greedy
generation per dev cell, carried to 64 families): one greedy generation per cell of the dev arms NN, ST and DT, at
order 0 and code mapping 0 (44 per family, 2,816 in all, the "about 2,800" above); a generation is valid if its first
token, stripped of whitespace, is one of the family's two codes.

**Further pre-freeze decisions (22 Dec, before any score).** The no-think-block rendering for the Qwen models (4,608
prompts) is dropped and not run. The NL-continuation arms are reported as descriptive per-cell means only, with no
inference. Confirmatory prompts are scored whatever the gates say; the analysis applies the gates. `readout_ok`
requires GT and G3 to be explicitly passed. The descriptive goal-free combination reference of NN is computed in the
analysis, not in the gates file.

**Pre-freeze decisions and code-review fixes (23 Dec, before any score).** (1) Dropped secondaries: the yes/no subset
(4,608 prompts), the explicit-probability subset (576 generations) and the no-think-block rendering are dropped by
decision of 22 Dec, before any score; they are not run and the analysis lists them under `not_computed`. (2) The NL
readout reported by `NL_cell_means` is the version without the end-of-turn token (the log-probability that the reply
begins with the reply text, as in EXP1); the version with it is stored in every record (`lp_succ_eot`, `lp_fail_eot`)
and is not part of the reported analysis. (3) Code log-probabilities are rounded to 6 decimals and NL
log-probabilities are not (shared scorer convention; an error of a few millionths of a nat, far below every margin).
(4) The frozen analysis runs only through `python -m wf.research.csa.run_analysis`, which binds each model's gates
file, dev scores and confirmatory scores to one run (SHA-256s, run id, device, model, addendum SHA-256) and refuses on
any mismatch, on an incomplete model and on a second run into the same output folder. It runs only from a checkout at
a params or deviation tag that has a design-frozen and a params tag among its ancestors, and records the tag. The
primary analysis runs once, as a CPU job, on every model that has finished (complete, or with a status marker) when
it runs; it does not wait for the others. A model that finishes later gets the identical analysis as a pre-declared
addendum in its own output folder, from a checkout whose analysis modules are byte-identical to the primary's (the
module SHA-256s recorded in the primary metrics, checked and recorded); models are never pooled. (5) Jobs: the stop signal comes
five minutes before the time limit; a clean stop exits 0 with a marker file and a Slurm comment, and the same submit
command resumes it; the two nodes with ECC errors are always excluded. (6) Resume after a post-freeze fix: saved work
may be resumed at a deviation tag only when no file that can change a score differs (everything under `wf/` except the
analysis modules and documentation); otherwise the deviation run starts a new run folder and does not reuse the old
dev or gates files.

CSA's prompts are short (about 250 to 300 tokens).

**Runbook (n5).** Dev and confirmatory run in one job per model: score dev, compute the gates, write the gates file
atomically (write to a temporary name, then rename), and only then score confirmatory. If they must run as separate
jobs, the gates file is still written before any confirmatory prompt is scored. Single GPU type per model, device recorded, resume per family.

## 10. Outcomes and what they license

Every quantity is a behavioural parameter of one readout under a pinned template in a two-line toy world. No outcome
licenses claims about representations, attention, mechanisms or training origin, and nulls are boundary conditions
for this world and readout, not evidence about ALFWorld or decisions.

| Outcome (per model) | Licensed reading |
|---|---|
| GC fails | primaries not assessable: no goal-free reliability use in two notices |
| Composite "combines" | each source's stated reliability still matters when the other is informative, here |
| Composite "objective prioritized" | the notice's stated reliability stops mattering when the objective is informative, though it matters beside a random objective; role-specific only if the NN analogue shows no prioritization between notices |
| Composite "notice unused alongside an objective line" | the notice is ignored beside any objective line, informative or not; not prioritization |
| Composite "notice reversed against an informative objective" (mirror: "objective reversed against an informative notice") | the source's stated reliability is used in the wrong direction when the other source is informative: higher stated reliability moves the prediction away from its named object; the attached reading of the other contrast says whether the other source still counts |
| Composite "both reversed against the other informative source" | each source's stated reliability is used in the wrong direction when the other is informative |
| Composite "neither counts against the other" | each source's stated reliability matters beside a random other line but not beside an informative one: one informative source at a time, no combination, or a readout ceiling; which source is used is not identified by C1 and C2 (C7 says whether order decides) |
| Composite qualified "position-dependent" | the apparent combination depends on line order |
| C5 positive | a random objective pulls the prediction against an informative contrary notice (re-measures LS's random-level pull under contrary evidence); the R1 split says whether matching raises or mismatching lowers |
| C7 differs | line order decides which of two conflicting sources wins |
| Demoted C3, C4, C6, C8 differ (either sign) | descriptive only; may be readout curvature at the model's operating points |
| Q1 below 0 | the prediction tracks the objective's stated reliability less than an equally reliable notice's, here |
| Q3 positive | the same words raise predicted success more as the objective than as a notice at random reliability |
| Replication contrasts negligible | role adds nothing once words and reliabilities match, relative to the model's own notice response |

**The BG reversal pattern (N3), exhaustive over the directional readings of the objective and the notice, crossed
with Q4.** "Of BG's sign" means Q4 Holm-rejected positive and the notice "reverses".

| Row | Objective, notice | Licensed reading |
|---|---|---|
| B1 | does not reverse, reverses | the BG pattern holds in CSA (with Q4 positive: of BG's sign; otherwise directions differ but the role contrast is not established) |
| B2 | neither reverses | with Q4 positive: both frames' anti-informative lines raise the named object's prediction, the objective's more; the BG pattern (poster in the right direction) does not hold here. With Q4 negative, the notice's more; otherwise no role difference shown |
| B3 | both reverse | role does not change the direction of anti-informative use here; Q4 describes magnitude only |
| B4 | objective reverses, notice does not | the opposite of the BG pattern |
| B5 | notice reverses, objective not determined, Q4 positive | role contrast of BG's sign; the objective's wrong-direction use not established |
| B6 | any other case with a "not determined" direction | the BG pattern is not determined in CSA |

**Expected statuses.** Gemma: assessable; composite "combines"; BG row B2 with Q4 positive, so the BG sentence is
expected to be qualified, not confirmed. Qwen3-8B: primaries "not assessable" in about two thirds of runs; its
replication rejections are expected regardless; row B2. Qwen3.5-9B: assessable on a tiny scale; "combines"; row B2;
its C1 and C2 are now mention-free, so a "counts" reflects reliability use, not name-following. All of this assumes
the code readout passes its gates, which is untested.

## 11. Implementable specification

- Generator `wf/research/csa/gen.py` (ported unchanged from the design-time generator; schema in
  `wf/research/csa/INTERFACE.md`): 64 dev families and 256 confirmatory families from `objects.txt`; arms GN 144,
  NN 144, R1 24, ST 16, DT 16 per family, NL arms; 103,680 records.
- Analysis (ported in a later part): `family_estimands()` (all estimands linear in the 156 cell-order means; v3 adds
  the mention-free C1 and C2, the totals, the NN competition analogues, C8 against R1 and against NN, the concurrency
  deficits), `composite()` and `single_use()` (N6; one-sided and with the new rows in v4), `bg_pattern()` (N3),
  `read_from_summaries()` (Holm over `PRIMARIES` = C1, C2, C5, C7; `DEMOTED` = C3, C4, C6, C8 read unadjusted),
  `gates()`, `readings()`.
- Design-time checks: 25 unit tests, all passing (v3 added mention-free contrasts, notice unused against
  prioritization, curvature-free nulls, the demotion rule recomputed from noiseless truths, BG exhaustiveness; v4 adds
  the one-sided "prioritized" and "unused" rule and the new composite rows); a counterbalancing audit with no failure
  (exact values C1 = C2 = 4.39, all other primaries, replication and demoted contrasts 0); the planted simulation and
  its summary (tables above, including the demotion table, the descriptive per-model N table and the one-sided
  rule's false-reading check).
- v4 rule changes are confined to `read_from_summaries()` (competition branch), `single_use()` and `composite()`;
  the generator, arms, prompt counts, gates, margins and runbook are unchanged from v3.
- Cluster-only checks before the freeze: GT on each tokenizer, rendered tail against the LS/BG roster, pace on a smoke
  of 2 dev families.

## 12. Limits and open points

The code readout's noise and validity are unknown; LS yes/no is only a proxy, so all projections are conditional.
CSA's confirmatory concurrency content is now qualitative (counts, prioritized, reversed, position); the size of any departure
from additivity is a secondary and curvature-sensitive. Relative curvature at S/max 0.6 is a stress assumption for
the tiny-scale Qwen profiles, but the rule was applied as written. "Objective prioritized" is role-specific only
relative to the NN analogue. The Qwen3-8B gate verdict is likely noise-driven. The q = 5 cells use frequency
wording, not LS's announced-random wording. Round 3 asked for no further full review; a diff check of F1 to F4 confirmed the fixes. The new composite rows (F4) have no planted scenario of their own; they are
covered by unit tests only, so their detection rates are unknown.
