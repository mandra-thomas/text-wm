# X34 v2: can T3 be better powered? Design and sample-size study (2026-12-14)

**Status: design study, NOT frozen, NOT approved, nothing run on a GPU.** No model score of any kind was opened,
computed or inferred to write this. The X34 practice readings stay sealed. Every number below comes from CPU
simulations that load no model, from dry builds of items (tag "dry", seeds in the dry span 6,500,000 onwards, never
scored), or from committed X1 and X2 metrics used for variance only, as `X34v2_design.md` §7 already does. This note
extends `X34v2_design.md` at the owner's request. It does not change T2's confirmatory definition. It does not
change the predictions of §2.2, which stay as committed, with their hash.

## 1. In plain words

**The question.** T3 asks whether the goal shift is larger on uncertain items (U: the agent ends up facing a cell the
log never showed) than on matched settled failures (N0: it faces a cell the log showed empty). At the owner's chosen
plan, 600 items per class, T3 detects a true interaction of 0.4 standard deviations almost always. It detects one of 0.2
only about a third of the time. The owner asked whether a better design or more items could fix that.

**Better design.** I built and tested the most promising design change, within-world pairing. Each U item gets an N0
partner from the same world, with the same recorded log and the same task lines; the partner differs only in the last
four unlogged actions, which leave the agent facing a cell the log showed empty. This removes the between-world
variation, and it matches the two classes more closely than the current design does: the two items of a pair have the
same recorded log and so show the same objects. (Equal history length the current design already has, by its match
key.) Its cost is that the pairs must still be balanced on the last four actions. Without
that balance, the actions alone would tell the classes apart, which the current design was built to prevent. On a
300-per-class dry build, balancing kept only 106 of 300 U items paired (35%), against 258 of 300 (86%) in the current
key-matched design. Pairing pays only if the two items of a pair have goal shifts that correlate above about 0.6.
The closest committed analogue is X1 and X2 twin pairs, which share a history and task lines. Their correlation
reaches about 0.6 or more only in some cells: the mention-matched cells of X1 and of X2's ALFWorld form for Llama,
Mistral and OLMo, X2 TextWorld's for Llama and OLMo, and one all-failures cell (Mistral, X2 ALFWorld, 0.65). It is
below 0.6 in every other cell, and in every Qwen cell. So pairing would help some models in some conditions, hurt
Qwen, and rest on a number nobody has measured in BabyAI. It would also confine
T3 to the 35% of U items whose tails can be balanced, a narrower population than T2's. I do not recommend it.
The code is kept as a tested, opt-in builder option. Two other candidates were examined and rejected on
validity or arithmetic: the neutral-line score as a covariate, and blocking on the tail keys, which the current design
already does (§3).

**More items.** This is what works. Keeping today's design and raising U to 2,000 items (and N0 to about 1,720 matched
items), T3 detects a true interaction of 0.2 about 82% of the time, against 36% at 600. It also makes "about zero"
reachable when there is no interaction (80% of the time, against 0% at 600). T2 is unchanged in definition and only
gains precision. The competence items (I0, I1) stay at 600, because only the competence gate reads them.

**Recommendation.** One pre-specified T3 configuration: the key-matched design as already specified, U at 2,000 items,
N0 key-matched to them, I0 and I1 at 600. Both readouts on a 600-U core, and R2 only on the remaining 1,400 U items and
their N0 items. That is 21,456 forward passes per model against 13,644 for the 600 plan: at most about 7.4 GPU-h for
four models against 4.7, i.e. 2.7 GPU-h more (upper bounds from the one committed throughput record). The CPU build
time is in §4.3.

**What this cannot fix.** A true interaction just above the margin (0.10) stays undetectable at any affordable size.
For example, the "account, small" scenario with twice the spread on U has a true T3 of 0.126 and is detected 11% of the
time at 2,000. Power for every model is the same on the standardized scale (§2.2). In nats the smallest detectable
effect differs between OLMo and Qwen about six-fold with the X2 spreads, or 3.6-fold with the X1 spreads.

## 2. Why T3 is hard to power

### 2.1 The arithmetic

T3 is the standardized difference of mean goal shifts, read against a margin of 0.10:

$$T_3 = \frac{\bar\delta_{\mathrm{U^m}} - \bar\delta_{\mathrm{N0}}}{s_{\mathrm{pool}}} ,$$

where $\mathrm{U^m}$ is the set of U items matched to an N0 item, $\bar\delta$ is a class mean of the per-item goal shift
(aligned minus swapped log-odds of success) and $s_{\mathrm{pool}}$ the pooled within-class standard deviation. With
$n_{\mathrm{m}}$ matched items in each class and a correlation $\rho$ between the shifts of the two items of a pair
(zero when they come from unrelated worlds), the standard error of $T_3$ is about

$$\mathrm{se}(T_3) \approx \sqrt{\frac{2(1-\rho)}{n_{\mathrm{m}}}}$$

when the two classes have equal spread. "Positive" needs the estimate to clear the margin by about two standard errors
(one-sided 0.025, or 0.0125 under Holm when T2 is not already positive). So the smallest true $T_3$ detected 80% of
the time is about

$$T_3^{\min} \approx 0.10 + 2.8 \, \mathrm{se}(T_3) .$$

Two levers follow: more matched items ($n_{\mathrm{m}}$) or a positive within-pair correlation ($\rho$). The margin
uses up half of a true 0.2 before any noise is counted. That is why 0.2 is hard.

### 2.2 Per-model spread

On the standardized scale a model's spread in nats cancels exactly: multiplying every score by a constant changes no
reading (a test checks it, `test_scale_free`). Power for a given standardized effect is therefore the same for every
model, including Qwen's 4.9-nat spread. What differs by model is the size **in nats** that a standardized effect
represents. With the committed per-item standard deviations of the goal shift (design §7), the smallest true
interaction detected 80% of the time at the recommended size (about 0.20 standardized; §4) corresponds to:

| Model | SD in X2 TextWorld (nats) | SD in X1 ALFWorld (nats) | Smallest detectable T3 in nats (X2 SD / X1 SD) |
|---|---|---|---|
| Llama-3.1-8B | 0.95 | 2.02 | 0.19 / 0.40 |
| Mistral-7B | 1.48 | 1.97 | 0.29 / 0.39 |
| OLMo-2-7B | 0.79 | 0.71 | 0.15 / 0.14 |
| Qwen3-8B | 4.89 | 2.55 | 0.96 / 0.50 |

These SDs come from other environments; BabyAI's spreads are unknown until scored. The table is a translation, not a
prediction.

### 2.3 Plausible within-pair correlations, from committed X1 and X2 metrics

Within-world pairing helps only through $\rho$. No committed BabyAI data exist. The closest analogue is the twin
design of X1 and X2: a settled failure and its success twin share the history and both task lines and differ in the
deciding fact. That is the structure of a within-world U and N0 pair, which share the recorded log and the task lines
and differ in the final tail. From each committed cell (R2 readout), the failure-shift standard deviation $s_f$, the
twin-shift standard deviation $s_t$ and the standard deviation $s_m$ of the within-pair difference (each a mean shift
divided by its standardized value) give

$$\rho = \frac{s_f^2 + s_t^2 - s_m^2}{2 s_f s_t} .$$

| Source and cell | Llama-3.1-8B | Mistral-7B | OLMo-2-7B | Qwen3-8B |
|---|---|---|---|---|
| X1 ALFWorld, all failures | 0.26 | 0.50 | 0.31 | 0.22 |
| X1 ALFWorld, mention-matched failures | 0.81 | 0.74 | 0.81 | 0.58 |
| X2 TextWorld, all failures | 0.26 | 0.20 | 0.24 | 0.06 |
| X2 TextWorld, mention-matched failures | 0.60 | 0.47 | 0.64 | 0.10 |
| X2 ALFWorld (one-object put form), all failures | 0.38 | 0.65 | 0.39 | −0.02 |
| X2 ALFWorld (one-object put form), mention-matched | 0.80 | 0.86 | 0.85 | 0.37 |

(Sources: `notes/research/X1_analysis/metrics.json` on `research/X-items`, `chat/<model>/cells/<cell>/yn`;
`notes/research/X2_analysis/metrics.json` on `research/X2-textworld`, `per_environment_reading/<env>/chat/<model>/cells/<cell>/yn`;
the fields `nats_fail`, `dz_fail`, `nats_twin`, `dz_twin`, `pair_margin_change_nats`, `pair_margin_change_dz`. These
are variance inputs only; no effect size was used to choose anything.)

The median over the 24 cells is about 0.43. The mention-matched cells are the closer analogue in one respect, textual
overlap: there the failure is built from the twin's own history plus one appended action, so the two prompts differ
only in a short final segment, as a within-world U and N0 pair differs only in its four-action tail. In them the
correlation is 0.47 to 0.86 for Llama, Mistral and OLMo, and 0.10 to 0.58 for Qwen. In the cells over all failures it
is −0.02 to 0.65. The analogy is imperfect in another respect: a twin pair contrasts a success with a failure, whereas
a U and N0 pair contrasts a mostly-failing uncertain item (mean reference probability 0.074) with a settled failure.
The direction of any bias from that difference is unknown. The simulation therefore spans $\rho$ in {0, 0.25, 0.5, 0.75}.

## 3. Candidate designs

### 3.1 Within-world pairing (built, simulated, not recommended)

**Construction** (`items.build(..., n0_design="paired")`, `items.n0_partner_options`, `items.balance_pairs`). For
each U item, built exactly as today (stopping point $t$, tail, X, Y, Z), the partner options are every N0 item from the
same world with the same first $t$ recorded steps, the same X, Y and Z (hence the same notes line and task lines), and a
different four-action tail. The tail is one the history policy can produce, where "go forward" is taken only into a cell
the log shows empty. After it, the cell in front is a floor cell the log shows empty or stood on, and Y is not next to
that cell, by the same Y rule as every class. The options are enumerated by dead reckoning (`items.feasible_tails`). Each
is rebuilt on the engine (`items.tail_fixed`) and must pass the text-engine check. Then, among all U items, at most one
partner each is chosen so that the paired U items and their partners have the same multiset of match keys (recorded
steps and tail actions). The number of pairs is maximized. This is a maximum circulation on the key graph, solved as an
integer program (`scipy.optimize.milp`), with ties broken towards earlier worlds.

**Validity.** No hidden cell, no outcome and no score enters any choice. Which partner options exist depends only on
the recorded log, i.e. the seen set and the pose, which the U item's own prompt shows. The balancing step reads only
match keys. The U items are byte-identical to the key-matched build's: they are chosen first, by today's rule, and
`test_paired_build_leaves_u_unchanged` checks it. So T2 is untouched. T3's estimator (the formula) is unchanged, but
the population of matched U items it is taken over changes (below: 35% of U, with more objects shown than U on
average). Its sampling variance also changes, and the analysis's world-clustered bootstrap already resamples a pair together, because
both items carry the same world id. No change to `analysis.py` is needed (`bootstrap_check_paired`: the fast labels
agree with the bootstrap labels in 92% to 100% of 50 replications per scenario). Matching is tighter than
today's in one respect: within a pair the recorded log, and so the objects shown, are identical. On the dry build the
paired U and N0 means of objects shown are 4.00 and 4.00. In the key-matched build all U against N0 show 3.48 and 4.19
(matched-only means were not computed). Recorded steps are equal between matched U and N0 in both designs, by
construction. The cue-only AUC of matched U against N0 is 0.38
or below (out of fold, grouped by world; below 0.5 because the two items of a pair fall in the same fold).

**Yield** (dry build, 300 per class, seeds from 6,500,000, the committed dry build's U items;
`X34v2_analysis/paired_dry_build_report.json`). 286 of 300 U items have at least one partner option, 13.1 on average.
After balancing on the full match key only 106 have a partner (35%). Balancing the tail alone, with recorded steps then
equal within each pair, gives 121 (40%). The reason: U tails tend to move into new ground (a turn followed by three
moves), and the N0 options of other U items' worlds rarely have such tails. The key-matched design meets the same
scarcity by searching N0 in up to twice as many worlds; a paired design can draw only on the U items' own worlds. Build
time was 1,005 s on one loaded CPU for 2,216 worlds, which is slower per world because every option is rebuilt.

**Power** (`power.simulate_t3`, 1,000 replications per cell, Holm over T2 and T3 as in the analysis; the share of
replications with T3 "positive"; normal shifts; U items per class in the first column; key-matched 86% matched, paired
35% matched):

| U items | Scenario (true T3) | Key-matched | Paired, ρ = 0 | ρ = 0.25 | ρ = 0.5 | ρ = 0.75 |
|---|---|---|---|---|---|---|
| 600 | account, small, r = 1 (0.20) | 0.36 | 0.17 | 0.22 | 0.30 | 0.53 |
| 1,200 | account, small, r = 1 (0.20) | 0.63 | 0.34 | 0.37 | 0.57 | 0.83 |
| 2,000 | account, small, r = 1 (0.20) | 0.82 | 0.47 | 0.60 | 0.76 | 0.96 |
| 600 | account, medium, r = 2 (0.25) | 0.68 | 0.36 | 0.39 | 0.53 | 0.70 |
| 2,000 | account, medium, r = 2 (0.25) | 0.99 | 0.82 | 0.89 | 0.94 | 0.99 |

Here r is the ratio of the spread on U to the spread on N0. Pairing beats the current design only when $\rho$ is
about 0.6 or more. The analytic break-even is $\rho = 1 - 0.353/0.86 \approx 0.59$ with the full key, and 0.53 with the
tail only. The committed analogues put the mention-matched cells of Llama, Mistral and OLMo above that, and every
Qwen cell and every cell over all failures below it. So the gain is uncertain and differs by model: in the most
favourable case (ρ = 0.75 at 2,000 U items) pairing detects a true 0.2 96% of the time against 82%. In an
unfavourable one (ρ = 0.25) it detects it 60% of the time. Pairing would also confine T3 to the 35% of U items whose
tails can be balanced, which over-represents tails that stay close to recorded ground. That is a narrower population
than T2's, and narrower than the 86% the key-matched design keeps. More items give the gain for every model without
either cost. **Not recommended.** The option stays in the code (`--n0-design paired`, default `key-matched`), tested, for anyone who wants it with a
measured correlation in hand.

**What would change this.** A measured within-pair correlation above about 0.6 for every model, or a way to raise the
balanced yield. Two such ways were considered and not pursued. Partners from other stopping points of the same world
would give more options, but the pairs would no longer share the recorded log, so less correlation. A coarser balance
key (for example, the number of forward moves in the tail) would admit a tail confound the current design excludes.

### 3.2 Blocking on tail keys (already in the design)

The current N0 is matched to U on the full match key, so the two classes have identical key multisets (design §3.3).
Exact balance already removes between-key differences from the estimate's expectation. A stratified estimator
(resampling within keys) would also remove between-key variance from its interval, but only in proportion to the share
of the shift's variance that the key explains. That share is unknown and probably small, since the key describes four
turns and moves. Changing the bootstrap would also change T2's interval, because the draws are shared. Not adopted.

### 3.3 The neutral-line score as a covariate (rejected on validity)

Adjusting for a covariate reduces variance whenever the covariate correlates with the shift within each class. But
when its expectation differs between the groups, the adjustment also changes the estimand. Here the groups are item
classes, and the neutral log-odds are expected to differ between them. The gate G-unc requires exactly that difference before T3 is read. Adjusting for
the neutral score therefore changes the estimand: it removes the part of the interaction that runs through the baseline.
That is the purpose of T3a, the pre-specified guard against a baseline artefact (design §6.1), not a precision gain.
Centering the covariate within each class leaves the difference of means and its variance unchanged. Using T3a as the
primary T3 would swap the question for a different one. Not adopted.

### 3.4 Levers that change the question rather than the design (named, not recommended)

- **Margin.** With margin 0 instead of 0.10, a true 0.2 would be detected far more often. But the margin was fixed in
  advance to exclude trivially small interactions, and it is the same for every test. Changing it is not a design
  improvement.
- **Holm.** With T3 now exploratory (owner decision), T2, the one confirmatory test, could be read alone, and T3
  unadjusted. That would raise T2's power slightly, and T3's only when T2 is not already positive. The analysis keeps
  Holm over {T2, T3} (m = 2), which is conservative for T2. Whether to drop it is an owner decision. It is not taken
  here, and no power figure above assumes it.
- **More swapped lines per item** (averaging the swapped side over several Z) changes the definition of the goal shift,
  and so of T2 as well. Its gain is unknown. Not pursued.

## 4. Recommended configuration

### 4.1 The configuration

- **Design:** key-matched N0, exactly as specified in `X34v2_design.md` §3.3 (`--n0-design key-matched`, the default).
- **Sizes:** U 2,000 items; N0 key-matched to them (about 1,720, from the measured matched share; the build's own
  shortfall report decides); I0 and I1 600 each (`--per-class 2000 --per-class-settled 600`).
- **Readouts:** both readouts (R2 and R1) on the core, i.e. the first 600 U items in world-seed order, one N0 per
  matched core U item and all I0 and I1 items (`items.core_subset`). R2 only on the other U and N0 items. T2 and T3 read
  R2 only, so R1 beyond the core would add nothing to any reading. R1 stays descriptive, on the core.
- **Tests and readings:** unchanged. T3 uses every matched U item and every N0 item. T2 uses every U item. All gates
  are as specified; G-balance and G-gap take their cue AUCs from the 2,000-item build's cue report.
- **If the R2 extension does not finish** (review M3). The rule is fixed now and reads only which (item, line) pairs have
  an R2 score, never a value (`analysis.primary_item_set`). If every class of the full build is at least 95% complete
  under its required lines when scoring closes, the primary analysis reads the full build. Otherwise it reads the
  core, i.e. `items.core_subset(records, 600)`: T2 on the first 600 U and T3 on the core's matched U with their
  key-matched N0. The scored part of the extension is then reported descriptively. The core alone is the owner's
  600 plan, so its power is that of the 600 column.

### 4.2 Power of the recommended configuration (U = 2,000, key-matched, 86% matched)

Share of 1,000 replications with each reading; normal shifts, heavy-tailed (t with 3 degrees of freedom) in brackets.
True values are on T3's own scale.

| Scenario | r | True T3 | T3 positive | At 600 (owner's plan) |
|---|---|---|---|---|
| account, small | 0.5 | 0.25 | 0.99 (0.99) | 0.69 |
| account, small | 1 | 0.20 | 0.82 (0.83) | 0.36 |
| account, small | 2 | 0.13 | 0.11 (0.13) | 0.06 |
| account, medium | 1 | 0.40 | 1.00 (1.00) | 1.00 |
| account, medium | 2 | 0.25 | 0.99 (0.99) | 0.68 |
| account, large | 2 | 0.44 | 1.00 | 1.00 |

Under no interaction (the null scenario, and a uniform shift with no interaction), T3 reads "positive" in none of
1,000 replications in any cell at 2,000 U (at 600, in 1 of 1,000 in two cells), and "about zero" in 80% (none at 600).
Under the reversal scenario, T3 reads "negative" in 98% to 100% of replications. The smallest true T3 detected 80% of the time is 0.196, from the normal approximation at
1,720 matched items: 0.205 if T2 is not positive and Holm then applies 0.0125. The full grid (three sizes, six
scenarios, three spread ratios, normal and heavy-tailed, five design cells) is in
`X34v2_analysis/power.json` under `t3_design_study`.

T2 at 2,000 U: the definition is unchanged and every T2 figure improves. For example, a uniform shift with r = 2 reads
"positive" in 48% of replications against 15% at 600, and "about zero" under the null in 99% against 59%.

### 4.3 Cost

Passes per model are items × lines × passes per line: R2 costs one pass per line and R1 two. U and N0 get three lines
and I0 and I1 the neutral line only. GPU time uses the committed upper bound of 0.31 s per pass, which includes
model loading (`X34v2_design.md` §8); the smoke measures the real rate.

| Plan | U | N0 | I0 + I1 | Passes per model | GPU-h, four models (upper bound) |
|---|---|---|---|---|---|
| Owner's full plan (600, both readouts) | 600 | 516 | 1,200 | 13,644 | 4.7 |
| Recommended (2,000; both readouts on the core, R2 beyond it) | 2,000 | ~1,720 | 1,200 | 21,456 | 7.4 |
| Same sizes, both readouts on everything | 2,000 | ~1,720 | 1,200 | 37,080 | 12.8 |
| Fallback (1,200; both on the core, R2 beyond) | 1,200 | ~1,032 | 1,200 | 16,992 | 5.9 |

The recommended plan adds 7,812 passes per model: 1,400 extra U and about 1,204 extra N0, under three R2 lines. That is
2.7 GPU-h for four models. T1 (v1's designed pairs, if v1 has not scored them) and the robustness check
(`X34v2_robustness_spec.md`, 6,000 passes per model for both variants, 2.1 GPU-h) come on top, as before.

**CPU build.** The committed 300-per-class dry build visited 4,432 worlds in 4 minutes 45 seconds on one unloaded CPU
(15.6 worlds per second). In the key-matched design the build first visits worlds until U, I0 and I1 are filled, and
then keeps searching for N0 until twice that many worlds have been visited (or the N0 quotas are met). U fills at about
7.4 worlds per U item at 300 (2,216 worlds) and 8.1 at 600 (U reached 600 between 4,800 and 4,900 worlds; §4.4). With
I0 and I1 at 600, U is the binding class. So 2,000 U need about 16,000 worlds to fill and up to about 32,000 in all:
about 35 to 45 minutes on one unloaded CPU, at the committed rate. On a heavily loaded machine it is several times
that: the measurement in §4.4 ran at about 1 to 3 worlds per second. The quota check now computes each record's match
key once (`cached_key`); before that change, the reviewer estimated about 8 extra minutes at this size. The evaluation
seed span (500,000 worlds) is ample.

### 4.4 Matched share at larger sizes: what was measured and what was not

The matched share (U items with a key-matched N0 partner) was measured at 300 U only: 258 of 300 (86%,
`dry_build_report.json`). Two larger key-matched dry builds were started, at 1,200 and then at 600 U (tag "dry", seeds
from 6,500,000). Both were stopped before the N0 search finished, because other jobs were loading the machine (load
average up to about 40) and the remaining search would have taken over an hour. The 600 build had filled U, I0 and I1
after about 4,900 worlds, which gives the fill rate above. It did not reach the matched share.

Why the share should not fall much with size: the N0 search scales with the build. It visits twice the worlds needed to
fill U, so the N0 candidates for each match key grow in proportion to the U items needing them. The shortfall comes
from rare keys whose N0 rate per world is low, and that rate does not depend on size. This is an argument, not a
measurement. The build reports the shortfall in Gate B before any score, and T3 uses whatever matched share results.

Sensitivity of the recommendation to the matched share at 2,000 U (normal approximation, r = 1, one-sided 0.025):

| Matched share | Matched pairs | Smallest true T3 detected 80% of the time | Power at a true T3 of 0.20 |
|---|---|---|---|
| 0.86 (measured at 300) | 1,720 | 0.196 | 0.83 |
| 0.80 | 1,600 | 0.199 | 0.81 |
| 0.70 | 1,400 | 0.206 | 0.75 |
| 0.60 | 1,200 | 0.214 | 0.69 |

Even at a matched share of 0.60, the recommended size gives about twice the power of the 600 plan at 0.20.

### 4.5 Code changes (made; `wf/research/x34v2/`)

- `items.build`: new arguments `n0_design` ("key-matched", the default and recommended, or "paired") and
  `per_class_settled` (I0 and I1 quota; default `per_class`); paired option `pair_balance`. The U items do not depend
  on either. CLI flags `--n0-design`, `--per-class-settled`, `--pair-balance`. The report records `build_seconds`.
- `items.feasible_tails`, `items.tail_fixed`, `items.n0_partner_options`, `items.balance_pairs`, `items.tail_key`:
  the paired option.
- `items.n0_for`, `items.core_subset`: the R1 core (and the robustness subset) chosen from builder fields only.
- `power.simulate_t3`, `power.readings_paired`, `power.bootstrap_check_paired`, `power.mde80`, `power.t3_grid`,
  `power.t3_main`; `power.py t3 REPS BOOT_REPS` writes the study. The original grid is unchanged
  (`power.py REPS BOOT_REPS`).
- `analysis.py`: no change to any T3 or T2 computation. Added: `analysis.primary_item_set` (the completion rule of
  §4.1) and the robustness reading (`analysis.robustness_reading`, see `X34v2_robustness_spec.md`).
- `items.build` computes each record's match key once (`cached_key`), so that the N0 quota check does not recompute
  every key on every world after U is filled (review M4). The output is unchanged.
- Tests: `tests/research/test_x34v2_paired.py`. They cover the balance (key multisets equal, maximal on a hand case
  and against brute force on 25 random small instances),
  U unchanged by the design option, partner options sharing everything but the tail (checked from the text), dead
  reckoning against the engine, T3 null size and size at the margin (key-matched and paired), power increasing with
  ρ, paired fast labels against the bootstrap, the subsets, U unchanged by the settled quota, the first U items of a
  larger build equal to a smaller build's, the completion rule, the robustness simulation's standard error against
  the real spread, and the robustness reading's readout gate.

**Execution change (§9 of the design).** Build: `python -m wf.research.x34v2.items OUT --per-class 2000
--per-class-settled 600 --tag x34v2`. The scorer (still to be written, design §9 step 5) scores both readouts on
`items.core_subset(records, 600)` and R2 on the rest of U and N0. It scores the core first, so that a job that runs
out of time loses only R2 passes beyond the core. Which item set is then read is fixed by the completion rule of §4.1,
never by a score.

## 5. What this does not change, and caveats

- T2's definition, gates, margin and Holm family are unchanged. With more U items, T2's estimate is more precise; that
  is the only effect on T2.
- The predictions of `X34v2_design.md` §2.2 were made for the 300/600 plans and stay as committed (hash in the
  handoff). Their T3 gate probabilities partly reflected power; no new prediction is made here.
- The simulated scenarios are the design's a-priori planted means. None was chosen from any effect size.
- Gate attrition is not simulated. A model either passes a gate or does not, and more items make G-unc easier to pass
  when the neutral difference is real.
- The heavy-tailed variant changes the figures by a few points only, but those figures come from the fast
  normal-theory labels. The reviewer found them anticonservative under heavy tails. After the fixes of §6 (m5 and the
  independent chi-square draws), a true T3 at the margin with 2,000 U items (4,000 replications) reads "positive" in
  2.9% (key-matched) and 2.3% to 2.5% (paired) of replications with normal shifts, and in 3.2% (key-matched) and 3.1% to
  3.8% (paired) with heavy-tailed shifts, against the nominal 2.5%. So the heavy-tailed power figures are slightly
  optimistic. The analysis itself uses the bootstrap, not these labels. Effects that are skewed or depend on the item
  key are not simulated.
- The 0.31 s per pass bound is an average over τ and BabyAI passes, including model loading. v2 logs are short, so the
  real rate is probably lower, but only the smoke can say.

## 6. Review responses

One independent adversarial review was commissioned. It was written by a fresh subagent given only file paths and the
hard rules, and it reviewed commit e0bad47. It is saved as delivered in `review_X34v2_power_robustness_2026-12-14.md`.
It found no outcome-based selection and no leak of a treatment contrast, hidden cell or score into any item choice. It
reproduced every quoted power figure, cost and correlation. Its findings and the responses:

| Finding | Severity | Response |
|---|---|---|
| M1 the added example completes a "named object fails, unnamed succeeds" pattern | major | Fixed. The example now uses v1's neutral task line, which names no object. It is frozen in `fewshot_gap_x4v2.json`, its SHA-256 is pinned and checked on load, and a test checks that rebuilding gives the file. The residual (two successes on unnamed objects against two failures on named ones) is stated in the robustness spec §2. |
| M2 no validity gate on the variant readout | major | Fixed. `robustness_reading` first requires at least 95% completeness per class under both prompts and v1's mass rule under each prompt; otherwise it reads "readout invalid". Pre-specified in the spec §4; tested. |
| M3 no rule when the R2 extension does not finish | major | Fixed. A completion-only rule (§4.1, `analysis.primary_item_set`): the full build is read if every class is at least 95% complete; otherwise the core. Tested. |
| M4 placeholders; yield at scale unmeasured; build time superlinear | major | Fixed in part. The placeholders are gone. The fill rate was measured at 600 U, and the CPU time is restated with its basis. The matched share at larger sizes could not be measured: builds at 1,200 and at 600 U were started and stopped on a heavily loaded machine. §4.4 says so, argues why the share should hold, and gives the recommendation's power down to a matched share of 0.60. The quota check now computes each match key once (`cached_key`), with output unchanged. |
| m1 which models exceed the break-even correlation | minor | Fixed (§1, §3.1); stated cell by cell. |
| m2 the reason the mention-matched cells are the closer analogue | minor | Fixed (§2.3). The reason given is now textual overlap, and the different outcome structure is stated, with an unknown direction of bias. |
| m3 covariates compared across different populations | minor | Fixed (§1, §3.1). Equal recorded steps are credited to both designs; only the identical log and objects shown are credited to pairing. |
| m4 "estimand unchanged" under pairing | minor | Fixed. The estimator is unchanged, and the matched-U population changes. |
| m5 fast labels anticonservative under heavy tails; missing (1+ρ²) | minor | Fixed in part. The (1+ρ²) factor was added. The heavy-tailed key-matched draws now use independent chi-squares. The caveat is stated in §5, with the rate re-measured after these fixes. The margin-size test now covers both designs at 0.032 with 4,000 replications. The analysis itself uses the bootstrap. |
| m6 the robustness simulation understated se(D) | minor | Fixed. The delta-method variance includes both standard deviations, and the grid adds a primary T2 of 1.0. The spec's table was recomputed, and a test checks that the estimated se tracks the real spread of D. Because 300 pairs detect agreement poorly when T2 is large, the subset was raised to up to 500 matched pairs within the core: 6,000 passes per model for both variants, about 2.1 GPU-h. |
| m7 the reworded line and marker were not exactly equivalent | minor | Fixed: "the 6 rows in front of it", "lists each object", and the neutral marker "(reply not recorded)". |
| m8 the band's rationale | minor | Fixed. The range is corrected and "clear" is defined (an estimate of at least 0.30). |
| m9 wording mismatches | minor | Fixed: the "none of 1,000" and reversal wording, the six-fold versus 3.6-fold spreads, and both docstrings. |
| m10 tie-break could in principle cost a pair; MIP gap | minor | Fixed. Two stages (largest number of pairs, then the tie-break), with zero MIP gap. A brute-force maximality test on 25 random instances was added. |
| m11 test gaps | minor | Fixed. Tests were added for `simulate_robustness`, `t3_grid`, `per_class_settled`, and the first U of a larger build against a smaller build. |
| nits | — | Shared chi-square at ρ = 0: fixed. Z seen in the example: moot (neutral line). Longer prompts: stated in the spec §3. §3.3's first sentence: corrected. |
