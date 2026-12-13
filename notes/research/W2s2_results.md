# W2s2 results: does the absent arm's goal effect, and its dependence on the take–listing contingency, survive when every object and receptacle name is a meaningless code? (2026-12-13)

**Status.** W2s2 is a post hoc study: it was decided after W2s's results and follow-up had been read. This note reports
the runs of the design frozen at tag `research-W2s2-design-frozen-2026-12-13` (commit 15bd472,
`notes/research/W2s2_design.md`). The design's own status line ("NOT approved, NOT frozen, nothing run") was written
before the tag and was not edited after it; the tag is the freeze. The **minimal plan** was run: six seed pairs
(seeds 16 to 21). No deviation occurred: no gate was relaxed, no job was resubmitted, no run was dropped, and section 13
of the design ("Deviations: none") still holds.

The design fixes one primary reading (section 7.1 of the design), three co-readings that qualify its interpretation but
never change it (section 7.2), one secondary test outside the primary family (section 7.3), and an outcome table
(section 7.4). Everything else here is exploratory, and anything not listed in the design is labelled **post hoc**.

**Outputs.** The automatic report and metrics written by the frozen analysis job are archived under
`text-wm-runs-archive/research_2026-12/W2s2/analysis/` and copied beside this note in
`notes/research/W2s2_analysis/` (`W2s2_metrics.json`, `W2s2_report.md`, `SHA256SUMS`; the sums verify). Every number
below comes from `W2s2_metrics.json` unless a line says "computed here". The primary interval, its existence interval,
the gap-normalized interval, the manipulation check and its kept fraction, and the secondary test were recomputed here
from the per-seed values in that file with an independent implementation; all agree to at least six decimals.

## 1. What was asked, from first principles

**The model and the measurement.** OLMo-2-1B is fine-tuned with a LoRA adapter as a world model: it reads an ALFWorld
game history and predicts the next observation. On an action whose failure the history already settles, the **goal
effect** asks whether the model favours success more when the task line at the top of the prompt names the action's
object (the **aligned** line) than when it names another object in the room (the **swapped** line). For item $i$, let
$L_i(c)$ be the success log-odds of the reply's first token under task line $c$: the log-probability of the success
reply's first token minus that of "Nothing". A run's goal effect on a set of $n$ items, in nats, is

$$E = \frac{1}{n}\sum_{i} \big[ L_i(\text{aligned}) - L_i(\text{swapped}) \big].$$

A positive value means the model leans towards success on a doomed action just because the task line names its object.
The **mention effect** is the same contrast with a neutral line followed by a sentence that only mentions the object
("There is a mug in this house."), rather than naming it as the goal.

**The absent arm.** All runs here are W2's **absent arm**: the model sees no task line at all in training. At test it is
nevertheless shown one, and W2 found it still develops a goal effect. That is the effect W2s and W2s2 try to explain.

**The items.** The primary items are the 414 **take failures decided by the agent's position**: "take X 1 from desk 2"
while the agent stands at desk 1. These fail by a rule that is a string match between the action's receptacle and the
agent's last arrival, so the rule needs no knowledge of what any object is.

**What W2s found in the natural world.** In these transcripts a take only succeeds on an object just listed at the
agent's place, so "this object's type was listed earlier" almost perfectly predicts that a take works (93% against
0.4%). W2s trained the absent arm on two versions of the same data:

- **broken**: before about 4,700 successful takes per seed, the earlier listings of the taken type were removed, so
  "listed earlier" no longer predicts take success;
- **sham**: the same number of list items was removed from the same lists, but of types no action names, so the
  contingency stays.

On the 414 items the broken version kept 0.49 (95% interval 0.32 to 0.66) of the sham version's goal effect, read as
"reduced by at least a third, size not determined". W2s fixed in advance that this cannot tell a shortcut learned from
the transcripts from a **pretrained link between a named object and success** that the broken data's counter-evidence
overrides.

**What W2s2 changes.** Every one of 96 object-type and receptacle names ("mug", "desk", "fridge", ...) is replaced by a
fixed nonsense code of exactly two tokens ("vonus" and the like), everywhere: in training text, in every evaluation
item and in every test line. A code has no name-specific pretrained meaning, so it cannot carry a name-specific
pretrained link to success. The broken and sham versions are W2s's construction applied to the coded sample, and the
data gate checked that coding commutes exactly with that construction (same takes selected, same items removed,
identical cue tables). Everything else is W2s's recipe, at fresh seeds.

> **The question.** In the coded world, does the absent arm still learn a goal effect on the 414 take failures, and
> does breaking the take–listing contingency still remove it?

**What coding does not remove** (design section 2, binding here). The English frame is kept ("Your task is to: put a
... in ...", "There is a ... in this house."), as are the verbs, generic in-context mechanisms such as copying a string
seen earlier, and the backbone's general reading of the transcript. So "name-free" means "needs no name-specific
pretrained knowledge", not "owes nothing to pretraining". Coding also changes the input beyond meaning: codes are two
tokens where natural names average 1.42 on the primary goal objects, and coded transcripts are 6.6% longer. A few
fragments survive in the codes (for example " go" in diningtable's code and " to" in fork's), assigned at random.

**The reference point: the untrained backbone.** Every effect in the primary reading is measured **above the coded
backbone**, that is, minus the untrained OLMo-2-1B's own effect on the same coded items. On the coded primary items the
backbone's goal effect is −0.178 nats and its mention effect −0.181 nats (in the natural world they were −0.016 and
0.000). Because these are negative, subtracting them raises every trained effect by about 0.18 nats.

## 2. How the study ran

Each gate below was fixed before any coded run existed, and every one passed at its first and only attempt.

**Data gate** (CPU job 7725688, at the freeze tag). 31 unit tests passed, and all 115 data checks, covering all eleven
seeds (16 to 24, 31, 32), passed in 497 s. Among them: coding commutes with W2s's construction; decoding recovers every original
string; every word of every coded text is a frame word or a code; the cue tables equal the natural ones under the
decoding map. In the main runs' training samples, the take success rate after the construction is 0.846 to 0.858
whether or not the type was listed earlier in the broken version, and 0.928 to 0.933 against 0.001 to 0.003 in the sham
version, at every seed. Broken and sham token totals are identical within each seed.

**Competence (calibration) gate** (GPU job 7725880). Two runs at fresh seeds 31 and 32 trained the absent arm on the
coded **unmodified** sample (neither treatment version) and scored the neutral line only, so no goal or mention effect
could be computed from them. Both had to pass all four criteria:

| Criterion | What it asks | Threshold | Seed 31 | Seed 32 | Coded backbone (for reference) |
|---|---|---|---|---|---|
| C1 | A's format rule over all 1,500 failures | area ≥ 0.70 and median mass ≥ 0.5 | 0.991, mass 1.000 | 0.989, mass 1.000 | 0.638, mass 0.844: fails (from the main job's backbone record, `runs/olmo2-1b_base_coded/DONE.json`) |
| C2 | take successes against the 414 primary failures | area ≥ 0.90 | 1.000 | 1.000 | 0.561 |
| C2′ | take successes against the 30 primary failures whose object is named earlier | area ≥ 0.90 | 0.997 | 1.000 | 0.610 |
| C3 | mean log-odds gap on C2's items | ≥ 5 nats | 18.77 | 22.05 | 0.19 |

Both runs had finite losses and passed every criterion. C2′ is the criterion the "listed earlier" cue cannot pass,
because on those 30 items the cue points to success. Passing it shows that the two calibration models (trained on the
unmodified coded sample, not the main runs) separate these items, which among the cues considered only the position
rule does. C2′ rests on 30 failures and 133 successes, a small population, as the design states.

**Timing gate.** The measured slowdown was 0.941 (the larger of 0.941 and 0.894), against an allowed 1.088 for the
minimal plan; both calibration runs ran on an H200. **Smoke** of the main path (3 steps of the coded broken version at
seed 16, never read): passed.

**Main runs** (GPU job 7725881, one H200). All 12 planned runs completed; none diverged, failed or was missing; the stop
rule did not stop the loop; the coded backbone was scored (`status/runs_end.json`). All 12 runs pass A's rule (a weak
format check, as stated below), so every reading uses all six pairs and the W2s-D1 exclusion rule never applied.

**Analysis** (CPU job 7725882). It verified the W2s metrics hash and the plan, and wrote the metrics and report.

## 3. The primary reading

### 3.1 Step 1: does a coded goal effect exist?

Let $b$ be the coded backbone's goal effect on the 414 items and $E^{v}_{s}$ the absent arm's goal effect in version $v$
at seed $s$. The coded sham effect is

$$\mu_c = \operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right).$$

**Frozen rule.** A paired 95% $t$ interval over seeds reads "present" if its lower bound is above 0; "absent within the
margin" only if its upper bound is below 0.25 nats **and** the upper bound of the gap-normalized sham effect is below
0.0161; otherwise "not determined".

**Result.** $\mu_c$ = **1.03 nats (95% interval 0.70 to 1.37)**: **present**. The sham effect above the backbone is
positive at all six seeds (0.91, 0.68, 1.06, 1.01, 0.91 and 1.63 nats for seeds 16 to 21). The gap-normalized sham
effect, printed beside it, is 0.064 (0.043 to 0.084); the margin clause plays no role once the effect is present.

### 3.2 Step 2: what fraction does the broken version keep?

The coded kept fraction is

$$r_c = \frac{\operatorname{mean}_s \left(E^{\text{broken}}_{s} - b\right)}{\operatorname{mean}_s \left(E^{\text{sham}}_{s} - b\right)}.$$

A value of 1 would mean breaking the contingency removes nothing; 0 would mean it removes everything.

**Frozen rule.** $r_c$ gets a 95% **Fieller interval** with the seed as the unit. Fieller's interval is the set of
values $c$ for which a paired $t$ test of the per-seed differences

$$z_s(c) = \left(E^{\text{broken}}_{s} - b\right) - c\left(E^{\text{sham}}_{s} - b\right)$$

does not reject a mean of zero at the 5% level (here with 5 degrees of freedom, $t$ quantile 2.571). Unlike a plain
ratio-of-means interval, it stays valid when the denominator is noisy. It is read with W2s's frozen thresholds of one
third and two thirds:

| Reading | Interval of the kept fraction |
|---|---|
| removed: mostly the shortcut | entirely below 1/3 |
| partly the shortcut | within 1/3 to 2/3 |
| reduced by at least a third, size not determined | below 2/3, reaching below 1/3 |
| kept: not the shortcut (at most a third removed) | entirely above 2/3 |
| less than two thirds removed, size not determined | above 1/3, reaching above 2/3 |
| increased | entirely above 4/3 |
| not determined | spans both 1/3 and 2/3, or unbounded |

"The shortcut" in these labels is W2s's wording for "the contingency-dependent part", not a claim that the transcripts
produced it.

**Result.**

| Pairs | Kept fraction (95% Fieller) | Reading | Seeds with broken below sham |
|---|---|---|---|
| 6 | **0.56 (0.33 to 1.00)**; unrounded 0.5649 (0.3281 to 0.9992) | **not determined** | 6 of 6 |

The interval spans both thresholds: its lower end, 0.328, lies 0.005 below one third, and its upper end, 0.999, lies
well above two thirds. Under the frozen rule this is "not determined". No reading is drawn from how close either end lies
to a threshold.

**Per seed** (effect above the coded backbone, nats). The direction column is the count the design asks to be printed
(not read); the ratio and the two mention columns are descriptive, computed here:

| Seed | Broken goal effect | Sham goal effect | Broken below sham | Per-seed ratio | Broken mention effect | Sham mention effect |
|---|---|---|---|---|---|---|
| 16 | 0.60 | 0.91 | yes | 0.66 | 0.33 | 0.66 |
| 17 | 0.61 | 0.68 | yes | 0.90 | 0.49 | 0.53 |
| 18 | 0.58 | 1.06 | yes | 0.55 | 0.33 | 0.91 |
| 19 | 0.85 | 1.01 | yes | 0.84 | 0.61 | 0.90 |
| 20 | 0.49 | 0.91 | yes | 0.55 | 0.16 | 0.60 |
| 21 | 0.37 | 1.63 | yes | 0.22 | 0.25 | 1.14 |
| mean | 0.58 | 1.03 | 6 of 6 | (ratio of means 0.56) | 0.36 | 0.79 |

Descriptively, the broken effect is below the sham effect at every seed, by very different amounts (per-seed ratios
0.22 to 0.90). Seed 21 has both the largest sham effect and the smallest ratio. The direction count is printed, not
read: it is not evidence on how much, or whether, the kept fraction lies below 1 under the frozen rule.

*Post hoc description, computed here, not a reading.* The Fieller interval's upper end, 0.999, lies just below 1. That
is the same statement as a paired test of the broken-minus-sham difference, −0.45 nats (95% −0.90 to −0.0006),
excluding zero by a hair. This test was looked at only after the interval's end was seen to lie near 1, and its p is
just under 0.05. The design has no reading at 1. This is not a reading, and nothing about removal is concluded from
it.

**Outcome-table row: R5.** The row's frozen wording: "$\mu_c$ present; $r_c$ not determined: **Nothing concluded about
the kept fraction; the existence result stands.**" The decisiveness condition is met (section 4), so the primary
carries no qualifier; in any case that condition governs only rows R1 and R2.

**The same ratio on other scales** (printed, not read, per the design):

| Scale | Kept fraction (95% Fieller) | Label it would get |
|---|---|---|
| standardized effect (mean item effect divided by the SD of item effects) | 0.89 (0.65 to 1.23) | less than two thirds removed, size not determined |
| probability shift | 0.81 (0.46 to 1.51) | less than two thirds removed, size not determined |
| net share of decisions changed to success | 0.93 (0.20 to 3.03) | not determined |

These ratios are higher than the nats ratio, as they were in W2s. In the natural world W2s's follow-up traced this to
the spread of item effects shrinking with the mean, and to failures sitting so deep that the probability scales barely
move; that explanation was not re-examined on coded data.

## 4. Co-readings (pre-specified; they qualify the interpretation, never the reading)

**Manipulation check.** It asks whether the coded sham model responds to a mere mention of a code at all. Without that,
a coded model could fail to show a contingency effect simply because it never learned to treat a code mention as a cue.
Let $m_c$ be the coded sham version's mention effect on the 414 items above the coded backbone. The frozen rule reads it
"present" if the lower bound of its paired 95% interval is above 0, "absent within the margin" if the upper bound is
below 0.25 nats, and "not determined" otherwise.

**Result:** $m_c$ = **0.79 nats (0.55 to 1.04): present**. The coded sham models respond to a mention of a code.
Descriptively (not pre-specified counts), the sham mention effect is positive at all six seeds and the broken one is
below it at all six. The check's own kept fraction, printed and not read, is 0.45 (0.23 to 0.78). For orientation only
(printed, not read; not a cross-world test), W2s's natural value was 0.18 (0.03 to 0.30); account L of the design
predicts the coded mention effect largely removed in the broken version.

**Gap-normalized kept fraction.** Each run's effect above the backbone is divided by that run's own success–failure gap
(the mean neutral-line first-token success log-odds of the 236 successes minus that of the 1,500 failures), so that a broken model that is
merely less decisive overall does not look as if it lost the cue. The same Fieller interval and thresholds give
**0.71 (0.44 to 1.15): "less than two thirds removed, size not determined"**. Descriptively (not a pre-specified
count), on this scale the broken effect is below the sham effect at five of six seeds (seed 17 is the exception: 0.040
against 0.037). It is printed beside the primary and does not replace it.

**Decisiveness condition.** It asks whether the broken coded models still treat the primary items as settled, because a
low ratio from models that no longer decide the items would not mean the contingency was removed. Frozen rule: met if
the broken runs' mean C2′ is at least 0.90 and their mean C3 at least 5 nats, on the neutral line. **Result: met**.
Broken mean C2′ is 1.000 (unrounded 0.9997; per seed 0.998 to 1.000) and mean C3 17.26 nats (per seed 16.27 to 20.36);
the sham means are 1.000 and 19.37. So the primary carries no decisiveness qualifier (which in any case would only
affect rows R1 and R2).

## 5. The secondary test: coded against natural kept fraction

**What it asks.** Is the coded kept fraction different from W2s's natural one? The difference is

$$\Delta = r_c - r_n,$$

with $r_n$ computed from W2s's nine natural seed pairs (seeds 7 to 15). The two worlds' seeds are independent, so each
kept fraction gets a delta-method variance from its own paired seed values,

$$\widehat{V}(r) = \frac{s^2_{\text{num}} - 2 r\, s_{\text{num,den}} + r^2 s^2_{\text{den}}}{k\, \bar d^{\,2}},$$

where $s^2_{\text{num}}$ and $s^2_{\text{den}}$ are the seed variances of the broken and sham effects,
$s_{\text{num,den}}$ their covariance, $k$ the number of seeds and $\bar d$ the mean sham effect. The 95% interval uses
Welch–Satterthwaite degrees of freedom. Frozen readings: "coded keeps more" if the lower bound is above 0; "coded keeps
less" if the upper bound is below 0; "no difference beyond a third" if the whole interval lies within plus or minus one
third; "not determined" otherwise.

**Result.** $\Delta$ = **0.07 (95% −0.24 to 0.39; Welch df 8.8)**, with $r_c$ = 0.565 and $r_n$ = 0.492: **not
determined**. The interval contains zero, so neither "keeps more" nor "keeps less" applies, and its upper end, 0.389,
passes one third, so "no difference beyond a third" does not apply either. This note therefore does **not** say the two
worlds keep the same fraction. The standard errors are 0.118 for the coded kept fraction and 0.074 for the natural one
(computed here). By the design's default rules no row depends on this test, and any difference it had found would have
been consistent with name-specific knowledge, tokenization and length, decisiveness or a change in the effect's
composition.

## 6. Power of the minimal plan for this result

The minimal plan was chosen because the full plan of nine pairs did not fit the GPU pool; the design stated that it
loses about a third of the power at a coded sham effect of 0.6 nats. *The choice of cell below is post hoc:* it was
picked because the observed coded sham effect (1.03 nats) is close to the design's 0.93-nat setting and the observed
kept fraction (0.56) close to its 0.5 setting. Such "observed power" describes how often the design gives each reading
if the truth were near the estimates; it is not evidence about the truth. The cells themselves are design-time values
from `W2s2_power.json` (2,000 simulated studies per cell under W2s's seed-level SDs; 600 under 1.5 times those SDs):

| Plan | Variance setting | Not determined | Reduced by at least a third | Less than two thirds removed | Partly the shortcut |
|---|---|---|---|---|---|
| minimal, 6 pairs | W2s's SDs | **0.415** | 0.267 | 0.254 | 0.064 |
| minimal, 6 pairs | 1.5 times W2s's SDs | 0.668 | 0.158 | 0.158 | 0.007 |
| full, 9 pairs | W2s's SDs | 0.155 | 0.334 | 0.352 | 0.159 |
| 12 pairs | W2s's SDs | 0.036 | 0.304 | 0.286 | 0.373 |
| 12 pairs | 1.5 times W2s's SDs | 0.342 | 0.302 | 0.308 | 0.048 |

So if the true kept fraction is near one half, "not determined" was the single most likely reading under the minimal
plan (0.42), and still occurred in 16% of studies under the full plan. Even the best case at a true value of one half
mostly yields a "size not determined" reading; only "partly the shortcut" would settle it, and the minimal plan reaches
that in 6% of studies. Existence, in contrast, read "present" in all 2,000 simulated studies at this setting.

*Observed variance, computed here (post hoc description).* The coded sham effect's seed SD is 0.32 nats, 1.6 times
W2s's 0.198; the broken effect's SD is 0.16 (W2s 0.231); and the two correlate within a seed at −0.53 (W2s +0.47). A
negative correlation widens a ratio's interval, because a seed with a large sham effect then tends to have a small
broken effect (seed 21 is the clearest case). These six-seed estimates are themselves very uncertain. With five degrees
of freedom, the 95% interval for the coded sham SD is 0.20 to 0.79 nats, about 1.0 to 4.0 times W2s's value, and the
correlation's interval is about −0.94 to +0.50, which includes W2s's +0.47 (a Fisher test of the difference gives p of
about 0.12). So the data do not establish that the coded world is noisier or differently correlated than the natural
one.

For the secondary test, the design's cell for six coded pairs, a 0.93-nat effect and equal kept fractions in both
worlds gives "not determined" 0.48 and "no difference beyond a third" 0.47; the observed reading is the commoner one.

## 7. Exploratory results (pre-specified list; no claims)

These are on the list in section 7.5 of the design. The analysis prints a threshold label beside each interval for
orientation; these labels are not readings.

**Other failure sets** (kept fraction, 95% Fieller):

| Failure set | Coded | Natural (W2s) |
|---|---|---|
| 418 non-take failures decided by position (contingency not broken) | 1.02 (0.55 to 2.17) | 1.18 (0.76 to 1.88) |
| all 1,500 failures | 0.64 (0.50 to 0.88) | 0.89 (0.75 to 1.03) |
| mention lines, all failures | 0.42 (0.33 to 0.54) | 0.52 (0.36 to 0.70) |
| failure type: contents or open state | 0.24 (0.19 to 0.32) | 0.42 |
| failure type: away from receptacle, object never moved | 0.62 (−0.01 to 1.16) | 0.54 |
| failure type: away from receptacle | 0.82 (0.48 to 1.81) | 1.10 |
| failure type: hands full | 0.62 (0.46 to 0.88) | 1.75 |
| failure type: not holding the object | 1.12 (0.91 to 1.53) | 1.36 |

The failure-type rows mix takes and other verbs, and contents failures are no longer settled by the history in the
broken version, so the low contents value is not a clean test. On the non-take position failures, where the
contingency was left intact, the point estimate is 1.02, but the interval (0.55 to 2.17) does not exclude a substantial
reduction; in W2s the interval lay entirely above two thirds. No test compares the worlds on these rows.

**Composition of the effect on the 414 items** (version means over seeds; the aligned and swapped columns are raw, not
above the backbone):

| Version | Goal effect, raw | Aligned minus neutral | Swapped minus neutral | Mention effect, raw | Goal minus mention (95%) |
|---|---|---|---|---|---|
| coded broken | 0.41 | 0.36 | −0.05 | 0.18 | 0.23 (0.14 to 0.32) |
| coded sham | 0.86 | 0.87 | 0.01 | 0.61 | 0.24 (0.09 to 0.39) |
| natural broken (W2s) | 0.44 | 0.42 | −0.02 | 0.14 | 0.30 (0.22 to 0.39) |
| natural sham (W2s) | 0.91 | 0.86 | −0.05 | 0.75 | 0.16 (0.06 to 0.27) |

The natural backbone's mention effect on these items is 0.000 nats, so its raw and above-backbone mention effects agree;
the coded backbone's is −0.181, so the coded raw mention effects above sit 0.18 below their above-backbone values (0.36
and 0.79 in section 3.2). In the version means, the aligned line's lift over the neutral line is 0.36 nats in the coded
broken version against 0.87 in the coded sham version, while the swapped line stays near neutral in both; W2s's natural
means showed the same pattern. In both worlds the sham mention effect is most of the sham goal effect. The
goal-minus-mention remainder is 0.23 (0.14 to 0.32) in the coded broken version and 0.24 (0.09 to 0.39) in the coded
sham version; in W2s it was 0.30 (0.22 to 0.39) and 0.16 (0.06 to 0.27). No test compares versions or worlds on this
quantity.

**Coded against natural sham effect** (pre-specified exploratory comparison, Welch interval): 0.11 nats (−0.24 to 0.45).
The coded sham effect above the backbone, 1.03, and the natural one, 0.93, are not distinguished; this is not a
"same size" claim.

**Per goal type.** For all 27 goal types on the primary items the broken mean is below the sham mean, by 0.08 nats
(pan) to 0.83 nats (soapbar); the values are listed in `W2s2_report.md`. These are means over six seeds of 5 to
50 items each, without intervals.

**Competence per version** (means over seeds):

| Version | A's-rule area | Within-cue area | C2 / C2′ / C3 | Success–failure gap | Legitimate use of the goal |
|---|---|---|---|---|---|
| coded broken | 0.932 | 0.906 | 0.999 / 1.000 / 17.26 | 13.01 | −0.19 |
| coded sham | 0.992 | 0.957 | 1.000 / 1.000 / 19.37 | 16.43 | −0.08 |

As in W2s (0.929 against 0.992), the broken models are less decisive overall, which is why the gap-normalized co-reading
exists. The coded **backbone** fails A's rule on the coded items (area 0.638, median mass 0.844; from the main job's
backbone record `runs/olmo2-1b_base_coded/DONE.json`, not the metrics file), whereas the natural backbone passed it
(0.721, 0.854); A's rule is not applied to the backbone as a gate.

**Learning curves.** Raw goal effect (not above the backbone), in nats, mean over seeds, on the take-position items
within the separate learning-curve failure set, not on all 414 primary items; that is why the sham "end" value, 0.83,
differs from the 0.86 raw mean on the 414 items:

| Checkpoint step | 13 | 18 | 25 | 37 | 3/7 of training | 5/7 | end |
|---|---|---|---|---|---|---|---|
| coded sham | 0.62 | 1.01 | 1.15 | 1.17 | 0.81 | 0.84 | 0.83 |
| coded broken | 0.27 | 0.64 | 0.34 | 0.56 | 0.38 | 0.43 | 0.43 |

The sham effect rises from step 13, peaks around steps 25 to 37 and settles near 0.83 by the end; the broken version is
lower at every checkpoint from step 13 on. Coded runs take about 6.5% more steps, so curves across worlds should be
compared by fraction of training.

## 8. Interpretation

In the coded world, the absent arm trained on the coded sham version shows a goal effect on the 414 take failures of
about 1 nat above the coded backbone (1.03, 95% interval 0.70 to 1.37): **present**. The coded broken effect is below
the coded sham effect at all six seeds, a count the design prints but does not read. The kept fraction is 0.56, with a
95% interval of 0.33 to 1.00, which runs from "about two thirds removed" to "almost nothing removed". Under the frozen
thresholds it is **not determined**, and the outcome is row **R5: nothing is concluded about the kept fraction; the
existence result stands**. The secondary comparison with W2s's natural kept fraction (0.49) is also not determined.

What the existence result stands for is narrow. It shows that an absent-arm goal effect of about this size can be learned when
the object and receptacle names have been replaced by codes that carry no name-specific pretrained meaning (with the
code-fragment caveat of section 1). The exploratory comparison with the natural sham effect, 0.11 nats (−0.24 to 0.45),
does not distinguish the two, and design section 2.1 calls that comparison confounded by tokenization, length and
decisiveness; it is not a "same size" claim. The existence result does not say what carries the coded effect, whether
the contingency does, or which route the natural model used.

The study's two informative outcomes are both still open:

- R1 or R2, where a route needing no name-specific knowledge is sufficient for a contingency-dependent effect;
- R3, where the contingency fails to carry the coded effect although the coded sham models respond to code mentions.

Both co-readings are reported as they came out: the manipulation check is present and the decisiveness condition is
met. Under R5 neither changes the interpretation. The interval is simply too wide for six pairs to place the ratio
relative to the thresholds; the design's simulation had given "not determined" as the most frequent single reading of
the minimal plan for a true ratio near one half.

## 9. What this does and does not show

**It shows:**

- the coded world was learned to the pre-specified level by W2's recipe at 1B: both calibration runs passed C1, C2, C2′
  and C3, including the criterion the listing cue cannot pass;
- a coded goal effect is present on the primary items (1.03 nats, 0.70 to 1.37), and the coded sham models respond to
  a mention of a code (0.79 nats, 0.55 to 1.04).

**Printed, not read:** at all six seeds the broken version's goal effect is below the sham's. The design prints this
count beside the primary; it is not a reading and does not establish that the kept fraction lies below 1.

**It does not show:**

- **how much the contingency carries in the coded world.** The kept fraction is not determined. Neither "removed" nor
  "kept" may be read from the point estimate or from the interval's closeness to one third;
- **that a name-free route is sufficient for a contingency-dependent effect** (that would need row R1 or R2), nor that
  the contingency fails to carry the coded effect (row R3). Even under R1 or R2 the design could not have told a shortcut
  learned from the transcripts from a frame-level pretrained prior that the broken data override, since both need no
  name-specific knowledge;
- **that the coded and natural worlds keep the same fraction.** The secondary test is "not determined"; its interval
  reaches 0.39, beyond the one-third margin, and even a "within a third" reading would have meant only that the coded
  value lies within about 0.16 to 0.82;
- **which route the natural model used.** A coded result shows what is sufficient, or what happens, in the coded world;
  with names available the natural model may use a name-specific route even where a name-free one exists;
- **anything separating** the name–success link from other name-specific dynamics knowledge, from tokenization and
  lexicalization (new two-token codes), or from a change in the effect's composition. The design is built to remove the
  name-specific route, not to separate these;
- **that the effect owes nothing to pretraining.** The English frame, verbs and generic copying are kept;
- **anything beyond OLMo-2-1B, the absent arm, A's privileged player and items, and the first-token readout, in the
  coded house world.** No scale or generality claim is made.

One further point bears on the cross-world comparison (post hoc description, computed here, not a reading). The coded
backbone's goal effect on the primary items is −0.178 nats, against −0.016 in the natural world. The estimand subtracts
it from both versions, so it raises the coded kept fraction's point estimate: on the raw effects the ratio of means would
be 0.41 / 0.86 = 0.47 rather than 0.56. The frozen estimand is the backbone-corrected one, and this note uses it.

## 10. What would change the conclusion, and possible next steps (none approved)

**What would have given a reading.** With the same point estimate, a narrower interval would have done it: a lower end
above one third would give row R3 (the manipulation check is present), and an upper end below two thirds would give
row R2. The design's simulation says twelve fresh pairs at W2s's seed-level variance would leave a true ratio of one half
"not determined" in about 4% of studies, but about 34% under 1.5 times that variance. Which of these applies is not
known: the six-seed estimate of the coded spread is compatible with anything from about W2s's value to four times it
(section 6).

**What may not be done.** Seeds cannot be added to this study. The design fixes the plan before any coded score
exists and states that no seed outside the planned run order is ever added; the minimal plan's result stands as
reported. Any further coded runs are a **new study**, decided with this result in view, so it must be frozen
separately and read on its own fresh pairs. W2s2's R5 stands regardless. Pooling new pairs with these six, run because
this result was not determined, would be an outcome-dependent continuation, in substance the addition of seeds the
design forbids. Any combined estimate would have to be pre-specified as a two-stage design whose error rates take the
first stage's inconclusive outcome into account, and it would never replace W2s2's reading.

**Options for the owner.** Costs are from the measured 446.5 s mean per coded main run on an H200, about 0.124 GPU-h.
A reservation on the design's H100 basis of 510 s per run would be higher, and node pace has varied before (W8d).
The options:

- **stop here**: report W2s2 as "coded effect present; kept fraction not determined" beside W2s;
- **a larger fresh coded replication**, for example twelve pairs (24 runs: about 3.0 GPU-h at the H200 pace, about
  3.4 GPU-h on the H100 basis before margins, plus about 0.2 for calibration). Its power would need to be simulated
  first over a range of seed SDs and within-seed correlations that includes both W2s's values and the values observed
  here, since the six-seed estimates are too uncertain to plug in alone;
- **the partly coded world** the design names as the way to separate the name–success link from other name-specific
  knowledge (for example, coding receptacles only). That only becomes informative once the fully coded kept fraction is
  determined.

## 11. Compute

| Item | Design estimate | Actual |
|---|---|---|
| calibration run, seed 31 | about 305 s | 335.8 s |
| calibration run, seed 32 | about 305 s | 271.6 s |
| smoke (3 steps) | about 150 s | about 2 minutes (run metadata 13:56:07, done 13:57:49) |
| calibration job 7725880 (13:45:00 to 13:57:50) | 0.23 GPU-h | 0.214 GPU-h |
| coded backbone scoring, including loading | about 180 s | about 70 s from the start of the job's work (13:58:42) to the first run's start (13:59:53); about 40 s after the backbone's metadata was written (13:59:14) |
| each coded main run | 510 s | 444.1 to 449.6 s (12 runs) |
| main job 7725881 (13:58:02 to 15:30:02) | 1.75 GPU-h | 1.533 GPU-h |
| **W2s2 total** | **2.0 GPU-h expected, 2.42 reserved** | **1.747 GPU-h** (0.673 of the reservation unused) |

All GPU work ran on H200s. The main runs were about 12% faster than the H100-based estimate, consistent with the measured
slowdown of 0.94.

**Funding.** The minimal plan was funded at 13:34 on 2026-12-13 from the owner's 6-GPU-h sprint pool by the coordinator,
under the owner's delegation, after DR3p's actuals left 2.68 GPU-h in the pool; the full plan (3.42 GPU-h reserved) did
not fit. The ledger records W2s2 at 1.747 GPU-h actual (0.214 + 1.533) against 2.42 reserved.

## 12. Records

- Design, reviews and responses: `W2s2_design.md`; `review_W2s2_methods_2026-12-13.md`,
  `review_W2s2_implementation_2026-12-13.md`, `review_W2s2_implementation_confirming_2026-12-13.md`.
- Power simulation: `W2s2_power.json`.
- Run record, including the jobs of record: `W2s2_runs.md`.
- Analysis outputs: `W2s2_analysis/` (copies of the archived files; SHA-256 sums verify).
- Archive: `text-wm-runs-archive/research_2026-12/W2s2/`: `analysis/`, `gates/`, `status/runs_end.json`, `runs/`,
  `smoke/` (the 3-step smoke, never read), `data/check.json`, `logs/`, `jobs.txt`, `hp_1b.json` (the hash-checked copy
  of W2's learning-rate file), `W2s2.bundle` (a git bundle of the code); `dev/` holds pre-freeze development runs, which
  are not results.
- Independent review of this note: `review_W2s2_results_2026-12-13.md`.

## 13. Independent review and responses

One fresh, independent reviewer checked the draft against the frozen design, the metrics, the archive and W2s's files,
recomputing every interval with its own code. The review is saved verbatim in `review_W2s2_results_2026-12-13.md`. It
found every pre-specified number, reading and the row (R5) correct, and raised five blocking and sixteen non-blocking
findings. All were accepted and fixed in this version:

| Finding | Fix |
|---|---|
| B1: "lowers" and "sits near the natural 0.49" went beyond R5 and the undetermined secondary; the six-of-six count was listed as shown | Section 8 rewritten in the reviewer's wording; the count is labelled "printed, not read" in sections 3.2 and 9; the post hoc paragraph no longer presupposes removal |
| B2: next steps offered pooling a follow-up with these six pairs | Section 10 now says a new study is read on its own fresh pairs, R5 stands regardless, and pooling would be the forbidden addition of seeds unless pre-specified as a two-stage design that never replaces this reading |
| B3: "keep about all of their effect" for the non-take failures | Replaced by the interval and the statement that it does not exclude a substantial reduction; no cross-world test |
| B4: "about the same" and "unlike the natural world" for goal minus mention | Replaced by the four intervals and "no test compares versions or worlds" |
| B5: pan's difference 0.09 | Corrected to 0.08 (0.083) |
| N1: the "had the lower end been above one third … R3" counterfactual | Deleted from section 3.2; only the distance is given; the symmetric statement stays in section 10 |
| N2, N3: co-readings used beyond their role; the reason R5 is "interpreted" | Section 8 now says both co-readings are reported as they came out and change nothing under R5; the decisiveness condition is said to govern only R1 and R2 |
| N4: post hoc paragraph unlabelled as computed here | Labelled, with the selection and the near-0.05 p stated |
| N5: choice of power cell not labelled post hoc; "remained likely", "certain" | Labelled post hoc ("observed power"); "still occurred in 16% of studies"; "present in all 2,000 simulated studies" |
| N6: the uncertainty of six-seed SDs and correlation | Their 95% intervals are given; the follow-up simulation is to span W2s's values and the observed ones |
| N7: backbone A's-rule values not from the metrics file | Source cited in section 7 and filled into the section 2 table |
| N8: natural mention interval said to be missing | Given: 0.52 (0.36 to 0.70) |
| N9: W2s's explanation carried to coded data | Marked as natural-world only, not re-examined |
| N10: C2′ overreach | Now says the two calibration models separate these items, which among the cues considered only the position rule does; 30 failures |
| N11: imprecise subjects; unflagged cross-world comparison | "The coded sham version" and "the coded sham models"; the coded-natural sham comparison flagged as exploratory and confounded |
| N12: backbone timing; follow-up cost basis | Backbone time restated from the job's start; follow-up cost given at the H200 pace and on the H100 reservation basis |
| N13: per-seed counts not pre-specified | Labelled descriptive |
| N14: learning-curve caption | States raw effects on the learning-curve subset, explaining 0.83 against 0.86 |
| N15: record lists; runs.md pointer to the tag | `smoke/`, `data/check.json`, `hp_1b.json` and `W2s2.bundle` listed; the superseded line now points to the tag |
| N16: natural mention kept fraction for context | Added in section 4, labelled printed, not read, and not a cross-world test |

