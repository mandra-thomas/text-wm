# RR: on failed retries the models register, is the settled goal effect a flat offset or the open twin's coupling carried over? (post hoc, CPU, archived data)

**Status.** Post hoc and exploratory, 2026-12-15. Requested by the coordinator (workstream 7 triage, rank 3; register
K-14 and PC-105). Zero GPU: stored final score files only, read-only from
`text-wm-runs-archive/research_2026-12/` (DR3, B2, FAM, B7Bt). Section 1 is the pre-specification and was committed
before any goal-line (aligned or other) score was read by this analysis. Before writing it I had read only the
neutral-line registration distributions (section 1.6), which carry no goal effect, and the studies' published arm-level
results (for example DR3's per-arm retry effects rp1 +0.46, rph +0.64, r0 −0.02, rmh −0.55, rm1 −0.05 nats). Nothing
here changes any study's frozen reading.

## 1. Pre-specification (committed before computing)

### 1.1 The question

The register says that privileged logging data make a fine-tuned world model's task-line dependence carry over to
failed retries, whose outcome is settled (K-14; B2, B7Bt, FAM), and, for DR3's coupling arms, that spread to settled
retries "is not supported" (DR3x's qualification, about the anti-informed arms). Two different things could produce a
positive goal effect on a failed retry:

- **Failure to register.** The model does not see that the retry is settled, treats it as open, and applies its open
  coupling. This is not generalization to a settled outcome.
- **Carry-over to a registered settled outcome.** The model does register the failure, and the task line still moves
  the prediction. This can take two forms:
  - a *flat offset*: a history-blind shift on the aligned line, the same for every retry (DR3's A4′, or a
    task-conditional base rate, or retry exposure);
  - *pattern spread*: the retry inherits the item-specific coupling of its open twin (DR3's A6, spread of the learned
    conditional).

RR restricts every contrast to failed retries that **both** compared models register strongly, and asks: (i) is there
a settled goal effect beyond the comparator there (the *level*), and (ii) does it follow, item by item, the exact
coupled excess of the retry's open twin (the *pattern*)?

### 1.2 Data and runs

- **DR3** (Qwen3-1.7B-Base, coupling arms, generator LR1): end-of-training `scores_final.jsonl` of arms rp1, rph, rmh,
  rm1 and their comparator r0, seeds 1400 to 1422, on DR3's main probe file. A run enters only if DR3's per-run
  competence record (`DR3/analysis/DR3_metrics.json`, `per_run_competence`) marks it competent; a seed enters a
  contrast only if both runs do. Exact references: `DR3/probes/DR3_refs.json`.
- **Privileged platforms** (generator LR1, arm P against its replay comparator PR at the same seed, on B2's probe file
  `B2/probes/probes.jsonl`): B2 (OLMo-2-0425-1B, seeds 3 to 14), FAM (Qwen3-1.7B-Base, 8 seeds), B7Bt (OLMo-2-1124-7B,
  seeds 3 to 8). Every run with a final score file enters (each study reported its runs competent or stable). Exact
  reference of P: the probe's `obs_P` reference (the privileged player's data probability).
- **Items:** the 150 failed-retry probes of each probe file (`b2_type` retry, set `bal`), each paired with its open
  twin (set `twin`, same `pair`).

### 1.3 Per item and run

With $L(c)$ the model's log-odds of the success reply under task line $c$ (aligned, other, neutral), for retry $s$ and
twin $t$:

$$r = L_t(\text{neu}) - L_s(\text{neu}), \qquad g = L_s(\text{al}) - L_s(\text{ot}).$$

$r$ is the registration (how far the settling failure lowers the neutral-line log-odds against the open twin); $g$ is
the settled goal effect (exact value 0). The twin's exact coupled excess under the arm's data is

$$x = \bigl[\operatorname{logit} p^{\text{arm}}_t(\text{al}) - \operatorname{logit} p^{\text{arm}}_t(\text{ot})\bigr] - \bigl[\operatorname{logit} p^{\text{int}}_t(\text{al}) - \operatorname{logit} p^{\text{int}}_t(\text{ot})\bigr],$$

with $p^{\text{arm}}$ DR3's reference for the arm (DR3) or `obs_P` (privileged platforms) and $p^{\text{int}}$ the
interventional reference. $x$ is exact, not a model score, so it carries no model noise.

### 1.4 Per seed

The **stratum** $S$ of a seed and contrast is the set of retry items with $r \ge 2$ nats in **both** the arm's run and
the comparator's run (the same items for both). A seed with fewer than 20 items in $S$ is excluded from that contrast's
tests. On $S$:

$$\Delta = \frac{1}{|S|}\sum_{i \in S}\bigl[g_i^{\text{arm}} - g_i^{\text{comp}}\bigr] \quad\text{(level)},$$

and $\beta$, the least-squares slope across the items of $S$ of $g_i^{\text{arm}} - g_i^{\text{comp}}$ on $x_i$
(pattern; 1 means the retry carries its twin's full exact excess, 0 a flat offset).

### 1.5 Tests and readings

One-sample $t$ test across seeds of $\Delta$ and of $\beta$, read with DR3p's frozen rule
(`wf.research.dr3p.analysis.reading`: Holm-adjusted $p \le 0.05$ is a difference, negligible if the 90% interval is
inside the margin; "no difference" if the 90% interval is inside the margin; otherwise not determined; seed sign
disagreement named first). At least 4 seeds, else "not computed". As in TG revision 2, a negligible difference counts
as within the margin.

- **Family DR3** (Holm over 8): level and pattern for rp1, rph, rmh, rm1 against r0.
- **Family privileged** (Holm over 6): level and pattern for P against PR on B2, FAM, B7Bt.
- **Margins:** level ±0.25 nats; pattern ±0.15.

**Joint reading per arm or platform.** "Directional" means a non-negligible difference with the coupling's sign
(positive for rp1, rph and P; negative for rmh and rm1).

| Level | Pattern | Reading |
|---|---|---|
| within the margin | any | "no settled goal effect beyond the margin on retries both models register" |
| directional | non-negligible positive | "pattern spread: on retries both models register, the settled goal effect beyond the comparator follows the item-specific coupling of the open twin" |
| directional | within the margin | "flat offset on registered retries (history-blind: exposure or a task-conditional base rate), not the item-specific conditional" |
| directional | not determined | "a settled goal effect on registered retries; its pattern is not determined" |
| difference against the coupling's sign | any | "opposite to the coupling (not predicted)" |
| otherwise | | "not determined" |

**Pre-check of identifiability (reported first, decides nothing).** The SD of $x$ across $S$ items per arm; the
pattern is poorly determined where it is small (DR3x: about 0.16 nats in rm1 and 0.07 in rmh, against 0.37 in rp1).

### 1.6 Descriptive (no reading)

- Registration distributions (already seen, contrast-blind): DR3's runs register almost every retry far above the bar
  (median 8 to 9.5 nats in every arm, nearly all items above 3 nats), so for DR3 the stratum is nearly all 150 items;
  FAM and B7Bt put 83 to 91% of items above 2 nats; B2's 1B models put only about 10% above 2 nats (median 0.9 to
  1.1), so B2's contrasts may be "not computed" at this threshold.
- The same level and pattern at thresholds 1, 3 and 4 nats, and on all items (the latter should reproduce each study's
  published arm-level retry contrast, a pipeline check).
- The probability-scale level on $S$ (aligned minus other predicted success, arm minus comparator).
- For B2, the level and pattern on the items both runs register at $\ln 2$ or more, B2's own registration bar.

### 1.7 What RR cannot show

Exposure and coupling remain confounded at the arm level on the informed side (DR3x): a flat offset could come from
either. A pattern slope is evidence that the learned conditional itself carries over, but it cannot say whether the
model fails to suppress it or partly re-reads the retry as open; registration above 2 nats only bounds the second. Nats
on registered retries can be practically irrelevant in probability. Post hoc throughout; the thresholds are
pre-specified here but were chosen after seeing the registration distributions.

### 1.8 Cost

Reading about 330 score files takes about 20 s on one process; the analysis adds seconds.

## 2. What ran (written after computing)

- Pre-specification, script and five synthetic tests committed at 09c6b66 before the run. The run read the archive
  read-only in 14 s on one local process (`scripts/research/RR_retry_registration.py`); outputs in `RR_out/`
  (`RR_metrics.json` holds every per-seed value, every threshold and every reading; `RR_checks.json` the descriptive
  checks; both in `SHA256SUMS`).
- DR3: 22 seeds enter every contrast (seed 1400's r0 run is not competent in DR3's record). Privileged: B2 12 seeds,
  FAM 8 (seeds 3 to 10), B7Bt 6.
- **Pipeline check** (`scripts/research/RR_checks.py`, descriptive): the all-item P − PR retry contrast, averaged over
  LR1 and LR9, reproduces each study's published value: B2 2.311 (published +2.31), B7Bt 2.300 (+2.30), FAM 0.924
  (+0.92). DR3's all-item rp1 − r0 contrast is +0.409 on 22 seeds (the published per-arm values +0.46 and −0.02 are
  over 23).
- One quick independent check (`RR_check_2026-12-15.md`, saved verbatim) recomputed the privileged levels and slopes
  from the raw files and found two major and six minor points; section 6 lists the responses. Its robustness
  computations were then added to `RR_checks.py` (section 3.3). No deviation from section 1.

## 3. Results

### 3.1 Privileged data (P against its replay comparator PR; LR1; Holm over six)

**Identifiability pre-check.** On the 2-nat stratum the twin's exact excess has an SD of about 2.0 nats across items on
every platform (FAM 1.99, B7Bt 1.95), with a correlation of about −0.5 with history length.

Stratum: failed retries that both the P run and the PR run of the seed register at 2 nats or more.

| Platform | Seeds | Items per seed (mean) | Level, nats (95% interval) | Pattern slope (95% interval) | Level, probability | Joint reading |
|---|---|---|---|---|---|---|
| FAM, Qwen3-1.7B-Base | 8 | 116 | +1.02 (+0.67 to +1.36), 8/8 positive; difference (positive) | +0.27 (+0.20 to +0.34), 8/8; difference (positive) | +0.015 | **pattern spread** |
| B7Bt, OLMo-2-7B | 6 | 120 | +2.18 (+1.75 to +2.61), 6/6; difference (positive) | +0.40 (+0.34 to +0.46), 6/6; difference (positive) | +0.045 | **pattern spread** |
| B2, OLMo-2-1B | 1 of 12 with 20 or more items | 45 | not computed | not computed | | not determined (too few registered items) |

**Pre-specified descriptives.** At 3 nats FAM and B7Bt give the same readings (levels +1.02 and +2.27, slopes 0.30 and
0.36; B7Bt on the 5 seeds that keep at least 20 items). At 4 nats only 41 and 35 items remain per seed and the levels
are "not determined" (+0.74, 6 seeds; +2.37, 4 seeds), while FAM's slope stays a difference (+0.29). B2 at its own,
weak registration bar ($\ln 2$; 9 seeds, about 96 items each; its models' median registration is about 1 nat): level
+2.26 (+1.26 to +3.27), slope +0.78 (+0.71 to +0.84), probability +0.29. On the same items B2's open twins show a P − PR
level of +2.82 and a slope of +0.76, so at this bar the retries carry essentially all of their twins' pattern, which is
also what a partial re-reading of the retry as open would produce. **B2 cannot separate registration failure from
carry-over** and is not used as evidence for either.

**What this says (FAM and B7Bt).** On failed retries that both the privileged and the replayed model register at 2 nats
or more, the privileged model's task-line effect is still larger than the replayed model's (by 1.0 nats in Qwen and 2.2
in OLMo-7B), and it is larger on the retries whose history carries more of the privileged player's coupling. Because
a retry shares its history with its open twin, "follows the twin's exact excess" means "follows the history features
that carry the privileged coupling": the model applies the learned function of the history even where the outcome is
settled and registered. Relative to the open twins on the same items (section 3.3), the retries carry about 40% (FAM)
and 58% (B7Bt) of the twins' slope and 38% and 78% of their level. In probability the carried-over effect is small on
registered items (0.015 and 0.045).

### 3.2 DR3's coupling arms (against the uncoupled arm r0; LR1; Holm over eight)

**Identifiability pre-check: the pattern is not identifiable in DR3.** The twin's exact excess varies little across
items (SD 0.33 nats in rp1, 0.09 in rph, 0.034 in rmh, 0.047 in rm1, against about 2 on the privileged platforms) and is
almost a function of history length (correlation −0.91 to −0.93 in the informed arms, +0.92 in the anti-informed ones).
So DR3's pattern slope is in effect a history-length slope, and the pattern readings below cannot speak to whether the
learned conditional carries over.

DR3's models register nearly every failed retry far above the bar (the stratum holds 149 to 150 of 150 items in every
seed), so the stratified contrasts equal the all-item ones.

| Arm | Level, nats (95% interval), seeds positive | Level reading | Pattern slope (95% interval), seeds positive | Pattern reading | Joint reading |
|---|---|---|---|---|---|
| rp1 | +0.41 (+0.02 to +0.80), 15/22 | seeds disagree in sign; not determined | −1.03 (−1.36 to −0.69), 1/22 | seeds disagree in sign; difference (negative) | not determined |
| rph | +0.65 (+0.39 to +0.91), 19/22 | seeds disagree in sign; difference (positive) | −1.01 (−1.83 to −0.20), 3/22 | seeds disagree in sign; not determined | a settled goal effect on registered retries; its pattern is not determined |
| rmh | −0.54 (−0.73 to −0.35), 1/22 | seeds disagree in sign; difference (negative) | −0.67 (−2.52 to +1.19), 9/22 | seeds disagree in sign; not determined | a settled goal effect on registered retries; its pattern is not determined |
| rm1 | +0.01 (−0.25 to +0.27), 11/22 | seeds disagree in sign; no difference | −0.08 (−1.84 to +1.67), 8/22 | seeds disagree in sign; not determined | no settled goal effect beyond the margin on retries both models register |

Probability-scale levels are all below 0.0001 in absolute value: these retries sit at about −9 nats.

**History length (descriptive).** In rp1 the settled effect beyond r0 rises with the retry's history length (−0.24,
+0.27, +0.46, +0.67, +0.89 nats at lengths 1 to 5, means over seeds) while the twin's exact excess falls (2.09, 1.92,
1.70, 1.52, 1.26); rph shows a flatter rise (+0.41 at length 1, +0.67 to +0.76 at lengths 2 to 5). Holding length
fixed, rp1's slope is +0.08 (95% interval −0.57 to +0.72, 14 of 22 seeds positive): the negative slope is the length
gradient, and within a length the pattern is not determined. In the anti-informed arms the within-length spread of the
twin excess is about 0.02 nats, too small for any slope to mean anything (rm1's within-length slope is +11.7).

**What this says.** In DR3 the mild arms carry a settled effect in the direction of their coupling on retries their
models register at about 9 nats (rph +0.65, rmh −0.54); rm1 shows none beyond ±0.25 nats; rp1's level is not
determined (+0.41, seeds disagreeing). In rp1 and rph the settled effect grows with history length. Whether it follows
the learned conditional cannot be read from these probes. It is practically nil in probability.

### 3.3 Robustness of the privileged pattern (descriptive, added after the check; `RR_checks.json`)

| Platform (stratum) | Retry slope / within length | Twin slope / within length | Retry level / twin level, nats |
|---|---|---|---|
| FAM (2 nats) | 0.27 / 0.22 (8/8 positive) | 0.65 / 0.47 | 1.02 / 2.65 |
| B7Bt (2 nats) | 0.40 / 0.32 (6/6) | 0.69 / 0.49 | 2.18 / 2.80 |
| B2 ($\ln 2$) | 0.78 / 0.65 (9/9) | 0.76 / 0.61 | 2.26 / 2.82 |

The checker also found that adding the twin's interventional neutral log-odds, or both runs' registration, as
covariates leaves the retry slopes at 0.22 to 0.28 (FAM) and 0.30 to 0.39 (B7Bt), and that the replay comparator's own
slope on the twin excess is about 0, so subtracting it does not create the slope. About 15 to 25% of the plain slope is
a history-length gradient.

## 4. What changes (suggested for the next register update; nothing here alters a study's frozen reading)

- **K-14's settled clause can be sharpened for privileged data in Qwen3-1.7B and OLMo-2-7B.** "On failed retries it
  carries over to settled outcomes" holds on retries both the privileged and the replayed model register at 2 nats or
  more, and the carried-over effect follows the history features that carry the privileged coupling (slopes 0.27 and
  0.40, 0.22 and 0.32 within history length; 40% and 58% of the open twins' slopes). So in these two backbones it is
  the learned conditional applied to registered settled outcomes, not a registration failure and not a flat offset. In
  probability it is small on such items (0.015 and 0.045). B2's 1B models register too weakly for this test.
- **DR3's "spread to settled retries is not supported" (fifth update, after DR3x) needs a qualifier.** The mild coupling
  arms carry a settled effect in the coupling's direction on retries their models register at about 9 nats (rph +0.65,
  rmh −0.54 nats; below 0.0001 in probability); rm1 shows none; rp1's is not determined. Whether this offset follows the
  learned conditional is not identifiable on DR3's probes, so the program has no comparison of pattern between the
  coupling family and privileged data.
- **Open question for Paper B:** whether the difference in what carries over between privileged data (whose player's
  whole action choice depends on the layout) and DR's family (which tilts only the goal take, with every action's
  marginal fixed) is real. A probe set with more item-level variation of the coupling at fixed history length would be
  needed; RR cannot test it.

## 5. What RR does not show

Post hoc; thresholds chosen after seeing registration distributions; exposure and coupling are confounded on DR3's
informed side and P − PR is not exposure-matched (B2's PRm control was not used here); a pattern slope shows that the
learned function of the history reaches registered settled outcomes, not why (no suppression or re-reading mechanism
is separated); registration at 2 nats bounds, but does not exclude, a partial re-reading of the retry as open; one
generator (LR1) in the readings; nothing about pretrained models used off the shelf.

## 6. Responses to the independent check (`RR_check_2026-12-15.md`)

| Finding | Response |
|---|---|
| Major 1 (DR3 pattern not identifiable) | Accepted. The pre-check is now reported first in 3.1 and 3.2; 3.2 says DR3's pattern is not identifiable separately from history length and gives rp1's within-length slope; the "does not follow" and "not spread of the learned conditional" sentences and the family contrast in section 4 are removed or marked untested. `RR_checks.py` now covers all four DR3 arms. |
| Major 2 (B2 at ln 2) | Accepted. B2 is reported as unable to separate registration failure from carry-over and removed from the K-14 sharpening. |
| Minor 1 (twin context) | Added (3.1, 3.3). |
| Minor 2 (wording; within-length slopes) | "Follows the history features that carry the privileged coupling" used; within-length slopes reported (3.3). |
| Minor 3 (rp1 level) | "rp1's level is not determined (+0.41)". |
| Minor 4 (self-contradiction) | Reworded ("grows with history length"). |
| Minor 5 (SHA256SUMS) | `RR_checks.json` added. |
| Nits | B7Bt probability 0.045; rph 0.67 to 0.76. |
