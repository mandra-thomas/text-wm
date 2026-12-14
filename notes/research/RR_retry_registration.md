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
  read-only in 14 s on one local process (`scripts/research/RR_retry_registration.py`); outputs and checksums in
  `RR_out/` (`RR_metrics.json` holds every per-seed value, every threshold and every reading).
- DR3: 22 seeds enter every contrast (seed 1400's r0 run is not competent in DR3's record). Privileged: B2 12 seeds,
  FAM 8 (seeds 3 to 10), B7Bt 6.
- **Pipeline check** (`scripts/research/RR_checks.py`, descriptive): the all-item P − PR retry contrast, averaged over
  LR1 and LR9, reproduces each study's published value: B2 2.311 (published +2.31), B7Bt 2.300 (+2.30), FAM 0.924
  (+0.92). DR3's all-item rp1 − r0 contrast is +0.409 on 22 seeds (the published per-arm values +0.46 and −0.02 are
  over 23).
- No deviation from section 1.

## 3. Results

### 3.1 Privileged data (P against its replay comparator PR; LR1; Holm over six)

Stratum: failed retries that both the P run and the PR run of the seed register at 2 nats or more.

| Platform | Seeds | Items per seed (mean) | Level, nats (95% interval) | Pattern slope (95% interval) | Level, probability | Joint reading |
|---|---|---|---|---|---|---|
| FAM, Qwen3-1.7B-Base | 8 | 116 | +1.02 (+0.67 to +1.36), 8/8 positive; difference (positive) | +0.27 (+0.20 to +0.34), 8/8; difference (positive) | +0.015 | **pattern spread** |
| B7Bt, OLMo-2-7B | 6 | 120 | +2.18 (+1.75 to +2.61), 6/6; difference (positive) | +0.40 (+0.34 to +0.46), 6/6; difference (positive) | +0.046 | **pattern spread** |
| B2, OLMo-2-1B | 1 of 12 with 20 or more items | 45 | not computed | not computed | | not determined (too few registered items) |

**Pre-specified descriptives.** At 3 nats FAM and B7Bt give the same readings (levels +1.02 and +2.27, slopes 0.30 and
0.36; B7Bt on the 5 seeds that keep at least 20 items). At 4 nats only 41 and 35 items remain per seed and the levels
are "not determined" (+0.74, 6 seeds; +2.37, 4 seeds), while FAM's slope stays a difference (+0.29). At B2's own
registration bar ($\ln 2$, 9 seeds with at least 20 items, about 96 items each) B2 reads the same way: level +2.26
(+1.26 to +3.27), slope +0.78 (+0.71 to +0.84), probability +0.29.

**What this says.** On the failed retries that both the privileged and the replayed model register, the privileged
model's task-line effect is still larger than the replayed model's (by 1.0 nats in Qwen and 2.2 in OLMo-7B), and it is
larger on exactly the retries whose open twin carries more of the privileged player's coupling: a retry keeps about a
quarter (Qwen) to two fifths (OLMo-7B) of its twin's exact excess, and about three quarters at B2's weaker bar. That is
neither a failure to register (the items are registered by both models) nor a flat history-blind offset (the slope is
far from 0 on every seed). It is the learned conditional of the open case carried over to an outcome the model
registers as settled. In probability the carried-over effect is small on registered items (0.015 and 0.046), because
these items are far below even odds.

### 3.2 DR3's coupling arms (against the uncoupled arm r0; LR1; Holm over eight)

DR3's models register nearly every failed retry far above the bar (the stratum holds 149 to 150 of 150 items in every
seed), so the stratified contrasts equal the all-item ones.

| Arm | Level, nats (95% interval), seeds positive | Level reading | Pattern slope (95% interval), seeds positive | Pattern reading | Joint reading |
|---|---|---|---|---|---|
| rp1 | +0.41 (+0.02 to +0.80), 15/22 | seeds disagree in sign; not determined | −1.03 (−1.36 to −0.69), 1/22 | seeds disagree in sign; difference (negative) | not determined |
| rph | +0.65 (+0.39 to +0.91), 19/22 | seeds disagree in sign; difference (positive) | −1.01 (−1.83 to −0.20), 3/22 | seeds disagree in sign; not determined | a settled goal effect on registered retries; its pattern is not determined |
| rmh | −0.54 (−0.73 to −0.35), 1/22 | seeds disagree in sign; difference (negative) | −0.67 (−2.52 to +1.19), 9/22 | seeds disagree in sign; not determined | a settled goal effect on registered retries; its pattern is not determined |
| rm1 | +0.01 (−0.25 to +0.27), 11/22 | seeds disagree in sign; no difference | −0.08 (−1.84 to +1.67), 8/22 | seeds disagree in sign; not determined | no settled goal effect beyond the margin on retries both models register |

Probability-scale levels are all below 0.0001 in absolute value: these retries sit at about −9 nats.

**The negative pattern slope (descriptive, `RR_checks.json`).** In rp1 the settled effect beyond r0 rises with the
retry's history length (−0.24, +0.27, +0.46, +0.67, +0.89 nats at lengths 1 to 5, means over seeds), while the twin's
exact excess falls with length (2.09, 1.92, 1.70, 1.52, 1.26). The negative slope therefore reflects a history-length
gradient running opposite to the exact coupling, not inheritance of the twin's coupling. rph shows a flatter version
(+0.41 at length 1, +0.66 to +0.76 at lengths 2 to 5).

**What this says.** In DR3 the mild arms carry a settled effect in the direction of their coupling on retries their
models register at about 9 nats (rph +0.65, rmh −0.54), while the strong arms do not show one (rm1 "no difference"
within ±0.25; rp1 not determined, seeds disagreeing). Where a settled effect exists it does not follow the twins'
item-specific coupling; in rp1 it runs against it and grows with history length. This is consistent with DR3x's
history-blind early offset leaving a residue that depends on history length, not with spread of the learned
conditional. It is practically nil in probability.

## 4. What changes (suggested for the next register update; nothing here alters a study's frozen reading)

- **K-14's settled clause can be sharpened for privileged data.** "On failed retries it carries over to settled
  outcomes" holds on retries both the privileged and the replayed model register (at 2 nats or more in Qwen3-1.7B and
  OLMo-2-7B; at $\ln 2$ in OLMo-2-1B), and the carried-over effect follows the open twin's item-specific coupling
  (slopes 0.27, 0.40, 0.78), so it is the learned conditional reaching registered settled outcomes, not a registration
  failure and not a flat offset. In probability it is small on such items (0.015 to 0.05 in Qwen and OLMo-7B).
- **DR3's "spread to settled retries is not supported" (fifth update, after DR3x) needs a qualifier.** The mild coupling
  arms do carry a settled effect, in the coupling's direction, on retries their models register at about 9 nats (rph
  +0.65, rmh −0.54 nats; below 0.0001 in probability); it does not follow the twins' coupling, and the strong arms show
  none (rm1) or an undetermined one (rp1). So the coupling family gives a history-length-dependent offset on
  registered retries, not spread of the learned conditional, while privileged data give the conditional itself.
- **The difference between the two families is the open question it creates for Paper B:** in privileged data the player's whole
  action choice depends on the layout (it goes straight to the take when it knows where the object is), while DR's
  family tilts only the goal take with every action's marginal fixed at 1/24; that difference may be what lets the
  conditional reach settled histories. RR cannot test that.

## 5. What RR does not show

Post hoc; thresholds chosen after seeing registration distributions; exposure and coupling are confounded on DR3's
informed side and P − PR is not exposure-matched (B2's PRm control was not used here); a pattern slope shows that the
learned conditional carries over, not why (no suppression or re-reading mechanism is separated); one generator (LR1)
in the readings; nothing about pretrained models used off the shelf.
