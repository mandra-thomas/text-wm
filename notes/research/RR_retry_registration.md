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
