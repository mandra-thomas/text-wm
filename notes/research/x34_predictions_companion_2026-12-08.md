# Companion to `x34_predictions.md`: scoring rules corrected after the confirming check (2026-12-08)

**Status.** Frozen at the annotated tag `research-X34-predictions-companion-frozen-2026-12-08`, before any X2, X3 or X4
score is read. It is the dated companion that `x34_predictions.md` allows ("a later correction goes into a new file that
names this one"). It changes no probability in `x34_predictions.md` (tag `research-X34-predictions-frozen-2026-12-08`);
it changes how they are scored, and it supersedes that file's section 6 and the parts of sections 4 and 5 named below.
Outcome labels are those of `x34_crossenv_rules.md` (tag `research-X34-crossenv-rules-frozen-2026-12-08`).

## 1. What earns the account credit

- **Credited (the test of the account):** only the two binary predictions of `x34_predictions.md` §4: the conditional
  size prediction (per model, BabyAI below ALFWorld, on the standardized scale and on the log-odds scale) and the
  ordering prediction (BabyAI has the smallest claim-set mean R2 log-odds shift among the readable environments).
- **Calibration only, no credit:** the label table (§2), the transfer cells (§3), the C2 table, the claim-set and outcome
  probabilities (§5). Their Brier scores are reported as a check of calibration, so the account cannot win on forecasts
  of competence and gates.

## 2. Baselines for the binary predictions

For a binary prediction with probability $p$ and outcome $o \in \{0, 1\}$ the Brier score is $(p - o)^2$; the mean over
scored binary predictions is compared with the same mean for the no-moderator baseline:
- **conditional size prediction:** the baseline gives probability 0.5 (no moderator, no expected direction);
- **ordering prediction:** the baseline gives probability one over the number of readable environments (any of them
  equally likely to be lowest).

The account is credited if and only if its mean Brier score over the scored binary predictions is below the baseline's.
The difference is reported with its sign; with at most nine binary predictions it carries no interval.

## 3. Corrections to the binary predictions' definitions

- **ALFWorld reference.** "BabyAI below the same model's ALFWorld" is scored against the **rules-stated ALFWorld arm**
  (`x34_crossenv_rules.md` §3, one-object put-form stratum), not against X2's frozen reading, so both sides share the
  action-rules policy. It is scored for a model only when both readings are "positive".
- **Ties.** The half-hit rule for ties within 0.05 nats is withdrawn. The ordering outcome is the event "BabyAI's
  point estimate is strictly the lowest"; an exact tie counts as the event not occurring. The score is then a plain Brier
  score and stays proper.
- **When the ordering is not scored:** if BabyAI is not readable, if the claim set is empty, or if fewer than three
  environments are readable. These cases are reported as "not scorable".
- **What the ordering cannot separate.** "BabyAI lowest" is predicted both by the familiarity account and by a
  difficulty account (BabyAI's determination is the simplest, so models are more confident and move less). A hit does
  not favour the familiarity account over that one. The conditional size prediction has the same limit. This is stated
  wherever the score is reported.

## 4. Mapping the outcome labels onto the frozen outcome categories

`x34_predictions.md` §5 gives probabilities for five cross-environment C1 categories. The frozen outcome rules produce
labels the categories did not name; they map as follows:
- "single model: …" is scored under the category of the label without the prefix;
- "shift on average, not in every model" is scored as "not determined";
- "shift in every readable environment, across three engine families" is the first category; the same label "within the
  readable engine families only" is the fourth;
- "differs between environments: …" is the second; "no shift in any" is the fifth; every "not determined" label is the
  third.

## 5. The claim-set table is incoherent with the per-cell gate probabilities, and is not scored

The per-cell probabilities of being outside the claim set (`x34_predictions.md` §2, column G) imply, if gates are
independent across environments, a probability of passing every environment of about 0.56 for Qwen3-8B (0.92 × 0.90 ×
0.90 × 0.75), 0.39 for Llama-3.1-8B, 0.04 for Mistral-7B and 0 for OLMo-2-7B. Under independence the claim set is then:
empty about 0.26, Qwen3-8B alone about 0.33, Qwen3-8B with Llama-3.1-8B about 0.21, three models about 0.01, any other
set about 0.20. The frozen claim-set table gives 0.10, 0.35, 0.30, 0.10 and 0.15. The two cannot both be the forecast.
The per-cell probabilities are kept and scored (calibration only); **the claim-set table is withdrawn from scoring** and
reported beside the implied distribution. Gates are not independent across environments for one model, so the implied
figures are approximations.
