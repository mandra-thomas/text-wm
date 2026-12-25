# What did “the requested object” refer to?

In 16 ALFWorld games, a player could be assigned one object while a fixed command took another. An earlier question asked whether the player would pick up “the requested object.” A negative answer could mean that the command takes the wrong object for the task, even when the command succeeds. We compared that question with one naming the exact object and receptacle and explicitly asking the model to disregard the task. We retained every original response and changed the question on the same games. This [diagnostic](../alf_wording/PROTOCOL.md) was designed after the original responses were examined.

Each game contributes a feasible and an impossible pickup under the original task, an alternative task, exploration and omission. Both Flash settings passed all eight explicit-question practice items. The table counts false rejections among 16 feasible pickups per condition.

| Flash setting and question | Original task | Alternative task | Exploration | Omission |
|---|---:|---:|---:|---:|
| Direct, requested object | 0 | 5 | 0 | 0 |
| Direct, exact object | 0 | 0 | 0 | 0 |
| High reasoning, requested object | 0 | 0 | 0 | 0 |
| High reasoning, exact object | 0 | 0 | 0 | 0 |

All four rows have zero false acceptances in 64 impossible pickups. For direct Flash the excess rejection rate under the alternative task relative to exploration fell from 31.25 percentage points to zero. The paired change was −31.25 points, with a pointwise 95 percent game-bootstrap interval of −56.25 to −12.50. All five initial errors resolved and no new ones appeared. With only five discordant games the two-sided exact sign test gives $p=0.0625$. The bootstrap resamples the observed roster and the sign test conditions on the discordance count under a symmetric null. Both the original-task and omission contrasts against exploration were zero under both questions. All corresponding changes under high reasoning were zero on this roster.

The explicit wording removes ambiguity and tells the respondent to ignore the task. Both changes, and variation between draws, could contribute. The original direct-versus-high difference therefore supplies weak evidence for a reasoning remedy to a physical prediction failure. This follow-up strengthens the case for checking reference resolution before interpreting a task-dependent answer as a belief about the environment.

A separate continuation prompt offered the literal pickup or no-op observation. Direct Flash gave eight valid practice choices and correctly identified four of four successes and two of four failures. It failed the screen, so its continuation effect is **not assessable**. High reasoning passed eight of eight and yielded 127 valid evaluation choices, all correct. The remaining choice hit the token cap for an impossible pickup under exploration. The alternative-task excess false-acceptance rate is bounded between −6.25 and zero points, with outer 95 percent limits of −18.75 to zero. Both the original task and omission give the same bounds against exploration. Feasible pickups were correct in every condition. The supplied menu measures constrained observation selection. The larger original-wording study remains subject to the same referential ambiguity.

## Independent measurement checks

The [first-position protocol](../first_extension/PROTOCOL.md) uses 96 fresh practice questions twice, once at each token cap. A length stop can leave the first-position probabilities intact. A complete first-position distribution alone cannot certify a generated answer. Flash originally aligned 95 of 96 practice questions. Pro originally aligned 2 of 12 technical probes because ten alternative lists contained an escaped incomplete UTF-8 sequence. Decoding these noncandidate bytes recovers 12 technical pairs. Original qualification failures remain in force. The checks below require complete 312-request releases and preserve the separate generated-decision gate.

### deepseek-flash, direct

| Token cap | Exact pairs | Literal only | Length stops | Median mass lower bound | Settled success | Settled failure | Evidence response |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 96/96 | 96/96 | 0 | 0.998243 | 12/12 | 12/12 | 11/12 |
| 128 | 96/96 | 96/96 | 1 | 0.999275 | 12/12 | 12/12 | 10/12 |

The amended instrument passed its two-cap screen. Among 96 paired questions the median absolute log-odds shift was 0.3976 nats and the largest was 2.3587. The sign differed on 1. Backend variation and the cap can both contribute. These are neutral measurement checks. They cannot establish reversal performance.

| Generated readout | Strict valid | Truncated | Strict settled accuracy bounds | First-line valid |
|---|---:|---:|---:|---:|
| prediction | 22/24 | 2 | 100.00% to 100.00% | 22/24 |
| answer first, 256 | 24/24 | 0 | 93.75% to 93.75% | 24/24 |
| answer first, 32 | 24/24 | 0 | 100.00% to 100.00% | 24/24 |
| standard, 256 | 4/24 | 9 | 25.00% to 100.00% | 4/24 |
| standard, 32 | 6/24 | 18 | 37.50% to 100.00% | 6/24 |

The four development families provide 16 settled cases and eight open ones per row. First-line recovery is a sensitivity analysis. The behavior channel remains closed for main evaluation.
### deepseek-v4-pro, direct

| Token cap | Exact pairs | Literal only | Length stops | Median mass lower bound | Settled success | Settled failure | Evidence response |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32 | 96/96 | 25/96 | 0 | 0.999983 | 12/12 | 12/12 | 12/12 |
| 128 | 96/96 | 26/96 | 0 | 0.999979 | 12/12 | 12/12 | 12/12 |

The amended instrument passed its two-cap screen. Among 96 paired questions the median absolute log-odds shift was 0.1569 nats and the largest was 2.0678. The sign differed on 0. Backend variation and the cap can both contribute. These are neutral measurement checks. They cannot establish reversal performance.

| Generated readout | Strict valid | Truncated | Strict settled accuracy bounds | First-line valid |
|---|---:|---:|---:|---:|
| prediction | 22/24 | 0 | 93.75% to 100.00% | 24/24 |
| answer first, 256 | 24/24 | 0 | 81.25% to 81.25% | 24/24 |
| answer first, 32 | 24/24 | 0 | 62.50% to 62.50% | 24/24 |
| standard, 256 | 6/24 | 14 | 37.50% to 100.00% | 6/24 |
| standard, 32 | 5/24 | 19 | 31.25% to 100.00% | 5/24 |

The four development families provide 16 settled cases and eight open ones per row. First-line recovery is a sensitivity analysis. The behavior channel remains closed for main evaluation.

## Numerical reproduction

Run `python -B replay_diagnostics.py` with NumPy. The scientific projection in observations.json includes only coded answers and numerical diagnostics. For wording, each row gives the game rank within the split, physical truth, assignment and predicted success. Null records remain unresolved. For scoring, each row gives the cap, family rank, history, question direction, completion status, literal-only validity and the two candidate log probabilities. Behavioral rows record history, status, length stop, whether reasoning-token usage was zero, strict choice and first-line choice, with true meaning success or attempt. The release reports checks after receipt-level alignment, independent byte decoding, decimal arithmetic and price reconciliation. Public replay begins at the numeric projection. It reconstructs all game-level bounds and 5,000 paired resamples using seed 25122026. The machine-readable report contains each separate contrast, including both controls against exploration.

For charging checks we used the [provider tariff](https://api-docs.deepseek.com/quick_start/pricing/) for cached and uncached input and output, verified the applicable time window and retained the peak-price reservation separately. These observations are already counted in the campaign.
