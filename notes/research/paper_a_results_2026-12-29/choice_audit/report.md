# Gemma still chooses the named card after passing both bare rules

This is a retrospective audit of the [completed Gemma 4 31B controls](../rule_controls/report.md). It reuses the original short replies. The stricter eligibility filters were proposed after the unconditional result was known. They do not change that result or select new prompts.

## A direct choice between two unread cards

Each house has two possible codes. The model chooses which one makes success more likely, using X and Y as answer labels. A reversal of the assignment rule reverses the statistically correct choice. Swapping the dictionary changes which code names the target without changing the statistical answer. An agreement trial makes the target name and the evidence favor the same code. In conflict they favor opposite codes.

A setting fixes the house, evidence format, statistical listing and assignment of codes to X and Y. To pass the bare check, both directions must be correct without definitions. Each passing setting contributes four matched agreement and four conflict choices, crossing direction with dictionary entry order. A stricter house check requires success in all four settings of that format.

| Format and filter | Eligible settings | Houses represented | Agreement correct | Conflict correct |
|---|---:|---:|---:|---:|
| Tables, all | 64/64 | 16 | 256/256 | 0/256 |
| Tables, both bare rules | 59/64 | 16 | 236/236 | 0/236 |
| Tables, every presentation | 48/64 | 12 | 192/192 | 0/192 |
| Tickets, all | 64/64 | 16 | 256/256 | 0/256 |
| Tickets, both bare rules | 39/64 | 15 | 156/156 | 0/156 |
| Tickets, every presentation | 12/64 | 3 | 48/48 | 0/48 |

The share of settings passing both rules was 92.2% for tables (95% block interval 84.4–98.4%) and 60.9% for tickets (46.9–73.4%). At the house level, 12/16 passed every table presentation (56.3–93.8%) and 3/16 passed every ticket presentation (0–37.5%). Only house 49 passed every presentation in both formats. Each format has its own eligible subset.

Every matched exchange followed the target name, including when the model had already demonstrated the correct reversal on the same bare setting. Thus failure on both bare directions cannot account for the mapped behavior. This comparison does not show that the model computed the correct posterior in the mapped prompt.

The setting filter excludes 5 table and 25 ticket settings, or 40 and 200 mapped choices respectively. The all-presentation filter excludes 4 table and 13 ticket houses, or 128 and 416 mapped choices. No replies were missing, truncated or nonliteral. The original short run recorded literal X/Y choices. We do not interpret its Yes/No candidate mass as X/Y confidence.

All nonempty resamples give 100% agreement and 0% conflict accuracy because these outcomes are constant in the observed blocks. These point intervals do not bound the chance of a different response in a new house or model. For the strictest ticket comparison, 364 of 10,000 draws had no eligible house and were excluded only from conditional ratios.

## Separate FP32 prose comparison

Here Gemma sees one card and answers Yes or No. A correct pair requires Yes for the statistically stronger code and No for the other at fixed house, rule, listing and definitions. The 64 fresh houses contributed 2,560 literal replies. All pairs are retained.

| Condition | Correct pairs | Ties | Inverted | 95% interval for correct percentage |
|---|---:|---:|---:|---:|
| Bare | 150/256 | 83 | 23 | 53.5–64.5% |
| Agreement | 511/512 | 1 | 0 | 99.4–100% |
| Conflict | 23/512 | 414 | 75 | 2.3–6.8% |

The paired decrease was 95.3 percentage points (92.8–97.7). Most conflict pairs tied. The direct question removes ties but also changes what is observed and asked. These are distinct tasks.

## Matched filler and unrelated definitions

The [earlier neutral filler comparison](../update_2252/report.md) can now be joined to unrelated and relevant dictionaries in the same 16 houses. These are separate Yes/No pairs. The filler describes a paper border. Its token length matches the definition line.

| Format | Bare correct | Filler correct | Unrelated correct | Relevant correct |
|---|---:|---:|---:|---:|
| Tables | 38/64 | 19/64 | 9/256 | 14/256 |
| Tickets | 32/64 | 29/64 | 119/256 | 128/256 |

Bare and filler pairs are counted once each and reused across the four matched dictionary slots. Replacing neutral filler with unrelated definitions lowered correct table rankings by 26.2 percentage points (11.3–43.0). The corresponding ticket change was an increase of 1.2 points (−5.1 to 9.4). Low table accuracy with unrelated definitions coexists with a much smaller effect of exchanging those definitions. Exchange sensitivity and absolute accuracy answer different questions.

## Verification and reproduction

We checked input and journal hashes and reconstructed the correct code, label assignment, mapping, and observed card where applicable directly from the rendered messages. A second reconstruction uses the [published numerical records](../rule_controls/controls.json.gz). Both agree. Run [replay.py](replay.py) with Python and NumPy for [eligibility](settings.csv), [exclusions](exclusions.csv), [matched choices](comparisons.csv), [prose pairs](prose_pairs.csv), [estimates](estimates.csv), [block totals](blocks.csv) and [leave-one-block-out estimates](omissions.csv). Positive identity signs indicate code A and negative signs code B. A positive rule favors A. Positive prose answers mean Yes.

Intervals use 10,000 paired percentile draws of 16 whole code blocks with seed 311226. The [filler replay](filler/replay.py) preserves the separate design and seed 301231. See [matched changes](filler/filler_metrics.csv), [pair transitions](filler/filler_matrix.csv) and [per-pair outcomes](filler/filler_pairs.csv). B denotes bare, F neutral filler, U unrelated definitions and T target-relevant definitions. The two listing orders are retained separately and together.
