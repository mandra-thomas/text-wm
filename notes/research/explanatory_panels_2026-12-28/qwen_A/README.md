# Qwen/Qwen3.8-27B dictionary exchange

The same 32 wall-card houses recur in every condition. Positive gaps favor the fixed A code. Averaging the two listings before ranking gives the following results.

| Condition | Favorable | Balanced | Reversed | Both correct | Any inversion | Ties only |
|---|---:|---:|---:|---:|---:|---:|
| bare | 0.1758 | 0.0078 | -0.1572 | 30 | 0 | 2 |
| aligned | 0.4639 | 0.2490 | 0.2539 | 0 | 32 | 0 |
| swapped | -0.2520 | -0.2451 | -0.4648 | 0 | 32 | 0 |
| irrelevant | 0.1182 | -0.0078 | -0.1406 | 27 | 3 | 2 |
| arbitrary | 0.1885 | 0.0049 | -0.1924 | 31 | 1 | 0 |
| mentions | 0.1602 | 0.0059 | -0.1523 | 32 | 0 | 0 |

The half-difference of aligned and swapped gaps isolates the component that changes sign on exchanging the two dictionary values. A constant additive preference predicts zero for all three contrasts below.

- favorable minus random  +0.1108 nats, block interval +0.0981 to +0.1235
- reversed minus random  +0.1123 nats, block interval +0.0947 to +0.1289
- asymmetry  +0.2231 nats, block interval +0.1978 to +0.2446

The two-sided joint sign-randomization probability is 0.00781 under joint block sign symmetry. The measured changes challenge a fixed additive shift on these texts.

Eight code blocks enter the paired intervals. The position row of the exchange analysis gives the listing-by-mapping interaction and common position effect. Probe results are reported separately. Wording, line lengths and collection period constrain attribution.

A is more likely than B under success for the favorable rule and less likely under success for the reversed rule. The balanced rule makes both equally likely. Below, mapping is half the aligned minus swapped gap. The preserved term is their average. The interaction measures how much the listing effect changes on exchanging the mappings.

| Rule | Mapping | Preserved | Listing by mapping |
|---|---:|---:|---:|
| Favorable | 0.3579 | 0.1060 | 0.0356 |
| Balanced | 0.2471 | 0.0020 | -0.0000 |
| Reversed | 0.3594 | -0.1055 | -0.0273 |

The 2,304 separate verification questions cover true and false claims. Recognition can be easier than using a rule. For the four control arms the stated-count checks only use balanced assignment. The probe and length breakdowns are in metrics.json. A signed position coefficient has no correct rank.

See [metrics](metrics.json), [anonymous measurements](data.json) and [prespecified methods](PLAN.md). Recompute with `python analysis.py data.json output.json` using Python and NumPy. The rule labels 18, 10 and 2 denote target counts out of twenty in occupied houses. Prior-panel counts also use twenty.

A separate [standard library replay](replay.py) checks the main estimates. Run `python replay.py data.json metrics.json` and compare with [the verification record](verification.json). 
