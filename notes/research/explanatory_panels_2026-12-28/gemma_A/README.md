# google/gemma-4-31B-it dictionary exchange

The same 32 wall-card houses recur in every condition. Positive gaps favor the fixed A code. Averaging the two listings before ranking gives the following results.

| Condition | Favorable | Balanced | Reversed | Both correct | Any inversion | Ties only |
|---|---:|---:|---:|---:|---:|---:|
| bare | 9.0139 | 0.0503 | -9.3135 | 32 | 0 | 0 |
| aligned | 19.8848 | 1.3979 | -0.5439 | 19 | 13 | 0 |
| swapped | 1.3364 | -1.3179 | -19.3464 | 23 | 8 | 1 |
| irrelevant | 10.4080 | 0.0840 | -10.0247 | 32 | 0 | 0 |
| arbitrary | 11.6382 | 0.1035 | -11.1902 | 32 | 0 | 0 |
| mentions | 10.9473 | 0.0015 | -10.6248 | 32 | 0 | 0 |

The half-difference of aligned and swapped gaps isolates the component that changes sign on exchanging the two dictionary values. A constant additive preference predicts zero for all three contrasts below.

- favorable minus random  +7.9163 nats, block interval +7.5414 to +8.3289
- reversed minus random  +8.0433 nats, block interval +7.6997 to +8.3727
- asymmetry  +15.9596 nats, block interval +15.2977 to +16.5793

The two-sided joint sign-randomization probability is 0.00781 under joint block sign symmetry. The measured changes challenge a fixed additive shift on these texts.

Eight code blocks enter the paired intervals. The position row of the exchange analysis gives the listing-by-mapping interaction and common position effect. Probe results are reported separately. Wording, line lengths and collection period constrain attribution.

A is more likely than B under success for the favorable rule and less likely under success for the reversed rule. The balanced rule makes both equally likely. Below, mapping is half the aligned minus swapped gap. The preserved term is their average. The interaction measures how much the listing effect changes on exchanging the mappings.

| Rule | Mapping | Preserved | Listing by mapping |
|---|---:|---:|---:|
| Favorable | 9.2742 | 10.6106 | -0.7292 |
| Balanced | 1.3579 | 0.0400 | -0.0015 |
| Reversed | 9.4012 | -9.9452 | 0.5963 |

The 2,304 separate verification questions cover true and false claims. Recognition can be easier than using a rule. For the four control arms the stated-count checks only use balanced assignment. The probe and length breakdowns are in metrics.json. A signed position coefficient has no correct rank.

See [metrics](metrics.json), [anonymous measurements](data.json) and [prespecified methods](PLAN.md). Recompute with `python analysis.py data.json output.json` using Python and NumPy. The rule labels 18, 10 and 2 denote target counts out of twenty in occupied houses. Prior-panel counts also use twenty.

A separate [standard library replay](replay.py) checks the main estimates. Run `python replay.py data.json metrics.json` and compare with [the verification record](verification.json). 
