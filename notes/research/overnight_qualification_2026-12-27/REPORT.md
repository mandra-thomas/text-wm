# Which overnight qualification failures change the scientific conclusion?

We distinguished a measured behavior from an interpretation requiring a separate control. We kept the original confirmatory decisions and separately identified prospectively registered supplementary estimates, retrospective diagnostics and unavailable comparisons. All denominators below concern the tested families and descriptions. Likelihood questions, score rankings, probability reports and generated choices are distinct measurements.

## Swapping two cue descriptions within the same house

Gemma with arbitrary codes and count prose favored whichever code was listed first on all four comparisons in 31 of 32 families. Answer scores favored the correct direct likelihood response on all 512 questions. Under favorable assignment in practice, the target cue ranked higher in 12 of 12 families when listed first and two of 12 when listed second. This practice result is additional evidence of positional sensitivity. It explains why the original conjunctive interpretation check failed. The mean paired order intervention was 28.983 nats (95% block interval 27.342 to 30.500). These are measurements of behavior on identical houses with the description order swapped. The direct probes cover a stated conditional association; perfect answers do not establish a general internal inference procedure.

Qwen with tickets always favored the first code in 16/32 families and ranked all four correctly in 0/32. Its mean order effect was 0.406 nats (0.373 to 0.438). Its forced-choice scores favored the correct answer on 281/512 direct likelihood questions. The order intervention established a positional effect. General comprehension of the ticket mechanism is unsupported. With percentages, 32/32 families passed all four predictive rankings. The 512 judgments share 32 families.

## The recovered one-box and independent-number evaluations

On 5,888 Qwen one-box prompts the primary success readout had zero jointly correct target-level rankings in each of six cue-form and role combinations (64 targets within 32 families per combination). The assigned-code gap still narrowed by 0.746 nats from favorable to reversed assignment (0.664 to 0.830). For assigned codes, the mean named-minus-other success gap was 4.305 nats under random assignment, 4.664 under favorable assignment and 3.918 under reversal. Under reversal the gap still favored the named object on all 64 assigned-code targets. The separately qualified inverted failure readout gave 2/64 jointly correct targets for quoted indirect descriptions and zero in each other combination. The exploratory paired score gave zero throughout. The primary differences in joint ordering, codes minus names and assigned minus quoted, were both zero. The option-letter comprehension and decision probes retain their separate format limitation.

On 384 Qwen independent-number prompts, toggling an irrelevant light probability from 10% to 90% increased success log odds by 0.0293 nats (paired family interval 0.0078 to 0.0488). **All 32 families kept the same, incorrect cue order under both light displays.** The observed interference is a score shift. Switching from a light probability to the true success probability gave the correct reversed order in 24/32 families, with six ties. The gap difference for the true probability versus the matching light was −0.609 nats (−0.668 to −0.555).

On the inverted failure readout the light-number effect was 0.0957 nats (0.0723 to 0.1172). On the exploratory paired readout it was 0.0625 (0.0449 to 0.0781). Both still had zero correctly ordered families under either light and 32/32 with the true probability. The failure-score light comparison is descriptive because each display fell below the registered seven-of-eight practice threshold. As a physical-discrimination check on the failure readout, each light display had 6/8 strict known-state wins, areas under the receiver operating characteristic curve of 0.914 and 0.875. The exact binomial interval for 6/8 is 0.349 to 0.968 if families are treated as independent draws. The two displays share the same eight families. In each light display the success readout achieved 8/8 (interval 0.631 to 1.000). These small practice checks limit claims about the scope of interference.

Success scores and sign-inverted failure scores can agree on which cue ranks higher while disagreeing on which outcome is more likely. Their signs opposed each other on 1,949 of 2,560 matched one-box observations (75 ties) and all 192 independent-number observations (zero ties).

## What practice already reveals about reasoning

| Model and mode | Strictly valid | Correct among all 96, unresolved scored as failures | Maximum correct if every unresolved response were correct | Truncated |
|---|---:|---:|---:|---:|
| Gemma immediate | 76 | 60 | 80 | 20 |
| Gemma deliberative | 84 | 84 | 96 | 0 |
| Qwen immediate | 96 | 70 | 70 | 0 |
| Qwen deliberative | 38 | 38 | 96 | 0 |

On the same eight practice families Gemma's deliberative lower bound exceeds its immediate upper bound by four responses. This is a finite practice-set count, with correlated observations and different generation budgets. Qwen's possible deliberative accuracy spans its immediate accuracy. The observations alone cannot distinguish absent, contradictory and noncanonical final answers. Original receipts retain generated-token hashes and accepted answers; rejected text is absent. Completion and strict formatting are reported separately.

## Other overnight controls

Both maintenance evaluations qualified and replayed with 1,536 prompts each. On the 32 machines, Gemma correctly ranked the latent fault under both strong laws in 28 families using percentages and zero with count tables. For the noisy test result the counts were six and one. Qwen's respective counts were zero and zero for the fault, one and zero for the test. This is transfer to a fixed synthetic diagnostic domain.

Qwen's format-only numerical supplement yielded valid reports in all 1,840 held-out calls. In the separate eight-prompt original-format, longer-budget diagnostic, five outputs were malformed and three truncated. Under strongest reversal before inspection the new format yielded zero correct rankings in 92 families, including 91 tied forecasts. Output validity is necessary for reporting a number; accuracy and discrimination require additional evidence.

Each Gemma padding comparison tested the same previously scored wall-card prompts with zero and seven masked pads. The explicit zero-pad path reproduced all 3,456 archived scores. Across the 288 paired cue contrasts per assignment, strict sign reversals numbered 21 under balanced, three under favorable, and six under reversed assignment. For the earlier arbitrary-code count and table panels, the same 0/32 and 32/32 families, respectively, passed joint ordering under both computational conventions. With tickets the count changed from seven to nine, involving four changed families. The sensitivity is condition-specific. The included padding_metrics.json reports how many families changed in each condition. The canonical scoring adapter passed CPU tests. GPU validation of that adapter remains open. The wall-card experiment and the subsequent within-house listing-order intervention have different prompt sets.

## Reproduction

Run analyze.py with the retrieved Qwen supplementary panels directory, its sealed practice diagnostics JSON, and a destination JSON path. It verifies both journal digests and reconstructs one-box strict rankings and the light interference contrast from individual observations. other_panels.py accepts the verified listing-order results directory, final campaign retrieved directory, numerical supplement's retrieved directory, and a JSON destination. The original registrations define inputs and qualification. The outcome tables give behavior on full finite samples and preserve the original inferential restrictions.
