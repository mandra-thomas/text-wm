# Can a small model tell an unseen cell from an empty one?

Exploratory BabyAI competence screen, 22 December 2026. PACE job 7873604 completed on an H100. This closes the pending entry in the [run record](PB_OB2_smoke3_runs.md). The [design](PB_OB2_smoke3_design.md) was frozen at `8b93579410761a7faba48870e7d4fa5558d55964` before the run.

**Qwen3-1.7B-Base qualified with the observation history alone.** Both training seeds passed when the model had to infer which cells it had seen. With an extra line explicitly listing shown-empty and unseen cells, only one seed passed. The rule required both. This screen establishes that a later experiment can use the history alone at the tested training setting. No goal appeared in training or scoring, so the screen cannot tell us whether a task affects predictions or where such an effect comes from.

## What the model had to distinguish

A pickup from a cell that was shown empty should fail. A pickup from an unseen cell might succeed. The test asks whether the model gives the second event higher odds of success even when the two histories match on cues such as the final pose, subsequent actions and number of unseen cells. Reconstructing visibility from earlier poses can also solve this test.

Each format used the same two training seeds and 20,000 neutral episodes per seed for two epochs. The decision used the final checkpoint. All four runs passed the first five checks on 600 practice items. The sixth check required a mean difference of at least 1.5 nats in the log odds of success across 400 matched pairs and separately at each recorded step count. A nat is a unit of natural log odds. For zero steps no such pairs can exist, so the registered rule used practice items. For one and two steps it used 192 and 208 pairs respectively.

| Input | Seed | Matched difference and 95% interval | Zero steps | One step | Two steps | Decision |
|---|---|---|---|---|---|---|
| History | 1 | 3.074 [2.8649, 3.2895] | 4.937 | 2.776 | 3.350 | Pass |
| History | 2 | 2.184 [2.0045, 2.3819] | 5.173 | 1.761 | 2.575 | Pass |
| History and stated facts | 1 | 1.326 [1.2360, 1.4326] | 4.653 | 1.369 | 1.286 | Fail |
| History and stated facts | 2 | 2.077 [1.9113, 2.2520] | 5.894 | 1.874 | 2.264 | Pass |

The intervals resample pairs 1,000 times within each run. They do not measure variation across training seeds. The first stated-facts run fell short overall and at one and two steps. Lowering the gap threshold to 1.25 in the planned sensitivity check qualifies both formats. Raising it to 1.75 keeps only history qualified. Every version selects history by the registered preference. The second training recipe was unnecessary and was never run.

The history result has limits. For seed 2 the matched difference fell below threshold in three overlapping descriptive groups, with 1.032 nats for tails of length three, 1.181 for tails ending in a turn and 1.032 for front-cell distance two. The [complete summary](PB_OB2_smoke3_analysis/summary.json) lists all 15 below-threshold breakdowns across the two formats and 40 unavailable breakdowns. These groups do not decide qualification. Two seeds cannot establish that explicit facts generally hurt.

A separate diagnostic contradicted the views by swapping the stated fact. On a scale where zero means the original gap is unchanged and one means a complete reversal, the observed changes were 0.266 and 0.209 for stated-facts seeds 1 and 2. This describes source preference during conflict. It does not measure competence on consistent inputs.

See the [analysis and reproduction instructions](PB_OB2_smoke3_analysis/report.md), [pre-training checks](PB_OB2_smoke3_analysis/check.json) and [checksums](PB_OB2_smoke3_analysis/SHA256SUMS).
