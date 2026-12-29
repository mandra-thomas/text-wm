# Checks of search decisions and recovered scores

## First site

In the 16 development scenes the resident asks for one of two objects. The planner seeks a fixed object and scores the pickup at each site. Comparison selects the first site only if its paired score exceeds the second. Thresholding instead asks if the first score exceeds zero. Ties go to the second site. We matched previously acquired prompts to the second-site acquisition, checked row and journal hashes and recomputed decisions from raw logits for both orientations, requests, laws and listings. The request-blind baseline succeeds half the time by symmetry.

With the request pointing away from the more likely location, the two-site comparison after averaging listings succeeds with probability 0.500 for Gemma and 0.1875 for Qwen. Paired differences from the blind baseline are 0 and −0.3125, with 95% intervals [0, 0] and [−0.3625, −0.2625] from 10,000 whole-scene resamples. Those are expected outcomes under the stated probabilities. A zero-width empirical interval reflects identical scene averages in this sample. Under the verified route rule, a first hit takes two commands and a recovered miss takes three. The corresponding means are 2.50 and 2.8125. This audit replays scores and route costs. It does not run a new simulator policy or a replanning agent. See [both decision rules by order](search_check.json) and the earlier [pilot report](../paper_a_results.md).

## Recovered observations

The supplemental acquisitions retained previously missing panels without reversing earlier qualification decisions. We verified the row and payload digests and exact stored unpadded repeats for 3,008 Gemma records and 2,304 OLMo records. The ranking check uses the same fixed statistical cue, positive and complementary questions and strict signs with the archived millionth-of-a-nat convention.

On the separate 48-house panel Gemma ranked all favorable cases and zero reversed cases correctly. On the 32 original name cases, joint success was five with A listed first, 26 with B first, and 17 after averaging. On the 96 OLMo houses joint success was zero even after averaging. These are within-run estimates on previously selected examples. They cannot certify prior failed confirmations, independent samples or stability across devices. See [recovered counts](paired_check.json) and [the original component metrics](../paired/gemma.json).

## Audit inputs

The [search](search_check.py), [recovered panels](paired_check.py), [dictionary](evidence_check.py) and [answer](comparative_check.py) scripts take the original study archive directory as their argument. These source audits require records held separately, including simulator inputs and generation receipts. The [anonymous response replay](../response_modes/replay.py) and [factorial replay](factorial_closure.py) can run directly from the public package. The randomized final-line sheet contains no explanations, private reasoning or linking key.
