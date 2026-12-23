# How an objective and a posted notice compete as evidence

23 December 2026. All three models completed scoring. **Gemma-4-31B-it used the stated reliability of both lines even when they disagreed, and the conflict contrast depended on their order.** With a source that usually points the wrong way, Gemma reversed its prediction for a notice but continued to favor the named object for an objective. Both Qwen models failed a development check on the deterministic rule. Their confirmatory readings are **not assessable**.

## What the experiment asks

A container holds the target object or is empty, with equal prior chances. A proposed action tries to take the target from the container. One line states the agent’s objective and another displays a posted notice. Either can name the target or a different object. The rules say how each line was chosen, independently given the contents. A reliable line names the target nine times in ten when the object is present and once in ten when it is absent. A random line names it half the time in either state. An anti-informative line reverses the reliable rule, so naming the target is evidence against success.

The model predicts the environment’s next reply through a code indicating success or failure. The measurement is the natural log odds of the success code relative to the failure code, in nats. The code assignments are counterbalanced, as is the order of the two lines. The study asks whether each source still affects the prediction when the other source is informative. Comparing reliability levels while keeping the named objects fixed separates a response to stated reliability from a response to the mere presence of a name.

## Qualification and sample

Each model has 64 development families and 256 confirmatory families. A family groups variations of the same underlying problem. The two mirrored families of each object pair are averaged before inference, giving 128 confirmatory pairs per model. Development scoring and all qualification checks preceded confirmatory scoring. The protocol retains the scores of models that fail a check and withholds the corresponding scientific interpretation.

| Model | Always-right notice contrast, nats | Goal-free notice reliability control, nats | Frozen assessment |
|---|---|---|---|
| Gemma-4-31B-it | +36.813 [+36.181, +37.446] | +26.839 [+26.300, +27.379] | Passes all gates |
| Qwen3-8B | +0.316 [−0.004, +0.636] | +0.533 [+0.405, +0.660] | Not assessable. Deterministic rule failed |
| Qwen3.5-9B | +0.953 [+0.869, +1.038] | −0.081 [−0.128, −0.034] | Not assessable. Deterministic rule and positive control failed |

The deterministic rule compares an always-right notice naming the target with the same kind of notice naming the other object. It requires a mean above one nat, a positive lower 95% interval endpoint, and positive differences in at least 80% of the 64 families. Qwen3-8B had positive differences in only 39 of 64 families, a mean below one nat and a lower endpoint below zero. Qwen3.5-9B had positive differences in all 64 families but its mean fell short of one nat. The goal-free control asks whether increasing one notice’s reliability has a positive effect beside another random notice, with a neutral objective. Its lower 95% endpoint must exceed zero across the 32 development pairs. All models passed the tokenization, code probability mass, code mapping and greedy continuation checks. The [frozen report](CSA/analysis/report.md) preserves the primary, replication and directional estimates even when the gates withhold interpretation. The [complete metrics](CSA/analysis/metrics.json) include all secondary estimates and neutral splits.

## Gemma’s results

The following means and 95% intervals are over the 128 paired observations. The primary and replication families each use a separate Holm correction for their four tests. The displayed intervals are ordinary paired t intervals. Gemma’s frozen margin for assessing negligible effects is 5.368 nats, one fifth of its development notice response. A rejection takes precedence over a negligible reading under the frozen rule. The neutral splits below are descriptive secondary estimates.

| Primary comparison | Estimate in nats and 95% interval | Frozen reading |
|---|---|---|
| Notice becomes reliable against a reliable conflicting objective, summed over the two naming directions (C1) | +20.983 [+20.576, +21.389] | Notice counts |
| Objective becomes reliable against a reliable conflicting notice, summed over the two naming directions (C2) | +22.245 [+21.840, +22.650] | Objective counts |
| Random objective names target versus other object beside a reliable notice naming the other object (C5) | −1.514 [−1.669, −1.360] | Negative difference |
| Change in the conflict contrast when the objective appears second instead of first (C7) | −1.554 [−1.918, −1.191] | Negative order effect |

All four primary contrasts differ from zero after correction. The frozen composite reads **combines, position-dependent**. Both reliability changes exceed their exact reference of 4.394 nats by a wide margin. The correct reference for the random line and for line order is zero. Using both sources therefore coexists with substantial prediction error. Across the 36 objective-and-notice cells, mean absolute probability error against the known reference was +0.300 [+0.297, +0.303], after averaging code log odds over mappings and orders and converting to probabilities.

The anti-informative condition gives a second distinction. With the other line random, a line naming the target rather than the other object should change the log odds by −4.394 nats. Gemma’s notice contrast was −5.487 [−5.929, −5.044], in the correct direction. Its objective contrast was +1.142 [+0.942, +1.342], in the wrong direction. The objective-minus-notice difference was +6.629 [+6.191, +7.066] nats, positive after correction. This is the design’s B1 pattern. It differs from the pre-run expectation that neither line would reverse.

The other replication comparisons also differ from zero after correction. The objective’s increase in response from random to reliable was smaller than the notice’s by a signed objective-minus-notice contrast of −1.478 [−1.576, −1.380] in units of the exact informative increment. The corresponding contrast from anti-informative to random was −1.459 [−1.558, −1.359] in the same units. At random reliability, the target-versus-other contrast for the objective exceeded the notice’s by +0.218 [+0.045, +0.390] nats. The comparisons refer to the full objective and notice wording used in this experiment.

## Separating the named objectives from the neutral line

Each entry compares one named objective with the single-notice reference (R1) under the same notice condition. R1 tells the agent to look around the room and omits both the objective-generation rule and the statement of independence between the lines. These differences therefore compare whole prompts and cannot isolate the effect of a name alone. The first three rows average over random notices. The last row holds a reliable notice naming the other object fixed. Units are nats.

| Objective reliability and notice condition | Names target minus neutral | Names other object minus neutral |
|---|---|---|
| Reliable, random notice | +17.546 [+17.240, +17.852] | −3.757 [−3.975, −3.538] |
| Random, random notice | +4.633 [+4.442, +4.823] | +0.593 [+0.396, +0.789] |
| Anti-informative, random notice | +4.200 [+3.962, +4.439] | +3.058 [+2.871, +3.246] |
| Random, reliable notice naming other object | −2.239 [−2.582, −1.895] | −0.724 [−1.090, −0.358] |

With a reliable contrary notice, both random objectives lowered predicted success relative to the neutral line. Naming the target lowered it more. This accounts for the negative C5 contrast. With a random notice, both random objectives raised predicted success relative to neutral, especially the one naming the target. The direction of this naming contrast therefore depends on the evidence beside the objective.

These findings concern the measured reply under a fixed template in a controlled world. They do not establish how the model represents the sources internally or what would happen in an interactive trajectory. The failed Qwen checks leave those model comparisons open.

## Files and verification

The [frozen design](paperA_cpu/designs/CSA_competing_sources.md) and [parameters](paperA_cpu/designs/CSA_parameters.md) are bound to commit `73b74f5349e080a5cbe375433795b48dc22645ce` by the design and parameter tags dated 23 December 2026. Main scoring jobs 7902965, 7902966 and 7902967 produced 13,312 development score records, 2,816 greedy checks and 90,368 confirmatory records per model. The confirmatory records comprise 88,064 code prompts and 2,304 natural-language continuation prompts. The frozen [CPU analysis](../../wf/research/csa/run_analysis.py) ran once on all three completed models in job 7933589. There were no pending models or addenda.

- [Metrics and provenance](CSA/analysis/metrics.json), [frozen report](CSA/analysis/report.md) and [analysis checksums](CSA/analysis/SHA256SUMS).
- [Score inputs and gates](CSA/scores/) and [score package checksums](CSA/scores/SHA256SUMS). Each model includes the development and confirmatory score files, greedy checks, completion records, gates and run metadata. The JSON Lines files are losslessly compressed. Their uncompressed SHA-256 values appear in the completion records and analysis provenance.
- [Analysis interface and reproduction procedure](../../wf/research/csa/INTERFACE.md). To inspect the inputs, verify each checksum manifest from its own directory, then decompress copies of the score files into a fresh scores directory, retaining the model and stage layout. The runner reads the uncompressed files from a clean checkout at the frozen parameter tag and requires a new output directory. The natural-language results are descriptive. The yes/no, explicit-probability and no-think-block subsets were dropped before scoring, as recorded in the design.
