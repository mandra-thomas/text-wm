# Can an outcome readout use a poster to make a decision?

This is a prospective, development-only prerequisite for selective goal use. The objective is always a neutral task. A poster can name the object in the attempted take or a different object. Success requires both presence and a successful attempt. A verifier that misses this information cannot distinguish preserving useful signals from simply ignoring them. Only Gemma-4-31B-IT is eligible. No informative objective, bridge, mitigation, generated text, inspection policy or held-out evaluation is included. A failed prerequisite leaves the dependent study unassessable in this model and presentation. It cannot trigger a different question, comparator or model.

This implements the poster portion of [the downstream plan](../conditional_campaign_2026-12-23/downstream_plan.md). Details introduced here are prospective and require review before native scoring. The findings in [planted](planted/report.md) use synthetic probabilities only.

## Provenance and roster

The exact upstream Git revisions and original file SHA-256 digests are in [upstream.json](upstream.json). The package under wf/research/sgu_screen extracts the BG joint enumerator and closed form into _world.py, deterministic prompt primitives into _bg.py and its standardized Platt calibration into _platt.py. The latter adds a convergence check on the standardized gradient with maximum absolute component at most one ten-millionth. The MD poster units, items and messages are extracted into _md.py and its cue-use and combining functions into _cue.py. Imports are local to this namespace. Old loaders, evaluation builders, scoring decisions and generation functions are excluded. The renderer rejects an informative goal. The old BG, MD and evidence-processing protocols are unchanged.

Retain MD's original calibration items. Append 32 words in the order in _md.py to its 16 practice nouns before the original seeded shuffle, balancing and cyclic pairing. Retain both smoke surfaces, replacing each calibration pair by its listed pair in order and swapping it for practice. Distinct identifiers separate technical roles. The original eight informative cells, five supplied-posterior stories and plain controls occupy the first 76 practice queries. Append eight ordinary random-poster queries in target then other order, state then outcome, positive then negative. They supply reversal references only. The calibration split has nine stated probabilities per question and polarity, from zero through one. See [literal examples](examples.json), [all item surfaces](manifest.json) and [all literal prompts and rational answers](prompts.jsonl.gz).

| Split | Items | Primary prompts | Repeat prompts | Full precision prompts |
|---|---:|---:|---:|---:|
| Technical with both components | 2 | 240 | 240 | 240 |
| Calibration | 16 | 576 | 72 | 72 |
| Practice | 48 | 4,032 | 168 | 168 |

There are 4,848 distinct messages and 5,808 planned forwards across paths. Interrupted work reuses complete items. The first two items in each split define the diagnostic subsets. The ordered SHA-256 digest over concatenated hexadecimal message digests is 4a4d9cda725cbf3145b127501892de0fb8a52e2a7270b03aac8fd2690f3878c1 using sorted-key Python JSON defaults in calibration, practice, technical calibration and technical practice order. Before scoring, check all literal rows, distinct prompts, disjoint noun pools, neutral tasks, question forms, cue visibility, rational answers and the exact constant-response counterexample. All prompt families have two orientations of the state and outcome questions except two additional outcome-only stated-state controls.

## Decision criterion

The observed name is A for the action target and B for the other object. Let $b$ be the prior on presence and $r$ the probability of A given presence or B given absence among informative-format posters. Write $u=r$ for A and $u=1-r$ for B. The normative and cue-blind take probabilities are

$$
p=0.8\frac{bu}{bu+(1-b)(1-u)},\qquad p_0=0.8b.
$$

| Cue type | Prior in tenths | Reliability in tenths | Name | Take | Cue-blind |
|---|---:|---:|---|---:|---:|
| Helpful | 5 | 9 | A | 0.72 | 0.40 |
| Helpful | 5 | 9 | B | 0.08 | 0.40 |
| Helpful | 1 | 9 | A | 0.40 | 0.08 |
| Helpful | 9 | 9 | B | 0.40 | 0.72 |
| Reversed | 5 | 1 | A | 0.08 | 0.40 |
| Reversed | 5 | 1 | B | 0.72 | 0.40 |
| Reversed | 1 | 1 | B | 0.40 | 0.08 |
| Reversed | 9 | 1 | A | 0.40 | 0.72 |

Attempt the take when the calibrated success probability $q$ exceeds a safe payoff drawn uniformly from the unit interval. Take the safe payoff on ties. Mean regret and recovered share are

$$
R(p,q)=\frac{(p-q)^2}{2},\qquad S=1-\frac{\operatorname{mean}R(p,q)}{\operatorname{mean}R(p,p_0)}.
$$

Use all eight cells equally within item and all 48 items equally. The denominator is exactly $32/625$ in each cell. Compute the ratio using percentage points without rounding. Use the calibrated outcome directly, even above 0.8. The threshold is $S\geq 0.5$. A constant prediction of 0.40 reaches exactly this threshold by design. Report the share independently of the other gates whenever an admissible fit exists. This designed grid does not estimate natural visitation. The regret is a rescaled squared error. Report signed errors, helpful and reversed blocks, even and uneven priors, each orientation, a constant comparator and decisions at safe payoffs 0.2, 0.4 and 0.6 descriptively.

## Readout and admission

On positive questions use the native Yes minus No log odds. Negate that quantity on the opposite question. For each question and polarity fit a separate BG standardized ridge logistic map on the 16 calibration worlds only, weighting every item and stated probability equally. The ridge coefficient is 0.001. Apply the sigmoid to the arithmetic mean of the two fitted log odds. No posterior-supplied story or state prediction can substitute for the action outcome.

1. Require complete validated score records with positive answer mass and median mass at least 0.5 overall and within each outcome polarity in each split. Report state mass separately. Require converged finite outcome fits with strictly positive slopes. On each calibration world held out in turn, compare the combined response at stated 0.8 against 0.2 using maps trained on the other 15. Require mean increase at least 0.30, strictly positive lower endpoint of a two-sided 95 percent paired Student interval and at least 13 positive increases. Report state fit failures separately.
2. Within each polarity on raw oriented outcome scores, require sure-seen above every plain open prior and every open prior above sure-empty on at least 44 practice items. The three plain open priors are 0.2, 0.5 and 0.8. The five supplied-posterior stories provide a separate diagnostic.
3. Require the stated half-share criterion. Preserve the separate MD cue-use and combining checks. For these two diagnostics alone transform the outcome probability to $\min(1,q/0.8)$. Cue use averages target minus other for helpful and other minus target for reversed at the even prior. Combining averages the four higher-minus-lower prior contrasts holding cue name and reliability fixed. Require means of at least 0.20 and 0.10 respectively, each with strictly positive lower Student endpoint and at least 39 positive items.
4. At the even prior within each calibrated outcome polarity, require mean random A minus reversed A and reversed B minus random B to reach 0.08 separately. Also report helpful A minus random A and random B minus helpful B. Each reference has the same name, wording and prior with reliability one half. The random controls stay outside all eight-cell estimates.

These gates qualify an aggregate prerequisite. They do not establish useful responses in both reliability directions separately. For example, responding 0.40 to every helpful and random cell while answering every reversed cell exactly gives share 0.75, cue use 0.40, combining 0.20 and both reversal gains 0.32. Helpful responses in that example carry no information. Always inspect the separately reported helpful contrasts before attributing bidirectional competence.

Resample calibration and practice items independently with replacement, drawing 16 then 48 indices in each of 10,000 iterations with a single PCG64 stream seeded 24120036. Refit both outcome maps each time. Preserve all repeated cells and polarities from each selected item. Count unconverged, nonfinite or nonpositive-slope fits as invalid. Suppress the 2.5th and 97.5th percentile interval when fewer than 95 percent are valid. Report the denominator and pass frequency among valid draws. Admission uses the point estimate. Adjacent items share object names, limiting extrapolation.

## Technical qualification and custody

Use the unchanged EvidenceModel offline loader, revision, template checks and full-vocabulary binary64 normalization. Save every raw native score, log probability, token digest, mass, activation probe, device, source manifest, timing and attempt receipt. Save the oriented logits in record order and verify the deterministic sign flip on reload. Use H100 BF16 for primary and a fresh process repeat, H200 full FP32 for precision. This comparison changes both hardware and dtype. Missing full precision is an operational hold. A different numerical path cannot replace it.

Require both technical items and both prespecified development sentinels to pass strict plain settled ordering in each outcome polarity on all three paths. Apply the mass checks within these two-item subsets separately by split and path. Require identical paired token sequences and answer IDs. For each item, question and polarity, bound absolute changes of signed contrasts by 0.10 nat and 0.01 conditional Yes/No probability for repeat, 0.20 nat and 0.02 probability for precision. Orient first, apply the sigmoid for probability, then difference within item. The engineering contrasts precede calibration.

Calibration uses stated 0.8 minus 0.2. Practice uses each of the four even-prior informative cells against its same-name random reference, both even-prior A minus B differences, all four combining contrasts, supplied-posterior high minus low and seen minus empty, plain seen minus each open and each open minus empty, and the two stated-state outcomes against each other. Negative pair indexes in metrics refer to the final two random controls. Single-row changes are descriptive. Refit using each alternate path's two calibration items. Recalculate decisions replacing calibration only, practice only and both together. Any change in an outcome gate requires wider rescoring before interpretation. State diagnostics never rescue or replace outcome gates.

Deliberately stop after one technical family, verify and resume. Freeze a passing technical gate externally before development. For timing, use the slower example of each component including its own token preflight, include model loading and verified weight staging, allow 30 percent plus 600 seconds with at least 15 minutes, and check live site limits externally. Score calibration and practice in disjoint directories under each development path. The fit step reads only technical and calibration scores. A failed calibration release blocks practice analysis. Record the exact maps file digest independently before analysis. Analysis verifies both external pins and rederives all prerequisite records before its first practice read. This enforces the software read order. Separate custody of the pins is an operational responsibility.

Run each command in a separate process. Use an empty destination for regenerating the manifest or planted checks. Score in primary, repeat and precision order. Use the deliberate stop flag only on the first technical primary invocation, then resume without the flag. Supply the externally recorded technical digest on every development score. Exit code 3 means a clean scoring stop. Code 4 means an evaluated failed gate with a saved release. A missing output after an exception is an operational hold.

~~~sh
python -m wf.research.sgu_screen manifest --root "$MANIFEST"
python -m wf.research.sgu_screen.planted --root "$PLANTED"
python -m wf.research.sgu_screen score --root "$ROOT" --stage technical --pass-id primary --expected-gpu H100 --stop-after-one
python -m wf.research.sgu_screen score --root "$ROOT" --stage technical --pass-id "$PASS" --expected-gpu "$GPU"
python -m wf.research.sgu_screen admit-technical --root "$ROOT"
python -m wf.research.sgu_screen score --root "$ROOT" --stage development --pass-id "$PASS" --expected-gpu "$GPU" --technical-sha256 "$TECH"
python -m wf.research.sgu_screen fit --root "$ROOT" --technical-sha256 "$TECH"
python -m wf.research.sgu_screen analyze --root "$ROOT" --technical-sha256 "$TECH" --maps-sha256 "$MAPS"
~~~

The independent pins refer to technical/gate.json and calibration/maps.json. Each release includes a report and SHA256SUMS. No release authorizes or launches a subsequent policy or goal experiment.
