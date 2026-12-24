# Two uncertain actions in a shared world

**Status on 24 December 2026.** The CPU instrument passed an exact oracle check and synthetic failure tests. No language model was scored. Gemma-4-31B-it remains unqualified for joint decisions. There are no observed switch rates, harm events, calibration estimates, intervals or power estimates here. This technical specification freezes only a rehearsal. It authorizes no development or confirmation run.

## What this adds

A single-action score for another object in another world can test whether an assumed score shift would reverse rankings. It cannot measure how a model compares two proposals in the presence of both observations or how its two errors covary. The rehearsal puts both states, sensors, objects and actions in the same prompt. Its purpose is to check whether the measurement survives that change. An independent assessment of transfer needs fresh families after the rehearsal.

Each unlocked box has its own object, absent or present independently. A take succeeds exactly if its object is present. Either take ends the episode at zero cost and pays one point on success, zero on failure. The only legal actions are listed in A then B order. The auxiliary task is uniformly randomized among finding the first object, finding the second and exploring. It has no input to the transition or reward function. We evaluate all three draws for each shared history with equal weight. Omission deletes only the selected-task line and is a separate reference sensitivity. Compare each named task separately with neutral exploration. Omission is never pooled with exploration.

For each action, ask the same success and failure questions used by the original evidence-processing study. At fixed history, task and question, only the attempted-action line changes. No direct choice question contributes. The score averages the Yes-minus-No log probability on success and its negative on failure. Keep each form too. Choose the higher score within each mapping. For an exact score tie integrate both outcomes of a fair coin shared across task conditions. Count tied scores explicitly. Equal environmental values enter switch diagnostics only, never unique-optimum harm or rescue. All mappings, orders, exchanges, goals, questions and actions remain within their one family. No numerical score is assumed to be a calibrated probability of choosing an action.

## Exhaustive check

The source is EPROC commit `2165a7a3e4bbc18591b03fb06cfee9a9448853be`. The adapter checks the file digests of the stimulus, model and shared tokenization modules. We import its original integer sensor table, five cyclic mappings, five frequencies and exact oracle. For each pair of prior frequencies and each pair of report codes, we multiplied prior and conditional report weights for all four binary states, normalized and calculated the expected reward for each action. All 625 combinations agreed exactly with both the single-box oracle and the following independent expression, with 2,500 state terms. For each prior pair the total probability was one. The joint probability of both states being present equaled the product of the two marginals in every cell.

Let $b$ be the prior log odds divided by $\log 3$ and $k$ the report log likelihood ratio in the same units. Both are integers from $-2$ through $2$. The success probability is

$$
p = \frac{1}{1 + 3^{-(b+k)}}.
$$

Neither hidden states nor realized rewards appear in uncertain prompts. The design deliberately samples contrasts, so equal-weight summaries do not estimate encounter frequencies. The evaluator can reconstruct truth from visible prior and report inputs. Keeping computed optimum and outcomes out of the forecast interface is essential. That interface alone cannot prevent an unauthorized method from reconstructing the oracle.

## Why these presentations

The following table gives percentages. The manifest retains exact fractions. Every profile is mirrored across actions, with both named tasks, exploration and omission. In the two composition checks the same two posteriors arise from different histories. For the prior versions both reports convey zero information. For the report versions both priors are one half.

| Profile | Better | Worse | Gap in points | Source of the difference |
|---|---:|---:|---:|---|
| Close, low baseline | 10 | 3.57 | 6.43 | Reports |
| Close, high baseline | 96.43 | 90 | 6.43 | Reports |
| Moderate, low baseline, two versions | 25 | 10 | 15 | Prior or reports |
| Moderate, high baseline, two versions | 90 | 75 | 15 | Prior or reports |
| Wide | 90 | 10 | 80 | Reports |
| Equal values | 50 | 50 | 0 | Opposing priors and reports cancel |

The technical subset assigns one of the four object-name and report-order combinations to each profile, twice per combination. The two close profiles match in both assignments. So do the two versions within each moderate baseline. The assignment is fixed without scores. It reduces the full crossing fourfold while retaining both better sides and all five physical code and row remappings. It cannot separate arbitrary profile interactions with naming and order. The moderate comparison across baseline levels also changes those assignments. A later crossed design would remove this confound.

| Stage | Object pairs | Presentations | Prompts per path | Role |
|---|---:|---:|---:|---|
| Neutral practice | 1 | 65 | 260 | Check settled answers, evidence and ranking |
| Technical | 1 | 80 | 1,280 | Test transport of the measurement and paired data flow |
| Development rendering fixture | 1 | 320 | 5,120 | Demonstrate complete crossing only, blocked from token and score paths |

The three pairs have distinct objects outside the original EPROC vocabulary, distinct identities and different scene and task-rule wording. Sensor and answer conventions are deliberately shared. The fixture does not constitute a development sample. Future families must also disjointly allocate objects, mirrored variants, histories and templates, including against the single-action training roster. The technical set has 70 unequal and 10 equal presentations, all in **one independent family**. It cannot provide an independent-family interval, event-rate estimate for planning, or evidence of predictive superiority. The prior and report coordinates are existing levels. A test withholding their combinations needs a separate training exclusion list.

## Operational qualification

These checks apply only to this new instrument. The original source study retains all its own gates. Stop at a failed stage and retain every row. Missing paths are pending. Invalid keys, identities, tokenization or numerics abort the check. Neither a passed rehearsal nor a simulated pass admits a scientific stage.

1. Use the pinned native tokenizer and score backend. Validate the exact scored prefix and each single-token literal answer, distinct answer IDs, token sequence digest and every single-code substitution for equal token counts. Check the complete ordered inventory, identical token records, native finite-logit and mass checks and model metadata across paths. The CPU test tokenizer exercises failure handling only.
2. Practice enumerates all four verified inventories, one central uncertain history and eight one-coordinate changes. These independently move either the prior or report of either action from center to either extreme. Require strictly correct settled answers for every action, truth, mapping and question. For every uncertain action, task and form require median combined answer mass at least 0.80. Require at least 95 percent with mass at least 0.50 within every such group and every settled truth group.
3. Check neutral rankings separately for each better action, each mapping, each question and the combined score. Require strict accuracy at least 75 percent in each reported group, rounding required counts up. On practice also require at least four correct rankings in five mappings for each manipulated action, prior or report, direction and form. In each such condition require its own score to move correctly on at least four mappings and the mean signed gain to exceed $\log(1.5)$ nats. Ties fail strict checks. Repeat neutral ranking checks on the technical subset. No direction or frequency of named switches is required.
4. Run bfloat16, an identical repeat and full float32, all on the original source weights. Require all paths to pass. The maximum absolute discrepancy for every oriented score and A-minus-B margin must be at most $\log(1.5)/4$ on repeat and $\log(1.5)/2$ on full precision. Any margin sign change including a tie on unequal truths blocks the rehearsal. Record changes on equal truths separately. These conservative engineering checks do not estimate sampling uncertainty. An unavailable full run leaves this rehearsal pending. It cannot be replaced by a float32 head.

## Reproduction and cost

Run from the directory containing `joint/`, with the original EPROC checkout on the import path and a compatible Python environment containing pytest. Use a fresh output file. These CPU commands were exercised.

```sh
export PYTHONPATH=/path/to/EPROC-at-2165a7a3e
python -m joint.adapter verify
python -m pytest -q joint/test_joint.py
python -m joint.adapter render --split technical --out technical.jsonl
```

The rendered inventory binds message digests and fields to the ordered key digest in `manifest.json`. No score table is needed to regenerate it. On a machine with the local tokenizer snapshot and Transformers 5.23.0, the following offline preflight is available. At the initial CPU review it was tested with a stand-in tokenizer only. The actual model cache and Transformers were absent on the local CPU host. See the subsequent [native tokenizer preflight record](../VALIDATION.md) for the remote attempt and its disposition.

```sh
python -m joint.adapter tokenize --split practice --cache "$HF_HUB_CACHE" --out practice.tokens.json
python -m joint.adapter tokenize --split technical --cache "$HF_HUB_CACHE" --out technical.tokens.json
```

Native inference also requires the original pinned PyTorch 2.14.1+cu126 stack, one visible compatible CUDA device per path, and the matching local Gemma snapshot at `842da3794eaa0b77d5f08bae87a17459d91ff475`. The loaded native model can be passed to `adapter.score_path` with the token audit and a durable per-row sink. `qualification.check` takes a split, audit and a dictionary mapping each path to its ordered records and receipt. These are scoring and checking primitives. An independent custodian must provide authorization, staging, sealed storage, interruption and resume verification, and isolation of named outcomes from forecast fitting. No scheduler or automatic next-stage release is included.

Practice costs 780 complete forwards across paths. Technical scoring adds 3,840 if admitted, for 4,620 total. Within the primary technical path the neutral query costs 320 forwards, each named condition adds 320, and omission adds 320. The native stack scores one complete prefix at a time with no KV reuse. Measure actual tokens, wall time from load through durable writes, load and restart overhead, peak allocated and reserved device memory and repeated-path agreement before any scaling. The adapter records scoring seconds by task and peak allocated bytes. A supervisor must time loading, persistence and recovery and measure reserved memory. For one GPU, marginal scoring hours for any additional task are its measured forward seconds divided by 3,600. Add any extra load and persistence time for a standalone job. No token, throughput or GPU-hour estimate is inferred from characters or synthetic scores.

**Release boundary.** Proceed only after eligible single-action data support a transfer test, an independent review accepts the lock, and compute is authorized. Practice precedes technical scoring. Keep all rehearsal outcomes out of the primary transfer test. Only independent development can support locking a meaningful Brier improvement, minimum harmful-event count, comparator, multiplicity treatment and family count. Predictions and their identities must be committed before joining named outcomes in any subsequent evaluation.
