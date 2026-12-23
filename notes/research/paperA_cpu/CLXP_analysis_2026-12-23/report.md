# TextCraft pilot data and analysis record

The [results note](../CLXP_results.md) gives the measured outcomes and the limits of the projected qualification rates. [metrics.json](metrics.json) is the unchanged output of CPU job 7922680, which took 7 minutes and 14 seconds on 23 December 2026. The SHA-256 of the analysis module matched [the implementation at c827b89](../../../../wf/research/clx/pilot_analysis.py). The [deviations log](../../../deviations.md) records the Qwen3-32B manifest repair before scoring (D1) and corrections to the pilot analysis before its first output (D2).

## Coverage and generation checks

All three proposers completed 215 matched pairs. Each package contains 430 episode files, 215 state caches, one smoke record and one run record. Checks against [the fixed sample](../../../../wf/research/clx/data/pilot_goals.json) found all expected keys and both arms. The episode actions and replies agree with the recorded candidate labels and the selected policy at every step. All of the original budget-specific success rates and paired mean interaction savings were also checked against the episodes. No candidate had missing regret in the analysis.

| Proposer | Main job | Resume | GPU time of main job | Unique cached states | Unparsed completions | Peak allocated MiB |
|---|---:|---:|---|---:|---:|---:|
| Gemma-4-31B-it | 7891737 | 7891738 | 5 h 6 min 8 s | 4,993 | 310 of 59,916 | 77,386 |
| Qwen3-32B | 7899680 | 7899681 | 11 h 4 min 42 s | 10,922 | 533 of 131,064 | 74,458 |
| Qwen3.8-27B | 7891741 | 7899682 | 10 h 34 min 51 s | 8,679 | 2 of 104,148 | 60,206 |

The fraction of unparsed completions was below 1% for every proposer. The eight-sample lists were empty in 2, 8 and 0 cached states respectively. Each state has a greedy completion and eleven sampled completions. Both episode policies used the first eight completions. The last four extend the proposal list solely for an offline comparison.

| Proposer | Single action with eight completions | Single action with twelve | Seconds per new state | Projected decisions per episode at cap eight |
|---|---:|---:|---:|---:|
| Gemma-4-31B-it | 92.03% | 91.13% | 3.63 | 0.320 |
| Qwen3-32B | 66.39% | 62.51% | 3.62 | 0.948 |
| Qwen3.8-27B | 51.31% | 48.44% | 4.37 | 2.355 |

The final column uses the same simulated acceptance probabilities and interpolation across the unsampled plan lengths as the results note. Raising the cap from five to eight increased projected exposure by less than 2% in each case, below the proposed 20% criterion. Extending the sample count from eight to twelve reduced the share of single actions by less than four percentage points for every proposer, below the proposed ten-point criterion. Projected first-choice success at the largest budget exceeded 60% for every proposer. No proposer’s simulated first qualification rate reached 50%. These observations do not support increasing the cap, adding samples, adding a larger budget, or reordering the proposers by the pilot’s stated criteria.

## Interpretation and uncertainty

The exposure alternatives in the metrics include an additional operating point that accepts 97% of feasible actions and 10% of infeasible ones. The analysis simulates independent acceptance decisions, so it cannot estimate effects of correlated verifier errors. Exposure counts are point projections. For the first qualification simulation, the standard deviation across goal resamples of the conditional pass rate is 0.0000 for Gemma, 0.0053 for Qwen3-32B and 0.0143 for Qwen3.8-27B. The simulation draws normally distributed goal and residual effects and separate binary successes for the two arms. It does not measure qualification directly or propagate all uncertainty in the assumptions.

In the central scenario at the lower exposure floor, the best single proposer and a calculation assuming independence across proposers both give about 0.187% for reaching any confirmatory contrast. Only one proposer cleared this exposure projection. The alternative labeled `spec_literal_pooledG1_x_maxG2` pools first-stage probabilities independently of which proposer meets the exposure constraint. That alternative gives about 0.213% and is retained for transparency. The projected probability of reaching the primary transfer comparison with the best single proposer is about 0.054%. At the higher floor all these projections are zero. The scoring pilot contains no task-line comparison.

## Provenance and reproduction

The execution logs record `research-CLX-pilot-2026-12-23` at `a76c8a4` for Gemma and Qwen3.8-27B, and `research-CLX-pilot-2026-12-23b` at `0f84e20` for Qwen3-32B. The model configuration returned a null `commit_hash` for each run. That field does not independently confirm the model revision. [The proposer module](../../../../wf/research/clx/proposer.py) specifies the model revisions, and the execution tags identify the code. The two new Qwen packages omit the host name and GPU identifier from the run metadata. The episode, state and smoke files are byte-identical to the archived records. Original run metadata digests appear in [integrity.json](integrity.json).

Use a clean checkout of this results commit and the project’s CPU analysis environment. The [recipe builder](../../../../wf/textcraft/freeze.py) verifies the pinned recipe database. Reconstruct it with `python -m wf.textcraft.freeze --fetch` if missing. The three archives contain paths under `runs/`. Extract them into a common empty directory. The following commands start at the repository root and use a temporary directory for the extracted data.

```sh
records=$(mktemp -d)
pilot_path="$PWD/notes/research/paperA_cpu/CLXP_analysis_2026-12-23"
gemma_path="$PWD/notes/research/paperA_cpu/CLXP_gemma_records_2026-12-23"
(cd "$pilot_path" && shasum -a 256 -c SHA256SUMS)
(cd "$gemma_path" && shasum -a 256 -c SHA256SUMS)
tar -xzf "$gemma_path/records.tar.gz" -C "$records"
tar -xzf "$pilot_path/qwen3-32b_records.tar.gz" -C "$records"
tar -xzf "$pilot_path/qwen3.8-27b_records.tar.gz" -C "$records"
(cd "$records" && shasum -a 256 -c "$gemma_path/RECORDS_SHA256SUMS")
(cd "$records" && shasum -a 256 -c "$pilot_path/qwen3-32b_RECORDS_SHA256SUMS")
(cd "$records" && shasum -a 256 -c "$pilot_path/qwen3.8-27b_RECORDS_SHA256SUMS")
python -m wf.research.clx.pilot_analysis --workers 8 \
  --runs "$records/runs/gemma4-31b-it" "$records/runs/qwen3-32b" "$records/runs/qwen3.8-27b" \
  --sizing "$pilot_path/sizing_input.json" --out "$records/recomputed.json"
```

The public [sizing input](sizing_input.json) contains the exact `joint_probability` field used by the analysis. The remaining fields of the original planning document are unused. The original full input’s digest is in the integrity record. The analysis uses a fixed seed of 20261223. The original CPU output is preserved here without refitting.
