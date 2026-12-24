# QFL development admission record for Qwen3.5-9B

This report accompanies the [development results](../QFL_development_results_2026-12-24.md). The original machine-generated output for this stage is [metrics.json](metrics.json), an unchanged copy of the development gate record. The implementation at [2b75c123](../../../../wf/research/qfl/gates.py) writes a gate record at this stage. This explanatory report was prepared for the release. The full analysis for an admitted model requires a completed confirmatory run and was not invoked.

## Development checks

The [run metadata](runs/qfl_dev/qwen3.5-9b/run_meta.json) identify commit `2b75c123233082d4febe9223a889e92234dc440c`, development seed 31221001 and the NVIDIA A40 device type. Job 7922640 wrote 240 [episode records](runs/qfl_dev/qwen3.5-9b/episodes_shard0.jsonl) across 60 games, with 2,973 [cached score records](runs/qfl_dev/qwen3.5-9b/scores_shard0.jsonl). All cached rows use the goal-blind prompt.

Admission requires both token checks (G0), both prior qualification decisions (G1), finite thresholds for both readouts (G4), all six exposure checks (G3) and at least one development competence pass (G2). All passed here, including both G2 checks. For G2, the upper bound of the 95% paired bootstrap interval for verifier minus no verifier must be below zero. The frozen calculation uses 2,000 bootstrap samples of whole episodes and seed 31221003. The exact stored contrasts and paired sign-flip results are under `detail.G2_dev` in the gate record.

Each exposure share uses all decision steps of that verifier as the denominator. The second check counts an infeasible goal craft being proposed, regardless of the alternatives, following [clarification 2](../designs/QFL_implementation_clarifications.md). Requiring a feasible alternative gives the same observed shares here.

| Decision steps | Count | Mixed feasible and infeasible choices | Infeasible goal craft proposed | Useful non-goal action proposed |
| --- | ---: | ---: | ---: | ---: |
| Minimum share | — | 20% | 10% | 20% |
| Next observation | 520 | 74.04% | 60.77% | 88.46% |
| Yes/no | 516 | 74.03% | 59.88% | 88.37% |

The [outcome qualification](runs/qualification/qwen3.5-9b/gate.json) and [yes/no qualification](../../DS/dsq_qual/qual_metrics.json) predate this run. The outcome qualification covered 401 states. QFL reused the [outcome thresholds](runs/calib/qwen3.5-9b/qfl_thresholds_outcome.json) and [yes/no thresholds](../../../../data/ds_pa/dscl_calib_v1.json) calibrated on 210 earlier games, including 150 previously used for confirmation in the earlier study, as specified in section 3. No new qualification phase was required for this model. Section 6 also describes a descriptive within-state discrimination statistic on development trajectories. The frozen gate writer does not emit it. The qualification file’s within-state statistic describes earlier games.

The [five-episode development smoke test](runs/qfl_devsmoke/qwen3.5-9b/smoke.json) and [twelve-episode load test](runs/qfl_load/qwen3.5-9b/load.json) contribute no episodes to the gate calculation. The [archived-query check](runs/qfl_devsmoke/qwen3.5-9b/b1_rescore.json) rebuilt 200 earlier qualification prompts with zero mismatches. All 200 rounded scores were within one sixty-fourth of a nat of their archived values. This check was descriptive.

## Ranking feasible actions within a decision

The [design](../designs/QFL_question_free_closed_loop.md) calls for a descriptive game-level measure in section 6, lines 418–419. The named reference [analyze_dspa.py, lines 321–345](../../../../wf/research/ds_pa/analyze_dspa.py#L321-L345) averages its blind scores across mixed states and uses per-game averages for a paired difference. These are distinct weighting conventions. This [supplement](within_state.py) reports both for each blind verifier, without constructing a task-line difference. It was reconstructed from the saved traces for publication, separately from the original admission record. Neither summary enters a gate.

For every decision with feasible and infeasible proposals, the area under the receiver operating characteristic curve (AUROC) is the fraction of feasible–infeasible pairs in which the feasible action scores higher, giving half credit for ties. We used each recorded decision once, applying [auroc_exact](../../../../wf/research/ds/existing_data.py#L117-L126) at the implementation commit above to its feasibility labels and rounded blind scores. All mixed decisions had complete scores and every game had at least one mixed decision. The game-weighted column averages within each game first. The decision-weighted column gives each mixed decision the same weight across all games. The [full results](within_state.json) include each game’s mean and count.

| Goal-blind verifier | Games | Mixed decisions | Equal weight per game | Equal weight per mixed decision |
| --- | ---: | ---: | ---: | ---: |
| Next observation | 60 | 385 | 0.8777 | 0.8531 |
| Yes/no | 60 | 382 | 0.8993 | 0.8821 |

The script's hand check gives the first game a correct ranking and a tie, and the second game an incorrect ranking. The respective means are 0.375 with equal game weights and 0.5 with equal decision weights. A step with only feasible proposals is excluded. An incomplete mixed step triggers an error.

To reproduce the supplement from the repository root, run the following.

```sh
folder=notes/research/paperA_cpu/QFL_development_analysis_2026-12-24
PYTHONPATH=. python "$folder/within_state.py" | diff - "$folder/within_state.json"
```

## Integrity and reproduction

[SOURCE_SHA256SUMS](SOURCE_SHA256SUMS) lists the original hashes relative to the source bundle, including the prior outcome qualification gate. [SHA256SUMS](SHA256SUMS) covers the published files. The public copies replace the machine name with `redacted` in the job record, episode rows and score rows. The device model is retained. Only the two shard hashes in the public [completion record](runs/qfl_dev/qwen3.5-9b/DONE.json) and its hash in the public [gate record](runs/gates/qwen3.5-9b/gates.json) changed to reflect those edits. [DONE.original.json](DONE.original.json) and [metrics.json](metrics.json) preserve the original bindings. No score, trajectory, gate or decision changed.

From the repository root with the project's Python dependencies installed, run the following to verify the release and recompute the development checks in memory. The frozen development calculation reproduced the gate record on both the original and published inputs.

```sh
(cd notes/research/paperA_cpu/QFL_development_analysis_2026-12-24 && shasum -a 256 -c SHA256SUMS)
python - <<'PY'
import json
from pathlib import Path
from wf.research.qfl.gates import compute

base = Path("notes/research/paperA_cpu/QFL_development_analysis_2026-12-24/runs")
model = "qwen3.5-9b"
result = compute(base, model, base / "qualification" / model / "gate.json")
assert result == json.loads((base / "gates" / model / "gates.json").read_text())
original = json.loads((base.parent / "metrics.json").read_text())
assert result == dict(original, dev_done_sha256=result["dev_done_sha256"])
print("Development gates reproduced")
PY
```
