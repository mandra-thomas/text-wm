# LM raw scientific results and analysis inputs

See the [results note](../LM_results_2026-12-24.md), [design](../LM_design.md) and
[frozen analysis outputs](../LM_analysis/). The 16 independent gzip-compressed tar
archives here extract to one common directory. They contain 2,175 files. The prefix
of each archive identifies the originating study. All parts of a study are required.

## Coverage

| Source | What is included |
|---|---|
| LM main | All 102 final score files (814,320 JSON lines), 240 intermediate score files (396,000 lines), 42 aligned and neutral planner cache pairs, run metadata, lists, training histories, validation records and completion markers |
| Earlier training runs | 148 final score files (1,212,480 lines) from DR3 (64), TG (32), FAM (30) and B7Bt (22), with 96 historical intermediate score files (345,600 lines), metadata, validation and completion records |
| Earlier planning runs | DR3p's 48 aligned and neutral cache pairs, their metadata and all 16 episode reference sets |
| Probe definitions | DR3 and B2 main probes and DR3 calibration probes |
| Calibration | All 12 neutral-only LM runs, the two DR3 reference runs for seeds 1300 and 1301, their records and the three learning-rate decisions. The 14 final score files contain 35,280 lines, and six earlier reference checkpoint files contain 3,600 lines |

LM main comprises 60 Qwen3-8B, 12 Qwen3-14B, 12 OLMo-2-7B and nine Qwen3-1.7B
training runs, plus nine rescoring runs on stored 1.7B adapters. All 93 new training
runs use commit `865e3772008c8ee98e79441d72b4033f6de30b7e`. The nine rescoring
runs and the final analysis use `9f4db8ca84279583815ceafe0f8d735a05b18068`.
The [deviation record](../../deviations.md#2026-12-24-lm-block-f-adapter-rescoring)
describes the repair and the separate provenance checks. Earlier runs carry their
own provenance. Counts here cover the inputs and outputs of the completed scientific
study. Model weights, trained adapters, infrastructure logs and failed attempts are
outside the package. The published data suffice to rerun the analysis without models.

[manifest.json](manifest.json) identifies each member, its archive, its extracted size
in bytes, the SHA-256 of the original, the SHA-256 of the public version and the
metadata fields changed. In all, 1,583 members are byte-identical, including every
scientific score file, planner cache, probe file, episode set and gate result.
The other 592 have metadata redactions only. These are 312 run metadata files, 264
configurations, nine validation files containing adapter paths, and seven run lists.
Absolute input paths became study-relative paths. Local model cache paths retain
only a placeholder and the last path component. Machine names and scheduler identifiers
were replaced by placeholders, and original command-line arrays were cleared.
Numeric values, model identifiers, input hashes, commit identifiers and GPU descriptions
are retained. Treat paths in these records as provenance, not as instructions to train.

## Reproduce the final analysis

From the repository root, use a Python environment with NumPy and SciPy and the
repository's dependencies. The following commands assume GNU `sha256sum` or its
equivalent and an empty extraction directory. The checks in the first two lines cover
the original frozen outputs and the separate descriptive supplement respectively.

```bash
(cd notes/research/LM_analysis && sha256sum -c SHA256SUMS)
(cd notes/research/LM_analysis && sha256sum -c SUPPLEMENT_SHA256SUMS)
raw=notes/research/LM_raw
(cd "$raw" && sha256sum -c SHA256SUMS)
data=$(mktemp -d)
for part in "$raw"/*.tar.gz; do tar -xzf "$part" -C "$data"; done
manifest="$PWD/$raw/files.sha256"
(cd "$data" && sha256sum -c "$manifest")
python scripts/research/LM_analysis.py \
  --lm "$data/LM" --archive "$data" --tier preferred --procs 4 \
  --commit 865e3772008c8ee98e79441d72b4033f6de30b7e \
  --rescore-commit 9f4db8ca84279583815ceafe0f8d735a05b18068 \
  --gates "$data"/LM/calib/gate_*.json --out "$data/reproduced"
python notes/research/LM_analysis/neutral_splits.py "$data" "$data/neutral_splits.json"
```

Compare the new metrics and report under `$data/reproduced` with the distributed
[metrics](../LM_analysis/LM_metrics.json) and [report](../LM_analysis/LM_report.txt).
Numerical libraries and platforms can give small floating-point differences.
The original output hashes are for the distributed bytes. The descriptive split
is separate from the frozen analysis and checks its task gaps against the distributed
metrics. Its by-arm means use all available seeds. The paired tests in the frozen
metrics instead use each comparison's matched seeds.

To reproduce the learning-rate decisions, use the extracted inputs from the preceding
commands. Leave the original gate files in place for the main analysis.

```bash
for model in qwen3-8b qwen3-14b olmo2-7b; do
  python scripts/research/LM_gate.py --root "$data/LM/calib" \
    --probes "$data/DR3/probes/probes_calib.jsonl" --ref "$data/DR3/calib/D3" \
    --rates 1e-4 3e-4 --seeds 1300 1301 --model "$model" \
    --out "$data/reproduced/gate_$model.json"
done
```
