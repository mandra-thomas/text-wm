# Reproduction

Use the project's Python environment with NumPy 2, SciPy, pytest and Matplotlib. The ledger and planted tests use only files in this branch. From the repository root, run

```sh
repo="$PWD"
archive="$repo/../text-wm-runs-archive"
cd notes/research/competence_gate_audit_2026-12-25
python="$repo/.venv/bin/python"
shasum -a 256 -c SHA256SUMS
"$python" -B integrate.py
"$python" -B -m pytest -q gate_audit/test_diagnostics.py paperb_audit/test_audit.py -p no:cacheprovider
```

The remaining steps reproduce results from original inputs. They require the archived data layout recorded in the manifests and the corresponding Git objects. Use a disposable checkout for regeneration because these scripts write derived outputs. The QFL development inputs come from commit `d3703a68`. The public tables contain aggregate results, per-seed summaries, and digests. Historical score archives and restricted reply files are separate inputs.

```sh
python="$repo/.venv/bin/python"
(cd gate_audit && "$python" -m unittest -v)
"$python" gate_audit/run.py --repo "$repo" --archive "$archive" --out gate_audit/outputs
"$python" gate_audit/supplemental.py --repo "$repo" --archive "$archive" --out gate_audit/supplemental_outputs
"$python" gate_audit/inherited.py --repo "$repo" --archive "$archive" --out gate_audit/inherited_outputs
MPLBACKEND=Agg "$python" gate_audit/plot.py
"$python" integrate.py
```

The released EXP3 analysis was also run from a temporary checkout of the published raw-data commit.

```sh
replay=$(mktemp -d)
git -C "$repo" archive 0c1cff3c wf data/ds_pa notes/research/paperA_cpu/designs/EXP3_parameters.md |
  tar -xf - -C "$replay"
package="$replay"
(cd "$replay" && "$python" -m wf.research.ds_pa.exp3_analyze \
  --params notes/research/paperA_cpu/designs/EXP3_parameters.md \
  --run "$archive/research_2026-12/EXP3/runs/main" \
  --stored "$archive/research_2026-12/DSPA/runs/conf_withlist" \
  --out "$package/gate_audit/exp3_frozen_replay")
```

Compare the new metrics in `$replay/gate_audit/exp3_frozen_replay` with `$archive/research_2026-12/EXP3/analysis/main_addendum_gemma/metrics.json`. Use the specialist reports for the remaining commands and source file manifests.
