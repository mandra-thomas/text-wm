# Running the published measurement analyses

The three analyses reuse archived scores. You can run the synthetic tests and regenerate the ALFWorld report and figures from this directory alone. Recomputing the estimates also requires the original score archives and Git objects. The crafting analysis additionally requires the original list of reserved games. Neither the score archives nor that list is included here.

## What changed for publication

- In `analyze.py`, `--repo` selects the Git checkout for the comparison between the two versions of the scoring code. It defaults to the current directory. This removes a fixed assumption about the archive's location relative to the checkout.
- In `downstream.py`, `--excluded` supplies the original exclusion file in both modes. The manifest uses the logical key `sealed_games_depdag.txt` regardless of the local path. The loader still checks the file digest and independently checks that the 69 excluded games exactly match the reserved set defined by the deterministic split. It checks the game and partition before decoding score values.
- In `report_core.py`, Matplotlib uses a temporary configuration directory when `MPLCONFIGDIR` is unset. The report reads `core/metrics.json` relative to the script and writes beside the script.
- `x2_analysis.py` and the three test files are byte-identical to the archived versions. X2 imports the adjacent `analyze.py`. Give X2 an explicit `--out` directory to avoid overwriting the published results.

The original metrics and manifests identify the scripts used for the runs. Rerunning the public scripts will record new code digests for X1 and crafting. X1 source paths also depend on the archive argument. These differences concern provenance. No scoring, qualification, exclusion, estimator or resampling rules changed.

## Tests and report from published data

Run the commands from the Git checkout root. The tests and figure regeneration were checked with Python 3.14.3, NumPy 2.4.6, pytest 9.2.0 and Matplotlib 3.11.2. Use a Python environment containing those packages. Keep assertions enabled because X1 uses them for validation.

```sh
set -eu
py="$PWD/.venv/bin/python"
study="$PWD/notes/research/measurement_2026-12-23"
out=$(mktemp -d)
printf 'Outputs in %s\n' "$out"
"$py" -B -m pytest -q -p no:cacheprovider "$study/test_analysis.py" \
    "$study/test_downstream.py" "$study/test_x2_analysis.py"
mkdir -p "$out/report/core"
cp "$study/core/metrics.json" "$out/report/core/"
cp "$study/report_core.py" "$out/report/"
"$py" "$out/report/report_core.py"
```

All 40 synthetic tests passed. Regeneration from the archived metrics matched the original report and all three PNGs byte for byte. Each PDF matched after ignoring its creation date. Fonts and plotting library versions can affect rendering on other machines.

## Recompute from the original inputs

Continue in the same shell. Set `ARCHIVE` to the directory containing `research_2026-12/`. Set `EXCLUDED` to the original exclusion file if running crafting. The repository must contain the commits recorded in the X1 run metadata, the two commits listed in `x2_analysis.py` and the crafting source revision in `downstream.py`. A shallow checkout may lack these objects. Stop if a digest, population or qualification check fails.

```sh
: "${ARCHIVE:?Set ARCHIVE to the score archive root}"
"$py" "$study/analyze.py" --repo "$PWD" --archive "$ARCHIVE" --out "$out/core"
cp "$study/report_core.py" "$out/"
"$py" "$out/report_core.py"
"$py" "$study/x2_analysis.py" --repo "$PWD" --archive "$ARCHIVE" --out "$out/x2"

: "${EXCLUDED:?Set EXCLUDED to the original exclusion file}"
"$py" "$study/downstream.py" --repo "$PWD" --archive "$ARCHIVE" \
    --excluded "$EXCLUDED" --metadata-only
"$py" "$study/downstream.py" --repo "$PWD" --archive "$ARCHIVE" \
    --excluded "$EXCLUDED" --out "$out/downstream_results"
```

The publication check compared the archived and public source, ran the tests and report, checked both Git comparisons and ran crafting in metadata-only mode. All four models passed the permitted-key coverage check without decoding score values. Omitting the exclusion file or supplying an empty one stopped the loader. The publication check did not rerun the numerical analyses.
