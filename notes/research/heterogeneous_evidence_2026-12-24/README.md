# Heterogeneous evidence CPU campaign

Start with [the scientific assessment](ASSESSMENT.md), then [Paper B reuse](PAPER_B_AUDIT.md), [settled-state and shrinkage results](LS_RESULTS.md), and [the technical inference protocol](TECHNICAL_PROTOCOL.md). These are exploratory analyses. No new native model outcomes are included.

Numerical outputs are in `ls_outputs/`, `paperb_outputs/` and `fixture_outputs/`. Reviews are in `reviews/`. `TECHNICAL_LOCK.json` freezes only the technical instrument; it does not freeze or authorize development. `SHA256SUMS` records package bytes.

Run tests using a Python environment with numpy, scipy and pytest. Set `HETERO_BACKEND` to a clean checkout of backend commit `217ac6eb306670eb0e5d4e8e489c64217c906ca2` for the native reader tests; these tests otherwise skip. From this directory:

```sh
python -B -m pytest -q -p no:cacheprovider test_ls_followup.py test_paperb_reuse.py test_heterogeneous.py test_technical_readback.py
python heterogeneous.py --build technical_fixture
python fixture_analysis.py
```

Archived-score analyses run from a repository checkout with the pinned git objects. Pass `--archive` explicitly to `ls_followup.py` for the earlier selective-mitigation package and to `paperb_reuse.py` for the original Paper B score archive. Input digests are checked. Their saved derived outputs are included here; this package does not duplicate the original raw archives. See each results report for commands, numerical caveats and uncertainty scope.

The original reviews remain dated records. After the implementation confirmation, two small additions rejected malformed source-record counts and recorded peak CUDA memory for each forward. All 32 tests subsequently passed without skips. The technical lock records the final bytes.
