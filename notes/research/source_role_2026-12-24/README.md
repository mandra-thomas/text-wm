# Gemma matched source-role experiment

Read the [prospective protocol](PROTOCOL.md) and [literal prompts](examples.json) before any scoring. The half-prior box, two conditionally independent sources, masking coins, action, reply codes and generation descriptions are held fixed. Only the designation of one source changes within the matched comparison. This development instrument tests whether a named object is interpreted differently when it appears in the assigned objective and when it is quoted in a notice.

## Reproduction

Run from the pinned checkout. The manifest builder also needs the historical CSA commit in the local Git object store for the object-pair overlap audit. Supply a fresh output folder.

```sh
python -m pytest -q tests/test_source_role.py
python -m wf.research.source_role.validate --out /tmp/new-source-role-validation
```

The [planted validation](planted/report.md) uses synthetic responses. It exercises all 32 development families and both numerical comparison paths with planted success and failure cases. The test suite separately exercises the complete two-family technical scorer, checkpoint, repeat, precision and analysis using a programmed CPU adapter. These checks cannot attest native Gemma tokenization, memory feasibility, speed, validity or directional response.

## Technical scoring

The launcher supplies a clean pinned source checkout, `SOURCE_ROLE_COMMIT` containing its full revision, the model stack from the evidence-processing pilot, and a verified node-local Gemma cache. The GPU launcher records the positive measured weight staging duration in `SOURCE_ROLE_WEIGHT_SECONDS`. Keep the output root external to the checkout. The first planned stop exits with status 3 after saving one family and a stop receipt. Require the matching receipt before resume. The subsequent processes use the same data root and unchanged code. Use H100 for both primary invocations and repeat and H200 for precision.

```sh
python -m wf.research.source_role.score --root "$RUN" --stage technical --pass-id primary --expected-gpu H100 --limit-families 1
python -m wf.research.source_role.score --root "$RUN" --stage technical --pass-id primary --expected-gpu H100
python -m wf.research.source_role.score --root "$RUN" --stage technical --pass-id repeat --expected-gpu H100
python -m wf.research.source_role.score --root "$RUN" --stage technical --pass-id precision --expected-gpu H200
python -m wf.research.source_role.analysis --root "$RUN" --stage technical
```

Store each stage's scores under its own pass directory. A final `done.json` binds all expected family files, the run identity and attempt journals. CPU analysis validates the score inventory and numerical checks before publishing a sealed report, metrics and gate in `technical/analysis/`. A failed technical screen ends expansion on this path. Preserve all failed checks.

A development run additionally requires a reviewed decision file and the same measured per-pass allocation from the technical gate, supplied as `SOURCE_ROLE_MINUTES` for each GPU phase. The decision JSON has model, commit, stage `dev`, approved true, technical_gate_sha256 and allocation_minutes exactly as computed. Pass its path to both the scorer and analysis through `--decision`. Use `--stage dev` and no family limit on every invocation. There is no automatic development launch or confirmation interface. Archive the gate and underlying raw diagnostics along with any result.
