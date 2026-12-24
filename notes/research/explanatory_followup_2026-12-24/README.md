# Evidence processing and decision prediction: explanatory follow-up

This package adds exploratory analysis of released source-role and crafting forecasts, exact-schema supplementary evidence-processing diagnostics, and a simulator fork adapter. It does not contain new model inference or alter frozen protocols.

Start with ASSESSMENT.md. Subpackages separate distinct evidence:

- `identification/`: mathematical counterexamples and restrictions on shared monotone inference/readout explanations; programmed examples only.
- `source/`: released CSA raw-score reconstruction, order and reliability analyses, retrospective prediction checks, and a prospective matched-source analysis specification.
- `eproc/`: supplementary equivalent-posterior, within-item reversal and coherent two-opportunity diagnostics. Existing EPROC data admission remains required; planted outputs demonstrate software behavior only.
- `downstream/`: decomposition of already locked CED forecasts and native simulator replay/fork feasibility using released, blind-only QFL development records. No confirmation or reserved CED outcomes.
- `reviews/`: independent verification and dispositions.

Original numerical results and inferential decisions are retained. New exploratory intervals do not replace original simultaneous tests. A script fitting on one part of an already published archive is not independent confirmation. Support or gate failure remains not assessable. See the individual reports for pinned source commits, dependencies, commands and exact input hashes.

The public package excludes the supplied request and private execution/coordination records. SHA256SUMS binds the included artifacts. Supplemental analysis code is frozen before this supplement accesses any native EPROC or matched-source outcomes, but it neither authorizes new scoring nor modifies an existing confirmation protocol.

For the combined CPU tests, use an absolute path to the project Python environment, set `EPROC_CHECKOUT` to the pinned EPROC checkout and `QFL_CHECKOUT` to the released QFL checkout, then run from this package directory. Running from another checkout's root can import that checkout's incompatible `wf` package before `PYTHONPATH`.

```sh
PYTHONPATH="$EPROC_CHECKOUT" QFL_CHECKOUT="$QFL_CHECKOUT" "$PYTHON" -B -m pytest -q -p no:cacheprovider identification/test_identification.py source/test_csa_response.py downstream/test_downstream_components.py eproc/test_diagnostics.py
```

The source-score reconstruction itself needs a working directory inside a clone containing the pinned CSA git objects; its unit tests do not. QFL replay runs in a subprocess against its own pinned checkout so the two native packages do not share an imported module namespace.
