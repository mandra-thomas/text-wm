# Matched source roles on the API

The [prospective specification](PROTOCOL.md) fixes a smaller API adaptation of the [native matched-role experiment](native/PROTOCOL.md). This package reproduced the original stimulus digests and verified every selected role pair, independently calculated every posterior and tested known signals. The [offline verification](validation.json) has zero provider calls. Native development data and the API experiment have distinct qualification and interpretation.

## Reproduction

With Python 3.11 or later, NumPy and SciPy, run these commands from this directory.

```sh
shasum -a 256 -c initial.sha256
python -B panels.py
python -B verify.py
```

The generator verifies the original 34 family digests from commit `217ac6eb306670eb0e5d4e8e489c64217c906ca2`, regenerates the frozen JSONL files and refuses changed content. The independent verifier can also check for overlap with the original 42 API request files. Use `python -B verify.py --existing ORIGINAL_CAMPAIGN_DIR`, with the original house and worlds manifests regenerated. Every main comparison consists of the same physical action, the same quoted instructions, the same assignment law and the same output mapping on both sides. Only the designation of the focal message changes.

Each local export is its complete manifest with a controller result attached to every item. Technical, development control, primary and optional companion stages are cumulative. Use these commands with the available files.

```sh
python -B analyze.py pilot.jsonl
python -B analyze.py pilot.jsonl controls.jsonl
python -B analyze.py pilot.jsonl controls.jsonl primary.jsonl
python -B analyze.py pilot.jsonl controls.jsonl primary.jsonl interaction.jsonl
python -B compare.py --lower low/pilot.jsonl low/controls.jsonl low/primary.jsonl --higher high/pilot.jsonl high/controls.jsonl high/primary.jsonl
```

The `gate` object has separate probability and behavior indicators. There is no scientific inference from the technical or development screen. Eligible main results report per-model signed and absolute family effects, paired identification intervals and uncertainty. A null endpoint denotes an unbounded interval end. The normalized channel conditions on P and Q. The score channel reports log-odds differences for those same candidates. Measured response probabilities can leave an interval even for completed responses. The behavior channel treats an invalid or truncated answer as wholly unresolved. The paired reasoning comparison uses only the behavioral channel and requires both settings to qualify at the same stage.
