# Joint rehearsal review response, 24 December 2026

The independent review found that an incorrectly labeled repeat could pass as a full-precision forward. That finding was valid. This revision changes the qualification software and what gets recorded, with no changes to the generator, manifests, number of queries, ranking thresholds or study admission. No native scoring took place.

## Receipt validation

The adapter now records an execution identifier and a digest covering path, source and runtime metadata, input audit, ordered score digest, memory and task timings. It binds the four joint implementation and manifest files and the native code identity. The checker requires the complete native metadata schema, calls EPROC's original identity and projection validators and applies the original cross-path comparison with explicit checks of observed runtime fields. An unchanged repeat must match the entire primary metadata record. Only the GPU, model configuration digest, precision-dependent fields and actual dtypes may differ for the full forward. Total parameter count and measured projection names must agree.

The full path requires float32 parameters, float32 projection inputs and outputs on at least three text layers and float32 logits. The bfloat16 path permits retained float32 layers as in the native loader. Both paths require matching source-file records with verified aggregate digests, pinned roster, model and tokenizer revisions, template options, native software stack, single unpadded forwards, disabled TF32, autocast and caching, and double-precision normalization. Reported revisions may be absent values only where the native loader permits them. Missing fields fail.

The checker recalculates token totals, medians and maxima, checks task timing keys and positive finite durations and requires positive integer peak allocated bytes. The receipt binds those measurements. It cannot establish that the recorded hardware, model, timings, source files, activation probes or distinct executions were real. A custodian still has to retain the original seals, match them to independently authorized executions and immutable code, check actual weight and token inputs and time loading, durable writes and recovery. The native probes sample projection boundaries. They cannot certify precision inside every kernel. At roughly 31.27 billion parameters the float32 weights alone require roughly 125 decimal GB, beyond one 80 GB device. Without the full pass, the rehearsal stays pending.

## Ties and denominators

The checker reports exact zero margins by path, task, question and combined score, separated by settled versus uncertain and equal versus unique truth. The downstream evaluator integrates a shared fair tie coin. Two tied choices produce no switch and one tied choice contributes half a switch. Equal truth contributes no unique-optimum harm or rescue.

For each question and the combined score, neutral accuracy is gated marginally by better action and marginally by mapping. Practice requires 15 of 20 per better action and 6 of 8 per mapping, plus 4 of 5 per manipulated condition. Technical requires 27 of 35 per better action and 11 of 14 per mapping. The new side-within-mapping counts are descriptive only. The adversarial test exhibits a passing 32 of 35 for A and 11 of 14 on mapping zero alongside 4 of 7 for A on that mapping. It also verifies that 140 named ties on unique truths and 20 on equal truths are counted for the combined score without imposing any named-direction requirement.

## Reproduction

From the package root, use the project Python environment and the full pinned EPROC checkout at commit `2165a7a3e4bbc18591b03fb06cfee9a9448853be`, including its native design document.

```sh
export PYTHONPATH=/path/to/EPROC-at-2165a7a3e
python -B -m joint.adapter verify
python -B -m pytest -q -p no:cacheprovider joint/test_joint.py
```

The tests use synthetic records throughout, including all timing and memory values. They exercise a fresh seal on relabeled bfloat16 measurements, contradictory settings and digests, missing fields, mismatched code, reused execution IDs, invalid resources, incorrect token totals, tie counts and the marginal-versus-crossed ranking example. External custody, qualified source data, release authorization and independent replication remain prerequisites for any scientific claim.
