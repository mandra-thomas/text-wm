# Learning how a resident makes requests

When a request changes the chance that an action will work, does a predictor learn the connection, apply it, and make a better decision? Three studies separate those questions. See the [inventory](inventory.md) and the [recovered Futurama results](../futurama_recovery_2026-12-28/README.md).

1. [History recovery](A/PLAN.md) retains the [original qualification outcome](practice/PRACTICE.md). The [partial Gemma result](A/recovered.md) uses available scores from later studies. It tests discrimination when the absolute threshold is unreliable.
2. [Resident records](B/PLAN.md) contrast raw experience with supplied counts, reliability, a known rule or a supplied outcome probability. A separate probe measures whether the model can identify the resident’s policy.
3. [Simulator retrieval](C/PLAN.md) uses the same two commands in two matched reachable states. [Replay validation](simulation/README.md) covers four smoke scenes and sixteen pilot scenes. The [engineering summary](simulation/audit.json) reports the one replaced setup and the validation pool. [Sequential decisions](C/followup.md) remain a proposed extension.

## Reproduction

Use Python 3.11 and NumPy. Run the following from this directory. Each completed checkpoint release has its own measurements and metrics. Before completion only the design and previously recovered results are available.

```sh
(cd B && python3 build_resident.py && python3 -B -m unittest test_resident)
python3 A/evaluate.py A/gemma/data.json
python3 evaluateB.py B/gemma/data.json B
python3 evaluateScenes.py C/gemma/data.json C C
python3 evaluateScenes.py D/gemma/data.json C D
```

For the simulator, first follow the [replay instructions](simulation/README.md) with a local copy of the source data. Run `python3 build_scenes.py "$OUTPUT/cases.json" C D` inside C to produce both stimulus files. The original games and observations stay outside this repository. An anonymized analysis table can be used without the simulator by supplying the corresponding compressed rows without message text. The IDs and design columns are unchanged. The first two models are Gemma-4-31B-it and Qwen3.8-27B, always analyzed separately.

The [scoring source](scorer/execute.py) records the inference procedure. To reconstruct the acquisition directory, copy the contents of scorer, A’s panel.py, roster.json and old.json, and the relevant generated stimulus file into a fresh working directory. Use the pinned weights checked by the manifests, PyTorch 2.14.1 with CUDA 12.6, Transformers 5.23.0 and a single H100. Use the model-specific native chat template. A score is a single unpadded BF16 forward pass with final logits evaluated in float32. Direct answers are greedy with thinking disabled. Native deliberation uses the same question and only the parsed final answer is retained. The cluster-specific admission and storage setup is separate. All studies replay four historical technical prompts before scoring. The code checks exact candidate token IDs, repeated and padded margins and prior logits, then writes a checksum per observation. Unresolved generations stay visible in the results.
