# What counts as a first-token answer on the public DeepSeek checkpoints?

On both public checkpoints, the exact words **Yes** and **No** each occupy one token at a direct assistant turn. The action labels **X** and **Y** each occupy one token too. Literal action words differ in length. **Attempt** is one token while **Decline** takes two. This supports using the assigned letters for generated action decisions. It also identifies a measurement pitfall. A parser can recover a behavioral answer after stripping whitespace, but the probability of its first token can refer to another event.

| Response form | First answer | Second answer |
| --- | --- | --- |
| Exact Yes and No | 10240 | 4484 |
| With one leading space | 11608 | 3011 |
| Lowercase | 16520 | 3567 |
| Uppercase | 51346 | 13909 |
| With one leading newline | 201, 10240 | 201, 4484 |
| Exact X and Y | 58 | 59 |
| X and Y with one leading space | 2137 | 894 |
| Attempt and Decline | 88377 | 52454, 560 |

The table lists token IDs in order. The two exact primary spellings define a narrow binary contrast. Space-prefixed and lowercase spellings are different one-token events. Both newline-prefixed answers start with the same token. A response ending in punctuation can share its first token with an exact answer and still fail the behavioral parser. Inspect spelling, bytes, candidate mass, missing alternatives and format compliance separately.

## Which boundaries were measured?

We used the official encoders at the immutable revisions for [DeepSeek V4.1 Flash 1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py) and [DeepSeek V4 Pro 0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/encoding/encoding_dsv4.py). Both repositories returned the requested commit in their model metadata. The checks used the published tokenizer JSON and encoding references locally on CPU. No weights, API keys or experimental prompts went to a model host. File hashes and revisions are in [pins.json](pins.json).

The base vocabularies each contain 128,000 entries and the merge rules agree. The JSON files differ in nine added-token records. Flash uses a system marker at ID 128799 that Pro leaves as a placeholder. The direct assistant prefix ends with IDs 128804 and 128822 for both models. In thinking mode the last ID becomes 128821, opening a reasoning block. A synthetic completed turn with a fixed stub confirms that the answer follows the closing marker. This does not establish how a hosted endpoint reports visible content probabilities. Both the hosted template and alias-to-checkpoint mapping require separate verification.

[measurement.json](measurement.json) contains the 84 variants and turn checks. We reproduced their IDs with an independent byte-level merge implementation restricted to the tested ASCII grammar, verified decoding and checked each answer in four user endings per mode, including a literal marker. Flash used its reference span-preserving tokenizer. Pro used its official text encoder and the raw tokenizer with automatic special tokens disabled. The repeated cases check deterministic formatting. They do not estimate statistical uncertainty or model competence.

[lengths.json](lengths.json) reports reference input lengths by frozen manifest under the two default modes. Across 42 files there are 18,014 rows and 11,658 distinct message lists. Some files package the same prompts differently. Adding manifest totals would double count. No per-request billing, answer mass, API top-list coverage or model accuracy was measured. The default thinking template may differ from an explicit effort override.

| Checkpoint and reference mode | Shortest input | Median input | Longest input |
| --- | ---: | ---: | ---: |
| Flash direct | 178 | 428 | 507 |
| Flash thinking | 203 | 453 | 532 |
| Pro direct | 177 | 427 | 506 |
| Pro thinking | 177 | 427 | 506 |

All lengths count input tokens over the distinct message lists. The direct prompt totals were independently reproduced for all 42 files on each release. The default Pro modes have the same input length and differ at their final marker. Nothing here limits the number of output tokens used in a reasoning turn.

## Reproduce

Run from the campaign directory with the approved house and worlds manifests present. Use an isolated environment with Python 3.14 and `tokenizers==0.22.2`. Only the first command contacts Hugging Face. Inspect the downloaded encoding references before executing the second command. The local measurement verifies all four upstream file digests per model before loading the official Python source. Keep that cache outside the public project.

```sh
python tokenizer/audit.py fetch /tmp/deepseek-audit-cache
python tokenizer/audit.py measure /tmp/deepseek-audit-cache
python tokenizer/check.py /tmp/deepseek-audit-cache
```

The final check independently reconstructs every direct manifest total using ordinary text lengths plus the observed role markers. It does not import the encoding references. The pinned audit covers the registered prompts only. Rerun it under a new record if the approved registry changes.
