# EXP3 cluster checks before the design freeze (2026-12-22)

Candidate commit d5813f8 (branch `research/paperA-EXP3-qff`), cloned clean on the cluster. No model weights were
loaded on a GPU and no score was computed; the checks below use tokenizers, the cached 135M test checkpoint and the
stored yes/no scores only.

1. **Tests on the pinned cluster stack** (torch 2.14.1+cu126, transformers 5.23.0, pytest 9.2.0; CPU node):
   `python -m pytest -q -p no:cacheprovider -W ignore -rs tests/research/test_exp3_*.py`: 153 passed, none skipped
   (206 s). The analysis tests read the stored yes/no run `conf_withlist`; its cluster copy is byte-identical to the
   archived copy (72 files, sha256 compared). Test 5 (Section 13, one-pass equivalence on the cached
   SmolLM2-135M-Instruct checkpoint, fp32) ran and passed on this stack.
2. **G0 token check with the four study tokenizers** (design Section 7, C6), the scorer's own `QFScorer.g0_tokens` on
   the 15-prompt smoke sample (3 development states x 5 conditions), tokenizers at the pinned revisions:

| Model | ok | `Nothing` id | tail consistent |
|---|---|---|---|
| qwen3.5-9b | true | 23036 | true |
| qwen3-8b | true | 23780 | true |
| mistral-7b-v0.3 | true | 11849 | true |
| gemma4-31b-it (with its generation suffix) | true | 40607 | true |

   For every model the six opening ids (one of them `You`) are single ids, constant across the prompts.
3. **Study-model one-pass equivalence** (generation pass against scoring pass, greedy first id equals the scored
   argmax, float32 head check) needs the study weights on a GPU. It is the G0 part of the smoke stage of each model
   (runbook Section 3), which runs from the tagged execution checkout; a G0 failure stops that model before any
   Stage 1 score and is handled by the runbook (bug: fix, re-tag, new run name; final: not assessable (G0)).
