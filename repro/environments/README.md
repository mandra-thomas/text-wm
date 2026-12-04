# Recorded software environments (GPU scoring)

These are package lists of the two cluster environments that scored the models. They are records, not tested install recipes: both environments are Linux with CUDA, and the CUDA driver version was never recorded.

| File | Environment | How and when it was recorded |
| --- | --- | --- |
| `serve_freeze_taken_2026-12-03.txt` | `serve` (Python 3.11.18; torch 2.6.0, transformers 4.51.3, tokenizers 0.21.4, accelerate 1.2.1, vllm 0.8.5, xformers 0.0.29.post2, triton 3.2.0, numpy 2.2.6, scipy 1.17.1, PyYAML 6.0.3): every confirmatory run and the studies before wave B | `pip freeze` run on 2026-12-03 in the environment on the cluster. It was not frozen at the time. Its site-packages folder was last modified on 2026-10-28 (the vLLM 0.8.5 install by `pace/fix_env.sbatch`), before the confirmatory runs, and its core versions equal those recorded in `runs/env.json` before those runs, so it is taken to be the environment those runs used. The last line is the project's own editable install. |
| `serve2_freeze.txt` | `serve2` (Python 3.11.18; torch 2.14.1+cu126, transformers 5.23.0, tokenizers 0.23.3, accelerate 1.16.0, numpy 2.3.5, scipy 1.17.1): wave B, TextCraft round 3 and the late studies | Written by `build_serve2.sbatch` when the environment was built on 2026-11-20 (copied unchanged from the cluster). |
| `build_serve2.sbatch` | the script that built `serve2` | Copied unchanged from the cluster. |

The ALFWorld server environment (alfworld 0.3.3, TextWorld 1.7.0, agentenv_alfworld 0.0.1) is described in `notes/reproducing.md`, section 1; no full package list of it was recorded. For CPU recomputation only `repro/requirements-rq2.txt` is needed.
