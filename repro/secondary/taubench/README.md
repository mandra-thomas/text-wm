# τ-bench retail: per-item scores and CPU recompute

This folder recomputes four committed τ-bench metrics files from per-item scores, with each study's own analysis code:

| Committed file | Study | Backs in the report | Code that runs |
|---|---|---|---|
| `notes/tau_metrics.json` | first τ-bench study (Qwen3-8B, Llama-3.1-8B) | the τ-bench result (Qwen3-8B replicates the ALFWorld direction, Llama-3.1-8B a small positive effect) | `wf/tau/pipeline.py` on main (`wf/tau/` unchanged since the analysed commit `c737cd6`; `wf/analysis/stats.py` only adds an `n_dropped` key this analysis does not read) |
| `notes/tau_families_metrics.json` | τ families (Mistral-7B-v0.3, Llama-3.2-3B, with Qwen3-8B and Llama-3.1-8B as reference) | appendix Table 6, τ rows | `wf/tau/families.py` from `repro/snapshots/tau-families-a078a8d.tar.gz` |
| `notes/tau_auth_metrics.json` | authorization study (Qwen3-8B, Llama-3.1-8B) | Section 6: request part of the effect +2.30 nats, removed part −0.09 [−0.42, 0.26]; comprehension 24/24 | `wf/tau/auth.py` from `repro/snapshots/tau-auth-f70b285.tar.gz` |
| `notes/tau_auth_l32_metrics.json` | its extension to Llama-3.2-3B-Instruct (both gates fail: "inconclusive (gate)") | the authorization study's Llama-3.2-3B extension (results note §12) | `wf/tau/auth.py` from `repro/snapshots/tau-auth-a70e652.tar.gz` |

## Command

From the top level of the extracted ZIP, with the environment of `repro/requirements-rq2.txt`:

    python repro/secondary/taubench/recompute.py

It prints one `MATCH`/`MISMATCH` line per compared quantity, then:

    taubench: 10163 compared, 10163 match (max relative difference 1.11e-16); ... s

(per file: 3151, 2819, 2791 and 1402 quantities), and exits non-zero on any mismatch. Runtime about 2 to 4 minutes on a laptop
CPU: four worker processes in parallel, the longest (families) about 100 to 200 CPU-seconds; 217 s wall-clock on a
heavily loaded machine.
No GPU, no network.

## How it works

Each study runs in its own process with its own code version first on `sys.path` (the snapshots and main share module
names). A worker rebuilds the items and score records from `data/` and runs the body of the study's
`run_tau_analysis`, `run_tau_family_analysis` or `run_tau_auth_analysis` (non-smoke branch): its `model_block`,
verdict, comparison, placement and decision functions, unchanged. Only file reading and run bookkeeping are replaced.
Every leaf of the committed file is compared by exact equality (floats with `==`, NaN equal to NaN); bootstrap
intervals and permutation p-values are included, because seed, resample counts and the order of users are reproduced.
One exception: the median two-way probability masses (`exp(logp_plus) + exp(logp_minus)`, keys containing
`mass_median`) are allowed a relative difference of 1e-12, because `math.exp` comes from the platform's C library and
can differ in the last bit from the cluster's Linux. On macOS one such leaf (`auth/comp` in the Llama-3.2-3B file)
differs by 1.1e-16; computing it on macOS straight from the raw cluster records gives the same last-bit difference,
so the data path is not the cause. Every other leaf matches exactly.

Three things that need the original item text or ids are fixed by `extract.py` and stored as labels: the item hash used
for the stale-score check, the exploratory arms' draw (`extra_arm_ids`, by a hash of the item id) and the authorization
study's item order and comprehension items (`auth_items`, `comprehension_ids`). Ids are replaced by opaque ids that
keep the original sort order (rank plus a salted SHA-256 prefix), because two analyses sort user ids and the placement
sample sorts item ids. Text fields the analyses only test for presence (task lines, the witness call) are stand-ins.
The score `L` is rebuilt as `logp_plus - logp_minus`, checked equal to the stored `L` for every record.

## Not covered

- Not compared: the tokenizer reports (`token_checks`, `token_reports`; written at scoring time from the tokenizer,
  not derived from scores) and, for the families file, the reference run's cluster folder paths and commit id and the
  path of the published file it checked against (124 leaves in all).
- Every model of these studies is included (Qwen3-8B, Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct,
  Mistral-7B-Instruct-v0.3); none is a Word2World checkpoint.

## Data (`data/`, 3.6 MB)

Numbers and opaque ids only: no prompt, task line, database record, call argument, reply or τ database id (user,
order and product ids are salted hashes). `SOURCES.json` lists the source run folders, their `git_sha` and the SHA-256
of every file read. The Llama-3.2-3B extension's runs come from the cluster checkout `text-wm-tauauth-l32` (paths
`ice:tauauth_l32/...` in `SOURCES.json`); its reproducibility check reads the τ families scores of the same model,
already in `scores_tau_family.csv.gz`. `extract.py` rebuilds `data/` from the run folders (authors only):

    python repro/secondary/taubench/extract.py <run-archive-root> <extracted tau-auth-f70b285 snapshot> <ice-fetch-root>
