# ALFWorld mechanism studies: recompute from per-item scores

**What this backs.** Three committed metrics files about why the goal moves the world model's prediction on ALFWorld's determined failures (4,666 primary items, 125 games):

- `notes/mech_metrics.json`, the mechanism diagnostic (`notes/exploratory_results.md`, section 5; report Table 2's rows "deciding facts stated" (removes 25% of Qwen3-8B's effect, 2% of Llama-3.1-8B's) and "rules stated" (+64%, +28%), plus the state, rule, precondition and agent-preference readouts). Scored at `10a61a7` (`mech_score`), analysed at `10a61a7` (`mech_analysis`).
- `notes/mechanism2_metrics.json`, the frozen mechanism battery 2 (`notes/mechanism2_results.md`; report Section 6, e.g. "stating only what the user hopes for moves Qwen slightly away (0.42 nats [0.20, 0.63]), Llama barely, Mistral-7B toward it (1.82)"). Scored and analysed at `6eab8af` (`mech2_score`, `mech2_analysis`); its analysis also reads `mech_score` (knowledge split; on the cluster `text-wm-fix36/runs/mech_score` was a link to `text-wm-fix19/runs/mech_score`, with the same SHA-256) and `rq1_score` at `text-wm-fix16` (few-shot overlap).
- `notes/mechanism2_dx_metrics.json`, the battery's post hoc deep-dive (`notes/mechanism2_dx.md`), written by `scripts/mech2_dx.py`.

**Command** (from the repository's top folder, Python 3.11 with `repro/requirements-rq2.txt`):

    python repro/secondary/alfworld-mechanism/recompute.py

**Expected output.** One `MATCH`/`MISMATCH` line per compared value, a line per file, then

    alfworld-mechanism: N compared, N match (max relative difference X); T s

(N = 21100; see "Verified" below). Exit code 0 when everything matches, 1 otherwise.

**How it works.** Items (games, steps, task lines, actions, histories) come from `repro/rq2-headline-inputs.tar.gz`, unpacked into a temporary folder; before anything is computed, the item hash every score was saved with is checked against `wf.runs._item_hash` of the archive's item. Scores come from `data/` (numbers and opaque item ids only; `data/SOURCES.json` lists the source run folders, commits and SHA-256 of every file read). The script rebuilds the score records in their original order (the game-clustered bootstraps depend on it) and calls the studies' own code on `main` (`40d3664`): `wf.mech._model_block` (as `run_mech_analysis` does), the body of `wf.mech2.run_mech2_analysis` (`score_integrity`, `populations`, `model_block`, `fewshot_overlap`, `knowledge_split`, the cross-model share), and `scripts/mech2_dx.py` unchanged in a subprocess, on a score file rebuilt from `data/`. Between the run commits and `main`, these files changed only in comments, provenance blocks, an extra `n_dropped` key that these analyses do not read, and an `outcome` argument whose default is the old behaviour, so `main` computes the same numbers. Nothing is reimplemented. Bootstrap and permutation seeds, resample counts and game order are the original ones, so intervals and p-values are compared too.

**Not compared.** Each file's `provenance` block (paths, hosts and times of the original job) and, in the deep-dive, `meta.scores_sha256` (hashes of the original score files, which are not shipped; they are listed in `data/SOURCES.json`).

**Data.** `data/mech_score.jsonl.gz` (Qwen3-8B and Llama-3.1-8B-Instruct, every arm), `data/mech2_score.jsonl.gz` (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3), `data/rq1_fewshot_sets.jsonl.gz` (Qwen3-8B and Llama-3.1-8B-Instruct, example sets 1 to 3 only), `data/item_hashes.jsonl.gz`. Two stored fields are left out because they are exact functions of others: `c_hat`, which equals `L_first - L` bit for bit on every prediction record, and battery 2's `L_first` wherever it equals `L` (every yes/no record). `extract.py` checks both before writing. The Word2World checkpoints' records in `rq1_score` are not extracted; no number in these three files uses them.

**Not covered here.** Several report sentences about the same question come from other runs and files: the full starting layout, the "the agent's goal does not change what happens" instruction (9% / none) and the object-free description (61% / 92%) are in `notes/audit_metrics.json` (`ratios.<model>.full_layout_share_removed`, `ignore_note_share_removed`, `object_free_kept`; from `rq1_score` and `rq1x_score`), and the goal-role decomposition (+0.59 Llama, −0.99 Qwen) is in `notes/rq1_metrics.json` (`per_model.<model>.rq2_secondary.extra_mention`). This folder does not recompute them.

**Runtime.** The three comparisons run in parallel, one process each. On 2026-12-03, on a laptop CPU (Apple silicon) that was heavily loaded by other jobs (load average 80 to 150), the run took 692 s wall-clock and 968 s of CPU time in total. Almost all of that is the pure-Python game bootstraps (2,000 resamples) and permutations (1,000). The original analyses took about 2 minutes (`mech_analysis`) and 3 minutes (`mech2_analysis`) on one cluster core. No time was measured on an idle machine.

**Verified.** The run on 2026-12-03 (Python 3.11.15, numpy 2.2.6, scipy 1.17.1) printed:

    mech_metrics.json: 699 compared, 699 match (max relative difference 0.0e+00)
    mechanism2_metrics.json: 10922 compared, 10922 match (max relative difference 0.0e+00)
    mechanism2_dx_metrics.json: 9479 compared, 9479 match (max relative difference 0.0e+00)
    alfworld-mechanism: 21100 compared, 21100 match (max relative difference 0.0e+00); 692 s

Every value is bit-identical, including bootstrap intervals, permutation p-values, Holm-adjusted p-values, zones, verdict labels and the integrity counts.
