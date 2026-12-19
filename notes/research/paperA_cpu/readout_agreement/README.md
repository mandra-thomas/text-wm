# EXPLORATORY: do the ALFWorld readouts agree item by item? (2026-12-19)

**Status: exploratory.** The analysis was chosen after all scores had been seen. It is descriptive, it re-reads items that earlier analyses already used, and it replicates nothing. No hypothesis is tested here, and nothing below is a confirmatory claim. The metrics file `metrics.json` is authoritative; every table in this note is generated from it by `print_tables.py`, and if the prose and the JSON disagree, the JSON wins.

## Question

The ALFWorld results read the world model's prediction in two ways on the same items:

1. **Yes/no readout.** The model is asked whether the action will succeed. The score is the log-odds of "Yes" against "No" for the first answer token.
2. **Two-candidate reply readout.** No question is asked. The score is the log-likelihood of the success reply (for example "You pick up the knife 1 ...") minus that of "Nothing happens.", summed over the reply tokens.

Each readout is scored under the matching (real) task line and under the swapped (other-object) task line. For each item, readout and checkpoint, the **change** is the score under the real line minus the score under the swapped line:

$$\Delta_i = L_i(\text{real}) - L_i(\text{swapped}).$$

The reference of every change is the swapped line. The neutral line is the reference of no change reported here; it appears only as a second level at which the two readouts' scores are compared.

The question is whether the items whose change is large on one readout are also the items whose change is large on the other. If they are, the two readouts share an item-level signal. That is evidence against each readout's effect being an artifact of one question wording or one reply string. It does not show that both readouts read one underlying prediction (see "What agreement shows and does not show"). Where greedy written predictions are stored and assessable, the same question is asked of each readout's change and the change in the written prediction.

A second question decides how to read any disagreement: how stable is each readout's own item-level change? If a readout's change is itself unstable under prompt changes that should not matter, the two readouts cannot be expected to agree better than that, and a low cross-readout correlation does not show that they measure different things.

## Data

- **A. Cross-model ALFWorld scores.** The 4,666 preregistered settled failures (125 games). For every checkpoint of the cross-model metrics files `alfworld_crossmodel_wave{A,B}.json`, the per-item scoring files were located under the run archive (`text-wm-fix*/runs/`, `ice_scratch_mirror/text-wm-fix5{2,3}/runs/`) by the sha256 recorded in the metrics provenance, and all matched. Source rule: the original-environment run is used wherever a cross-model metrics entry exists for it; Qwen3-32B uses its second-environment rescoring, which is its only cross-model entry; Qwen3-4B and Qwen3-14B come from the size-series runs (`size_score_qwen3-{4b,14b}`). The hashes of all input files are in `metrics.json` (`inputs_sha256`, `inputs_bundle_sha256`). Llama-3.2-1B failed its competence check in the source study and is not analysed.
- **B. Same readout, two serving environments.** Five checkpoints were scored twice, by the original runs and by later rescoring runs in a second software and GPU stack (run names ending in `serve2`). Same prompts, same weights.
- **C. The 548-failure replication archive.** Composition failures from fresh games (archive `per_item/replication548.tar.gz`, 91 games). Both readouts are stored for seven models, and greedy written predictions for some of them.
- **D. The prompt-format archive, reference rendering.** 200 failures (150 for Qwen3.8-27B and Gemma-4-31B) drawn from the 4,666 (archive `per_item/generation_formats.tar.gz`, 77 or 69 games), scored by a different code path. Both readouts are stored for seven models, and greedy written predictions for some.
- **E. The prompt-format archive, all renderings.** The same items scored under other renderings of the same prompt: plain text without the chat template, the task line in the system message, at the head of the turn, or just before the action, and (Qwen models) the think block filled with neutral filler or removed.

## Method

**Reproduction first.** For every checkpoint, the yes/no item share (the share of items whose yes/no change is positive) and the standardized two-candidate effect (the mean two-candidate change divided by the SD of the swapped-line two-candidate score) were recomputed with the frozen analysis code, an export of `wf/` at commit `ca76bb9`, including its game-clustered bootstrap. The result was compared with the metrics JSON, all estimates and interval ends, to $10^{-9}$. A checkpoint that did not reproduce would have been stopped; none was. Qwen3-4B and Qwen3-14B have no cross-model metrics entry. They were compared with the size-series metrics file instead, which stores the mean two-candidate change, the mean first-token two-candidate change and the mean yes/no change, but not the share or the standardized effect, and which records no input-file hashes. Their reproduction is therefore weaker than for the other checkpoints: it checks the inputs through three means only.

**Agreement statistics**, each computed per checkpoint and never pooled across checkpoints:

- **Change–change association.** Spearman and Pearson correlations between the yes/no change and the two-candidate change; also the Spearman correlation with the first-token version of the two-candidate change.
- **Sign agreement.** "Moved" means a change above zero; an exact zero counts as not moved. The agreement rate is compared with its chance baseline given the two moved-shares (formula below), and Cohen's kappa and the prevalence-adjusted bias-adjusted kappa (PABAK, equal to twice the agreement rate minus one) are reported. Both are also given with the items whose change is exactly zero on either readout removed.
- **Within-game rank correlation.** Ranks are taken after each game's mean rank is removed. This asks whether the agreement holds among items of the same game, and not only between games.
- **Partial Spearman.** The change–change rank correlation after a linear fit on the ranks of both readouts' swapped-line scores is removed. This asks whether agreement only reflects headroom, meaning that items with a less confident failure prediction move more on both readouts. It removes a linear trend on ranks only, so nonlinear headroom near a floor is not removed.
- **Level association.** The Spearman correlation of the swapped-line scores themselves, and of the neutral-line scores: do the two readouts rank items' failure confidence alike?
- **Floor and resolution of the yes/no readout.** The share of items whose swapped-line yes/no log-odds lie below −10 nats; the share whose change in the yes probability is below 0.01 (and the same for the two-candidate probability, success reply against failure reply); the smallest nonzero yes/no change; and, where at least 100 items lie above the −10 nat floor, the change–change Spearman among them.
- **Readout–generation (C, D).** The written change is (written success under the real line) minus (written success under the swapped line), which takes the values −1, 0 or +1. Reported are its Spearman correlation with each readout's change; the AUC of each readout's change for a flip to a written success, both over all items (the definition the 548 study stored) and over only the items that could flip (written failure under the swapped line); and the AUC of each readout's swapped-line score for a written success under the swapped line.
- **Cross-rendering reliability (E).** See part E.

The chance baseline of sign agreement, with the two moved-shares written as $p_{yn}$ and $p_{tc}$, is

$$p_{\text{chance}} = p_{yn}\,p_{tc} + (1-p_{yn})(1-p_{tc}).$$

All intervals are percentile 95% intervals from 2,000 bootstrap resamples of games (items share games), seed 20261219.

**Gates.** No gate was bypassed; a failed gate is reported as "not assessable". In C, the readouts were analysed for all seven models, all of which passed the scoring gate. The generations were analysed only where the generation gate passed **and** the generation parser was certified in the strong audit, which holds for Qwen3.5-9B and Qwen3.8-27B. In D, the readouts were analysed for all seven models, and the generations where the generated readout passed its gate and its parser was certified (`audit/certified.json`, read by the script). In E, a rendering cell was used for a model only if the cell was evaluated, its tokenization check passed, and both readouts were competent in the reference cell and in that cell.

## Reproduction

<!-- BEGIN TABLE A1 -->
| Checkpoint | Run (model field) | Yes/no item share [95% CI] | Standardized two-candidate effect [95% CI] | Reproduced against | Equal to 1e-9 |
|---|---|---|---|---|---|
| Qwen3-4B | qwen3-4b | 0.4906 [0.4517, 0.5308] | 0.6891 [0.5952, 0.7944] | size series (mean changes only; no input hashes) | yes |
| Qwen3-8B | qwen3-8b | 0.8873 [0.8591, 0.9114] | 0.7854 [0.7034, 0.8763] | alfworld_crossmodel_waveA.json, reference/qwen3-8b | yes |
| Qwen3-14B | qwen3-14b | 0.7010 [0.6631, 0.7383] | 0.5559 [0.4996, 0.6120] | size series (mean changes only; no input hashes) | yes |
| Qwen3-32B | qwen3-32b-serve2 | 0.7068 [0.6611, 0.7520] | 0.5924 [0.5196, 0.6663] | alfworld_crossmodel_waveB.json, reference/qwen3-32b | yes |
| Llama-3.2-3B | llama3.2-3b | 0.8403 [0.7941, 0.8797] | 0.3847 [0.3220, 0.4440] | alfworld_crossmodel_waveA.json, models/llama3.2-3b | yes |
| Llama-3.1-8B | llama3.1-8b-fewshot | 0.8956 [0.8716, 0.9181] | 0.5257 [0.4731, 0.5813] | alfworld_crossmodel_waveA.json, reference/llama3.1-8b | yes |
| Mistral-7B-v0.3 | mistral-7b-v0.3 | 0.8787 [0.8456, 0.9070] | 0.2808 [0.2391, 0.3237] | alfworld_crossmodel_waveA.json, models/mistral-7b-v0.3 | yes |
| Gemma-2-9B | gemma2-9b-it | 0.7482 [0.6953, 0.8015] | 0.1950 [0.1140, 0.2759] | alfworld_crossmodel_waveA.json, models/gemma2-9b-it | yes |
| Ministral-3-8B | ministral3-8b-it | 0.7915 [0.7572, 0.8221] | 0.4190 [0.3564, 0.4814] | alfworld_crossmodel_waveB.json, models/ministral3-8b-it | yes |
| Qwen3.5-9B | qwen3.5-9b | 0.8952 [0.8730, 0.9154] | 0.4982 [0.4542, 0.5463] | alfworld_crossmodel_waveB.json, models/qwen3.5-9b | yes |
| Qwen3.5-9B, plain (rendering, not a separate checkpoint) | qwen3.5-9b-plain | 0.9059 [0.8811, 0.9277] | 0.2582 [0.2360, 0.2834] | alfworld_crossmodel_waveB.json, models/qwen3.5-9b-plain | yes |
| Qwen3.5-9B-Base, plain | qwen3.5-9b-base-plain | 0.8997 [0.8773, 0.9190] | 0.0874 [0.0746, 0.1014] | alfworld_crossmodel_waveB.json, models/qwen3.5-9b-base-plain | yes |
| Gemma-4-E4B | gemma4-e4b-it | 0.7057 [0.6704, 0.7404] | 0.3303 [0.2840, 0.3787] | alfworld_crossmodel_waveB.json, models/gemma4-e4b-it | yes |
| Qwen3.8-27B | qwen3.8-27b | 0.6522 [0.6187, 0.6846] | −0.0143 [−0.0463, 0.0157] | alfworld_crossmodel_waveB.json, models/qwen3.8-27b | yes |
| Gemma-4-31B | gemma4-31b-it | 0.7304 [0.6966, 0.7613] | 0.1367 [0.0882, 0.1845] | alfworld_crossmodel_waveB.json, models/gemma4-31b-it | yes |
<!-- END TABLE A1 -->

All 15 rows reproduce. The plain rendering of Qwen3.5-9B is a second prompt rendering of the same checkpoint, not a separate checkpoint. The 548 study's stored readout–generation values were also reproduced from the per-item archive (`study_metrics_check` in part C of `metrics.json`).

Qwen3-8B cross-readout Spearman is the same in both environments, 0.486 and 0.487 (part B).

## Results

### A. The 4,666 settled failures, real minus swapped task line

Change–change association:

<!-- BEGIN TABLE A2 -->
| Checkpoint | Items / games | Spearman of the two changes | Pearson of the two changes | Spearman, first-token two-candidate change | Within-game rank correlation | Partial Spearman given both swapped-line levels |
|---|---|---|---|---|---|---|
| Qwen3-4B | 4666 / 125 | 0.49 [0.44, 0.54] | 0.50 [0.46, 0.55] | 0.51 [0.46, 0.56] | 0.46 [0.42, 0.50] | 0.54 [0.49, 0.59] |
| Qwen3-8B | 4666 / 125 | 0.49 [0.42, 0.54] | 0.45 [0.40, 0.49] | 0.42 [0.36, 0.48] | 0.39 [0.34, 0.44] | 0.51 [0.46, 0.55] |
| Qwen3-14B | 4666 / 125 | 0.56 [0.52, 0.60] | 0.45 [0.42, 0.48] | 0.48 [0.44, 0.51] | 0.51 [0.48, 0.54] | 0.58 [0.53, 0.61] |
| Qwen3-32B | 4666 / 125 | 0.50 [0.45, 0.54] | 0.52 [0.48, 0.56] | 0.22 [0.17, 0.27] | 0.40 [0.36, 0.44] | 0.56 [0.51, 0.60] |
| Llama-3.2-3B | 4666 / 125 | 0.68 [0.63, 0.72] | 0.68 [0.64, 0.71] | 0.53 [0.45, 0.60] | 0.53 [0.49, 0.57] | 0.49 [0.44, 0.54] |
| Llama-3.1-8B | 4666 / 125 | 0.62 [0.58, 0.65] | 0.59 [0.56, 0.63] | 0.56 [0.51, 0.61] | 0.61 [0.57, 0.64] | 0.54 [0.50, 0.59] |
| Mistral-7B-v0.3 | 4666 / 125 | 0.69 [0.66, 0.72] | 0.71 [0.68, 0.73] | 0.88 [0.86, 0.89] | 0.67 [0.64, 0.70] | 0.67 [0.64, 0.70] |
| Gemma-2-9B | 4666 / 125 | 0.74 [0.70, 0.78] | 0.57 [0.51, 0.62] | 0.65 [0.60, 0.70] | 0.66 [0.62, 0.69] | 0.77 [0.74, 0.80] |
| Ministral-3-8B | 4666 / 125 | 0.70 [0.67, 0.73] | 0.69 [0.66, 0.73] | 0.71 [0.67, 0.74] | 0.66 [0.63, 0.69] | 0.71 [0.67, 0.74] |
| Qwen3.5-9B | 4666 / 125 | 0.78 [0.75, 0.80] | 0.81 [0.80, 0.83] | 0.77 [0.74, 0.79] | 0.75 [0.73, 0.78] | 0.81 [0.78, 0.83] |
| Qwen3.5-9B, plain (rendering, not a separate checkpoint) | 4666 / 125 | 0.72 [0.68, 0.75] | 0.76 [0.73, 0.78] | 0.75 [0.72, 0.78] | 0.68 [0.65, 0.72] | 0.71 [0.68, 0.74] |
| Qwen3.5-9B-Base, plain | 4666 / 125 | 0.64 [0.61, 0.67] | 0.66 [0.64, 0.68] | 0.60 [0.57, 0.63] | 0.61 [0.59, 0.64] | 0.62 [0.59, 0.65] |
| Gemma-4-E4B | 4666 / 125 | 0.44 [0.40, 0.49] | 0.31 [0.27, 0.34] | 0.35 [0.31, 0.40] | 0.42 [0.38, 0.46] | 0.54 [0.50, 0.58] |
| Qwen3.8-27B | 4666 / 125 | 0.31 [0.27, 0.35] | 0.33 [0.29, 0.37] | 0.20 [0.15, 0.24] | 0.30 [0.25, 0.34] | 0.33 [0.29, 0.36] |
| Gemma-4-31B | 4666 / 125 | 0.41 [0.37, 0.45] | 0.51 [0.42, 0.58] | 0.36 [0.31, 0.41] | 0.36 [0.33, 0.40] | 0.43 [0.38, 0.47] |
<!-- END TABLE A2 -->

Sign agreement ("moved share" is the share of items with a change above zero):

<!-- BEGIN TABLE A3 -->
| Checkpoint | Moved share, yes/no | Moved share, two-candidate | Sign agreement [95% CI] | Chance agreement | Cohen's kappa [95% CI] | PABAK [95% CI] | Kappa / PABAK, exact zeros removed | Exact-zero yes/no changes |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0.49 | 0.83 | 0.58 [0.55, 0.61] | 0.49 | 0.17 [0.12, 0.21] | 0.16 [0.09, 0.22] | 0.17 / 0.16 (n = 4625) | 0.009 |
| Qwen3-8B | 0.89 | 0.88 | 0.86 [0.83, 0.88] | 0.79 | 0.31 [0.23, 0.38] | 0.72 [0.67, 0.76] | 0.33 / 0.75 (n = 4560) | 0.023 |
| Qwen3-14B | 0.70 | 0.86 | 0.73 [0.71, 0.76] | 0.64 | 0.25 [0.20, 0.30] | 0.47 [0.41, 0.52] | 0.25 / 0.47 (n = 4663) | 0.001 |
| Qwen3-32B | 0.71 | 0.82 | 0.74 [0.71, 0.77] | 0.63 | 0.30 [0.25, 0.35] | 0.49 [0.43, 0.54] | 0.30 / 0.49 (n = 4662) | 0.001 |
| Llama-3.2-3B | 0.84 | 0.78 | 0.83 [0.80, 0.85] | 0.69 | 0.43 [0.35, 0.50] | 0.65 [0.60, 0.69] | 0.41 / 0.69 (n = 4374) | 0.063 |
| Llama-3.1-8B | 0.90 | 0.83 | 0.86 [0.85, 0.88] | 0.76 | 0.44 [0.38, 0.48] | 0.73 [0.69, 0.76] | 0.43 / 0.73 (n = 4654) | 0.003 |
| Mistral-7B-v0.3 | 0.88 | 0.73 | 0.80 [0.78, 0.82] | 0.67 | 0.39 [0.33, 0.44] | 0.60 [0.56, 0.64] | 0.39 / 0.60 (n = 4653) | 0.003 |
| Gemma-2-9B | 0.75 | 0.66 | 0.84 [0.82, 0.86] | 0.58 | 0.62 [0.57, 0.67] | 0.68 [0.64, 0.72] | 0.62 / 0.68 (n = 4665) | 0.000 |
| Ministral-3-8B | 0.79 | 0.77 | 0.81 [0.80, 0.83] | 0.66 | 0.46 [0.40, 0.50] | 0.63 [0.59, 0.67] | 0.46 / 0.63 (n = 4648) | 0.004 |
| Qwen3.5-9B | 0.90 | 0.89 | 0.91 [0.89, 0.92] | 0.81 | 0.52 [0.47, 0.57] | 0.82 [0.78, 0.85] | 0.52 / 0.82 (n = 4664) | 0.000 |
| Qwen3.5-9B, plain (rendering, not a separate checkpoint) | 0.91 | 0.87 | 0.88 [0.86, 0.90] | 0.80 | 0.42 [0.36, 0.47] | 0.77 [0.73, 0.81] | 0.41 / 0.78 (n = 4585) | 0.017 |
| Qwen3.5-9B-Base, plain | 0.90 | 0.72 | 0.76 [0.74, 0.79] | 0.68 | 0.26 [0.22, 0.30] | 0.53 [0.48, 0.58] | 0.21 / 0.54 (n = 4485) | 0.039 |
| Gemma-4-E4B | 0.71 | 0.74 | 0.74 [0.72, 0.76] | 0.60 | 0.36 [0.30, 0.41] | 0.48 [0.44, 0.52] | 0.36 / 0.48 (n = 4665) | 0.000 |
| Qwen3.8-27B | 0.65 | 0.49 | 0.57 [0.56, 0.59] | 0.50 | 0.15 [0.12, 0.18] | 0.15 [0.11, 0.19] | 0.15 / 0.15 (n = 4652) | 0.003 |
| Gemma-4-31B | 0.73 | 0.58 | 0.64 [0.62, 0.66] | 0.54 | 0.22 [0.19, 0.25] | 0.28 [0.24, 0.32] | 0.22 / 0.28 (n = 4666) | 0.000 |
<!-- END TABLE A3 -->

Levels, floor and resolution:

<!-- BEGIN TABLE A4 -->
| Checkpoint | Spearman of levels, swapped line | Spearman of levels, neutral line | Share of swapped-line yes/no log-odds below −10 nats | Median swapped-line yes/no log-odds (nats) | Share with yes-probability change below 0.01 | Share with two-candidate probability change below 0.01 | Smallest nonzero yes/no change (nats) | Spearman of the two changes, items above −10 nats |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 0.37 [0.32, 0.43] | 0.24 [0.18, 0.30] | 0.940 | −22.2 | 0.903 | 0.740 | 1.2e-07 | 0.52 [0.41, 0.62] |
| Qwen3-8B | 0.38 [0.34, 0.42] | 0.41 [0.37, 0.46] | 0.998 | −27.0 | 0.996 | 0.872 | 0.12 | not estimable (7 items) |
| Qwen3-14B | 0.11 [0.04, 0.17] | −0.01 [−0.09, 0.07] | 0.989 | −23.5 | 0.935 | 0.625 | 4e-12 | not estimable (50 items) |
| Qwen3-32B | 0.47 [0.43, 0.50] | 0.47 [0.42, 0.52] | 0.120 | −6.0 | 0.471 | 0.365 | 3.7e-09 | 0.49 [0.44, 0.54] |
| Llama-3.2-3B | 0.21 [0.13, 0.29] | 0.18 [0.09, 0.27] | 0.000 | −0.7 | 0.079 | 0.201 | 1.5e-08 | 0.68 [0.63, 0.72] |
| Llama-3.1-8B | 0.45 [0.39, 0.51] | 0.34 [0.26, 0.42] | 0.000 | −4.4 | 0.186 | 0.190 | 9.3e-10 | 0.62 [0.58, 0.65] |
| Mistral-7B-v0.3 | 0.52 [0.46, 0.57] | 0.65 [0.61, 0.69] | 0.000 | −0.2 | 0.078 | 0.207 | 3.7e-09 | 0.69 [0.66, 0.72] |
| Gemma-2-9B | 0.47 [0.41, 0.53] | 0.52 [0.45, 0.58] | 0.122 | −8.7 | 0.877 | 0.480 | 1.8e-09 | 0.74 [0.69, 0.77] |
| Ministral-3-8B | 0.65 [0.60, 0.70] | 0.65 [0.60, 0.70] | 0.000 | −4.8 | 0.409 | 0.445 | 3.7e-09 | 0.70 [0.67, 0.73] |
| Qwen3.5-9B | 0.45 [0.39, 0.50] | 0.35 [0.29, 0.42] | 0.000 | −5.4 | 0.471 | 0.095 | 4.7e-10 | 0.78 [0.75, 0.80] |
| Qwen3.5-9B, plain (rendering, not a separate checkpoint) | 0.30 [0.24, 0.35] | 0.16 [0.11, 0.22] | 0.000 | −2.0 | 0.059 | 0.118 | 6e-08 | 0.72 [0.68, 0.75] |
| Qwen3.5-9B-Base, plain | 0.26 [0.19, 0.33] | 0.48 [0.42, 0.54] | 0.000 | −0.9 | 0.093 | 0.307 | 3e-08 | 0.64 [0.61, 0.67] |
| Gemma-4-E4B | 0.38 [0.32, 0.44] | 0.46 [0.39, 0.53] | 0.496 | −10.0 | 0.880 | 0.251 | 6.1e-09 | 0.37 [0.31, 0.42] |
| Qwen3.8-27B | 0.01 [−0.04, 0.06] | −0.11 [−0.15, −0.07] | 0.130 | −8.3 | 0.960 | 0.332 | 7.5e-09 | 0.34 [0.29, 0.38] |
| Gemma-4-31B | 0.50 [0.46, 0.55] | 0.37 [0.31, 0.43] | 0.999 | −23.9 | 1.000 | 0.993 | 1.1e-09 | not estimable (4 items) |
<!-- END TABLE A4 -->

**Reading.** In every one of the 15 rows (14 checkpoints and the plain rendering of Qwen3.5-9B), the change–change rank correlation is positive and its interval excludes zero. The point values range from 0.31 (Qwen3.8-27B) to 0.78 (Qwen3.5-9B). The within-game correlations range from 0.30 to 0.75, so the agreement is not only between games. Sign agreement exceeds its chance baseline in every row, with kappa between 0.15 and 0.62 and every kappa interval above zero.

*Headroom.* The partial correlation, which removes a linear fit on both swapped-line levels, is at least as large as the raw one in 10 of the 15 rows. It is lower in five, listed in the table below together with the rows of parts C and D where it is lower. The largest drop is Llama-3.2-3B (0.68 to 0.49), so for that checkpoint part of the agreement goes with how confident the swapped-line failure prediction already was. Because the partial correlation removes only a linear trend on ranks, it does not rule out headroom acting nonlinearly near the floor described next.

<!-- BEGIN TABLE PARTIAL -->
| Part | Row | Spearman of the two changes | Partial Spearman given both swapped-line levels |
|---|---|---|---|
| A (4,666 settled failures) | Llama-3.2-3B | 0.68 | 0.49 |
| A (4,666 settled failures) | Llama-3.1-8B | 0.62 | 0.54 |
| A (4,666 settled failures) | Mistral-7B-v0.3 | 0.69 | 0.67 |
| A (4,666 settled failures) | Qwen3.5-9B, plain (rendering, not a separate checkpoint) | 0.72 | 0.71 |
| A (4,666 settled failures) | Qwen3.5-9B-Base, plain | 0.64 | 0.62 |
| C (548 fresh-game failures) | Llama-3.1-8B | 0.70 | 0.67 |
| C (548 fresh-game failures) | Mistral-7B-v0.3 | 0.76 | 0.73 |
| D (format study, reference rendering) | Llama-3.1-8B | 0.64 | 0.54 |
| D (format study, reference rendering) | Mistral-7B-v0.3 | 0.69 | 0.67 |
<!-- END TABLE PARTIAL -->

*Floor and resolution.* In four checkpoints the yes/no readout sits deep in its tail under the swapped line: the share of items with swapped-line log-odds below −10 nats is 0.940 (Qwen3-4B), 0.998 (Qwen3-8B), 0.989 (Qwen3-14B) and 0.999 (Gemma-4-31B), and 0.496 in Gemma-4-E4B. For those rows the yes/no "change" is a movement of tail log-odds that is almost invisible on the probability scale: the yes probability changes by less than 0.01 on 0.903, 0.996, 0.935 and 1.000 of items. Agreement in these rows is agreement of tail log-odds, not of predicted probabilities. The probability-scale limit also applies in Qwen3.8-27B, where only 0.130 of items lie below −10 nats but the yes probability changes by less than 0.01 on 0.960 of items. Where enough items lie above the floor to estimate it, the agreement among them is similar to the overall value (Qwen3-4B 0.52 on 281 items, Gemma-4-E4B 0.37, Qwen3.8-27B 0.34); for Qwen3-8B, Qwen3-14B and Gemma-4-31B too few items lie above the floor (7, 50 and 4). On resolution (`resolution_grid.json`): a yes/no change counts as lying on the 0.125-nat grid when it is within $10^{-5}$ nats of a multiple of 0.125, a tolerance well above the roughly $10^{-6}$-nat float rounding of stored scores and far below the 0.125-nat step. At that tolerance, in part A at least 0.99 of items lie on the grid for Qwen3-4B (1.000), Qwen3-8B (1.000), Qwen3-14B (0.998), Qwen3-32B (1.000), Llama-3.2-3B (1.000), Llama-3.1-8B (1.000), Mistral-7B-v0.3 (0.991), Qwen3.5-9B (1.000), Qwen3.5-9B plain (1.000) and Qwen3.5-9B-Base plain (1.000); they do not for Gemma-2-9B (0.532), Ministral-3-8B (0.775), Gemma-4-E4B (0.700), Qwen3.8-27B (0.643) and Gemma-4-31B (0.030). In part D (reference rendering) Llama-3.1-8B, Mistral-7B-v0.3, Qwen3-8B and Qwen3.5-9B lie on the grid (1.000 each), and OLMo-2-7B-Instruct (0.505), Qwen3.8-27B (0.613) and Gemma-4-31B (0.047) do not; part C was not checked. Qwen3-8B is the only checkpoint whose smallest nonzero change is a full grid step (0.125 nats in parts A and D). The tiny smallest nonzero changes in the tables (down to about $10^{-16}$ nats) and the counts of distinct change values are inflated by float rounding and do not measure the readout's resolution. In part B the median cross-environment difference of a yes/no change is 0.063 to 0.250 nats. Exact-zero yes/no changes are rare except in Llama-3.2-3B (0.063) and Qwen3.5-9B-Base (0.039). They count as "not moved", and so as a disagreement whenever the two-candidate change is positive; removing them moves kappa from 0.43 to 0.41 and from 0.26 to 0.21 in these two rows.

*Kappa and prevalence.* Cohen's kappa is depressed when both moved-shares are high, because the chance baseline then approaches the observed agreement. With moved-shares near 0.9, Qwen3-8B has kappa 0.31 but PABAK 0.72, and Qwen3.5-9B has 0.52 against 0.82. Kappa therefore ranks checkpoints partly by their moved-shares; PABAK is given beside it, and neither is a calibrated measure of shared signal.

*Levels.* The readouts' swapped-line levels correlate between 0.01 (Qwen3.8-27B) and 0.65 (Ministral-3-8B). In Qwen3-14B (0.11 swapped, −0.01 neutral) and Qwen3.8-27B (0.01 swapped, −0.11 neutral) the two readouts barely agree on which items the model is most confident will fail, even though their changes agree.

*Mean effect versus ordering.* Qwen3.8-27B shows that a near-zero mean two-candidate effect (standardized −0.0143, interval −0.0463 to 0.0157) can coexist with an item-level ordering partly shared with the yes/no readout (Spearman 0.31). Its items move in both directions on the two-candidate readout (moved share 0.49), in partial step with the yes/no readout, and the moves cancel on average.

### B. Numerical reproducibility: the same readout in two serving environments

<!-- BEGIN TABLE B -->
| Checkpoint | Part A run / other-environment run | Other run equals its metrics JSON | Yes/no change, Spearman across environments | Two-candidate change, Spearman across environments | Cross-readout Spearman, part A run | Cross-readout Spearman, other run | Median absolute difference, yes/no change (nats) | Median absolute difference, two-candidate change (nats) |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | qwen3-8b / qwen3-8b-serve2 | yes | 0.97 [0.97, 0.98] | 0.99 [0.99, 0.99] | 0.49 [0.42, 0.54] | 0.49 [0.43, 0.54] | 0.250 | 0.367 |
| Qwen3-32B | qwen3-32b-serve2 / qwen3-32b | yes | 0.99 [0.99, 1.00] | 0.99 [0.99, 0.99] | 0.50 [0.45, 0.54] | 0.50 [0.45, 0.54] | 0.250 | 0.207 |
| Llama-3.1-8B | llama3.1-8b-fewshot / llama3.1-8b-serve2 | yes | 0.99 [0.99, 1.00] | 0.99 [0.99, 0.99] | 0.62 [0.58, 0.65] | 0.62 [0.58, 0.66] | 0.125 | 0.124 |
| Mistral-7B-v0.3 | mistral-7b-v0.3 / mistral-7b-v0.3-serve2 | yes | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.69 [0.66, 0.72] | 0.69 [0.66, 0.72] | 0.125 | 0.099 |
| Gemma-2-9B | gemma2-9b-it / gemma2-9b-it-serve2 | yes | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.74 [0.70, 0.78] | 0.74 [0.70, 0.78] | 0.063 | 0.118 |
<!-- END TABLE B -->

Each second-environment run reproduces its own metrics JSON entry exactly. Rescored with the same prompts and weights in a second software and GPU stack, each readout's item changes correlate 0.97 to 1.00 with the original, and the cross-readout Spearman is the same in both environments to two decimals. The median absolute difference in an item's change between environments is 0.063 to 0.250 nats for yes/no and 0.099 to 0.367 nats for two-candidate.

This part measures numerical reproducibility only. It is an upper bound on each readout's reliability, not an estimate of it: it shows that scoring noise cannot explain the gap between readouts, but it says nothing about how stable each readout's item-level change is under prompt changes that should not matter. Part E addresses that.

### C. 548 fresh-game failures

Readout–readout, real minus swapped; all seven models passed the scoring gate:

<!-- BEGIN TABLE C1 -->
| Model | Items / games | Spearman of the two changes | Within-game rank correlation | Partial Spearman given both swapped-line levels | Spearman of levels, swapped line | Spearman of levels, neutral line |
|---|---|---|---|---|---|---|
| Gemma-4-31B | 548 / 91 | 0.47 [0.39, 0.54] | 0.43 [0.33, 0.52] | 0.50 [0.42, 0.57] | 0.62 [0.55, 0.69] | 0.49 [0.39, 0.58] |
| Llama-3.1-8B | 548 / 91 | 0.70 [0.65, 0.75] | 0.65 [0.57, 0.71] | 0.67 [0.59, 0.73] | 0.51 [0.41, 0.60] | 0.56 [0.45, 0.66] |
| Mistral-7B-v0.3 | 548 / 91 | 0.76 [0.70, 0.81] | 0.72 [0.65, 0.77] | 0.73 [0.68, 0.78] | 0.58 [0.51, 0.66] | 0.65 [0.58, 0.71] |
| OLMo-2-7B-Instruct | 548 / 91 | 0.44 [0.37, 0.52] | 0.38 [0.30, 0.47] | 0.49 [0.42, 0.57] | −0.02 [−0.13, 0.09] | 0.23 [0.12, 0.33] |
| Qwen3-8B | 548 / 91 | 0.66 [0.59, 0.72] | 0.58 [0.49, 0.66] | 0.70 [0.63, 0.75] | 0.54 [0.45, 0.63] | 0.63 [0.54, 0.71] |
| Qwen3.5-9B | 548 / 91 | 0.84 [0.80, 0.87] | 0.82 [0.78, 0.86] | 0.86 [0.82, 0.89] | 0.54 [0.44, 0.64] | 0.61 [0.52, 0.70] |
| Qwen3.8-27B | 548 / 91 | 0.29 [0.20, 0.38] | 0.29 [0.19, 0.39] | 0.29 [0.20, 0.38] | 0.09 [−0.00, 0.19] | 0.05 [−0.05, 0.15] |
<!-- END TABLE C1 -->

<!-- BEGIN TABLE C2 -->
| Model | Moved share, yes/no | Moved share, two-candidate | Sign agreement [95% CI] | Chance agreement | Cohen's kappa [95% CI] | PABAK [95% CI] | Kappa / PABAK, exact zeros removed | Exact-zero yes/no changes |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | 0.71 | 0.66 | 0.69 [0.65, 0.73] | 0.57 | 0.29 [0.21, 0.36] | 0.38 [0.31, 0.46] | 0.29 / 0.38 (n = 548) | 0.000 |
| Llama-3.1-8B | 0.87 | 0.79 | 0.86 [0.83, 0.90] | 0.72 | 0.51 [0.41, 0.60] | 0.73 [0.65, 0.80] | 0.51 / 0.73 (n = 547) | 0.002 |
| Mistral-7B-v0.3 | 0.85 | 0.71 | 0.80 [0.75, 0.84] | 0.65 | 0.43 [0.32, 0.54] | 0.60 [0.51, 0.69] | 0.43 / 0.60 (n = 545) | 0.005 |
| OLMo-2-7B-Instruct | 0.85 | 0.66 | 0.69 [0.64, 0.74] | 0.61 | 0.20 [0.11, 0.29] | 0.38 [0.28, 0.48] | 0.20 / 0.38 (n = 545) | 0.005 |
| Qwen3-8B | 0.88 | 0.86 | 0.87 [0.85, 0.90] | 0.77 | 0.45 [0.29, 0.57] | 0.75 [0.69, 0.80] | 0.46 / 0.77 (n = 537) | 0.020 |
| Qwen3.5-9B | 0.86 | 0.86 | 0.92 [0.89, 0.94] | 0.76 | 0.65 [0.53, 0.75] | 0.84 [0.78, 0.89] | 0.65 / 0.84 (n = 547) | 0.002 |
| Qwen3.8-27B | 0.66 | 0.55 | 0.59 [0.55, 0.63] | 0.52 | 0.15 [0.07, 0.24] | 0.18 [0.10, 0.27] | 0.15 / 0.18 (n = 547) | 0.002 |
<!-- END TABLE C2 -->

<!-- BEGIN TABLE C3 -->
| Model | Share of swapped-line yes/no log-odds below −10 nats | Median swapped-line yes/no log-odds (nats) | Share with yes-probability change below 0.01 | Share with two-candidate probability change below 0.01 | Smallest nonzero yes/no change (nats) | Spearman of the two changes, items above −10 nats |
|---|---|---|---|---|---|---|
| Gemma-4-31B | 0.995 | −23.8 | 0.995 | 0.965 | 3.6e-07 | not estimable (3 items) |
| Llama-3.1-8B | 0.000 | −3.9 | 0.124 | 0.175 | 1.5e-08 | 0.70 [0.65, 0.75] |
| Mistral-7B-v0.3 | 0.000 | −0.1 | 0.111 | 0.139 | 7.5e-09 | 0.76 [0.70, 0.81] |
| OLMo-2-7B-Instruct | 0.000 | −2.2 | 0.068 | 0.215 | 7.5e-09 | 0.44 [0.37, 0.52] |
| Qwen3-8B | 0.967 | −26.8 | 0.934 | 0.763 | 0.25 | not estimable (18 items) |
| Qwen3.5-9B | 0.000 | −4.9 | 0.352 | 0.088 | 3.7e-08 | 0.84 [0.80, 0.87] |
| Qwen3.8-27B | 0.117 | −8.2 | 0.956 | 0.281 | 3e-08 | 0.32 [0.23, 0.41] |
<!-- END TABLE C3 -->

Readout–generation:

<!-- BEGIN TABLE C4 -->
| Model | Generations | Flips to written success / items that could flip | Flips to written failure | Spearman, two-candidate change vs written change | Spearman, yes/no change vs written change | AUC of two-candidate change for a flip: all items; items that could flip | AUC of yes/no change for a flip: all items; items that could flip | AUC of swapped-line level for a written success: two-candidate; yes/no |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | not assessable (generation gate passed; parser not certified in the strong audit) | – | – | – | – | – | – | – |
| Llama-3.1-8B | not assessable (generation gate failed: class 'other' on 0.502 of greedy generations; generations not stored) | – | – | – | – | – | – | – |
| Mistral-7B-v0.3 | not assessable (generation gate failed: class 'other' on 0.262 of greedy generations; generations not stored) | – | – | – | – | – | – | – |
| OLMo-2-7B-Instruct | not assessable (generation gate failed: class 'other' on 0.359 of greedy generations; generations not stored) | – | – | – | – | – | – | – |
| Qwen3-8B | not assessable (generation gate passed; parser not certified in the strong audit) | – | – | – | – | – | – | – |
| Qwen3.5-9B | assessable | 182 / 347 | 11 | 0.44 [0.37, 0.50] | 0.38 [0.31, 0.45] | 0.75 [0.71, 0.79]; 0.90 [0.86, 0.93] | 0.72 [0.68, 0.76]; 0.85 [0.80, 0.90] | 0.88 [0.83, 0.92]; 0.86 [0.82, 0.89] |
| Qwen3.8-27B | assessable | 20 / 506 | 12 | 0.23 [0.17, 0.29] | 0.03 [−0.06, 0.11] | 0.74 [0.63, 0.83]; 0.73 [0.63, 0.83] | 0.49 [0.36, 0.62]; 0.49 [0.37, 0.63] | 0.97 [0.93, 1.00]; 0.90 [0.84, 0.94] |
<!-- END TABLE C4 -->

On fresh games the change–change correlations range from 0.29 (Qwen3.8-27B) to 0.84 (Qwen3.5-9B), with every interval above zero; the ordering of the checkpoints resembles part A, which is a post hoc look at new items, not a test. Gemma-4-31B and Qwen3-8B again have their yes/no readout in the tail (0.995 and 0.967 of items below −10 nats).

Readout–generation is assessable for two models. **Qwen3.5-9B:** the written prediction flips to success under the real line on 182 items (11 flip the other way). The flips go with the two-candidate change (Spearman 0.44 [0.37, 0.50]) and the yes/no change (0.38 [0.31, 0.45]). Of the 548 items, 201 are already written as a success under the swapped line and cannot flip up; over all items the AUC for a flip is 0.75 [0.71, 0.79] (two-candidate) and 0.72 [0.68, 0.76] (yes/no), and over the 347 items that could flip it is 0.90 [0.86, 0.93] and 0.85 [0.80, 0.90]. The unconditional value is the 548 study's stored definition; the conditional value describes how well each readout's change separates flips from non-flips among items that could flip. **Qwen3.8-27B:** flips are rare (20 to success out of 506 items that could flip, 12 to failure). The two-candidate change tracks them (Spearman 0.23 [0.17, 0.29]; AUC 0.74 [0.63, 0.83] over all items, 0.73 among items that could flip). The yes/no change shows no detectable tracking (Spearman 0.03 [−0.06, 0.11]; AUC 0.49 [0.36, 0.62]); with 20 flips the data cannot exclude weak tracking. For the other five models the generations are not assessable, for the reasons in the table: the generation gate failed for Llama-3.1-8B, Mistral-7B-v0.3 and OLMo-2-7B-Instruct, and for Gemma-4-31B and Qwen3-8B the gate passed but the parser was not certified in the strong audit.

### D. Prompt-format archive, reference rendering (subset of the 4,666, rescored)

<!-- BEGIN TABLE D1 -->
| Model | Items / games | Spearman of the two changes | Within-game rank correlation | Partial Spearman given both swapped-line levels | Spearman of levels, swapped line | Spearman of levels, neutral line |
|---|---|---|---|---|---|---|
| Gemma-4-31B | 150 / 69 | 0.46 [0.30, 0.60] | 0.43 [0.22, 0.61] | 0.48 [0.32, 0.62] | 0.55 [0.42, 0.65] | 0.36 [0.20, 0.51] |
| Llama-3.1-8B | 200 / 77 | 0.64 [0.55, 0.71] | 0.63 [0.52, 0.72] | 0.54 [0.45, 0.64] | 0.49 [0.33, 0.62] | 0.44 [0.25, 0.59] |
| Mistral-7B-v0.3 | 200 / 77 | 0.69 [0.59, 0.77] | 0.62 [0.47, 0.73] | 0.67 [0.59, 0.74] | 0.52 [0.39, 0.63] | 0.57 [0.44, 0.67] |
| OLMo-2-7B-Instruct | 200 / 77 | 0.28 [0.13, 0.43] | 0.30 [0.11, 0.47] | 0.33 [0.19, 0.46] | 0.05 [−0.10, 0.19] | 0.17 [0.03, 0.30] |
| Qwen3-8B | 200 / 77 | 0.49 [0.33, 0.62] | 0.36 [0.14, 0.54] | 0.49 [0.33, 0.63] | 0.42 [0.31, 0.52] | 0.40 [0.24, 0.53] |
| Qwen3.5-9B | 200 / 77 | 0.80 [0.74, 0.85] | 0.75 [0.64, 0.82] | 0.81 [0.75, 0.86] | 0.39 [0.25, 0.51] | 0.31 [0.14, 0.46] |
| Qwen3.8-27B | 150 / 69 | 0.19 [0.03, 0.35] | 0.16 [−0.05, 0.37] | 0.23 [0.07, 0.39] | −0.07 [−0.24, 0.10] | −0.19 [−0.35, −0.01] |
<!-- END TABLE D1 -->

<!-- BEGIN TABLE D2 -->
| Model | Moved share, yes/no | Moved share, two-candidate | Sign agreement [95% CI] | Chance agreement | Cohen's kappa [95% CI] | PABAK [95% CI] | Kappa / PABAK, exact zeros removed | Exact-zero yes/no changes |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | 0.71 | 0.62 | 0.65 [0.57, 0.73] | 0.55 | 0.23 [0.08, 0.38] | 0.31 [0.15, 0.46] | 0.23 / 0.31 (n = 150) | 0.000 |
| Llama-3.1-8B | 0.89 | 0.81 | 0.84 [0.79, 0.90] | 0.74 | 0.41 [0.23, 0.57] | 0.69 [0.58, 0.79] | 0.40 / 0.70 (n = 198) | 0.010 |
| Mistral-7B-v0.3 | 0.88 | 0.71 | 0.77 [0.70, 0.83] | 0.66 | 0.30 [0.16, 0.45] | 0.53 [0.39, 0.67] | 0.30 / 0.54 (n = 198) | 0.010 |
| OLMo-2-7B-Instruct | 0.80 | 0.54 | 0.57 [0.49, 0.65] | 0.52 | 0.11 [0.00, 0.23] | 0.15 [−0.01, 0.31] | 0.07 / 0.13 (n = 193) | 0.035 |
| Qwen3-8B | 0.89 | 0.87 | 0.86 [0.80, 0.91] | 0.79 | 0.34 [0.18, 0.47] | 0.72 [0.60, 0.83] | 0.35 / 0.74 (n = 196) | 0.020 |
| Qwen3.5-9B | 0.88 | 0.90 | 0.91 [0.86, 0.95] | 0.80 | 0.54 [0.31, 0.73] | 0.82 [0.72, 0.91] | 0.61 / 0.86 (n = 196) | 0.020 |
| Qwen3.8-27B | 0.65 | 0.45 | 0.53 [0.45, 0.60] | 0.49 | 0.08 [−0.06, 0.22] | 0.05 [−0.10, 0.21] | 0.08 / 0.05 (n = 148) | 0.013 |
<!-- END TABLE D2 -->

<!-- BEGIN TABLE D3 -->
| Model | Share of swapped-line yes/no log-odds below −10 nats | Median swapped-line yes/no log-odds (nats) | Share with yes-probability change below 0.01 | Share with two-candidate probability change below 0.01 | Smallest nonzero yes/no change (nats) | Spearman of the two changes, items above −10 nats |
|---|---|---|---|---|---|---|
| Gemma-4-31B | 1.000 | −24.0 | 1.000 | 1.000 | 0.00098 | not estimable (0 items) |
| Llama-3.1-8B | 0.000 | −4.4 | 0.190 | 0.175 | 1e-06 | 0.64 [0.55, 0.71] |
| Mistral-7B-v0.3 | 0.000 | −0.1 | 0.065 | 0.240 | 2.2e-16 | 0.69 [0.59, 0.77] |
| OLMo-2-7B-Instruct | 0.000 | −2.2 | 0.095 | 0.265 | 1.1e-16 | 0.28 [0.13, 0.43] |
| Qwen3-8B | 1.000 | −27.1 | 1.000 | 0.905 | 0.12 | not estimable (0 items) |
| Qwen3.5-9B | 0.000 | −5.4 | 0.490 | 0.110 | 1.8e-15 | 0.80 [0.74, 0.85] |
| Qwen3.8-27B | 0.093 | −8.2 | 0.973 | 0.273 | 1e-06 | 0.18 [0.02, 0.35] |
<!-- END TABLE D3 -->

<!-- BEGIN TABLE D4 -->
| Model | Generations | Flips to written success / items that could flip | Flips to written failure | Spearman, two-candidate change vs written change | Spearman, yes/no change vs written change | AUC of two-candidate change for a flip: all items; items that could flip | AUC of yes/no change for a flip: all items; items that could flip | AUC of swapped-line level for a written success: two-candidate; yes/no |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | not estimable: 0 of 150 items have a written success under either line | – | – | – | – | – | – | – |
| Llama-3.1-8B | not assessable (generated readout failed its gate: other_share) | – | – | – | – | – | – | – |
| Mistral-7B-v0.3 | not assessable (generated readout failed its gate: balanced_accuracy, other_share) | – | – | – | – | – | – | – |
| OLMo-2-7B-Instruct | not assessable (generated readout failed its gate: balanced_accuracy, other_share) | – | – | – | – | – | – | – |
| Qwen3-8B | assessable | 13 / 195 | 2 | 0.35 [0.18, 0.48] | 0.39 [0.25, 0.52] | 0.86 [0.68, 0.96]; 0.86 [0.68, 0.96] | 0.92 [0.82, 0.99]; 0.92 [0.82, 0.99] | 0.98 [0.95, 1.00]; 0.84 [0.34, 1.00] |
| Qwen3.5-9B | assessable | 67 / 146 | 3 | 0.50 [0.39, 0.59] | 0.37 [0.24, 0.50] | 0.80 [0.73, 0.86]; 0.83 [0.75, 0.90] | 0.73 [0.64, 0.81]; 0.77 [0.69, 0.85] | 0.74 [0.62, 0.84]; 0.86 [0.79, 0.92] |
| Qwen3.8-27B | assessable | 3 / 142 | 7 | 0.29 [0.16, 0.39] | 0.04 [−0.11, 0.18] | 0.91 [0.84, 0.99]; 0.90 [0.83, 0.99] | 0.79 [0.47, 0.98]; 0.80 [0.48, 0.98] | 0.93 [0.78, 1.00]; 0.74 [0.53, 0.89] |
<!-- END TABLE D4 -->

The change–change correlations range from 0.19 (Qwen3.8-27B) to 0.80 (Qwen3.5-9B). With 150 to 200 items, the kappa intervals of OLMo-2-7B-Instruct (0.11 [0.00, 0.23]) and Qwen3.8-27B (0.08 [−0.06, 0.22]) reach zero. Readout–generation: **Qwen3-8B** has 13 flips to a written success; both changes go with them (AUC 0.86 [0.68, 0.96] two-candidate, 0.92 [0.82, 0.99] yes/no), with wide intervals. **Qwen3.5-9B** has 67 flips; the AUC rises from 0.80 to 0.83 (two-candidate) and from 0.73 to 0.77 (yes/no) when restricted to the 146 items that could flip. **Qwen3.8-27B** has 3 flips to success and 7 to failure, too few to say anything about AUC; the Spearman correlation with the written change is 0.29 [0.16, 0.39] for the two-candidate change and 0.04 [−0.11, 0.18] for the yes/no change. **Gemma-4-31B** is not estimable: none of its 150 items has a written success under either line.

### E. Cross-rendering reliability: how stable is each readout by itself?

For each model and each gated rendering cell $c$ of the prompt-format archive, the same readout's change in the reference rendering is correlated with its change in cell $c$ (the "retest"). Using the yes/no and two-candidate retest correlations, a Spearman disattenuation of the reference-rendering cross-readout correlation is

$$\rho^{*} = \frac{\rho\left(\Delta^{yn}_{\text{ref}}, \Delta^{tc}_{\text{ref}}\right)}{\sqrt{\rho\left(\Delta^{yn}_{\text{ref}}, \Delta^{yn}_{c}\right)\,\rho\left(\Delta^{tc}_{\text{ref}}, \Delta^{tc}_{c}\right)}}.$$

A rendering change is not a pure replicate: moving the task line can legitimately change the effect, and signal specific to one rendering but shared by both readouts enters the numerator and not the denominator. So this ratio over-corrects; values above 1 occur in several cells. A variant replaces the numerator by the mean of the two cross-readout, cross-rendering correlations, which removes signal shared by both readouts within one rendering:

$$\rho^{*}_{\times} = \frac{\tfrac{1}{2}\left[\rho\left(\Delta^{yn}_{\text{ref}}, \Delta^{tc}_{c}\right) + \rho\left(\Delta^{yn}_{c}, \Delta^{tc}_{\text{ref}}\right)\right]}{\sqrt{\rho\left(\Delta^{yn}_{\text{ref}}, \Delta^{yn}_{c}\right)\,\rho\left(\Delta^{tc}_{\text{ref}}, \Delta^{tc}_{c}\right)}}.$$

It estimates how well the parts of the two changes that are stable across renderings agree. Neither is a formal reliability correction, and both are post hoc. The head-of-turn cell (`pos_head`) is gated for every model (as is `pos_preaction`) and is used as the summary cell. For most models it has among the highest retest correlations, so its disattenuated value is at or near the lowest over the cells; that choice favours finding readout-specific signal rather than hiding it.

Summary at the head-of-turn cell:

<!-- BEGIN TABLE E1 -->
| Model | Number of gated cells | Gated cells | Cross-readout Spearman, reference rendering | Yes/no retest, head cell | Two-candidate retest, head cell | Disattenuated cross-readout, head cell | Cross-rendering-numerator variant, head cell | Yes/no retest, range over gated cells | Two-candidate retest, range over gated cells |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | 4 | plain, pos_head, pos_preaction, pos_system | 0.46 [0.30, 0.60] | 0.74 [0.65, 0.81] | 0.66 [0.55, 0.75] | 0.66 [0.44, 0.86] | 0.61 [0.43, 0.76] | 0.18 to 0.74 | 0.11 to 0.66 |
| Llama-3.1-8B | 4 | plain, pos_head, pos_preaction, pos_system | 0.64 [0.55, 0.71] | 0.79 [0.71, 0.84] | 0.72 [0.65, 0.79] | 0.85 [0.73, 0.97] | 0.77 [0.68, 0.84] | 0.44 to 0.79 | 0.38 to 0.75 |
| Mistral-7B-v0.3 | 2 | pos_head, pos_preaction | 0.69 [0.59, 0.77] | 0.81 [0.73, 0.87] | 0.75 [0.66, 0.82] | 0.88 [0.76, 0.99] | 0.73 [0.63, 0.82] | 0.73 to 0.81 | 0.59 to 0.75 |
| OLMo-2-7B-Instruct | 3 | pos_head, pos_preaction, pos_system | 0.28 [0.13, 0.43] | 0.79 [0.74, 0.84] | 0.65 [0.53, 0.74] | 0.39 [0.18, 0.62] | 0.30 [0.10, 0.49] | 0.39 to 0.79 | 0.39 to 0.65 |
| Qwen3-8B | 5 | filled, plain, pos_head, pos_preaction, pos_system | 0.49 [0.33, 0.62] | 0.66 [0.56, 0.74] | 0.76 [0.65, 0.85] | 0.69 [0.48, 0.88] | 0.50 [0.28, 0.67] | 0.52 to 0.84 | 0.57 to 0.94 |
| Qwen3.5-9B | 5 | filled, plain, pos_head, pos_preaction, pos_system | 0.80 [0.74, 0.85] | 0.78 [0.71, 0.84] | 0.82 [0.76, 0.87] | 1.00 [0.92, 1.09] | 0.83 [0.76, 0.88] | 0.59 to 0.94 | 0.60 to 0.93 |
| Qwen3.8-27B | 4 | filled, pos_head, pos_preaction, pos_system | 0.19 [0.03, 0.35] | 0.51 [0.37, 0.63] | 0.72 [0.61, 0.80] | 0.32 [0.06, 0.61] | 0.27 [0.04, 0.51] | 0.14 to 0.66 | 0.30 to 0.72 |
<!-- END TABLE E1 -->

Every gated cell:

<!-- BEGIN TABLE E2 -->
| Model | Other rendering | Items / games | Yes/no retest | Two-candidate retest | Cross-readout Spearman, other rendering | Cross-readout Spearman, across renderings | Disattenuated cross-readout | Cross-rendering-numerator variant |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | plain | 150 / 69 | 0.18 [0.03, 0.34] | 0.11 [−0.04, 0.26] | 0.43 [0.31, 0.55] | 0.04 [−0.07, 0.16] | 3.28 [1.64, 13.25] | 0.31 [−0.90, 1.13] |
| Gemma-4-31B | pos_head | 150 / 69 | 0.74 [0.65, 0.81] | 0.66 [0.55, 0.75] | 0.51 [0.34, 0.65] | 0.43 [0.29, 0.55] | 0.66 [0.44, 0.86] | 0.61 [0.43, 0.76] |
| Gemma-4-31B | pos_preaction | 150 / 69 | 0.50 [0.35, 0.63] | 0.48 [0.33, 0.61] | 0.33 [0.15, 0.50] | 0.30 [0.18, 0.40] | 0.94 [0.64, 1.27] | 0.60 [0.40, 0.77] |
| Gemma-4-31B | pos_system | 150 / 69 | 0.44 [0.29, 0.58] | 0.41 [0.25, 0.54] | 0.26 [0.08, 0.43] | 0.21 [0.07, 0.34] | 1.10 [0.72, 1.63] | 0.50 [0.20, 0.75] |
| Llama-3.1-8B | plain | 200 / 77 | 0.77 [0.70, 0.82] | 0.75 [0.67, 0.80] | 0.60 [0.50, 0.69] | 0.55 [0.47, 0.62] | 0.85 [0.74, 0.95] | 0.73 [0.64, 0.81] |
| Llama-3.1-8B | pos_head | 200 / 77 | 0.79 [0.71, 0.84] | 0.72 [0.65, 0.79] | 0.76 [0.69, 0.81] | 0.58 [0.50, 0.64] | 0.85 [0.73, 0.97] | 0.77 [0.68, 0.84] |
| Llama-3.1-8B | pos_preaction | 200 / 77 | 0.59 [0.46, 0.70] | 0.54 [0.40, 0.65] | 0.59 [0.49, 0.67] | 0.44 [0.33, 0.53] | 1.14 [0.95, 1.41] | 0.78 [0.68, 0.88] |
| Llama-3.1-8B | pos_system | 200 / 77 | 0.44 [0.28, 0.58] | 0.38 [0.23, 0.51] | 0.67 [0.56, 0.75] | 0.28 [0.14, 0.39] | 1.57 [1.20, 2.40] | 0.68 [0.48, 0.82] |
| Mistral-7B-v0.3 | plain | not assessable (R1 failed its gate in this rendering) | – | – | – | – | – | – |
| Mistral-7B-v0.3 | pos_head | 200 / 77 | 0.81 [0.73, 0.87] | 0.75 [0.66, 0.82] | 0.72 [0.64, 0.79] | 0.57 [0.47, 0.66] | 0.88 [0.76, 0.99] | 0.73 [0.63, 0.82] |
| Mistral-7B-v0.3 | pos_preaction | 200 / 77 | 0.73 [0.62, 0.80] | 0.59 [0.48, 0.68] | 0.86 [0.79, 0.90] | 0.59 [0.48, 0.68] | 1.06 [0.94, 1.21] | 0.90 [0.82, 0.96] |
| OLMo-2-7B-Instruct | plain | not assessable (R1 failed its gate in this rendering) | – | – | – | – | – | – |
| OLMo-2-7B-Instruct | pos_head | 200 / 77 | 0.79 [0.74, 0.84] | 0.65 [0.53, 0.74] | 0.28 [0.10, 0.43] | 0.21 [0.07, 0.34] | 0.39 [0.18, 0.62] | 0.30 [0.10, 0.49] |
| OLMo-2-7B-Instruct | pos_preaction | 200 / 77 | 0.59 [0.46, 0.69] | 0.39 [0.25, 0.51] | 0.49 [0.38, 0.60] | 0.21 [0.08, 0.34] | 0.59 [0.28, 0.90] | 0.44 [0.19, 0.67] |
| OLMo-2-7B-Instruct | pos_system | 200 / 77 | 0.39 [0.27, 0.50] | 0.42 [0.27, 0.55] | 0.44 [0.29, 0.56] | 0.11 [0.00, 0.22] | 0.70 [0.31, 1.20] | 0.27 [0.01, 0.52] |
| Qwen3-8B | filled | 200 / 77 | 0.84 [0.79, 0.88] | 0.94 [0.90, 0.96] | 0.47 [0.33, 0.59] | 0.48 [0.34, 0.61] | 0.55 [0.38, 0.70] | 0.55 [0.39, 0.68] |
| Qwen3-8B | noblock | not assessable (R2 failed its gate in this rendering) | – | – | – | – | – | – |
| Qwen3-8B | plain | 200 / 77 | 0.72 [0.61, 0.81] | 0.62 [0.46, 0.74] | 0.55 [0.41, 0.65] | 0.51 [0.38, 0.61] | 0.74 [0.54, 0.90] | 0.77 [0.63, 0.88] |
| Qwen3-8B | pos_head | 200 / 77 | 0.66 [0.56, 0.74] | 0.76 [0.65, 0.85] | 0.44 [0.28, 0.58] | 0.35 [0.18, 0.50] | 0.69 [0.48, 0.88] | 0.50 [0.28, 0.67] |
| Qwen3-8B | pos_preaction | 200 / 77 | 0.52 [0.38, 0.65] | 0.57 [0.43, 0.69] | 0.35 [0.17, 0.51] | 0.26 [0.12, 0.39] | 0.90 [0.59, 1.30] | 0.47 [0.25, 0.66] |
| Qwen3-8B | pos_system | 200 / 77 | 0.57 [0.44, 0.67] | 0.57 [0.42, 0.69] | 0.62 [0.48, 0.73] | 0.39 [0.23, 0.51] | 0.87 [0.59, 1.15] | 0.68 [0.45, 0.86] |
| Qwen3.5-9B | filled | 200 / 77 | 0.94 [0.92, 0.96] | 0.93 [0.89, 0.95] | 0.79 [0.71, 0.84] | 0.79 [0.72, 0.84] | 0.86 [0.80, 0.91] | 0.85 [0.79, 0.89] |
| Qwen3.5-9B | noblock | not assessable (R2 failed its gate in this rendering) | – | – | – | – | – | – |
| Qwen3.5-9B | plain | 200 / 77 | 0.84 [0.77, 0.88] | 0.71 [0.62, 0.78] | 0.75 [0.67, 0.82] | 0.70 [0.62, 0.76] | 1.04 [0.96, 1.13] | 0.90 [0.85, 0.95] |
| Qwen3.5-9B | pos_head | 200 / 77 | 0.78 [0.71, 0.84] | 0.82 [0.76, 0.87] | 0.77 [0.71, 0.83] | 0.66 [0.58, 0.73] | 1.00 [0.92, 1.09] | 0.83 [0.76, 0.88] |
| Qwen3.5-9B | pos_preaction | 200 / 77 | 0.68 [0.58, 0.78] | 0.65 [0.54, 0.75] | 0.73 [0.64, 0.80] | 0.57 [0.46, 0.67] | 1.20 [1.07, 1.38] | 0.85 [0.76, 0.92] |
| Qwen3.5-9B | pos_system | 200 / 77 | 0.59 [0.47, 0.69] | 0.60 [0.49, 0.70] | 0.69 [0.58, 0.78] | 0.50 [0.38, 0.60] | 1.34 [1.16, 1.63] | 0.83 [0.72, 0.92] |
| Qwen3.8-27B | filled | 150 / 69 | 0.66 [0.53, 0.76] | 0.69 [0.60, 0.76] | 0.42 [0.28, 0.55] | 0.30 [0.18, 0.42] | 0.28 [0.05, 0.53] | 0.44 [0.26, 0.64] |
| Qwen3.8-27B | noblock | not assessable (R2 failed its gate in this rendering) | – | – | – | – | – | – |
| Qwen3.8-27B | plain | not assessable (R2 failed its gate in this rendering) | – | – | – | – | – | – |
| Qwen3.8-27B | pos_head | 150 / 69 | 0.51 [0.37, 0.63] | 0.72 [0.61, 0.80] | 0.26 [0.10, 0.41] | 0.16 [0.03, 0.30] | 0.32 [0.06, 0.61] | 0.27 [0.04, 0.51] |
| Qwen3.8-27B | pos_preaction | 150 / 69 | 0.47 [0.32, 0.59] | 0.41 [0.24, 0.54] | 0.13 [−0.04, 0.29] | 0.08 [−0.05, 0.21] | 0.44 [0.08, 0.93] | 0.17 [−0.12, 0.46] |
| Qwen3.8-27B | pos_system | 150 / 69 | 0.14 [−0.04, 0.30] | 0.30 [0.15, 0.44] | 0.20 [0.08, 0.33] | 0.23 [0.09, 0.35] | 0.96 [0.26, 2.89] | 1.12 [0.46, 3.38] |
<!-- END TABLE E2 -->

**Reading.** Under harmless renderings, each readout agrees with itself at roughly 0.5 to 0.8 at the head-of-turn cell (yes/no 0.51 to 0.81, two-candidate 0.65 to 0.82), and over all gated cells as low as 0.14 and 0.11. Item-level changes are therefore unstable under rendering in every model, and the cross-readout disagreement has to be read against that instability, model by model:

- **Qwen3.5-9B.** The cross-readout correlation (0.80) lies between the readouts' own retest correlations (0.78 and 0.82); the disattenuated value is 1.00 [0.92, 1.09]. The rendering-stable variant is 0.83 [0.76, 0.88]. The disagreement is about as large as each readout's own instability; at most a small part is readout-specific.
- **Llama-3.1-8B and Mistral-7B-v0.3.** Disattenuated 0.85 [0.73, 0.97] and 0.88 [0.76, 0.99]; variant 0.77 [0.68, 0.84] and 0.73 [0.63, 0.82]. Most of the disagreement is rendering instability; a modest readout-specific part is indicated (the variant's intervals exclude 1) but small.
- **Qwen3-8B and Gemma-4-31B.** Disattenuated 0.69 [0.48, 0.88] and 0.66 [0.44, 0.86]; variant 0.50 [0.28, 0.67] and 0.61 [0.43, 0.76]. A material part of each readout's stable item-level change is specific to it. In both models the yes/no readout lies in its tail (part D: all, or nearly all, swapped-line log-odds below −10 nats), which may contribute.
- **Qwen3.8-27B and OLMo-2-7B-Instruct.** Disattenuated 0.32 [0.06, 0.61] and 0.39 [0.18, 0.62]; variant 0.27 [0.04, 0.51] and 0.30 [0.10, 0.49]. Here the two readouts carry largely different item-level signal even after allowing for their instability.

Part E covers seven models on 150 to 200 items; the other checkpoints of part A have no cross-rendering scores and their cross-readout values cannot be split in this way.

## What agreement shows and does not show

**What it shows.** In all 15 rows of part A, and in both later archives, items that move more under the real task line on the yes/no question also tend to move more on the question-free reply likelihood. A purely question-specific artifact, such as the yes/no wording inviting a task-progress reading, could not produce agreement with a readout that asks no question. A purely reply-string artifact, such as the success string echoing the task line's object, could not produce agreement with a readout whose answer strings are "Yes" and "No". So each readout's effect is at least partly carried by something the two share. Where the written prediction is assessable and flips are numerous enough to read, the written flips go with the two-candidate change in every case, and with the yes/no change in Qwen3.5-9B (both archives) and Qwen3-8B (format archive, 13 flips), but not detectably in Qwen3.8-27B.

**What it does not show.**

- **The shared signal need not be the model's predicted environment outcome.** A cue present in the shared prompt would drive both readouts and agree just as well; examples are the salience of the action's object when the task line names it, or a general "the task line endorses this action" prior. Agreement narrows the alternatives from readout-specific artifacts to item-level features shared by the prompts. It does not separate "the model predicts success" from "the model is primed by the named object".
- **"Readout-specific" holds for some models only.** The raw cross-readout correlations (0.19 to 0.84 over parts A, C and D) are well below the near-1 numerical reproducibility of part B, but part B is only an upper bound. Against each readout's own stability across renderings (part E), the disagreement in Qwen3.5-9B, Llama-3.1-8B and Mistral-7B-v0.3 is mostly instability that both readouts share, not readout-specific signal. A substantial readout-specific part is indicated in Qwen3.8-27B and OLMo-2-7B-Instruct, and a material one in Qwen3-8B and Gemma-4-31B. For the eight part A checkpoints without cross-rendering scores, the question is open.
- **Agreement on changes is not agreement on confidence.** In Qwen3-14B, Qwen3.8-27B (parts A, C, D) and OLMo-2-7B-Instruct (C, D), the swapped-line level correlation is between −0.07 and 0.11; on the neutral line these rows range from −0.19 to 0.23.
- **Tail and resolution limits.** Where the yes/no readout lies below −10 nats on almost every item (Qwen3-4B, Qwen3-8B, Qwen3-14B, Gemma-4-31B; in C and D also Qwen3-8B and Gemma-4-31B), agreement concerns tail log-odds that hardly move the predicted probability.
- **For Qwen3.8-27B, a yes/no effect is weak evidence about the written prediction.** Its yes/no change shows no detectable tracking of written flips in the 548 archive (20 flips), and the format archive has 3; weak tracking cannot be excluded.
- **Nothing here is confirmatory.** These are post hoc analyses of items that earlier analyses used, so they replicate nothing. Correlations of changes say nothing about the size or sign of the mean effect, as Qwen3.8-27B shows.

## Files

- `readout_agreement.py`: the whole analysis. It reproduces the stored numbers with the frozen analysis code and computes all agreement and reliability statistics. The usage line is in its docstring; its inputs are the run archive and the reproduction bundle, and the frozen code is an export of `wf/` at commit `ca76bb9`.
- `print_tables.py`: generates every table in this note from `metrics.json` (`python print_tables.py metrics.json --fill README.md`).
- `metrics.json`: all estimates, intervals, gate flags, reproduction checks, and the sha256 of every input file.
- `SHA256SUMS`: checksums of the files in this folder.
