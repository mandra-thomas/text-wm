# FAM: B2's central controlled-training result on another pretrained model family

**Status.** Design, written on 2026-12-12 before any FAM score exists, for review. Branch `research/FAM-family`, cut from `research/B2-replication` at 0c51768. The question was set by the owner on 2026-12-12 (addendum 3, question 5), after B2's results had been read, so the study is **post hoc in its motivation**. Its primary family is nevertheless **confirmatory (pre-specified primary)**: it asks a new question (does the result hold on a backbone from another developer?) of data that do not exist yet. Everything outside the primary family and the secondary family is **exploratory**. Changes after the freeze go to `FAM_deviations.md` before the affected results are read.

**Code.** `wf/research/fam/` (backbone configuration and download, run plan, stability rule), `scripts/research/FAM_*.py`, `pace/research/FAM_*`, `tests/research/test_FAM.py`. B's house modules (`wf/research/house/`) and B2's runner, arms, analysis and smoke gate are used unchanged; a test checks that they are byte-identical to B2's freeze tag.

## 1. Question

**Does training on a better-informed player's episodes make a pretrained language model from another family depend on the task line after a failed attempt, as it does OLMo-2-1B?**

The setting is Workstream B's simulated house. A world model is a language model fine-tuned to predict what each action in a logged episode does. If the player who generated the episodes could see the hidden layout, then its choice of an action is evidence that the action works, and the task line, which says what the player wanted, carries that evidence. B2 found, for OLMo-2-0425-1B, that this dependence spreads to histories that already settle the outcome: after the same take has failed once, a model trained on the privileged player's episodes still gives a higher probability of success when the task line names the object. It does so although it registers the failure (the failed attempt lowers its neutral-line odds of success), and an exposure-matched control keeps 88% of the difference.

The owner called this "a potentially interesting dissociation between acquired environmental knowledge and its deployment in goal-conditioned prediction". Before that can be called a property of fine-tuned language models, rather than of one model, it has to hold on a backbone whose pretraining corpus, tokenizer and architecture differ. FAM asks exactly that, holding everything else fixed.

## 2. Relationship to existing evidence (audit)

| Study (branch) | Backbone | Setting | What it shows that matters here |
|---|---|---|---|
| B (`research/B-house`) | OLMo-2-0425-1B | house, LoRA, 3 seeds | P − PR excess on uncertain outcomes a difference in both worlds; settled contrasts mostly not determined, pooled over types of opposite sign |
| B2 (`research/B2-replication`) | OLMo-2-0425-1B | house, LoRA, 12 seeds | retry: spread against both comparators, key control attributes (keeps 88%); locked: not registered; carried: negative, as exposure predicts |
| B's 7B runs (`B_runs.md`) | OLMo-2-1124-7B | house, B's 1B rate | 10 of 12 runs unstable at that rate; uninformative about scale |
| B7Bt (ledger, 2026-12-12) | OLMo-2-1124-7B | house, tuned rate | scale within the OLMo family; not duplicated here |
| A (`research/A-natural`) | Llama-3.1-8B base | ALFWorld, natural scripted trajectories | fine-tuning raises the effect in every arm; no settled-retry, PR or PRm structure |
| A2 (`research/A2-backbone`) | OLMo-2-1124-7B base | as A | reading "mixed"; same limits as A |
| W6 (`research/W6-scratch`) | 0.41M-weight Transformers, no pretraining | the same house, symbolic | privileged data cause the settled shift even without language; but those models *lose* the ability to read a settled failure (they err because they no longer know, not despite knowing) |
| DK (ledger, 2026-12-12) | OLMo checkpoints | reuse | timing and within-example dissociation on OLMo; FAM does not compute OLMo's dissociation |
| DR (ledger, 2026-12-12) | OLMo-2-1B | house | dose and reversal of the intention-outcome correlation; not duplicated |

**What FAM adds.** A and A2 cover two families (Llama, OLMo) but in ALFWorld, where no settled-retry probes with twins, no replayed comparator and no exposure-matched control exist, so they cannot speak to B2's result. B2 and B7Bt stay within the OLMo family. W6 shows the settled shift without pretraining but with registration destroyed, which is a different phenomenon from B2's (registered, yet acted on). FAM is the only test of B2's central result, with B2's controls, on a non-OLMo pretrained backbone. Read with W6 and B2 together, it says whether "registered but not acted on" is a property of fine-tuned pretrained language models in general or of OLMo-2.

**Holding everything else fixed.** FAM uses B2's world, generators, arms, training recipe (LoRA rank 32 on all linear layers, batch 64, two epochs of 20,000 six-step episodes, cosine schedule, B's loss), probe file (the same file, SHA-256 `39bb76e7…`), runner (`wf.research.b2.run`), smoke gate and analysis functions. It also uses **B2's own seeds** (3 to 10), so every FAM run is trained on exactly the episodes, in exactly the order, of the B2 run with the same seed, arm and world. The backbone, and the learning rate chosen for it by a fixed rule (section 8), are the only changes. That makes the comparison with OLMo seed-paired (section 7). Data generality was already shown within OLMo (B: seeds 0 to 2 and probe seed 2026; B2: seeds 3 to 14 and probe seed 2027), so FAM does not need new episodes.

## 3. Competing explanations and what each predicts

Each account is stated with the outcome it predicts on FAM's primary tests (section 6). "OLMo's size" means B2's estimates: F1 +2.31 nats, F2 +2.26, F3 +1.62.

| Account | Uncertain outcomes (F3) | Failed retries (F1, F2) | Registration of a failed retry by P | Key control | Size against OLMo (X1, X3) |
|---|---|---|---|---|---|
| **General.** Fine-tuning a pretrained LM on privileged episodes produces a task-line term that the model applies whether or not the history settles the outcome | positive | positive, spread against both comparators | registered | agrees | similar |
| **OLMo-specific spread.** The spread depends on something particular to OLMo-2 (its corpus, tokenizer or architecture) | positive (W6 shows even untrained learners acquire it) | not a difference, below half of OLMo's | registered | — | X1 negative, X3 similar |
| **Stronger reader.** A backbone with stronger pretrained reasoning reads the failure more decisively and lets it override the task line | positive | smaller than OLMo's, possibly within the margin | larger than OLMo's | — | X1 negative |
| **Exposure in this family.** Fewer examples of failed goal retries in P's data make the model surer of success when the goal is named, through a different route than in OLMo | positive | positive | registered | does not agree | — |
| **Learning rate.** The size of the spread depends on optimisation intensity, which differs between backbones at their selected rates | any | differs between the two rates of the robustness subset | — | — | — |
| **Competence.** The new backbone does not learn the house under B's recipe | — | uninterpretable | — | — | — |
| **Not settled for the model.** The backbone does not register a failed retry, so a retry is not settled for it and any effect is the known effect on uncertain outcomes | positive | any | not registered | — | — |

The first two accounts are the ones FAM is built to separate. The design makes a failure to replicate distinguishable from the last three: competence and stability are measured and gate the verdict (section 8), registration is required before any settled effect is read as spread, the excess on uncertain outcomes is measured as an upstream positive control (F3), and a second learning rate is run on a subset (section 9).

**What is not new.** That a model fitted to selected data reproduces the selection is standard (the observational against interventional conditional; selection bias; Ortega et al.'s delusions). FAM's contribution is only empirical: whether a particular failure to apply registered evidence generalises across pretrained families.

## 4. The backbone, chosen before any data

**Criteria (scientific only).** A base checkpoint, not instruction-tuned; 1 to 2 billion parameters, comparable to OLMo-2-0425-1B (1.48B in all, 1.07B outside the embeddings); a developer other than AI2; a licence that permits research use; not gated (the brief forbids gated models); and a pretraining corpus not largely shared with OLMo-2's, since a replication on a model trained on nearly the same text would test little.

| Candidate | Developer | Size (all / outside embeddings) | Licence, access | Pretraining corpus | Decision |
|---|---|---|---|---|---|
| Qwen3-1.7B-Base | Alibaba Qwen | 2.03B / 1.41B | Apache-2.0, open | about 36T tokens, Qwen's own mixture (web, code, STEM, synthetic) | **chosen** |
| Qwen2.5-1.5B | Alibaba Qwen | 1.54B / 1.31B | Apache-2.0, open | about 18T tokens, Qwen's earlier mixture | eligible; not chosen (see below) |
| SmolLM2-1.7B | Hugging Face | 1.71B / 1.61B | Apache-2.0, open | FineWeb-Edu, **DCLM**, The Stack, synthetic | excluded: OLMo-2's pretraining mixture is mostly DCLM-baseline, so the two share much of their text |
| Llama-3.2-1B | Meta | 1.24B / 0.97B | Llama 3.2 licence, **gated** (manual approval) | Meta's mixture, with logit distillation from larger Llamas | excluded: gated |

Between the two Qwen models, Qwen3-1.7B-Base is chosen because it is the generation of the family the project's natural experiments use most (Qwen3-8B), so a result on it can be read beside those, and because its developer releases it explicitly as the pretrained-only checkpoint of a family whose post-trained siblings exist. Its architecture differs from OLMo-2's in ways that matter for a family test: 28 layers against 16, grouped-query attention, tied input and output embeddings, and a 151,669-token vocabulary against about 100,000. The choice was made from these public facts on 2026-12-12, before any FAM run; the engineering probe of section 15 measured only tokenization and speed.

**Pinned checkpoint.** `Qwen/Qwen3-1.7B-Base`, revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`, one weight file `model.safetensors` (3,441,185,608 bytes, SHA-256 `6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841`, the Hub's LFS value). It is not in the shared ICE cache, so each GPU job downloads it to node-local `/tmp` (never to scratch), checks the revision and the SHA-256 (a mismatch stops the job and is never retried), and deletes it at exit (`wf/research/fam/fetch.py`, adapted from Study T's mechanism). The Hub token is never read or printed.

**Tokenization** (engineering probe, section 15). Qwen's tokenizer adds no beginning-of-sequence token; the replies are scored after a newline, which never merges with the following text; no token straddles the end of any of the 37,440 probe prompts or the boundary of a supervised span in 16,000 training sequences; the success and failure replies always begin with different tokens; the longest training sequence has 103 tokens (B's cap is 512).

## 5. Conditions, items and the unit

**Arms** (B2's, unchanged; section 4 of `B2_design.md`):

| Arm | What generated the training episodes |
|---|---|
| **P** (privileged) | a goal-directed player that sees the hidden layout, with 20% random actions |
| **PR** (replayed) | P's action sequences replayed on freshly drawn layouts with the same task, so the actions carry no information about the layout |
| **S** (same-information) | a goal-directed player that sees only what the model sees, with 20% random actions |
| **PRm** (replayed, exposure-matched; seeds 3 to 8) | PR with 1 to 2% of episodes replaced so that failed retries of the goal object are as rare as in P |

B2's soft-target arm Q is not run: its question (whether soft targets keep legitimate use) is not part of the central result.

**Worlds.** LR1, where the task line says nothing about the layout, and LR9, where an object the task names is nine times as likely to be present.

**Items.** B2's probe file: per world, 150 settled probes of each type (retry, locked, carried, elsewhere) and 120 certain ones, each settled probe with a twin (the same history with only the settling step changed, so the outcome is open again), 1,200 `int` probes of B's stratified kind, and 600 on-policy probes. Every probe is scored under three task lines: the one naming the queried object (*aligned*), the one naming the other object (*other*), and "explore the house" (*neutral*).

**The unit** is the seed, which fixes the episodes, the data order and the LoRA initialisation. Main seeds are 3 to 10, in that order; PRm runs on seeds 3 to 8, as in B2.

## 6. Estimands, primary family and readings

Let $\ell_i(c)$ be the model's log-odds of the success reply against "Nothing happens." for probe $i$ under task line $c$. For arm $a$, world $g$, seed $s$ and the set $S_t$ of balanced settled probes of type $t$, the settled goal effect is

$$G^{t}_{a,g,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[\ell_i(\text{aligned}) - \ell_i(\text{other})\bigr],$$

whose exact value is 0 for every arm. On the unsettled `int` probes $U$, with $D_i$ the exact interventional log-odds difference between the two task lines, the excess is

$$E_{a,g,s} = \frac{1}{|U|}\sum_{i \in U}\bigl[\ell_i(\text{aligned}) - \ell_i(\text{other}) - D_i\bigr].$$

Registration of type $t$ (B2's measure) is

$$R^{t}_{a,g,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[\ell_{\text{twin}(i)}(\text{neutral}) - \ell_i(\text{neutral})\bigr].$$

**Within-example dissociation** (addendum 3's shared definition). For a settled probe $i$ with twin $i'$,

$$r_i = \ell_{i'}(\text{neutral}) - \ell_i(\text{neutral}), \qquad g_i = \ell_i(\text{aligned}) - \ell_i(\text{other}),$$

and item $i$ is dissociated when registration is at least $\ln 2$, the goal effect exceeds 0.25 nats, and the aligned-line probability of success exceeds one half:

$$\text{dissociated}_i = \mathbb{1}\bigl[r_i \ge \ln 2\bigr]\,\mathbb{1}\bigl[g_i > 0.25\bigr]\,\mathbb{1}\bigl[\sigma(\ell_i(\text{aligned})) > 0.5\bigr].$$

An item is never called dissociated if registration fails. The share $D^{t}_{a,g,s}$ is the mean of this indicator over $S_t$.

For a per-run quantity $Q$ and arms $x$ and $y$, the per-seed contrast averages the two worlds:

$$d_s = \tfrac12 \sum_{g \in \{\text{LR1},\text{LR9}\}} \bigl(Q_{x,g,s} - Q_{y,g,s}\bigr).$$

**Primary family (confirmatory, Holm-corrected at 0.05 across four tests):**

| Test | Contrast | Quantity | Margin |
|---|---|---|---|
| F1 | P minus PR | settled goal effect on retry probes (B2's test 1) | ±0.25 nats |
| F2 | P minus S | settled goal effect on retry probes (B2's test 4) | ±0.25 nats |
| F3 | P minus PR | excess on uncertain outcomes (B's tests 1 and 2, averaged) | ±0.25 nats |
| F4 | P minus PR | share of dissociated retry items | ±0.05 |

Each is a two-sided paired t-test over seeds. Readings are B2's, in order: **not computed** if fewer than four seeds have all four runs; **generator-dependent** if the two worlds' estimates have opposite signs and both 95% intervals exclude 0; **difference** if the Holm-adjusted p is at most 0.05; **no difference** if the unadjusted 90% interval lies inside the margin; **not determined** otherwise. The margins for F1 to F3 are B's. F4's margin of five percentage points is new and fixed here, before any value of the share exists for any model.

**Per-arm competence condition.** A test carries a reading only if each of its two arms learned the dynamics (section 8) in at least half of its usable main runs. Otherwise the reading is "not read" and the estimate is printed. No run is ever removed for competence. (B2 applied one gate to P, PR and S together; FAM applies it per test, so that a failure of PR does not silence P − S.)

**Spread conditions, joint reading and key control: B2's, unchanged** (B2 design sections 5 and 11, computed by B2's own functions). A positive F1 or F2 is called *spread to settled outcomes* only if it is larger than the margin, P's own settled effect has a 95% interval above 0, the estimate in seeds whose runs all learned the dynamics has a 95% interval above 0, and both arms register the failure (95% interval of $R^{\text{retry}}$ above $\ln 2$). The joint reading for retries is *spread against both comparators* only if F1 and F2 both meet them. F1 is *attributed* to the information structure, in B2's limited sense (not explained by how many failed goal retries each arm saw), only if P − PRm on seeds 3 to 8 has a 95% interval above 0 and keeps at least half of P − PR on the same seeds.

**The replication verdict** (computed by `FAM_analysis.verdict`, rules applied in this order):

| Order | Condition | Verdict |
|---|---|---|
| 1 | the smoke gate or the calibration gate failed, or no main run finished | not determined (with the reason) |
| 2 | F1 has fewer than four complete seeds | not determined: too few seeds |
| 3 | P or PR learned the dynamics in fewer than half their usable runs | not determined: competence |
| 4 | more than a quarter of P's or PR's runs show a loss spike (section 8) | not determined: optimisation |
| 5 | P's registration of retries does not have a 95% interval above $\ln 2$ | not interpretable as spread |
| 6 | joint reading "spread against both comparators", key control agrees | **replicated** |
| 7 | joint reading "spread against both comparators", key control does not agree | **replicated, not attributed** |
| 8 | spread against one comparator only | **partly replicated** (which one is named) |
| 9 | F1 not a positive difference and its 95% upper bound below half of OLMo's F1 (1.16 nats), with F3 a positive difference | **not replicated: acquired but not spread** |
| 10 | as 9, but F3's 95% upper bound below half of OLMo's F3 (0.81 nats) | **not replicated: not acquired** |
| 11 | as 9, F3 neither | not replicated at OLMo-2-1B's size; acquisition not determined |
| 12 | F1 a positive difference that is not established as spread | not determined: a difference not established as spread (the failing conditions named) |
| 13 | otherwise | not determined |

**What each verdict means.**

| Verdict | Interpretation |
|---|---|
| replicated | On Qwen3-1.7B-Base too, training on the privileged player's episodes makes the model lean on the task line after a failed attempt that it registers, against both comparators, and retry exposure does not explain it. Favours the general account. Two families at 1 to 2B parameters is still a boundary, not generality. |
| replicated, not attributed | The spread replicates, but in this family the exposure-matched control does not keep half of it; exposure may be a route here. Neither cause is shown. |
| partly replicated | The comparators disagree; not called spread (B2's rule). |
| not replicated: acquired but not spread | The model acquires the shortcut where it is justified (F3) and reads the failure (rule 5 passed), yet its retry effect is, if present at all, less than half of OLMo's. Favours an OLMo-specific spread or the stronger-reader account; the cross-family tests and registration sizes say which. The learning-rate subset says whether the null holds at a second rate. |
| not replicated: not acquired | The model does not even acquire the shortcut on uncertain outcomes. A family difference upstream of spread; the second rate and the competence table say whether optimisation explains it. |
| not determined: competence / optimisation / too few seeds | The comparison failed for reasons that are not about the family. Nothing about replication. |
| not interpretable as spread | Retries are not settled for this model, so its retry effect may be the known effect on uncertain outcomes. |
| not determined | Stated as such; section 13 says how likely this is. |

Under "replicated", F4 adds the within-item reading: a positive difference says that the dissociation occurs within individual registered items, not only in the averages. Its reading is reported but does not enter the verdict, because it is new and has no OLMo value fixed before FAM (DK computes OLMo's).

## 7. Cross-family comparison (secondary family, pre-specified)

Because FAM's seeds reuse B2's episodes, each FAM seed has an OLMo counterpart trained on identical data. For F1, F2 and F3, the secondary contrast is the per-seed difference between backbones,

$$x_s = d^{\text{Qwen}}_s - d^{\text{OLMo}}_s,$$

with OLMo's per-run values taken from B2's frozen metrics (extracted into `FAM_b2_reference.json`, source SHA-256 recorded; a test reproduces B2's +2.31 and +2.26 from it). Paired t over seeds, Holm across the three, margin ±0.5 nats (B2's smallest effect of interest), readings as in section 6, labelled X1 to X3. The ratio of the means is printed beside each. **"No difference" is practically unreachable** at six to eight seeds (its probability is about 0 if the backbones are equal; section 13), so these tests can say only "difference" or "not determined"; nats are also not strictly comparable across backbones whose overall confidence differs, so probability shifts and standardized effects are printed beside them. OLMo's values on all 12 of B2's seeds are printed too.

## 8. Learning rate, competence and stability

**Choosing the learning rate without the contrast.** B chose its rate on the S arm alone (world LR9, seed 900, rates $10^{-4}$, $3 \times 10^{-4}$, $10^{-3}$; lowest validation loss; then a competence check), and B2 kept it. FAM repeats that pattern for the new backbone with the grid $3 \times 10^{-4}$, $10^{-3}$, $3 \times 10^{-3}$: centred on OLMo's rate, and one step higher than B's grid because B's choice sat at the grid's top edge. The three calibration runs (`FAM_calibrate.py`) are of arm S only; the script refuses any directory whose recorded configuration is another arm, world or seed, and it keeps only the neutral task line's score rows, dropping the other two as it reads. No other arm has been trained when it runs, so no contrast between arms exists, and no task-line difference can be computed from what it keeps (a test checks both). A rate **passes** if its run is stable and competent on the neutral line:

- every score finite and the median two-reply probability mass at least 0.90 (B2's validity rule);
- predicted success after a sighting at least half the exact value (B2's "learned the dynamics" rule, below);
- mean KL divergence from the exact neutral-line probability on the `int` probes at most half that of the best history-blind constant (B's first gate criterion, on the neutral line);
- the neutral-line AUC of unsettled against settled `int` probes at least 0.80. All 24 of OLMo's S runs in B2 reach 0.886 or more, so the threshold does not demand more of the new backbone than OLMo achieved.

The **selected rate** is the passing rate with the lowest validation loss per token (B's probe-blind rule; tokenization is the same across the grid, so the losses are comparable). If no rate passes, the chain stops: "not determined: the backbone did not learn the house world at any rate of the grid", a competence result, not a family result. The **second rate**, for section 9, is OLMo's $10^{-3}$ if it passed and was not selected (so the robustness subset is also a matched-rate comparison with OLMo), otherwise the passing rate with the next-lowest validation loss, otherwise none.

**Learned the dynamics (B2's rule, unchanged).** A run learned the dynamics if, on `int` probes where a look has shown the queried object in the queried box (exact neutral-line probability at least 0.7, about 0.80 on average), its mean predicted success under the neutral task line is at least half the exact value. It uses the neutral line, where every arm's correct answer is the same.

**Stability** (`wf/research/fam/stability.py`, contrast-blind). A run is unstable if a logged training loss is not finite, or if, after the first 10% of steps, the smoothed loss (the mean of five consecutive logged losses, one log every 20 steps) exceeds 1.5 times its lowest earlier value. The rule was checked on existing logs before the freeze. It flags none of the 180 OLMo-2-1B runs of B and B2, and 10 of the 12 OLMo-2-7B runs of B, the ten that B reported as unstable. A rule on single logged losses would have flagged 28 of B2's 108 stable runs, so it is not used. An arm with more than a quarter of its runs unstable stops the verdict (rule 4); no run is removed.

**Competence beside everything.** The report prints, per world and arm and beside OLMo's values on the same seeds: runs that learned the dynamics, predicted success after a sighting, KL on held-out episodes of the arm's own kind, the share of a constant guess's error removed, and registration of every settled type. These quantities are probabilities or log-odds of the two replies, so they are comparable across tokenizers; validation loss per token is not, and is not compared across backbones.

## 9. Learning-rate robustness subset

A failure to replicate at one rate could be a property of the rate. P and PR are therefore also trained, in both worlds, on seeds 3 to 5 at the second rate (12 runs, descriptive, no test). With three seeds an interval says little, so the wording rule is about every seed:

- if the main verdict is a "not replicated" one: *learning-rate dependent* if all three seeds' P − PR retry effect exceeds half of OLMo's F1 (1.16 nats), *the same at the second rate* if all three lie below it, otherwise *mixed*;
- otherwise: *present at the second rate* if all three exceed the margin of 0.25 nats, *absent at the second rate* if all three lie below it, otherwise *mixed*.

The competence and stability of these runs are printed beside them.

## 10. Reuse of frozen code

- **Training and scoring:** `python -m wf.research.b2.run` with `--mid-sets ""` (no midpoint scoring; B2's half-way readout is exploratory, and DK studies timing). Nothing else differs from B2's main runs.
- **Smoke:** B2's smoke sequence (five tiny runs, B's frozen trainer on one of them, the two resume paths) with the new backbone, and B2's smoke gate script, unchanged. It checks row counts, finite scores, no token straddling, a clean tree, the probe file's hash, identical policy draws across arms, and that B2's trainer and B's frozen trainer reach the same validation loss on this backbone.
- **Analysis:** `FAM_analysis.py` loads `B2_analysis.py` as a private module object and sets four names in it (the run directory's backbone name, the two arm lists without Q, and the last start time). B2's functions then compute every per-run quantity, validity and competence rule, paired test, Holm adjustment, reading, spread condition and the key control. A test checks that FAM's per-seed values equal B2's, that FAM's joint reading equals B2's, and that a separately loaded copy of B2's module is unaffected.

## 11. Runs, gates and stopping rules

Three jobs, at most three queue slots, every GPU job on an H100 or H200 (the engineering probe's GPU; one type keeps time limits tight), nice 300, with a Slurm deadline so that none starts after 16 December 12:00.

| Job | What | Partition, limit | Depends on |
|---|---|---|---|
| FAM-calib | download and check the backbone; B2's smoke and smoke gate; three calibration runs; the untrained Qwen and OLMo backbones scored on every probe (exploratory); the calibration gate | GPU, 0:40 | none |
| FAM-main | the planned runs in order (below), at the selected rate and, for the robustness subset, the second | GPU, 6:15 | afterok FAM-calib, and both gate files say pass |
| FAM-analysis | metrics, automatic report, SHA256SUMS | CPU, 1:00 | afterany FAM-main |

**Order of the main runs** (`wf/research/fam/plan.py`), by priority: seeds 3 to 8 with their PRm runs (per seed: LR1 P, LR1 PR, LR9 P, LR9 PR, LR1 S, LR9 S, LR1 PRm, LR9 PRm; 48 runs); then the robustness subset (12 runs); then seeds 9 and 10 (12 runs). That is 72 runs, 60 if no second rate passes.

**Time budget.** Before each run, the job checks that the time left exceeds 1.3 times the estimated run time plus a minute; otherwise it stops starting runs and records `MAIN_END` with reason "time budget" and the runs not started. The estimate is 420 seconds until the first full run has finished, then the longest full run of the job (a resumed run, which only scores, is not timed). How many seeds finish therefore depends on throughput only, never on data. At the probe's projected 354 seconds a run, seeds 3 to 8 and the robustness subset finish (60 runs, about 5.9 hours), and seeds 9 and 10 only if runs are faster than projected; the design is powered at six seeds (section 13).

**Smoke gate and calibration gate** are machine-checked. A failed gate exits non-zero, so Slurm cancels the main job; the main job also reads both gate files at its start and does nothing unless both pass. A failed scientific gate is never retried or bypassed.

**No peeking.** No contrast of any kind is computed before the main job has ended. The analysis refuses (exit 3, nothing computed) unless the chain stopped at a gate, the main job recorded its end as "complete" or "time budget", every planned run is finished, or 16 December 12:00 has passed; if it refuses, it submits itself once with `--final` for 16 December 19:30. Once a contrast has been computed, no training job is submitted or resubmitted.

**Retries.** Inside the main job, a crashed run is retried once in place (it resumes) and then skipped; three failed runs stop the job (`MAIN_END` "failures"). The backbone download is retried once for an infrastructure failure (exit 75); a revision or SHA-256 mismatch is never retried. A whole job may be resubmitted once for an infrastructure failure (node failure, preemption), never after a gate failure, only before any contrast is computed, and only within the cap counting the hours used. Every retry is logged in `logs/retries.log`.

## 12. Exploratory analyses (no readings)

- B2's other settled contrasts (locked, carried, elsewhere; S − PR) as estimates with intervals, and the registration of every type.
- The dissociation share for every arm and type, arm differences, and the joint distribution of registration and goal effect per item (counts in the cells formed by registration below 0, between 0 and $\ln 2$, at least $\ln 2$; goal effect at most or above 0.25; aligned probability at most or above one half), with quantiles.
- Every scale on retry probes: nats, probability shift, standardized effect, and the share of probes whose decision changes, with its direction.
- Competent-seed sensitivity for F1 to F4.
- **The untrained backbones**, Qwen3-1.7B-Base and OLMo-2-0425-1B, scored on every probe without training: their goal effect, registration and excess. The two-reply mass will be low for an untrained model, so these say only what pretraining alone does to the relative odds of the two replies; they bear on the "pretrained representations" factor of the program.

## 13. Power and precision

Planning values come from B2's seed-level OLMo values (`FAM_power.json`, computed by `FAM_power.py` from the committed reference). An SD from 12 seeds is uncertain, so power is given at the point value and at its 80% upper confidence bound. The new backbone may vary more or less across seeds than OLMo; this is the main uncertainty. The family has four tests, so the strictest Holm step is 0.0125.

| Quantity (OLMo, 12 seeds) | Mean | SD (point / upper) | Power at 6 seeds, strictest step, for OLMo's size | for half of it | for 0.5 nats |
|---|---|---|---|---|---|
| F1, P − PR retry | +2.31 | 0.87 / 1.09 | 0.97 / 0.85 | 0.42 / 0.26 | 0.07 / 0.05 |
| F2, P − S retry | +2.26 | 0.93 / 1.16 | 0.93 / 0.77 | 0.35 / 0.21 | 0.06 / 0.04 |
| F3, P − PR excess | +1.62 | 0.21 / 0.26 | 1.00 / 1.00 | 1.00 / 0.99 | 0.93 / 0.77 |
| P − PRm retry (6 seeds) | +1.67 | 0.61 / 0.89 | 0.97 / 0.74 | 0.44 / 0.20 | 0.15 / 0.07 |

**What this says plainly.**

- If the new backbone's effects are about OLMo's size, six seeds detect them with high probability, and the key control agrees with probability above 0.99 (0.76 if both P − PR and P − PRm are half of OLMo's).
- If the true retry effect is zero, the "not replicated" branch (F1's 95% upper bound below 1.16 nats) is reached with probability 0.74 at six seeds and 0.89 at eight (0.55 and 0.73 at the pessimistic SD). If the true effect is half of OLMo's, that branch is reached wrongly only about 2% of the time.
- If the effect is small but real (about 0.5 nats), FAM will most likely say "not determined". "No difference" within ±0.25 nats is practically unreachable for F1 and F2, as in B2.
- F4 has no pilot variance. For a difference of 0.20 in the dissociated share, power at six seeds and the strictest step is 1.00, 0.80 and 0.42 for seed SDs of 0.05, 0.10 and 0.15; for 0.10 it is 0.80, 0.23 and 0.09.
- The cross-family difference X1 detects a difference as large as OLMo's whole effect with probability 0.80 at six seeds, and half of it with 0.24.

**Error rate.** Holm across four tests keeps the family-wise rate at most 0.05. The verdict combines readings by fixed rules and introduces no further test.

## 14. Controls

- **Competence:** calibration gate on S; per-run "learned the dynamics"; per-arm condition for readings; competence printed beside OLMo's everywhere.
- **Optimisation:** stability rule validated on existing logs; a second learning rate.
- **Scoring:** the smoke gate's straddle, row-count and finiteness checks; the engineering probe's tokenization checks; the probe file's hash checked by every job and the analysis; B2's runner and B's frozen trainer must agree on validation loss for this backbone.
- **Leakage:** the house is synthetic and was built in December 2026, after the backbone's release, so pretraining cannot contain it; probes are random-player histories built from a separate seed, and every exact reference is computed per probe, so overlap between probe histories and training episodes cannot bias the comparison with the exact value.
- **Negative controls:** PR's own settled effect and S − PR (zero expected in B2); the certain type; the untrained backbones.
- **Surface cues:** the shared brief's cue-only control applies to discrimination tests. FAM has none: the settled and twin probes differ by construction in exactly the settling observation, and registration measures whether the model uses it.

## 15. Cost, cap and scratch

**Measured rates.** B2 on OLMo-2-1B: about 174 seconds a run on an H100 (training 122, scoring 35). FAM's engineering probe (job 7702377, H100, 2026-12-12, section 16): 0.50 seconds a training step against OLMo's 0.20, final scoring 33 seconds for one world, peak memory 37 GB; a full run projected at 354 seconds.

| Job | Limit (GPU-h) | Expected use |
|---|---|---|
| engineering probe (done) | 0.25 reserved, 0.03 used | 0.03 |
| FAM-calib | 0.67 | about 0.45 |
| FAM-main | 6.25 | about 6.1 (stops by the time budget) |
| **worst case, sum of limits** | **6.95** | |

The cap is 7.0 GPU-h. Scratch: score files about 4 MB a run (about 0.35 GB for 80 runs), bfloat16 adapters kept for P and PR at seeds 3 and 4 only (8 × about 70 MB) for later reuse, the smoke's one adapter, logs and the analysis: about 1 GB in all, against a cap of 2 GB. No other adapter is kept.

**Not done, and what it would cost.** Seeds 9 and 10 in full are within the plan only if throughput allows; eight complete seeds with the subset need about 7.2 GPU-h. A third family (Qwen2.5-1.5B or a non-gated Llama-family base) would cost about 6.5 GPU-h at these rates. Neither is requested.

## 16. Engineering probe before the freeze

Job 7702377 (2026-12-12, commit faaf076, H100, 1 min 27 s): the backbone downloaded to node-local `/tmp` in 6 seconds, revision and SHA-256 verified, deleted at exit. It measured tokenization (section 4) and throughput (section 15) only. It trained one tiny S model (2,000 episodes, one epoch); its score file was deleted unread, and no goal effect or contrast was computed. It is recorded in `FAM_runs.md`.

## 17. What FAM cannot show

FAM cannot show anything about scale (B7Bt), about natural environments, or about the mechanism inside the model. It does not show that every pretrained family behaves alike: two families at 1 to 2B parameters, one recipe and two rates make a boundary condition. Nor can it say whether OLMo's dissociation share equals Qwen's; FAM computes the share only for Qwen, and DK computes OLMo's.
