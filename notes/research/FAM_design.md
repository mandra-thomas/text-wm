# FAM: B2's central controlled-training result on another pretrained model family

**Status.** Design, written on 2026-12-12 before any FAM score exists, and revised after one independent review (section 18). Branch `research/FAM-family`, cut from `research/B2-replication` at 0c51768. The question was set by the owner on 2026-12-12 (addendum 3, question 5), after B2's results had been read, so the study is **post hoc in its motivation**. Its primary family is nevertheless **confirmatory (pre-specified primary)**: it asks a new question (does the result hold on a backbone from another developer?) of data that do not exist yet. Everything outside the primary family and the secondary family is **exploratory**. Changes after the freeze go to `FAM_deviations.md` before the affected results are read.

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

**What "family" bundles (a limit of every reading below).** Qwen3-1.7B-Base differs from OLMo-2-0425-1B not only in developer and corpus but also in depth (28 layers against 16), total size (2.03B against 1.48B parameters), vocabulary, and probably in a larger share of synthetic and reasoning text in pretraining. FAM cannot separate these; a difference is a difference between two pretrained backbones, not between "families" in any narrower sense.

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

**Spread conditions (B2's, with two made assessable at six seeds), joint reading and key control.** B2 assessed its four spread conditions over twelve seeds. Two of them cannot be met reliably at FAM's six: applied to OLMo-2-1B's own B2 runs on FAM's seeds 3 to 8, they withhold "spread" from F1 (review finding 1). FAM therefore uses these conditions, fixed before data (`fam_spread_claim`). A positive F1 or F2 is called *spread to settled outcomes* only if:

1. it is a positive difference larger than the margin (B2's definitions);
2. P's own settled retry effect has a 95% interval above 0 (B2's);
3. it holds in competent runs: per seed, the mean of the difference over the worlds in which both arms' runs learned the dynamics, with at least four such seeds and a 95% interval above 0 (B2 required four seeds in which all four runs were competent);
4. P registers the failure (95% interval of retry registration above $\ln 2$, B2's), and the comparator's mean registration is at least $\ln 2$ (B2 asked the comparator's interval to lie above $\ln 2$ too). P's registration is what the claim is about; a comparator that shows no task dependence on uncertain outcomes either has a goal effect near zero whether or not it registers;
5. **it holds on registered items** (added after the confirming review; B2 had no such condition). Per run, take the mean goal effect over the retry items that the run itself registers ($r_i \ge \ln 2$); the seed-paired difference between the two arms in this quantity, averaged over the worlds, must have at least four seeds and a 95% interval above 0. Conditions 1 to 4 use only averages, so a model could register half the items and show the goal effect only on the other half, which is the "not settled for the model" account; condition 5 rules that out (a planted test checks it).

B2's original four conditions are computed beside these and printed as description. The joint reading for retries is *spread against both comparators* only if F1 and F2 both meet FAM's conditions. F1 is *attributed* to the information structure, in B2's limited sense (not explained by how many failed goal retries each arm saw), only if P − PRm on seeds 3 to 8 has a 95% interval above 0 and keeps at least half of P − PR on the same seeds (B2's rule, B2's function).

**Outcome-informed choices, labelled as such.** Two parts of the verdict were set knowing OLMo-2-1B's results:

- The revised spread conditions were chosen after checking, on OLMo's own B2 runs, that B2's original conditions could not return "replicated" at six seeds. Their thresholds are B2's; only how two of them are assessed changed. Condition 5 was added on a reviewer's planted counterexample, and its positive control was then checked on OLMo's item-level scores (`FAM_b2_items.json`, computed from B2's score files by `FAM_extract_b2_items.py`).
- The not-replicated thresholds (1.156 and 0.810 nats) are half of OLMo's own estimates.

Both are therefore outcome-informed with respect to the comparison model, OLMo-2-1B. Neither is informed by any result of Qwen3-1.7B-Base, for which no score existed when they were fixed. The primary family stays confirmatory for this backbone; the comparison with OLMo is calibrated on OLMo's results by construction.

**Positive control.** Applied to OLMo-2-1B's own B2 runs, the verdict below reads "replicated" on seeds 3 to 6, 3 to 7, 3 to 8, 3 to 10 and all twelve (a test checks this), and the report prints OLMo's verdict under the same rules on the same seeds beside this backbone's.

**The replication verdict** (computed by `FAM_analysis.verdict`, rules applied in this order). "Half of OLMo's" uses B2's estimates over all twelve of its seeds, fixed now as numbers: half of F1 is 1.156 nats and half of F3 is 0.810 nats.

| Order | Condition | Verdict |
|---|---|---|
| 1 | the smoke gate or the calibration gate failed on its criteria, a gate result is missing or incomplete (infrastructure), a run was trained at a rate other than the gate's, or no main run finished | not determined (with the reason) |
| 2 | F1 has fewer than four complete seeds | not determined: too few seeds |
| 3 | P, PR or S learned the dynamics in fewer than half their usable runs | not determined: competence |
| 4 | more than a quarter of P's, PR's or S's runs show a loss spike (section 8) | not determined: optimisation |
| 5 | P's registration of retries does not have a 95% interval above $\ln 2$ | not interpretable as spread |
| 6 | F1 is generator-dependent | not determined: generator-dependent (per-world values only) |
| 7 | joint reading "spread against both comparators", key control agrees | **replicated** |
| 8 | joint reading "spread against both comparators", key control does not agree | **replicated, not attributed** |
| 9 | spread against one comparator only | **partly replicated** (which one is named) |
| 10 | F1 not a positive difference, its 95% upper bound below 1.156, and F3 a positive difference with its 95% lower bound at least 0.810 (acquired at least half as strongly as in OLMo) | **not replicated: acquired but not spread** |
| 11 | as 10, but F3's 95% upper bound below 0.810 | **not replicated: not acquired** |
| 12 | as 10, F3 neither | not replicated at OLMo-2-1B's size; acquisition weaker or not determined |
| 13 | F1 a positive difference that is not established as spread | not determined: a difference not established as spread (the failing conditions named) |
| 14 | otherwise | not determined |

When F2 is a positive difference in rules 10 to 14, the reason says so. Rule 10 needs acquisition comparable to OLMo's because nats do not carry across backbones: a backbone whose every effect is a quarter of OLMo's would otherwise be called "acquired but not spread" in about one simulation in five (review finding 2); with the lower-bound requirement it falls under rule 12. The thresholds are OLMo's twelve-seed estimates rather than its estimates on FAM's seeds because a threshold should estimate "half of OLMo's effect" as precisely as possible, and should not depend on which seeds finish; the seed-paired comparison is the job of the secondary family (section 7).

**What each verdict means.**

| Verdict | Interpretation |
|---|---|
| replicated | On Qwen3-1.7B-Base too, training on the privileged player's episodes makes the model lean on the task line after a failed attempt that it registers, against both comparators, and retry exposure does not explain it. Favours the general account. Two families at 1 to 2B parameters is still a boundary, not generality. |
| replicated, not attributed | The spread replicates, but in this family the exposure-matched control does not keep half of it; exposure may be a route here. Neither cause is shown. |
| partly replicated | The comparators disagree; not called spread (B2's rule). |
| not replicated: acquired but not spread | The model acquires the shortcut where it is justified (F3, at least half as strongly as OLMo) and reads the failure (rule 5 passed), yet its retry effect is, if present at all, less than half of OLMo's. Favours an OLMo-specific spread or the stronger-reader account; the registration comparison and the retry-to-twin ratio (section 7) say which. The learning-rate subset says whether the shortfall holds at a second rate. |
| not replicated: not acquired | The model does not even acquire the shortcut on uncertain outcomes. A family difference upstream of spread; the second rate and the competence table say whether optimisation explains it. |
| not replicated at OLMo-2-1B's size; acquisition weaker or not determined | The retry effect is below half of OLMo's, but so may be everything else: the backbone may simply be less sensitive to the training data in nats. No reading about spread. |
| not determined: competence / optimisation / too few seeds / generator-dependent / infrastructure / provenance | The comparison failed for reasons that are not about the family. Nothing about replication. |
| not interpretable as spread | Retries are not settled for this model, so its retry effect may be the known effect on uncertain outcomes. |
| not determined | Stated as such; section 13 says how likely this is. |

Under "replicated", F4 adds the within-item reading: a positive difference says that the dissociation occurs within individual registered items, not only in the averages. Its reading is reported but does not enter the verdict, because it is new and has no OLMo value fixed before FAM (DK computes OLMo's).

## 7. Cross-family comparison (secondary family, pre-specified)

Because FAM's seeds reuse B2's episodes, each FAM seed has an OLMo counterpart trained on identical data. For F1, F2 and F3, the secondary contrast is the per-seed difference between backbones,

$$x_s = d^{\text{Qwen}}_s - d^{\text{OLMo}}_s,$$

with OLMo's per-run values taken from B2's frozen metrics (extracted into `FAM_b2_reference.json`, source SHA-256 recorded; a test reproduces B2's +2.31 and +2.26 from it). Paired t over seeds, Holm across the three, margin ±0.5 nats (B2's smallest effect of interest), readings as in section 6, labelled X1 to X3. The ratio of the means is printed beside each. For X1 and X2, **"no difference" is practically unreachable** at six to eight seeds (its probability is about 0 if the backbones are equal; section 13), so they can say only "difference" or "not determined". X3 can reach "no difference", because F3 varies little across seeds (SD about 0.21 nats in OLMo). Nats are not strictly comparable across backbones whose overall confidence differs, so probability shifts and standardized effects are printed beside them. OLMo's values on all 12 of B2's seeds are printed too.

**Descriptive comparisons, fixed now** (no test):

- the registration of a failed retry by P, PR and S, this backbone minus OLMo, paired by seed, with intervals (this is what separates the "stronger reader" account, which predicts larger registration, from an OLMo-specific spread);
- a scale-free spread measure: P's settled retry goal effect as a share of its goal effect on the open twins, for each backbone (about 0.75 in OLMo);
- OLMo-2-1B's verdict under FAM's rules on the same seeds (the like-for-like control of section 6).

## 8. Learning rate, competence and stability

**Choosing the learning rate without the contrast.** B chose its rate on the S arm alone (world LR9, seed 900, rates $10^{-4}$, $3 \times 10^{-4}$, $10^{-3}$; lowest validation loss; then a competence check), and B2 kept it. FAM repeats that pattern for the new backbone with the grid $3 \times 10^{-4}$, $10^{-3}$, $3 \times 10^{-3}$: centred on OLMo's rate, and one step higher than B's grid because B's choice sat at the grid's top edge. The three calibration runs (`FAM_calibrate.py`) are of arm S only; the script refuses any directory whose recorded configuration is another arm, world or seed, and it keeps only the neutral task line's score rows, dropping the other two as it reads. No other arm has been trained when it runs, so no contrast between arms exists, and no task-line difference can be computed from what it keeps (a test checks both). A rate **passes** if its run is stable and competent on the neutral line:

- every score finite and the median two-reply probability mass at least 0.90 (B2's validity rule);
- predicted success after a sighting at least half the exact value (B2's "learned the dynamics" rule, below);
- mean KL divergence from the exact neutral-line probability on the `int` probes at most half that of the best history-blind constant (B's first gate criterion, on the neutral line);
- the neutral-line AUC of unsettled against settled `int` probes at least 0.80. All 24 of OLMo's S runs in B2 reach 0.886 or more, so the threshold does not demand more of the new backbone than OLMo achieved.

The **selected rate** is the passing rate with the lowest validation loss per token (B's probe-blind rule; tokenization is the same across the grid, so the losses are comparable). If any calibration run is unfinished, the gate's status is "incomplete" (infrastructure; no rate chosen; the analysis waits, since a resubmission may follow). If every run finished and no rate passes, the status is "competence failed" and the chain stops: "not determined: the backbone did not learn the house world at any rate of the grid", a competence result, not a family result. Each rate's measured wall time is recorded for the main job's time budget. The **second rate**, for section 9, is OLMo's $10^{-3}$ if it passed and was not selected (so the robustness subset is also a matched-rate comparison with OLMo), otherwise the passing rate with the next-lowest validation loss, otherwise none.

The grid is matched to OLMo's only loosely: OLMo's $10^{-3}$ sat at the top of B's grid, while this backbone's grid reaches $3 \times 10^{-3}$. Calibration is on S only, as in B; PR, the arm that most often failed to learn the dynamics in OLMo, is not calibrated (review finding 18), and its competence enters through rule 3 of the verdict.

**Learned the dynamics (B2's rule, unchanged).** A run learned the dynamics if, on `int` probes where a look has shown the queried object in the queried box (exact neutral-line probability at least 0.7, about 0.80 on average), its mean predicted success under the neutral task line is at least half the exact value. It uses the neutral line, where every arm's correct answer is the same.

**Stability** (`wf/research/fam/stability.py`, contrast-blind). A run is unstable if a logged training loss is not finite, or if, after the first 10% of steps, the smoothed loss (the mean of five consecutive logged losses, one log every 20 steps) exceeds 1.5 times its lowest earlier value. The rule was checked on existing logs before the freeze. It flags none of the 180 OLMo-2-1B runs of B and B2, and 10 of the 12 OLMo-2-7B runs of B, the ten that B reported as unstable. A rule on single logged losses would have flagged 28 of B2's 108 stable runs, so it is not used. An arm with more than a quarter of its runs unstable stops the verdict (rule 4); no run is removed.

**Competence beside everything.** The report prints, per world and arm and beside OLMo's values on the same seeds: runs that learned the dynamics, predicted success after a sighting, KL on held-out episodes of the arm's own kind, the share of a constant guess's error removed, and registration of every settled type. These quantities are probabilities or log-odds of the two replies, so they are comparable across tokenizers; validation loss per token is not, and is not compared across backbones.

## 9. Learning-rate robustness subset

A failure to replicate at one rate could be a property of the rate. P and PR are therefore also trained, in both worlds, on seeds 3 to 5 at the second rate (12 runs, descriptive, no test). Two per-seed quantities are read there: F1 (P − PR on retries) and F3 (P − PR excess on uncertain outcomes). With three seeds an interval says little, so the wording rule is about every seed:

- if the main verdict is a "not replicated" one: for each of F1 and F3, "every seed at the second rate above half of OLMo's (no test): the shortfall at the selected rate does not hold at the second rate, a rate-by-backbone dependence" if all three seeds exceed half of OLMo's value; "every seed at the second rate below half of OLMo's (no test): the same at both rates" if all three lie below it; otherwise "mixed";
- otherwise: "all three seeds above the margin (no test)", "all three seeds below the margin (no test)", or "mixed", for each of F1 and F3.

The competence and stability of these runs are printed beside them. The subset runs right after seeds 3 to 5 of the main design (section 11), so it does not depend on a thin throughput margin.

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

**Order of the main runs** (`wf/research/fam/plan.py`), by priority: seeds 3 to 5 with their PRm runs (per seed: LR1 P, LR1 PR, LR9 P, LR9 PR, LR1 S, LR9 S, LR1 PRm, LR9 PRm; 24 runs); the robustness subset (12 runs); seeds 6 to 8 with their PRm runs (24 runs); then seeds 9 and 10 (12 runs). That is 72 runs, 60 if no second rate passes. With the subset placed fourth, a shortfall in throughput costs main seed 8 (leaving five seeds, at which OLMo's own runs read "spread against both comparators" in 80% of subsets of its seeds; section 13), not the subset's third seed.

**Time budget.** Before each run, the job checks that the time left exceeds 1.15 times the estimated run time plus a minute; otherwise it stops starting runs and records `MAIN_END` with reason "time budget" and the runs not started. The first estimate is the longest calibration run's measured wall time (the same size of run on the same backbone; 420 seconds if none is recorded); after the first full run of the main job, it is the longest full run of that job. A resumed run, which only scores, and a run retried in place are not timed. How many seeds finish therefore depends on throughput only, never on data. At the probe's projected 354 seconds a run, seeds 3 to 8 and the robustness subset finish (60 runs, about 5.9 hours), and seeds 9 and 10 only if runs are faster than projected; the design is powered at six seeds (section 13).

**The calibration job's order.** Smoke and smoke gate; the three calibration runs; the calibration gate; and only then, in the time left (each step bounded by `timeout` so that it can never push the job past its limit and so cancel the main job), the exploratory scoring of the untrained backbones.

**A stable path for the backbone.** Each job downloads the backbone to its own node-local directory and points the fixed path `/tmp/fam_model_Qwen3-1.7B-Base_ea980cb0` at it, so that every run's recorded `--base` is the same in every job and a resubmitted job can resume an interrupted run (review finding 3).

**Smoke gate and calibration gate** are machine-checked. A failed gate exits non-zero, so Slurm cancels the main job; the main job also reads both gate files at its start and does nothing unless both pass. A failed scientific gate is never retried or bypassed.

**No peeking.** No contrast of any kind is computed before the main job has ended. The analysis refuses (exit 3, nothing computed) unless the chain stopped at a gate, the main job recorded its end as "complete" or "time budget", every planned run is finished, or 16 December 12:00 has passed; if it refuses, it submits itself once with `--final` for 16 December 19:30. Once a contrast has been computed, no training job is submitted or resubmitted.

**Retries.** Inside the main job, a crashed run is retried once in place (it resumes) and then skipped; three failed runs stop the job (`MAIN_END` "failures"). The backbone download is retried once for an infrastructure failure (exit 75); a revision or SHA-256 mismatch is never retried. A whole job may be resubmitted once for an infrastructure failure (node failure, preemption, an incomplete calibration), never after a gate failure on its criteria, only before any contrast is computed, and only within the cap. **The worst case of the chain is 6.95 of the 7.0 GPU-hours, so a resubmission fits only after the failed job's unused reservation has been released in the ledger (its limit minus the hours it actually used), and only up to that amount.** In practice that allows a resubmission of a job that failed early, not of one that failed late. Every retry is logged in `logs/retries.log`. The analysis job refuses to overwrite a finished report; to re-analyse after a resubmission, `analysis/` is moved aside first.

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

**The whole verdict, resampled from OLMo's own runs** (`verdict_resampling` in `FAM_power.json`; review finding 1). Applied to OLMo-2-1B's B2 runs, FAM's verdict reads "replicated" on seeds 3 to 6, 3 to 7, 3 to 8 and 3 to 10. Among subsets of OLMo's own twelve seeds of a given size (drawn without replacement, so they overlap heavily: this shows that the rules are not too strict for OLMo's data, not how often a fresh draw of seeds would succeed), the joint reading "spread against both comparators" (verdict "replicated" or "replicated, not attributed") is reached in 80% of the 792 subsets of five seeds, 99.9% of the 924 subsets of six and all 495 subsets of eight (with spread condition 5; before it, 94% at five); a competence stop occurs in 0.6%, 0.1% and 0% of them. (Most resampled subsets read "not attributed" only because the reference has PRm runs for seeds 3 to 8 alone; FAM runs PRm on its seeds 3 to 8.) Under B2's original spread conditions the same exercise gave "replicated" in about 21% of six-seed subsets, which is why the conditions were revised.

**What this says plainly.**

- If the new backbone behaves like OLMo, FAM's verdict says so for most subsets of OLMo's seeds at five to eight seeds, and the key control agrees with probability above 0.99 (0.76 if both P − PR and P − PRm are half of OLMo's).
- If PR learns the dynamics as rarely as OLMo's did (7 of 12 runs on seeds 3 to 8), it only just meets the per-arm competence condition; a backbone whose PR fails more often than that stops the verdict for competence, which is reported as such.
- If the true retry effect is zero, F1's 95% upper bound falls below 1.16 nats with probability 0.74 at six seeds and 0.89 at eight (0.55 and 0.73 at the pessimistic SD); which "not replicated" label follows depends on F3. If the true effect is half of OLMo's, that bound is reached wrongly only about 2% of the time. If every effect is a quarter of OLMo's, F3's lower bound will almost never reach 0.810 (F3 would be about 0.40 with a seed SD near 0.2), so the label is rule 12's, not "acquired but not spread".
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

FAM cannot separate the developer's corpus from depth, size or vocabulary (section 3). It cannot show anything about scale (B7Bt), about natural environments, or about the mechanism inside the model. It does not show that every pretrained family behaves alike: two families at 1 to 2B parameters, one recipe and two rates make a boundary condition. Nor can it say whether OLMo's dissociation share equals Qwen's; FAM computes the share only for Qwen, and DK computes OLMo's.

## 18. Review and response

One independent review of method and code, on commit f391ae6 before any FAM run: `review_FAM_method_code_2026-12-12.md` (verdict "fatal flaw: do not freeze"). Every point and its response:

| Finding | Response |
|---|---|
| 1 (fatal). The verdict cannot reach "replicated" for an OLMo-identical backbone at FAM's seeds | **Adopted (option a), confirmed first.** Applied to OLMo's B2 runs on seeds 3 to 8, B2's spread conditions withhold "spread" from F1 (two of six seeds competent in all four runs; PR's registration interval reaches below $\ln 2$). FAM's conditions now make those two assessable at six seeds (section 6). Positive-control test: OLMo's runs read "replicated" on seeds 3–6, 3–7, 3–8, 3–10 and all twelve. Section 13 now resamples the whole verdict from OLMo's runs. B2's original conditions are still printed. |
| 2. "Not replicated" labels depend on the nats scale | **Adopted.** "Acquired but not spread" now needs F3's 95% lower bound at least half of OLMo's F3; otherwise rule 12. Scale-free retry-to-twin ratio printed for both backbones. Planted test of a quarter-size replication. |
| 3. Resume after a resubmission is broken by the job-specific snapshot path | **Adopted.** Stable symlink `/tmp/fam_model_Qwen3-1.7B-Base_ea980cb0` passed as `--base` (section 11). |
| 4. Infrastructure failures in calibration labelled as competence | **Adopted.** Calibration status "incomplete" (exit 75, no rate chosen); missing or incomplete gate results are infrastructure, and the analysis waits for a possible resubmission; competence wording only for "competence failed". Tests. |
| 5. Exploratory scoring and an unguarded lookup before the calibration gate | **Adopted.** Gate right after the calibration runs; the untrained backbones scored afterwards, each step guarded and bounded by `timeout` to the time left. |
| 6. The robustness subset rests on a ~4% throughput margin | **Adopted.** First estimate from the calibration runs' measured wall time; start margin 1.15 × estimate + 60 s; the subset now runs after seeds 3 to 5, so a shortfall costs main seed 8, not the subset. |
| 7. The subset does not check acquisition (F3) | **Adopted.** Same per-seed rule for F3, printed beside F1. |
| 8. The verdict ignores S's competence and stability | **Adopted.** S added to rules 3 and 4. Test. |
| 9. Generator-dependent F1 not handled | **Adopted.** Rule 6. Test. |
| 10. "Not replicated" ignores a positive F2 | **Adopted.** Named in the reason. |
| 11. Threshold convention (12-seed against same-seed OLMo) | **Answered.** The twelve-seed values are kept and written into the design as numbers (1.156, 0.810): a threshold should estimate "half of OLMo's effect" as precisely as possible and must not depend on which seeds finish; seed pairing is the secondary family's job. Justification in section 6. |
| 12. X3 can reach "no difference" | **Adopted.** Text corrected (section 7). |
| 13. Robustness wording claims more than three points support | **Adopted.** Descriptive wording with "(no test)"; "rate-by-backbone dependence" instead of "not a property of the backbone". |
| 14. Registration comparison not pre-specified | **Adopted.** P's, PR's and S's registration, this backbone minus OLMo, seed-paired, descriptive (section 7). |
| 15. No room in the cap for a resubmission; `SHA256SUMS` blocks re-analysis | **Answered.** The worst case is 6.95 of 7.0; a resubmission fits only after the failed job's unused reservation is released, up to that amount (section 11, stated plainly). Re-analysis: move `analysis/` aside (section 11 and `FAM_runs.md`). |
| 16. Provenance of the runs' learning rates; analysis job without tag and clean-tree checks | **Adopted.** Runs at an unexpected rate stop the verdict (rule 1). Analysis job checks the freeze tag and a clean tree. Test. |
| 17. An in-place retry inflates the time estimate | **Adopted.** Retried and resumed runs are not timed. |
| 18. The calibration does not test PR | **Not adopted.** It would cost about 0.3 GPU-h of a cap with no slack, and departs from B's pattern; PR's competence is checked by rule 3, and the resampling puts a competence stop for an OLMo-like PR at about 0.1% at six seeds. Stated in section 8. |
| 19. Backbone confounds; nominal learning-rate matching | **Adopted.** Sections 3, 8 and 17. |
| 20. Report gaps | **Adopted in part.** Per-item quantiles printed; per-seed shares of dissociation already carry seed intervals; competence-stop probability added to section 13. Cells are still pooled over runs (they are a description of the joint distribution). |

**Confirming review** (`review_FAM_confirming_2026-12-12.md`, same reviewer, commit 5e4ec10; verdict "freeze after the listed fixes"):

| Finding | Response |
|---|---|
| 1 (major). A planted model with no dissociated item reads "replicated": mean registration and mean goal effect can come from different items (inherited from B2) | **Adopted.** Spread condition 5, "holds on registered items" (section 6). The reviewer's planting is now a test and is refused. OLMo's positive control rechecked with item-level values computed from B2's score files (`FAM_b2_items.json`, CPU job recorded in `FAM_runs.md`). |
| 2. A provenance failure at download was labelled infrastructure | **Adopted.** The job writes `STOP_PROVENANCE`; the analysis reads it as a scientific stop. Test. |
| 3. The resampling overstates its precision | **Adopted.** Reworded as "among subsets of OLMo's own twelve seeds", with what it does and does not show (section 13). |
| 4. A dirty tree or missing tag stops the analysis for good | **Adopted.** The refusal is written loudly to `logs/ANALYSIS_REFUSED.txt` with the job id; the job then needs a manual resubmission (`FAM_runs.md`). |
| 5. Recovery after an incomplete calibration is manual | **Adopted.** Exact commands in `FAM_runs.md`. |
