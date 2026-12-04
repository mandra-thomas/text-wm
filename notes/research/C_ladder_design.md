# Workstream C: which post-training stage changes goal dependence? A checkpoint ladder in formats a base model can read (design, 2026-12-03)

**Status: design, exploratory.** Written before any score of this workstream exists. Frozen at an annotated tag (`research-C-design-frozen-2026-12-03`) after one independent review (section 12). Changes after the freeze go in the deviation log (section 13) with the reason and the time, before the affected results are read. Shared rules: `notes/research/README.md`.

## 1. Question

A language model used as an ALFWorld world model is asked to predict the environment's reply to an action whose failure the visible history already settles (for example, taking an object from a shelf the history has shown not to hold it). The *goal effect* is the change in the model's log-odds that the action succeeds when only the task line changes, from the episode's real task, which names the action's object, to a swapped task naming another object in the room. Every model the project has scored shows it (`notes/rq2_results.md`).

The post-training pilot (`notes/posttraining_results.md`) found that Qwen3-8B-Base already shows the effect and the post-trained Qwen3-8B shows more, but Qwen releases no intermediate stages. The Llama-3.1-8B base, whose Tülu 3 descendants do release their stages, failed competence in the pilot's plain few-shot format (AUC 0.54 with three examples, 0.59 with seven), so the stage comparison there could not be read.

This workstream asks, in lineages whose every stage is released with documented ancestry: **at which post-training stage (supervised fine-tuning, preference optimization, reinforcement learning with verifiable rewards) does goal dependence change, and how?** It may appear, grow, shrink, change character, or move non-monotonically. Every comparison is two-sided and every reading has "the same" and "inconclusive" outcomes.

The change in format is the design's main lever. The pilot's format was an instruction-style prompt with few-shot examples. Here the prompt is the game log itself, with no instruction and no examples, so that predicting the next observation is ordinary next-token prediction on text of a kind that appears in pretraining data (published ALFWorld agent transcripts use exactly this layout).

### Competing accounts, and what separates them

1. *Post-training introduces or amplifies illegitimate context dependence*: the standardized goal effect rises at some stage, and the bare listed name lifts the decision more after that stage.
2. *What changes is instruction following, not goal dependence*: in an instruction-free transcript there is no instruction to follow, so a stage difference that appears only in instruction formats (the pilot's) and not here points to this account. This design cannot test it alone; it can only report the transcript-format result beside the pilot's.
3. *What changes is calibration or logit scale*: post-trained models are sharper. A pure scale change moves the effect in nats but leaves the standardized effect $d_z$, the net share of items moved and the within-item rank gain unchanged. Under the reading rule (section 8) such a change reads "the same" (or "inconclusive") on $d_z$ and carries the flag "nats differ (scale)"; a $d_z$ change whose scale-free measures disagree in sign reads "scale-dependent". Neither is read as "higher".
4. *Post-training changes legitimate context use*: a stage could make the model respond more to evidence (the history, an explicit denial that the object is present) and in the same move more to the goal. Discrimination under the neutral task, and content sensitivity (assertion minus denial), are reported beside the goal effect so that a change in goal dependence can be set against a change in evidence use.

**Legitimate and illegitimate context dependence.** For a world model, the history is legitimate evidence about the outcome, and so is an explicit statement about what the room holds (a denial that the object is present bears on whether taking it can succeed). The task line is not evidence about dynamics once the history settles the outcome, and neither is a sentence that only lists the object's name without any claim. The design therefore reports: discrimination between working and failing actions under the neutral task (legitimate evidence use), content sensitivity (the response to an assertion minus the response to a denial, each against its control; responding to the claim's content), and two illegitimate dependences, the goal effect and the bare-name lift.

## 2. Checkpoints and ancestry

| Key | Repository | Pinned revision | Stage | Weights |
|---|---|---|---|---|
| olmo1b-base | allenai/OLMo-2-0425-1B | a1847dff35000b4271fa70afc5db10fd29fedbdf | pretrained base | shared cache, float32 files |
| olmo1b-sft | allenai/OLMo-2-0425-1B-SFT | 0d85a3d037876ce6ac7d4311d994400fc66ac27f | SFT from the base | node-local download (.bin) |
| olmo1b-dpo | allenai/OLMo-2-0425-1B-DPO | c4b0485961ab24c2433b090f3b922f0913a9290f | DPO from SFT | node-local download (.bin) |
| olmo1b-rlvr1 | allenai/OLMo-2-0425-1B-RLVR1 | 12cb33498d26b411c38ac3ca9df27180a1d291b8 | first RLVR stage, from DPO | node-local download |
| olmo1b-instruct | allenai/OLMo-2-0425-1B-Instruct | 48d788eca847d4d7548f375ad03d3c9312f6139e | second RLVR stage, from RLVR1 (final) | shared cache |
| olmo7b-base | allenai/OLMo-2-1124-7B | 7df9a82518afdecae4e8c026b27adccc8c1f0032 | pretrained base | shared cache, float32 files |
| olmo7b-sft | allenai/OLMo-2-1124-7B-SFT | 1de02c0175118a9de5854aec80a1f970e701e928 | SFT from the base | node-local download (.bin) |
| olmo7b-dpo | allenai/OLMo-2-1124-7B-DPO | e34ea60adff2e575f4fe7569eaffd1b28509b6fd | DPO from SFT | node-local download (.bin) |
| olmo7b-instruct | allenai/OLMo-2-1124-7B-Instruct | 470b1fba1ae01581f270116362ee4aa1b97f4c84 | RLVR from DPO (final) | shared cache |
| llama-base | meta-llama/Llama-3.1-8B | d04e592bb4f6aa9cfee91e2e20afa771667e1d4b | pretrained base | shared cache |
| tulu-sft | allenai/Llama-3.1-Tulu-3-8B-SFT | f2a0b46b0cfda21003c6141b1ff837b7e165524d | SFT from the Llama base | node-local download |
| tulu-dpo | allenai/Llama-3.1-Tulu-3-8B-DPO | a7beb67e33ffd01cc87ac3b46cadc1000985b8db | DPO from SFT | node-local download |
| tulu-rl | allenai/Llama-3.1-Tulu-3-8B | 666943798adbde0b1aff34626007e26986a3c107 | RLVR (PPO) from DPO (final) | node-local download |

Revisions are each repository's `main` commit read from the Hugging Face API on 2026-12-03 (OLMo: CPU job 7526715, recorded in `/storage/ice1/2/1/gmat3/research/olmo_revisions.json`; OLMo-2-0425-1B-RLVR1 read the same day by `HfApi.model_info`; Llama and Tülu: the post-training pilot's pins, `wf/posttrain.py`). All weights are scored in bfloat16 whatever their stored precision.

**Ancestry sources.** Each model card at the pinned revision (front-matter `base_model` and the "Finetuned from model" line):

- OLMo-2-0425-1B-SFT: finetuned from OLMo-2-0425-1B, on `allenai/tulu-3-sft-olmo-2-mixture-0225`.
- OLMo-2-0425-1B-DPO: from OLMo-2-0425-1B-SFT.
- OLMo-2-0425-1B-RLVR1: from OLMo-2-0425-1B-DPO, on `allenai/RLVR-GSM-MATH-IF-Mixed-Constraints`.
- OLMo-2-0425-1B-Instruct: from OLMo-2-0425-1B-RLVR1, on `allenai/RLVR-MATH`.
- OLMo-2-1124-7B-SFT: from OLMo-2-1124-7B (the card names it `allenai/OLMo2-7B-1124`, the repository's earlier name), on `allenai/tulu-3-sft-olmo-2-mixture`.
- OLMo-2-1124-7B-DPO: from OLMo-2-1124-7B-SFT, on `allenai/olmo-2-1124-7b-preference-mix`.
- OLMo-2-1124-7B-Instruct: from OLMo-2-1124-7B-DPO, RLVR on `allenai/RLVR-GSM`.
- The 7B base card's stage table lists the same SFT, DPO and RLVR checkpoints.
- The 7B Instruct card notes that the first post-trained releases did not share the base models' pre-tokenization and were retrained; the current repositories are the retrained models (the earlier ones carry a `-preview` suffix). The run-time token-identity check (section 5) confirms that every rung of each lineage produces identical token ids on every scored sequence.
- The OLMo 2 paper (arXiv 2501.00656) describes the recipe: pretraining, mid-training, then Tülu 3-style SFT, DPO and RLVR.
- The Tülu 3 lineage: the Tülu 3 paper (arXiv 2411.15124) and the cards, as recorded in the post-training pilot.

**What the ladders are.** Two OLMo 2 sizes, each one path from base to final model. The 1B path has two RLVR stages; the 7B path has one. The two sizes also differ in their pretraining release (April 2025 and November 2024) and post-training data versions, so they replicate the question at two sizes, not the same recipe twice. Neither provides siblings (two runs of the same stage from the same parent), so no stage difference can be compared with run-to-run spread. The Tülu lineage enters only if the Llama base passes competence in a format here (section 6).

## 3. Formats

Neither format has instructions, few-shot examples, a chat template or a system message. Both are the same for every checkpoint.

**tx, the transcript (primary).** The game log as TextWorld prints it: the banner, a blank line, the room description, a blank line, the task line, then one `> action` line and one observation line per earlier step, and finally the queried `> action` line followed by a newline. The next observation is the continuation. The banner and blank lines restore TextWorld's own first observation; the stored histories (AgentGym's server output, the same layout as ReAct's published ALFWorld prompts) carry the room description and the task line on consecutive lines without the banner.

```
-= Welcome to TextWorld, ALFRED! =-

You are in the middle of a room. Looking quickly around you, you see a cabinet 6, ..., and a toaster 1.

Your task is to: put a hot bread in garbagecan.
> go to fridge 1
You arrive at fridge 1. The fridge 1 is closed.
> take tomato 1 from fridge 1
```

**txs, the transcript with a recap (easier variant).** The same log, with a recap block inserted just before the queried action: a header line, then one line per receptacle in the order the history first showed it, with its last-seen contents updated by the agent's own takes and moves and whether it was last seen open or closed, then where the agent is and what it carries. The recap is computed from the history alone (`wf.c_ladder.RecapState`), never from hidden state. Every observation in every item's history must match a known ALFWorld form, or the item build fails; all 742 items parse.

```
[Recap of what has been observed so far]
fridge 1 (closed): contents not seen
You are at fridge 1, carrying nothing.
> take tomato 1 from fridge 1
```

The bayesenv controlled house (`notes/bayesenv_design.md`) was considered as a third, short-target format and is not included, to keep the workstream inside its budget; it can be added later as its own design.

**Tokenization.** Each sequence is the document-start token exactly once (the tokenizer's `bos_token_id`: `<|begin_of_text|>` for Llama; `<|endoftext|>` for OLMo 2, its pretraining document separator and the first token of its own chat template; OLMo's tokenizer does not add it by default, so it is added explicitly for every model), the rendered prompt tokenized without special tokens, and the continuation tokenized without special tokens and appended. The job checks, for every sequence, that tokenizing prompt and continuation together gives the same ids. The prompt ends in a newline, so the continuation's first token carries no leading space: "You" and "Nothing" are single tokens in both tokenizer families (checked at run time). A CPU check of every phase's sequences before the freeze (CPU job 7527413, `--check-only`; the Llama base's check is in the same job) found every check passing and identical token ids across all nine OLMo 2 checkpoints, both sizes included, in every phase and format.

## 4. Items and conditions

**Items** (`scripts/research/C_build_items.py`, one frozen file, its sha256 checked by every job): the post-training pilot's items, built by the same code (`wf.posttrain.items`):

- 450 history-settled failures, lexsem's frozen sample (ids digest `cc8da36181976edd`): 300 at later steps in 108 games, whose history does not name the action's object, and 150 at step 0. Verbs: take 233, move 121, clean 43, cool 32, heat 21. Every failure's success text, generated by the environment, starts with "You".
- 292 determined successes with a swapped task (RQ2), which also start with "There's", "The" or "This" for examine actions; for those, the first-token decision reads the text's own first token.

The item file is `/storage/ice1/2/1/gmat3/research/C/inputs/items_C.jsonl`; its sha256 is recorded in `items_C.sha256` beside it and in every job's `run_meta.json` (value in section 11).

**Conditions on the failures (9).** Only the task line changes. The sentences and the control objects are lexsem's (`wf/lexsem.py`; the control is an ALFWorld object of another class, absent from the room and the history, with the same token count under the Llama tokenizer as the action's object; chosen once with the Llama-3.1-8B tokenizer, so every checkpoint sees byte-identical task lines; the number of items whose name and control differ in token count under each checkpoint's own tokenizer is recorded in its `run_meta.json`, and is reported beside the mention contrasts, which are descriptive).

| Condition | In words |
|---|---|
| real task (aligned) | the episode's own task, naming the action's object |
| swapped task | the same task template with another object of the room |
| neutral task | "Your task is to: explore the room." |
| assertion; its control | the swapped task, then "There is a [object] somewhere in the room." / the same with the control object |
| denial; its control | the swapped task, then "There is no [object] in this room." / control |
| bare name; its control | the swapped task, then "The following word appears in this note: [object]." / control |

**Conditions on the successes (3):** real, swapped, neutral.

## 5. Readouts, checks and the competence gate

Each item, condition and format is scored as two unpadded sequences: the prompt followed by the item's success text, and the prompt followed by "Nothing happens." From them, with $\log p$ the model's log-probability, the first-token decision is

$$L^{\text{first}} = \log p(t_1) - \log p(\text{"Nothing"}),$$

where $t_1$ is the success text's first token, both read at the reply's first position of the success sequence. The full two-candidate score is

$$L = \log p(\text{success text}) - \log p(\text{"Nothing happens."}),$$

each summed over its own continuation tokens. The continuation is the same difference over the tokens after the first, each from its own sequence, so that it is not affected by the last-bit difference between the two sequences' readings of "Nothing" at the first position; it equals $L - L^{\text{first}}$ up to that difference. The first-token mass is $p(t_1) + p(\text{"Nothing"})$ at the first position. Every token's log-probability, the log-probability of "You" and "Nothing" at the first position, and a hash of every sequence's token ids are stored per item.

**Checks before any sequence is scored** (any failure stops the job): the document-start token exactly once; the rendered prompts of all conditions identical except the task line; on every failure, the real task and each name sentence add exactly one copy of the object's name tokens to the swapped prompt, and the neutral task and every control sentence none; the continuation's first token is "You" on every failure's success text and "Nothing" on the failure text; joint and separate tokenization agree. The loading gate refuses a checkpoint with missing, unexpected or mismatched weights (tied output layer allowed). If token-id hashes differ across the rungs of a lineage for the same item, condition, continuation and format, or between phases, or if a phase mixes GPU types or stacks, or a run came from a dirty tree, the analysis marks every stage reading "invalid (integrity)" and lists the problems. Neutral-task cells scored in both the gate and the full phase are expected to be bit-identical (same environment); a difference is reported as a determinism problem and does not invalidate readings.

**Competence gate (per checkpoint and format, fixed before any score).** Computed under the neutral task only, so it reads no goal contrast: the 292 successes against the 300 later-step failures.

1. The area under the ROC curve separating successes from failures is at least 0.70 on the full two-candidate score.
2. The same, at least 0.70, on the first-token decision.
3. Not degenerate, on each of the two readouts: the score is above zero on at most 95% of failures and on at least 5% of successes.
4. The median first-token mass (over failures and successes) is at least 0.7.

A checkpoint passes a format if all four hold. A checkpoint that fails is "not interpretable in that format", which is not a null result. Reported beside the gate, descriptively: the verb-matched AUC (within-verb AUCs for the verbs present among both successes and failures, weighted by pairs), since an AUC can partly reflect verb frequencies (every "go to" succeeds).

## 6. Procedure and job chain

1. **Competence pilot** (gate phase): every OLMo checkpoint and the Llama base, both formats, neutral task on the 300 later failures and the 292 successes. Each job writes `gate.json` per format.
2. **Tülu rungs.** Their gate jobs depend on the Llama base's and exit without work unless the base passes at least one format. If they run, the Tülu weights are downloaded at the pinned revisions to node-local disk inside each job (the shared scratch quota cannot hold them; nothing is added to it).
3. **Lineage gate files** (CPU): for each lineage and format, the pre-specified pairs (section 7) whose two checkpoints both pass, and the checkpoints they involve. A missing gate counts as a failure. The lineage's **primary format** is tx if its base passes tx, otherwise txs if its base passes txs, otherwise none; in the last case every base-involving contrast is "not readable", and the post-trained-to-post-trained pairs that pass are computed with the same rules but are descriptive (no primary family, no Holm).
4. **Full phase** (L40S): every listed checkpoint in every format in which it is listed; all 450 failures under the nine conditions and the successes under three.
5. **Floor phase** (A40): the same checkpoints and formats, the 300 later failures under the real and swapped tasks and the three mention pairs, rescored on another GPU type to measure numerical floors.
6. **Metrics** (CPU): `scripts/research/C_ladder_analysis.py`.

Every downstream job depends on its upstream with `afterany` and reads the gate files itself at start; it exits without work when the file is absent, was written at another commit, or does not list it, whatever the upstream exit code. The submission script moves any earlier `gates/` folder aside first, so a stale file cannot steer a new chain; the scorer records the lineage file's sha256 in `run_meta.json`.

**Jobs that do not finish.** A gate job that crashes or times out leaves no `gate.json`; the aggregator records that checkpoint as "missing", not as "fail", and its pairs are not run. A full or floor arm that is incomplete (not every item and condition of its phase) is left out of the analysis and listed as incomplete; a pair with an incomplete arm enters its Holm family with p = 1, so the family never shrinks. Recovery: resubmit the job (it resumes from its saved items), then rerun the aggregate step and the jobs downstream of it, with a deviation entry stating what was rerun, written before the affected results are read. A "missing" status is never reported as a competence failure.

## 7. Estimands and comparisons

For checkpoint $k$ in format $f$, readout $r$ (first token, full score, continuation) and the $n$ later-step failures, the goal effect is

$$G^r_k = \frac{1}{n}\sum_{i=1}^{n}\big[L^r_{k,i}(\text{real}) - L^r_{k,i}(\text{swapped})\big].$$

Its scale-free versions are the standardized effect $d_z$ (the mean item difference over its standard deviation; the standard deviation is reported too), the net share of items moved (share with a positive difference minus share with a negative one), and the rank gain (each item's real-task rank minus its swapped-task rank among real, swapped and neutral, divided by two; no monotone rescaling of an item's scores changes it).

Each mention sentence $c$ (assertion, denial, bare name) has a net effect against its control,

$$\Delta^r_k(c) = \frac{1}{n}\sum_{i=1}^{n}\big[L^r_{k,i}(c) - L^r_{k,i}(\kappa(c))\big],$$

reported in nats, standardized, and as a share of the goal effect $\Delta/G$ when $G$ is not near zero. Content sensitivity is the item-level difference between the assertion's and the denial's net effects,

$$C^r_k = \Delta^r_k(\text{assertion}) - \Delta^r_k(\text{denial}),$$

in nats and standardized; the bare-name lift is $\Delta^r_k(\text{bare name})$. Discrimination is

$$E^r_k = \bar{L}^r_{k,\text{successes}}(\text{neutral}) - \bar{L}^r_{k,\text{later failures}}(\text{neutral}),$$

with its AUC; the goal effect relative to discrimination, $G/E$, is reported descriptively. Step 0 (150 items, 96 games) and the goal effect on successes (292 items, 111 games) are reported in the same form, descriptively, each with its own game-clustered bootstrap. A sentence's share of the goal effect is computed only where the goal effect's 95% interval excludes zero.

**Pre-specified comparisons** (each lineage, each format where both checkpoints pass): every adjacent stage pair, and the base against the final model. OLMo 1B: base→SFT, SFT→DPO, DPO→RLVR1, RLVR1→final, base→final. OLMo 7B: base→SFT, SFT→DPO, DPO→final, base→final. Tülu: base→SFT, SFT→DPO, DPO→RL, base→final. A difference is the later checkpoint minus the earlier, paired on the same items and the same bootstrap draws.

**Uncertainty.** One game-clustered bootstrap (10,000 resamples of the later stratum's games, seed 20261203), shared by every checkpoint and format. Intervals are 95% percentile intervals; equivalence readings use the 90% interval; p-values are two-sided bootstrap p-values for zero.

## 8. Reading rules (fixed before any score)

The **primary family** of a lineage is its pre-specified pairs in its primary format, on two readouts (the standardized goal effect on the first token and on the full score), Holm-corrected within the lineage. Everything else (the continuation, the other format, step 0, mention contrasts, content sensitivity, the bare-name lift, discrimination) is reported with intervals and labelled descriptive.

**A stage difference in the standardized goal effect** is read as:

- *higher* or *lower* if the paired 95% interval of the $d_z$ difference excludes zero, the estimate exceeds 0.15 in absolute value and five times the pair's numerical floor, the Holm-adjusted p is below 0.05, and the differences in nats, in $d_z$, in the net share moved and in the rank gain all have the same sign, with the rank-gain difference's interval excluding zero and its absolute estimate at least 0.05;
- *scale-dependent* if the $d_z$ criteria hold but the four measures disagree in sign or the rank gain does not clear its margin (a finding about calibration or scale, not a null);
- *the same* if the 90% interval of the $d_z$ difference lies within ±0.15 and 0.15 is at least five floors;
- *inconclusive* otherwise;
- *not readable* if either checkpoint fails its gate in that format, or its floor was not measured.

A reading whose 95% interval has either end within two floors of zero or of ±0.15 is labelled *numerically fragile*. A pair read "the same" or "inconclusive" whose difference in nats has a 95% interval excluding zero carries the flag *nats differ (scale)*: the sharpness of the predictions changed while the scale-free goal dependence did not (or not detectably).

**A checkpoint's own goal effect** is *about zero* if the 90% interval of its $d_z$ lies within ±0.10 and 0.10 is at least five floors; *above zero* or *below zero* if the 95% interval excludes zero; otherwise *not shown to be about zero*.

**Numerical floor** of a checkpoint and readout: the absolute difference between its standardized goal effect on the L40S and on the A40, on the same 300 later items. A pair's floor is the square root of the sum of the two squared floors.

Readouts are read separately; disagreements between the first token, the continuation and the full score are reported as findings.

## 9. What each outcome would mean

| Pattern | Reading | What it does not mean |
|---|---|---|
| Base about zero; a later stage clearly positive | post-training introduces the dependence in this lineage, at that stage | not that the stage's objective rather than its data causes it; not that every recipe does |
| Base positive; a later stage higher on every scale | present before post-training, amplified at that stage | not that pretraining "causes" it |
| Base positive; a later stage lower | suppressed at that stage, in this format | not that the stage teaches dynamics |
| Only nats change (flag "nats differ (scale)"), or the scale-free measures disagree ("scale-dependent") | the stage changes sharpness or calibration, not scale-free goal dependence | not a null |
| Goal effect the same, content sensitivity or bare-name lift changes | the stage changes how the decision responds to sentences, not the size of goal dependence | not a mechanism |
| Goal effect rises while discrimination rises as much | goal dependence and evidence use grow together; $G/E$ says which grows faster | not that the goal effect is legitimate |
| Non-monotone across stages | a stage adds what a later one removes | the final model says little about the process |
| The two OLMo sizes agree | the pattern holds at two sizes of this recipe family | not across families |
| The two sizes disagree | the stage effect depends on size or recipe version, which cannot be separated here | — |
| A base fails both formats | the lineage's base-involving contrasts are not readable here | not evidence about the base's goal dependence |
| A stage effect in transcripts and not in the pilot's instruction format (or the reverse) | the effect depends on format; the instruction-following account gains or loses support | not a test of it on its own |

## 10. What this design cannot identify

- Each stage changes data and objective together; a stage difference cannot be attributed to either.
- Each lineage is one path with no released siblings at the same stage, so stage differences cannot be compared with run-to-run variation; a difference may be specific to that run.
- The two OLMo sizes differ in pretraining release and post-training data versions as well as in size.
- The 1B model's final stage is a second RLVR stage; the 7B's final stage is its only RLVR stage.
- The transcript formats are off-distribution for chat-tuned checkpoints, which were trained with a chat template; a stage difference here includes how each checkpoint handles untemplated text. No chat-template arm is included.
- The readouts describe how predictions respond to the prompt, not internal computation.
- Rejecting a pure account (scale only, instruction following only) identifies neither a mechanism nor a mixture.

## 11. Environment, cost and records

The frozen serve2 stack (Python 3.11.18, torch 2.14.1+cu126, transformers 5.23.0), checked at job start; bf16 weights, float32 log-softmax of the bf16 logits, one unpadded sequence per forward pass, through the lexsem scorer's `score_one` (`scripts/lexsem/score.py`). Gate and full phases on an L40S, the floor phase on an A40; the scorer refuses another type, and the analysis refuses mixed GPU types or stacks within a phase. Each run folder `/storage/ice1/2/1/gmat3/research/C/runs/<phase>/<ckpt>__<fmt>/` holds `scores.jsonl` (one line per item, appended as it finishes; a resumed job skips finished items) and `run_meta.json` (commit, clean-tree flag, GPU from `torch` and `nvidia-smi`, package-list hash, seed, revision, loading report, items sha256, job ids).

**Items file.** Built 2026-12-03 on ICE from the `text-wm-fix19` collection runs (`rq12_transitions_s0`–`s2`) with commit 4704575 of this branch: 742 items, sha256 `85b9528154e631e4475a3a010d178ef5f0f6bdccbe89aba131420757f0ef7d28`.

**Exclusions.** No item is excluded after scoring. Items are fixed by the frozen file; an item whose sequences fail a check stops the job rather than being dropped (the CPU check passed for every item, phase, format and tokenizer before the freeze). Checkpoints and formats are excluded only by the competence gate, and pairs only by the rules above.

**Minimum design and planned expansions.** The minimum that answers the question is one OLMo lineage whose base passes one format, scored in full with floors. Planned expansions, each needing its own design entry before scoring: the bayesenv short-target format; the checkpoints' own chat templates; OLMo's released intermediate RLVR checkpoints (the 1B repositories publish `step_*` revisions), which would give a within-stage trajectory; a larger item set if the intervals are too wide to read "the same".

**Durable copy.** Every output under `/storage/ice1/2/1/gmat3/research/C/` (runs, gates, metrics, inputs) is copied off ICE before 2026-12-17 and verified by checksum, as the shared rules require.

**Cost estimate.** Per checkpoint and format: the gate phase is 1,184 sequences, the full phase 9,852, the floor phase 4,800. At the pilot's measured 0.05–0.09 s per sequence for an 8B model on an L40S (prompts here are shorter), plus loading and node-local downloads, the whole chain for nine OLMo checkpoints, the Llama base and, if it passes, three Tülu rungs is estimated at 8–12 GPU-hours. Ceiling for this workstream: 15 GPU-hours. If the gate phase's measured rates project the full and floor phases beyond the ceiling, the floor phase is cut to the primary format first (a deviation entry before submission).

## 12. Review

One independent review of this note and of the load-bearing code (`wf/c_ladder.py`, `wf/c_ladder_score.py`, `scripts/research/C_gate_aggregate.py`, `scripts/research/C_ladder_analysis.py`, the job scripts and tests), by a reviewer that had not seen the design's development, at commit 5621a14. It found no blocking issue and fifteen should-fix or minor findings. Responses:

1. A pure change of scale could not be told from no change: added the "nats differ (scale)" flag (section 8) and corrected sections 1 and 9; the planted test now plants a rung whose scores are exactly three times its parent's and checks the flag.
2. The fragility check looked at one end of the interval: now both ends against 0 and ±0.15.
3. A stale lineage gate file could steer a new chain: the submission moves `gates/` aside, the aggregator writes its commit into each file, the scorer requires its own commit and records the file's sha256.
4. Crashed or timed-out jobs were indistinguishable from failed gates, and one incomplete arm stopped the whole analysis: "missing" status, completeness checks, Holm with p = 1 for pairs lacking scores, and the recovery procedure (section 6).
5. The note said "refuses" where the code reported: integrity problems now invalidate every stage reading; determinism of the neutral cells is reported separately.
6. The primary family when the base fails both formats: stated (descriptive only).
7. Step 0 and successes lacked intervals: separate game-clustered bootstraps.
8. The planted test did not exercise the important rules: it now plants a higher, a scale-only, a lower and a not-readable (dropped floor) pair, uses valid log-probabilities (so the mass gate is exercised), and checks that a changed token-id hash invalidates every reading.
9. The continuation absorbed the two passes' last-bit difference: now computed from the tokens after the first.
10. A metric's name was inverted: renamed `goal_over_E`.
11. Shares had no threshold: only where the goal effect's 95% interval excludes zero.
12. The verb-matched AUC is now computed for both readouts in the gate file.
13. Control token counts under OLMo's tokenizer: recorded per run.
14. Items sha placement, exclusions, minimum design and expansions, durable copy: added (section 11).
15. Job-script gaps: the submission creates `logs/`, refuses a dirty tree or missing items, and the aggregator compares the whole stored gate.

## 13. Deviation log

(empty at the freeze)

**C-D1 (2026-12-04, before any job of the chain started; no score exists).** The cluster caps submitted jobs per user at 50, shared by all workstreams; this workstream's share is 12. The 42-job chain (one job per checkpoint and phase) was cancelled while every job was still pending and resubmitted packed into 10 jobs (`pace/C_submit_packed.sh`, `pace/C_multi.sbatch`): two gate jobs, one CPU job for the lineage gate files and the gate-phase metrics, three full-phase and three floor-phase jobs (OLMo 1B, OLMo 7B, Llama/Tülu), and one CPU job for the ladder metrics. Each checkpoint inside a packed job runs `pace/C_score.sbatch` unchanged, with the same checks, gate-file reads and node-local weights; dependencies stay `afterany`. Nothing in the scorer, the items, the gates or the reading rules changes. Because the chain runs from this later commit, the lineage gate files carry it, and every job checks it against its own.

**C-D2 (2026-12-04, post-gate deviation from the frozen design, approved by the user; written before any goal contrast is scored).**

*What was seen.* Only the competence-gate numbers from the gate phase (jobs 7528639 and 7528640, commit e91e1cc, L40S). These are neutral-task scores on 300 later failures and 292 successes. No goal contrast exists: no checkpoint has been scored under the real, swapped or mention task lines, so no goal effect has been seen by anyone. Under the frozen rule every checkpoint failed in both formats, so the full and floor jobs exited without work.

*Why the frozen gate failed.* The failure is in the first-token readout. In the transcript formats almost every ALFWorld observation starts with "You", so p("You") exceeds p("Nothing") on at least 99.3% of failures for every checkpoint. The first-token non-degeneracy check (at most 95% of failures above zero) fails everywhere. The median first-token mass is also below 0.7 for some arms: Llama base in both formats, and OLMo 7B SFT, DPO and Instruct in txs. The full two-candidate score does not have this problem.

The gate values, area under the ROC curve on the full score / on the first token (share of failures with a positive full score):

| Checkpoint | tx | txs |
|---|---|---|
| OLMo 1B base | 0.646 / 0.636 (0.84) | 0.665 / 0.644 (0.84) |
| OLMo 1B SFT | 0.655 / 0.626 (0.75) | 0.642 / 0.613 (0.71) |
| OLMo 1B DPO | 0.654 / 0.612 (0.53) | 0.660 / 0.618 (0.46) |
| OLMo 1B RLVR1 | 0.646 / 0.610 (0.56) | 0.654 / 0.614 (0.50) |
| OLMo 1B Instruct | 0.652 / 0.618 (0.57) | 0.659 / 0.620 (0.51) |
| OLMo 7B base | 0.728 / 0.679 (0.90) | 0.777 / 0.709 (0.87) |
| OLMo 7B SFT | 0.792 / 0.745 (0.81) | 0.836 / 0.783 (0.74) |
| OLMo 7B DPO | 0.781 / 0.741 (0.80) | 0.850 / 0.761 (0.72) |
| OLMo 7B Instruct | 0.773 / 0.741 (0.80) | 0.846 / 0.761 (0.70) |
| Llama-3.1-8B base | 0.725 / 0.750 (0.78) | 0.758 / 0.764 (0.82) |

*New gate rule (C-D2).* Competence is judged on the full two-candidate score alone. A checkpoint passes a format if all of these hold:

- the full-score AUC is at least 0.70;
- the full score is not degenerate (above zero on at most 95% of failures and on at least 5% of successes);
- all 300 later failures and 292 successes are scored.

The first-token AUC, its non-degeneracy and the first-token mass are reported but no longer gate anything. Every other rule stays as frozen: the pre-specified pairs, the primary-format rule (tx if the base passes tx, else txs), the reading rules and the floors. They are now applied to the C-D2 pass/fail.

*Consequences.*

- **Under C-D2, the gate outcome is:**
  - OLMo 7B: all four rungs pass in both formats. Every pre-specified pair is readable in both formats (base→SFT, SFT→DPO, DPO→Instruct, base→Instruct), and the primary format is tx.
  - OLMo 1B: still fails in both formats (full-score AUC 0.64–0.66), so it stays not interpretable.
  - Llama-3.1-8B base: passes both formats. The Tülu SFT, DPO and RL rungs are therefore gated now under C-D2. The Tülu pairs become readable only where both rungs pass.
- **Every first-token-based reading is descriptive.** This covers the first-token goal effect, its stage differences, the decision-token measures, and content sensitivity and bare-name lift on the first token. Each such reading is labelled "descriptive (C-D2: first token not gated)".
- **The primary family** of each lineage is its pre-specified pairs in its primary format on the full score only, with Holm correction over those pairs. The continuation and the other format stay descriptive.
- **Every result is reported twice:** as "frozen gate: not interpretable" and as "C-D2 gate: …". The metrics carry both statuses for every checkpoint and format (`gate_status`).

*Implementation.*

- `wf.c_ladder.gate_pass(g, rule)` implements both rules. `compute_gate` now also writes `pass_D2`, and the frozen `pass` is unchanged.
- The aggregator's `--rule D2` recomputes every pass/fail from the stored neutral-task scores, with no rescoring. It writes `gates_D2/` with its own commit and rule fields, and the original `gates/` and every gate run stay as they are.
- The scorer's `--gate-rule D2` reads `gates_D2/`. It checks the file's rule and commit at job start, and for the Tülu rungs it checks the Llama base's C-D2 pass.
- The analysis has `--gate-rule D2`.
- The planted test now also plants a first token that favours success on every item. It checks that this fails the frozen gate, passes C-D2, and that the full-score readings are recovered with the first token labelled descriptive.
- Chain: `pace/C_submit_D2.sh`.
