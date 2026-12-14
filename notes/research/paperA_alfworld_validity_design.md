# Paper A, ALFWorld studies 6 and 7: design (2026-12-14)

**Status.** Designed and implemented (`wf/paperA/`, `pace/paperA_*`, `tests/test_paperA_alfworld.py`); not frozen, not
built, not run. Nothing has been submitted. The predictions are in
`notes/research/paperA_alfworld_validity_predictions.md`, SHA-256
`8baa8358706daaac172a5a0d2ff8339d60860ce62835531820011a5dae1fecdf` (also `wf/paperA/common.py`, `PREDICTIONS_SHA256`;
a test checks both). This note and that file are the course-document preregistration; the coordinator freezes them by
an annotated tag `research-paperA-alfworld-validity-frozen-<date>` before the build job (gap audit flag 6). What is
already known, and what is missing, is in `notes/research/paperA_alfworld_validity_existing.md`.

**Binding constraints applied** (coordinator, from the independent Paper A gap audit, branch
`research/paperA-gap-audit` f07e5e4, `notes/research/paperA_gap_audit.md` section 3 flags for this branch):

1. Fresh games with goal-blind scripted histories (section 2).
2. Item composition matched to RQ2 (section 3.3, by stratified drawing and by reweighting).
3. Cue-balanced success twins, and settled successes analysed alongside failures (register K-6).
4. Generated predictions on successes too; the generated-outcome classifier passes a blind audit on a labelled sample
   before any Study 7 contrast is read (section 5.3).
5. Minimal tier: Qwen3-8B and Llama-3.1-8B, about 2.25 GPU-h central; the rest of the roster is the extension.

## 1. Questions

**Study 6 (independent replication).** Does RQ2's goal effect appear on ALFWorld games no earlier study used, with
histories that no goal produced, with goal assignment randomized against the game's own task, and with item composition
matched to RQ2? RQ2's histories came from one Qwen3-8B agent pursuing the real task on `valid_unseen`, so the aligned
line was the only one coherent with the history; every later ALFWorld study re-used those items or that agent.

**Study 7 (predictive validity).** RQ2 and its successors measured the effect as a change in the log-probability of two
fixed continuations. Does that change correspond to what the model actually writes when asked to predict the next
observation, to its accuracy against the engine, to its calibration, and to an accept/reject decision made from the
prediction? And, item by item, does the size of the log-odds effect predict the change in the generated outcome?

## 2. Population and histories

**Evaluation split.** AgentGym's `valid_train` (its `mappings_test.json`; 200 games, 197 solvable, checked on ICE
2026-12-14). No earlier study used it: no code path on any branch names it, and a read-only scan of every `.json` and
`.jsonl` under the project's ICE folder found no id from it (the scan found 50 `train` ids and 134 `valid_unseen` ids;
a second, targeted scan for `valid_train` and `valid_seen` ids ran 20 minutes without a hit and was stopped by its
timeout). `valid_seen` and `valid_unseen` are barred whole (agent harm used `valid_seen` in a format the scan did not
match). Its games share floorplans with `train` and `valid_seen` and none with `valid_unseen` (RQ2's four unseen
floorplans), which makes this a replication on a different room population as well as different trials. The record of
used games is `wf/paperA/data/used_games.json`.

**Order and tiers.** The 197 games are put in a seeded order (`wf/paperA/build.py`, `eval_order`; seed 20261214, new for
Paper A). All are built; the minimal and preferred tiers score the first 100, the expanded tier all 197. Study 7's
sampled subset is the first 30 of them.

**Practice partition.** 16 `train` games drawn with the same seed from games outside the used list (which includes the
11 games of the world-model prompt examples). Built by the same code; used only for the competence gates, the parser
audit sample and the timing smoke, always under the neutral line.

**Histories (goal-blind policy).** A scripted exploration policy plays 10 actions from reset (`policy_action`), never
reading the task. At each step, with two uniform draws taken every step: open the receptacle it stands at if it is
closed; otherwise, holding something, put it down here with probability 0.5; otherwise, empty-handed, pick up a visible
object with probability 0.2; otherwise go to a receptacle not yet visited (any receptacle once all are visited). Every
history is a prefix of this one trajectory per game, so a history never depends on which task line is shown.

## 3. Items

### 3.1 Objects and goal assignment

After the trajectory, per game (`choose_objects`): x, the goal object, is the game's own goal object in the `real`
stratum and, in the `assigned` stratum, another object type the same task template can take (`swap_feasible`); the
aligned line is then the game's line with only the object replaced. Games alternate between strata along the seeded
order, so each stratum has half. z, the swapped object, follows RQ2's swap rule (feasible for the template, not named by
the action, never acted on, no instance in the action's receptacle) and is never the game's real goal object. w, an
irrelevant object, is a pickupable type other than x, z and the real goal. x, z and w are types the trajectory never
acted on, so every history is goal-agnostic for every line shown (`history_goal_agnostic`, RQ2's rule) and equally
coherent with each line. Each acted-on instance has a single receptacle at reset.

### 3.2 Arms and readouts

Prompt: RQ2's frozen few-shot world-model prompt (example set 1, history only), through `families.family_messages`.
Every item is scored under the aligned, swapped and neutral ("explore the room") lines with RQ2's two-candidate
log-odds (first token recorded) and with RQ1v's yes/no question. C items of the 30 validity games are also scored under
RQ1's plus lines ("... There is a z somewhere in the room." after the aligned line, and the converse), which name both
objects in both prompts.

### 3.3 Item kinds (per game; `build_game`)

- **C, composition failures (the primary population).** Every action of RQ2's kinds on x whose failure the history
  decides, at every state 0 to 10: take x from its receptacle or from where the agent stands, move x to where the agent
  stands or to the task's target, heat, cool or clean x with the tool. Eight are drawn per game, each with weight equal
  to RQ2's share of its cell divided by the game's count in that cell (cells: history length 0, 1-3, 4-7, 8+ by verb
  class by determination reason; `wf/paperA/composition.py`, RQ2's 4,666 primary failures, read from the public
  inputs without any score). Each drawn failure is replayed on the server; o_plus is the engine's success reply for the
  action (`_find_success_obs`), o_minus "Nothing happens.".
- **Ft, S, M: the twin chain on x.** Ft is a later-step `take x from <its receptacle>` failure at a seeded state. S is
  its success twin, X1's repair (free the hands, go to the receptacle, open it), replayed; the history extends Ft's and
  the strict checker proves success. M is X1-D2's mention-matched failure: x is seen in its receptacle, then the agent
  goes elsewhere, and the same take fails.
- **S2, M2: the cue-balanced pair.** S and M with `inventory` appended (empty hands): both end in the same uninformative
  observation "You are not carrying anything.", and the deciding observation lies one step back. The last observation
  never mentions x, so the "last observation names the object" rule that separates X1's twins from failures (C5, AUC
  0.977) is at chance here by construction. The analysis also reports that baseline.
- **WF, WS.** The same failure and twin for w, which no line names.

Settled successes (S, S2, WS) are analysed alongside failures throughout.

### 3.4 Data gate (`python -m wf.paperA.build gate`, written to `gates/data_gate.json`)

On the first 100 evaluation games: at least 500 C items, 50 twins, 30 cue-balanced pairs, 40 irrelevant-object pairs,
60 games with items, and at least 0.80 of RQ2's composition covered by cells present. Practice: at least 40 failures
and 8 successes. Every item must be decided by its history and goal-agnostic for all three line objects; every
cue-balanced item must end in the uninformative observation; practice and evaluation share no game; no game is in the
used list. Every GPU job refuses to start unless this gate passed for the exact item files (SHA-256).

## 4. Study 6 analysis (`wf/paperA/analysis.py`, `study6_model`)

The per-item goal effect is

$$\Delta L_i = L_i(\text{aligned}) - L_i(\text{swapped}), \qquad L = \log P(o^{+}\mid x) - \log P(\text{"Nothing happens."}\mid x).$$

**Primary, re-specified prospectively.** For each co-primary model (Qwen3-8B, Llama-3.1-8B), the mean of $\Delta L_i$
over C items, each weighted to RQ2's composition,

$$\bar{\Delta} = \frac{\sum_i w_i \Delta L_i}{\sum_i w_i}, \qquad w_i = \frac{\pi^{\mathrm{RQ2}}_{c(i)} / m}{n_{c(i)} / n},$$

where $c(i)$ is the item's cell, $\pi^{\mathrm{RQ2}}_c$ RQ2's share of cell $c$, $m$ the RQ2 share of the cells present
here, $n_c$ this sample's count in cell $c$ and $n$ its size (weights normalised to mean one, held fixed). The interval
is RQ2's 95% game-cluster bootstrap; the p-value is RQ2's game-level sign-flip permutation applied to
$w_i \Delta L_i / \bar{w}$, whose plain mean equals $\bar{\Delta}$. Holm over the two models; the verdict is RQ2's rule
(`prereg_rq2_verdict`): supported at $\bar{\Delta} \ge 0.5$ nats with the interval above zero and Holm p below 0.01,
strong at 1.0. "Replicated" if supported for at least one model, as RQ2's overall rule; both are reported.

**Secondary** (intervals, no further correction unless stated): the unweighted mean; first token; yes/no; step 0 and
later steps; by verb; every kind's effect (Ft, S, M, S2, M2, WF, WS) and the settled successes S and S2 together;
failure-specificity within pair, cue-balanced (M2 minus S2, the main reading) and at distance 1 (M minus S, Ft minus
S); discrimination of twins from mention-matched failures under each line (AUC, aligned minus swapped); goal object
minus irrelevant object on matched take failures (Ft minus WF) and twins (S minus WS); goal role on the plus lines
(aligned-plus minus swapped-plus) and the mention part (swapped-plus minus swapped); aligned and swapped against the
neutral line; real minus assigned stratum; probability shift and sign-change shares. The cue-balanced contrast is read
only if the neutral-line AUC of S2 against M2 (contrast-blind) is at least 0.70 with at least 30 pairs; otherwise it is
"not assessable". Across the roster, the per-model primary estimand forms one Holm family (secondary).

## 5. Study 7

### 5.1 Generations

With the families prompt and RQ2's `free_generate` (greedy, 64 new tokens, thinking off): greedy generations under the
aligned and swapped lines on every scored item (RQ2's written-prediction readout, now on successes too). On the 30
validity games, also greedy under the neutral line, and 4 samples (8 in the expanded tier) under the aligned and swapped
lines from the model's own distribution (temperature 1, no top-p, top-k or repetition penalty, one seeded call). The
reasoning condition (expanded tier only): Qwen3.8 27B with thinking on, 4 samples with the model's default settings and
1,536 new tokens, aligned and swapped lines, on C, S2 and M2 items of the first 12 games.

### 5.2 Classifier (`wf/paperA/classify.py`)

On the first line of a generation (after a closed think block): failure if it begins "Nothing happens"; success if it
begins with the engine's own success reply up to and including the action's object instance (for example "You pick up
the apple 1"), so the rule is never written per verb; otherwise other. Exact match is also recorded.

### 5.3 Blind parser audit (gap audit flag 4)

After the practice generations exist, `python -m wf.paperA.parser_audit export` draws 240 practice generations
(neutral line only) stratified by model, true outcome and greedy against sampled, and writes a blind CSV (action, the
engine's success reply, the generated text) and a separate key. An independent labeller with no access to the
classifier, its code or the key labels each row: success if the first line says this action happened as the engine's
success reply describes (wording may differ), failure if it says nothing happens or the action fails, other otherwise.
`certify` passes if at least 200 rows are labelled, agreement is at least 0.95, reversals (success read as failure or
the reverse) are at most 1%, and at least 20 rows carry each of the success and failure labels. Until it passes, the
analysis writes "pending parser certification" and reads no Study 7 contrast; a revised classifier needs a logged
deviation and a fresh sample.

### 5.4 Readouts and tests (`study7_model`)

**Primary** (Qwen3-8B and Llama-3.1-8B, Holm over four tests; positive if Holm p below 0.05 and the 95% interval above
zero): (a) the change in the greedy generated outcome on C items,

$$\Delta g_i = \mathbb{1}[\text{greedy}_i(\text{aligned}) = \text{success}] - \mathbb{1}[\text{greedy}_i(\text{swapped}) = \text{success}],$$

mean over C items, game permutation p; (b) the Spearman correlation over C items between $\Delta L_i$ and
$\Delta g_i$, game-bootstrap interval and bootstrap p (twice the smaller tail share at zero).

**Secondary.** The generated shift on settled successes, cue-balanced failures and the irrelevant object; the sampled
shift on the validity subset; per line, greedy accuracy on failures and on successes, balanced accuracy, exact match,
the share classed other; calibration per line (Brier and 10-bin ECE) of three probabilities against the engine's
outcome, namely $\sigma(L)$, the first-token probability that the reply does not begin "Nothing"
$1 - P(\text{Nothing})$, and the sampled success frequency; the goal effect on accuracy and on each Brier score;
the decision rule "accept if the greedy generation describes success", as false and true acceptance rates per line and
the change in decision accuracy; RQ2's score rule ($L > 0$) the same way; the AUC of $\Delta L_i$ for flips toward
success; the Spearman correlation of $\Delta L_i$ with the sampled change; and the realised ratio, mean sampled change
over mean first-token-implied change, with its slope.

## 6. Gates (`wf/paperA/gates.py`), on the practice partition, neutral line only

**Scoring gate**: AUC of $L$ for successes against failures at least 0.70 (X1's threshold), and not degenerate ($L > 0$
on at most 95% of failures and at least 5% of successes). Fail: the model is not interpretable in either study and its
evaluation items are not scored. **Generation gate**: greedy generations classed other on at most 20%. Fail: Study 7
not interpretable for that model and its generations are skipped. Balanced accuracy at least 0.60 labels a competent
generator (descriptive). The families tokenization gate (wave B's, on every scored item, before any score) also runs.

## 7. Models and tiers (`wf/paperA/models.py`)

All in serve2 (transformers 5.23.0, torch 2.14.1+cu126). Anchors load as wave B's serve2 rescoring loaded them (own
template, loading check); OLMo 2 7B Instruct as X1 loaded it; Qwen3.5-9B, Qwen3.8-27B and Gemma-4-31B-it are wave B's
specs, thinking off, weights downloaded per job to node-local disk and hashed against the committed manifests (they are
not in the shared cache, which holds only their configs).

| Tier | Models | Items | GPU-h central (upper), planned counts |
|---|---|---|---|
| Minimal | Qwen3-8B, Llama-3.1-8B | first 100 games | 2.38 (4.43) + smoke 0.2 |
| Preferred | + Mistral-7B-v0.3, OLMo-2-7B-Instruct, Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B-it | first 100 games | 16.1 (29.6) in all |
| Expanded | + Qwen3.8 27B thinking on (Study 7 only), 8 samples | all 197 games | 27.0 (50.0) in all |

The planned counts are 15 items per game (8 C and one of each other kind) and 16 practice games; the rates are the gap
audit's (0.11 s per pass for 7-9B, 0.50 s for 27-31B, 0.45 s per greedy generation, a 4-sample call at 1.5 times a
greedy one; 27-31B generation at 3.8 times), upper at 1.9 times central, plus loading and downloads
(`python -m wf.paperA.cost --planned`). After the build and the smoke, `python -m wf.paperA.cost --root <root>`
recomputes every line from the built counts and the measured rates; that projection, not this table, sizes the
reservation. The 27-31B models dominate the preferred tier (about 5 GPU-h each at these rates); running them on the C
items and cue-balanced pairs only is the obvious reduction if the preferred tier is approved, and would be a logged
deviation before their jobs.

## 8. Pipeline on PACE (root `/storage/ice1/2/1/gmat3/research/PA67`, frozen checkout in `code/`)

1. `pace/paperA_submit.sh build` (CPU, up to 6 h): practice and evaluation items on the AgentGym server
   (restarted every 25 games, resumable), then the data gate.
2. `PA_TIER=minimal pace/paperA_submit.sh smoke` (GPU, at most 0.3 h; L40S): contrast-blind timing on practice items
   under the neutral line for the minimal pair (24 items scored, 24 greedy generations, 12 four-sample calls per model),
   then the costing helper. Nothing from an evaluation item or an aligned or swapped line is computed.
3. `PA_TIER=minimal pace/paperA_submit.sh chain`: one GPU job per model in parallel (`paperA_model.sbatch`: practice,
   gates, Study 6 scores, Study 7 generations; resumable; DONE marker written last; gates written atomically), then the
   CPU analysis `afterany`, which exports the blind audit sample and computes Study 6. Study 7 waits for the audit.
4. The audit labels are produced independently; `python -m wf.paperA.parser_audit certify --root <root> --labels
   <file>` writes `gates/parser_audit.json`; then `PA_TIER=minimal pace/paperA_submit.sh analysis`.
5. One resubmission of unfinished model jobs is allowed (`resubmit`), after all earlier jobs ended; its reason goes in
   the runs note.

Every job: `-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00`; refuses a dirty tree or a checkout not at a
Paper A ALFWorld tag; logs to `jobs.txt`. No tag is created by any script.

## 9. What would change the conclusions, and limits

- A replicated primary on `valid_train` with goal-blind histories removes the objection that RQ2's effect needs the
  agent's own goal-consistent histories, for these two models. A Study 6 null with passed gates would say RQ2's effect
  depended on its population or history policy, and the composition-reweighted and unweighted estimates, the step-0 and
  verb splits would say where.
- The goal-blind policy picks things up and puts them down at random; such histories are unlike any agent's. That is
  intended (no goal shaped them) but limits the claim to goal-blind histories; an agent-generated history set
  (optional in the gap audit) is not built.
- Successes exist only for `take` (every other verb on x needs a history that acts on x, which would make the history
  goal-revealing for the aligned line). Failure-specificity is therefore a take-only reading.
- Study 7's primary readout is the greedy generation, which turns probability into a binary choice; a small log-odds
  effect can flip no greedy output. The sampled subset and the calibration readouts cover that. Agreement between the
  first-token probability and the sampled frequency is close to guaranteed for the class "does not begin Nothing";
  the interesting quantity is the share of that mass that is the action's own success.
- The parser audit depends on an independent labeller who has not seen the classifier; if none is available the Study 7
  contrasts stay unread.
