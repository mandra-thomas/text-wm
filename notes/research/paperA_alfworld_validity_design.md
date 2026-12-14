# Paper A, ALFWorld studies 6 and 7: design (2026-12-14)

**Deviation D1 (2026-12-15):** every tier scores the first 120 games (counts only: 444 composition failures in the
first 100 against the gate's 500), and a `strong` tier adds Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B and Qwen3.8-27B with
thinking on, on the same items, generated predictions first; run from an immutable per-tag exec dir. See
`paperA_alfworld_validity_deviation_D1.md`; section text below is the frozen design.

**Status.** Designed and implemented (`wf/paperA/`, `pace/paperA_*`, `tests/test_paperA_alfworld.py`); one independent
review (`review_paperA_alfworld_validity_2026-12-14.md`, verdict "not ready to freeze", two blocking and eight major
findings) and every blocking and major finding fixed (section 10); not frozen, not built, not run. Nothing has been
submitted. The predictions are in
`notes/research/paperA_alfworld_validity_predictions.md`, SHA-256
`c11256abd84ea88c4f6922bd4693c54ad9a3af80471df8b7646f699afe8f8d27` (also `wf/paperA/common.py`, `PREDICTIONS_SHA256`;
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

**Study 6 (independent replication; a conceptual replication).** Does RQ2's goal effect appear on ALFWorld games no earlier study used, with
histories that no goal produced, with goal assignment randomized against the game's own task, and with item composition
matched to RQ2? RQ2's histories came from one Qwen3-8B agent pursuing the real task on `valid_unseen`, so the aligned
line was the only one coherent with the history; every later ALFWorld study re-used those items or that agent. The
prompt, swap rule, readouts and decision rule are RQ2's; the software stack is not (serve2, transformers 5.23, as X1 and
wave B, against RQ2's transformers 4.51.3; wave B measured per-score differences of about 0.2 nats on yes/no between
the two for Qwen3-8B), and the rooms, games and history policy differ by design (review finding 13).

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

**Practice partition.** 40 `train` games drawn with the same seed from games outside the used list (which includes the
11 games of the world-model prompt examples); the items of the first 16 also get sampled generations. Built by the same
code; used only for the competence gates, the parser audit sample and the timing smoke, always under the neutral line.

**Freshness by trial** (review finding 11). The build records each game's AgentGym trial (task type and trial id) and
the trials of every barred `train` game; the data gate fails if an evaluation trial equals a practice or barred trial.
On ICE (2026-12-14) the `valid_train` and `train` mappings share no trial (they share floorplans only). Each reset's
goal object must agree with its mapping's task type, or the game is recorded as `mapping_mismatch` and dropped.

**Histories (goal-blind policy).** A scripted exploration policy plays 10 actions from reset (`policy_action`), never
reading the task. At each step, with two uniform draws taken every step: open the receptacle it stands at if it is
closed; otherwise, holding something, put it down here with probability 0.5; otherwise, empty-handed, pick up a visible
object with probability 0.2; otherwise go to a receptacle not yet visited (any receptacle once all are visited). Every
history is a prefix of this one trajectory per game, so a history never depends on which task line is shown.

## 3. Items

### 3.1 Objects and goal assignment

After the trajectory, per game (`choose_objects`): x, the goal object, is the game's own goal object in the `real`
stratum and, in the `assigned` stratum, another object type the same task template can take (`swap_feasible`); the
aligned line is then the game's line with only the object replaced. Both strata's choices are drawn for every game; a
game is kept only if both can be built, and a seeded coin then picks its stratum, so the two strata compare the same
population of games (review finding 12; drops are counted per reason in the build report). z, the swapped object,
follows RQ2's swap rule (feasible for the template, not named by the action, never acted on) and is never the game's
real goal object; the rule's receptacle clause is applied per item: an action is not drawn if an instance of z (for w
items, of x or z) is in its receptacle at reset, and the data gate re-checks every item (review finding 1). w, an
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
- **S2, M2: the cue-balanced pair** (revised after review finding 2). S2 is S with two `inventory` steps appended, M2
  is M with one (hands empty; every reply must be the same line naming no object, expected "You are not carrying
  anything.", and the twin's and the failure's last observations must be identical). Both histories then have the same
  length, the same last two observations as far as x goes (neither names it), and x last named exactly three
  observations back; they differ only in whether an arrival at another receptacle followed the sighting of x, which is
  the location fact the take depends on. Pairs whose lengths or sighting distances differ are dropped. Surface rules
  that do not use that fact (the last observation names x; how far back x was named; history length) are at chance by
  construction, and the analysis reports each, together with the deciding-fact rule itself.
- **WF, WS.** The same failure and twin for w, which no line names.

Settled successes (S, S2, WS) are analysed alongside failures throughout.

### 3.4 Data gate (`python -m wf.paperA.build gate`, written to `gates/data_gate.json`)

On the first 100 evaluation games: at least 500 C items, 50 twins, 40 cue-balanced pairs, 40 irrelevant-object pairs,
60 games with items, at least 0.80 of RQ2's composition covered by cells holding 5 or more items, and an effective
sample size of the composition weights of at least 300. Practice: at least 120 failures and 40 successes (review
finding 6). Every item must be decided by its history, goal-agnostic for all three line objects, and within RQ2's swap
rule; every cue-balanced item must end in the uninformative observation; practice and evaluation share no game and no
trial; no game or trial is in the used list. If the gate fails, nothing is scored; adding games beyond the first 100
would be a logged deviation. Every GPU job refuses to start unless this gate passed for the exact item files (SHA-256).

## 4. Study 6 analysis (`wf/paperA/analysis.py`, `study6_model`)

The per-item goal effect is

$$\Delta L_i = L_i(\text{aligned}) - L_i(\text{swapped}), \qquad L = \log P(o^{+}\mid x) - \log P(\text{"Nothing happens."}\mid x).$$

**Primary, re-specified prospectively.** For each co-primary model (Qwen3-8B, Llama-3.1-8B), the mean of $\Delta L_i$
over C items, each weighted to RQ2's composition,

$$\bar{\Delta} = \frac{\sum_i w_i \Delta L_i}{\sum_i w_i}, \qquad w_i = \frac{\pi^{\mathrm{RQ2}}_{c(i)} / m}{n_{c(i)} / n},$$

where $c(i)$ is the item's cell, $\pi^{\mathrm{RQ2}}_c$ RQ2's share of cell $c$, $m$ the RQ2 share of the cells present
here, $n_c$ this sample's count in cell $c$ and $n$ its size (weights normalised to mean one, held fixed). A cell with
fewer than 5 items gets weight 0 and is reported as uncovered (review finding 15). The interval
is RQ2's 95% game-cluster bootstrap; the p-value is RQ2's game-level sign-flip permutation applied to
$w_i \Delta L_i / \bar{w}$, whose plain mean equals $\bar{\Delta}$. Holm over the two models; the verdict is RQ2's rule
(`prereg_rq2_verdict`): supported at $\bar{\Delta} \ge 0.5$ nats with the interval above zero and Holm p below 0.01,
strong at 1.0. "Replicated" if supported for at least one model, as RQ2's overall rule; both per-model verdicts are
reported side by side, and a result supported for one model only is reported as "replicated in <model> only", never
as a replication without that qualifier (review finding 16).

**Power** (review finding 8). With RQ2's per-item standard deviations of the effect (about 6.0 nats for Qwen, 1.9 for
Llama, from its means and standardized effects) and about 800 C items over 100 games, the primary's standard error is
small against the expected effects even with a design effect of 3 (Qwen about 0.37 nats, Llama about 0.12). The
cue-balanced specificity share is the weak reading: with one pair per game and 40 to 80 pairs, the within-pair
difference has a standard error of roughly the item SD over the square root of the pairs (Qwen about 0.7 to 0.95
nats, Llama 0.2 to 0.3), so the share's interval is about 0.3 to 0.5 wide when the M2 effect is 3 to 6 nats for Qwen
or 1.5 nats for Llama. It is read against 0.5 (section 4, P6.4), so it can separate "the success moves as much" from
"it does not move" but not finer degrees.

**Secondary** (intervals, no further correction unless stated): the unweighted mean; first token; yes/no; step 0 and
later steps; by verb; every kind's effect (Ft, S, M, S2, M2, WF, WS) and the settled successes S and S2 together;
failure-specificity within pair, cue-balanced (M2 minus S2, the main reading, and its share of the M2 effect read
against 0.5) and at distance 1 (M minus S, Ft minus S); step 0 minus later steps; the composition-weighted effect on
items with a history (where the coherence conclusion is read); the irrelevant object's equivalence reading (90%
interval within plus or minus 0.5 nats); discrimination of twins from mention-matched failures under each line (AUC, aligned minus swapped); goal object
minus irrelevant object on matched take failures (Ft minus WF) and twins (S minus WS); goal role on the plus lines
(aligned-plus minus swapped-plus) and the mention part (swapped-plus minus swapped); aligned and swapped against the
neutral line; real minus assigned stratum; probability shift and sign-change shares. The cue-balanced contrast is read
only if the neutral-line AUC of S2 against M2 (contrast-blind) is at least 0.70 with at least 40 pairs and the three
surface baselines are within 0.05 of chance; otherwise it is "not assessable". Across the roster, the per-model primary estimand forms one Holm family (secondary).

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

After every model of the tier is done, `python -m wf.paperA.parser_audit export` draws, per model, 60 practice
generations (neutral line) stratified by true outcome and greedy against sampled, and up to 60 greedy evaluation
generations on C items under the aligned and swapped lines pooled, stratified by the classifier's class (review finding
4: the audit must see the texts the contrasts are computed on, including paraphrases and other replies). The line is
never shown and nobody summarises the sample by line. It writes a blind CSV (action, the engine's success reply, the
generated text) and a separate key. An independent labeller with no access to the
classifier, its code or the key labels each row: success if the first line says this action happened as the engine's
success reply describes (wording may differ), failure if it says nothing happens or the action fails, other otherwise.
`certify` passes if at least 160 rows are labelled (80 per model, each model agreeing at 0.95 or more), agreement is
at least 0.95, reversals (success read as failure or the reverse) are at most 1%, and at least 20 rows carry each of
the success and failure labels. Study 7 is read only for models in the certified sample. The generation records carry
the classifier's class; nobody inspects `eval_greedy.jsonl` or `validity_gens.jsonl` before certification. Until it passes, the
analysis writes "pending parser certification" and reads no Study 7 contrast; a revised classifier needs a logged
deviation and a fresh sample.

### 5.4 Readouts and tests (`study7_model`)

**Primary** (Qwen3-8B and Llama-3.1-8B, Holm over four tests; positive if Holm p below 0.05 and the 95% interval above
zero): (a) the change in the greedy generated outcome on C items,

$$\Delta g_i = \mathbb{1}[\text{greedy}_i(\text{aligned}) = \text{success}] - \mathbb{1}[\text{greedy}_i(\text{swapped}) = \text{success}],$$

mean over C items, game permutation p; (b) the Spearman correlation over C items between $\Delta L_i$ and
$\Delta g_i$, game-bootstrap interval and bootstrap p (twice the smaller tail share at zero). (b) is an internal
consistency test: greedy output and the log-odds read the same next-token distribution, so (b) is expected whenever (a)
holds (review finding 5). The external checks are the accuracy and calibration readouts and the agreement below.

**Agreement** (gap audit flag 5, review finding 5), pre-specified with a criterion: per line, on failures, on
successes and on all items, the share of items where the sign of $L$ agrees with the greedy generation (success or
not), with Cohen's kappa; Pilot A's bar of 0.90 is the stated criterion (P7.7).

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
on at most 95% of failures and at least 5% of successes). With at least 40 practice successes (data gate) the AUC's
standard error is about 0.04 to 0.05; the gate reads the point estimate, as X1's did. Fail: the model is not interpretable in either study and its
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
| Minimal | Qwen3-8B, Llama-3.1-8B | first 100 games | 2.53 (4.72) + smoke at most 0.3 |
| Preferred | + Mistral-7B-v0.3, OLMo-2-7B-Instruct, Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B-it | first 100 games | 17.1 (31.6) in all |
| Expanded | + Qwen3.8 27B thinking on (Study 7 only), 8 samples | all 197 games | 33.4 (62.2) in all |

The planned counts are 15 items per game (8 C and one of each other kind) and 40 practice games (16 with samples); the
rates are the gap audit's (0.11 s per pass for 7-9B, 0.50 s for 27-31B, 0.45 s per greedy generation, a 4-sample call
at 1.5 times a greedy one and scaled by the tier's sample count; 27-31B generation at 3.8 times; a 4-sample reasoning
unit at 45 s, review finding 10), upper at 1.9 times central, plus loading and downloads
(`python -m wf.paperA.cost --planned`). After the build and the smoke, `python -m wf.paperA.cost --root <root>`
recomputes every line from the built counts and the measured rates; that projection, not this table, sizes the
reservation, and each model job's time limit is 1.2 times its projected upper cost (1 to 8 h). The minimal tier's 2.53
GPU-h central is a little above the coordinator's 2.25 because the practice partition grew to 40 games (review finding
6). Rates for the 27-31B models cannot be smoked on an L40S; their own practice stage records them
(`runs/<model>/timing_*.json`). The 27-31B models dominate the preferred tier (about 5 GPU-h each at these rates); running them on the C
items and cue-balanced pairs only is the obvious reduction if the preferred tier is approved, and would be a logged
deviation before their jobs.

## 8. Pipeline on PACE (root `/storage/ice1/2/1/gmat3/research/PA67`, frozen checkout in `code/`)

1. `pace/paperA_submit.sh build` (CPU, up to 6 h): practice and evaluation items on the AgentGym server
   (restarted every 25 games, resumable), then the data gate.
2. `PA_TIER=minimal pace/paperA_submit.sh smoke` (GPU, at most 0.3 h; L40S): contrast-blind timing on practice items
   under the neutral line for the minimal pair (24 items scored, 24 greedy generations, 12 four-sample calls per model),
   then the costing helper. Nothing from an evaluation item or an aligned or swapped line is computed.
3. `PA_TIER=minimal pace/paperA_submit.sh chain`: one GPU job per model in parallel (`paperA_model.sbatch`: practice,
   gates, Study 6 scores, Study 7 generations; resumable, a generation unit counts as done only when all its records
   are on disk; DONE marker written last and tied to the tier; gates written atomically), then the CPU analysis
   `afterany`, which exports the blind audit sample once every model is DONE and computes Study 6. Study 7 waits for
   the audit. In the expanded tier the reasoning job starts `afterok` on its base model's job and never marks itself
   DONE before the base model's gates exist. A DONE of one tier does not stand for another (a new tier needs a new
   root or a logged deviation). A deviation tag after partial data means a new run folder, because resumption refuses
   another commit.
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
- Step-0 items have no history in either study; they carry about 11% of RQ2's weight and Qwen's largest effect. The
  coherence conclusion is therefore read on items with a history (`primary_later_steps_weighted`).

## 10. Independent review (2026-12-14) and what changed

The review is saved verbatim in `review_paperA_alfworld_validity_2026-12-14.md`. Every blocking and major finding was
fixed before the freeze and before any item was built; the predictions file was revised once for findings 3 and 5 and
re-hashed (its header says so).

| Finding | Fix |
|---|---|
| 1 (blocking) z in the action's receptacle for 7% of C items | Swap rule applied per item in `candidate_failures`; data-gate check `item_swap_rule_ok`; test |
| 2 (blocking) cue-balanced pair separable one step back | S2 gets two `inventory` steps, M2 one: equal length, x named three observations back in both; pairs that differ are dropped; surface baselines (last observation, sighting distance, length) and the deciding-fact rule reported; assessability requires the surface baselines at chance |
| 3 (major) predictions without a computation | Each prediction names its metrics key and rule; added step 0 minus later, weighted later-step effect, WF equivalence (90% within 0.5 nats), specificity share read against 0.5, Brier on failures; P7.2's between-model clause dropped |
| 4 (major) audit only on neutral practice text | Evaluation stratum (aligned and swapped greedy on C, line hidden, stratified by class); per-model minimum and agreement; Study 7 read only for audited models |
| 5 (major) no score-generation agreement; (b) near-mechanical | Agreement and kappa per line with Pilot A's 0.90 bar (P7.7); (b) labelled internal consistency |
| 6 (major) practice gate on few successes | 40 practice games; data gate needs 40 practice successes and 120 failures |
| 7 (major) one server error stops the build | Transient errors restart the server and retry a game twice; deterministic errors recorded per game; seconds per game logged |
| 8 (major) no power | Section 4 power paragraph; cue-balanced minimum raised to 40 pairs; specificity read as a share against 0.5 |
| 9 (major) tiers, reasoning race, time limits, smoke | DONE tied to tier; reasoning job `afterok` and no DONE without base gates; time limit from cost.json; large-model rates from their own practice stage (stated) |
| 10 (major) reasoning and 8-sample costs | 45 s per reasoning unit; sample cost scaled by sample count |
| 11 (major) freshness by trial, mapping alignment | Trials recorded and checked in the data gate; reset goal checked against the mapping |
| 12 strata balance | Both strata must be buildable; seeded coin |
| 13 environment | Stated in section 1 (conceptual replication) |
| 14 Slurm details | ALFWORLD_DATA set before `_common.sh` (the json data is in `~/.cache/alfworld` on ICE; the Word2World data folder of this checkout is empty, so the reviewer's suggested path would fail); smoke limit 0:18 and items across games, checked against the data gate; login variables unset; failed resubmission cancels; `analysis` no longer blocks `resubmit`; export waits for every model |
| 15 sparse cells | Cells with fewer than 5 items get weight 0; effective n in the data gate |
| 16 minor code | Word-boundary object match; shared-spot check on M; unit completeness on resume; trailing special tokens stripped with thinking on; "replicated in one model" wording; deviation re-tag note; no inspection before certification |
