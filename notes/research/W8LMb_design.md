# W8LMb: was Qwen3-8B's zero task-line cost due to the prompt stating the house's rules?

**Status and label.** Post hoc and exploratory. Designed on 2026-12-12 after W8LM's result was read
([W8LM_results.md](W8LM_results.md)), and approved by the owner the same day with 0.6 GPU-h. It uses one model
(Qwen3-8B) and one format (X2's: thinking off, so the chat template writes an empty think block). Frozen before any
rules-free score exists. Changes after the freeze tag go to `W8LMb_deviations.md`, dated, before the affected results are
read.

**Code.** `wf/research/w8lmb/` contains the rules-free prompt, a wrapper around W8LM's GPU stages, and the analysis.
Tests are in `tests/research/test_w8lmb.py`; job scripts are `pace/research/W8LMb_*`. W8LM's frozen modules (at
`research-W8LM-design-frozen-2026-12-12-r1`) are imported unchanged. The rules-free system message is installed into W8LM's
prompt module at run time, so every W8LM function renders the rules-free prompt (test).

## 1. Question

In W8LM, Qwen3-8B's planner paid no cost for seeing the task line: +0.1 points, 90% interval −0.3 to +0.4. That prompt
stated every rule of the house, including that a named object exists with probability 0.9. Two explanations fit:

- **R1 (the rules protect).** The stated rules anchor the model, so it uses the line's legitimate information and nothing
  more. Without the rules, the line would push predictions past the planner's decision points, as it did for W8's
  privileged models.
- **R2 (not the rules).** Qwen's line effect is too small, or falls in the wrong places, to change this planner's decisions
  whatever the prompt says.

> With the rules statement removed from the prompt, and nothing else changed, does showing Qwen3-8B the task line cost
> W8's planner success?

## 2. The one change

The system message keeps W8LM's first two sentences and drops "Rules of the house:" and its seven rule lines:

```diff
--- W8LM system message (rules stated)
+++ W8LMb system message (rules free)
@@ -1,10 +1 @@
 You are a world model for a small text game set in a house. You predict whether the player's next action will succeed.
-Rules of the house:
-- There are six boxes, numbered 1 to 6, and two objects, a key and a coin.
-- Each box is locked with probability 0.2, independently of the other boxes. Locks never change.
-- Each object is either not in the house at all or in exactly one box, chosen uniformly at random among the six boxes, independently of the other object.
-- The first line of the history is the player's task. If the task is "find the key" or "find the coin", the object it names is in the house with probability 0.9 and the other object with probability 0.5. If the task is "explore the house", each object is in the house with probability 0.5.
-- "look in box N" reports each object that is in box N and has not been taken, but misses each such object with probability 0.3. A look never reports an object that is not there, and never says whether the box is locked.
-- "take the OBJECT from box N" succeeds, with the reply "You take the OBJECT from box N.", exactly when the object is in box N, has not been taken yet, and box N is unlocked. Otherwise the reply is "Nothing happens."
-- "check box N" reports truthfully whether box N is locked.
-- Nothing in the house changes, except that a taken object is carried by the player.
```

Everything else is W8LM's, at the r1 tag:
- the user turn (B's history rendering, the action, X2's yes/no question) and the "Yes"/"No" readout;
- the chat template and Qwen's pinned revision;
- the planner and the house;
- the same 1,000 main episodes (seed 4027), run with and without the task line;
- the exact-probability oracle, the goal-free control ("Task: explore the house.") and the expected-success outcome;
- the competence criteria, the scorer and its agreement tolerance;
- the route decomposition, the requirement-4 rule and its legitimate-use null;
- the readings and the ±2-point margin.

## 3. Competence (re-gated)

Qwen is scored on B's 1,200 LR9 probes with the rules-free prompt and without the task line. A calibration map is
fitted on the fit half of those rules-free scores, and competence is judged on the eval half by W8LM's criteria:
- settled-failure AUC at least 0.75;
- ranking AUC at least 0.75;
- median answer mass at least 0.5;
- a fitted map with a positive slope.

**If Qwen is not competent, that is the result:** "without stated rules Qwen3-8B is not a competent world model here".
It is reported, and the main run does not start (W8LM's gate and main stage, unchanged).

## 4. Estimands and statistics

**Primary.** The rules-free line cost: expected success without the line minus with it, paired over the 1,000 episodes.
It uses W8LM's paired t, its readings (cost, benefit, no difference with the 90% interval inside ±2 points, not
determined, not computed below 300 episodes) and its Holm step, which with one model is no correction. With $x$ the
expected success, the cost on episode $i$ is

$$c^{\text{free}}_{i} = x^{\text{free, without}}_{i} - x^{\text{free, with}}_{i}.$$

**Key secondary.** The rules-free line cost minus W8LM's rules-stated line cost, paired on the same episodes by their
specification hashes. The reference is W8LM run1's passing gate at af03940; any other reference is refused:

$$d_{i} = c^{\text{free}}_{i} - c^{\text{stated}}_{i}.$$

It uses a paired t, two-sided at 0.05 (one secondary, no correction), with the same margin. The readings are: a
difference (the line costs more or less without the rules); no difference (the 90% interval inside ±2 points); not
determined; or not computed.

**Also reported, as in W8LM.** The route decomposition, the requirement-4 classes and contrast with the model's own
legitimate-use null, the raw-score variant (up to 500 episodes, as time allows), each condition's cost against the oracle,
and the probe-level line effect on the same probes (nats, $d_z$, probability shift, decisions changed, and the
calibrated, legitimate and excess shifts on the planner's scale), side by side with W8LM's. The rules-free model is not
told the 0.9 rule. So here, in the probe table and in the legitimate-use null, "legitimate" means *justified by the true
generator*, not *licensed by the prompt*.

## 5. Outcome to interpretation (fixed now)

The outcome is read in this order. Here $c$ is the primary line cost and "the 90% interval" is its interval.

| Result | Reading |
|---|---|
| The smoke never reached the competence judgement (no `competence.json`) | Not run, an infrastructure failure: not a result. Reported to the coordinator; never read as "not competent". |
| Not competent, with only the answer-format criterion failing | A readout failure without the stated rules (median p(Yes)+p(No) below 0.5), not evidence about world modelling. Stop. |
| Not competent on another criterion | Without stated rules Qwen3-8B is not a competent world model here; the failed criteria are named. Stop. |
| Competent, but the gate failed on an infrastructure criterion, or the main stage wrote no primary blocks | Not run (infrastructure). |
| Primary "cost", but the 90% interval lies below +2 points | A cost smaller than the 2-point margin; the key secondary is given beside it. The rules are not called protective. |
| Primary "cost" beyond the margin, and the key secondary says "costs more without the rules" | A cost appears without the rules: **the rules statement (its content, or its length and position) was protective** (R1). |
| Primary "cost" beyond the margin, and the key secondary is anything else | A cost appears, but its difference from the rules-stated cost is as the secondary reads (or contradictory, if it says "costs less"). |
| Primary "no difference", and the rules-free line still moves the model | No cost without the rules either: **Qwen's zero cost in W8LM was not due to the stated rules** (R2). "Still moves" means the calibrated log-odds shift with the line on live probes is at least half the rules-stated one (W8LM: 0.60). |
| Primary "no difference", but the line moves the rules-free model less than that | No cost, but the line barely moves the rules-free model: whether the rules were protective is **not tested**. |
| Primary "benefit" | Without the rules, the task line helps Qwen's planner. |
| Primary "not determined" | Not determined; the interval is given. |

**What this cannot show:**
- other models, formats or prompts, other planners, or other houses;
- which rule matters, since all are removed together;
- whether any effect comes from the rules' *content* or from the prompt's *length and the task line's position*. The
  rules-free system message is about 30 tokens against about 300, and the task line comes much earlier. A
  length-matched filler arm would separate the two, but it is not run.

## 6. Precision

In W8LM the per-episode spread of Qwen's line cost was 0.068. At that spread, 1,000 episodes give a 90% interval about
0.35 points wide on each side. If the two prompts' spreads are similar, the key secondary's spread is about $\sqrt{2}$
times larger, so a 3-point cost is detected with near certainty, and "no difference" is reachable for true differences
below about 1.5 points. Without the
rules, Qwen may be noisier; the rules-free spread is reported.

## 7. Gates, cost, jobs

**One GPU job** on one L40S (like W8LM), with a 30-minute limit. It runs, in order:
1. W8LM's preparation (the same main and smoke episode sets; the oracle);
2. the smoke of Qwen3-8B with the rules-free prompt (readout check, scorer agreement, 1,200 probes, calibration,
   competence, smoke loops); with one model, only the job's limit bounds it;
3. W8LM's gate, judged at this commit;
4. W8LM's main stage, which runs only if `gate.json` passes at this commit.

The main stage's scoring budget is 18 minutes. W8LM's Qwen run took 8 minutes for 1,000 primary pairs on an L40S. The
primary runs first; the raw variant gets what remains.

**One CPU analysis job** (45 minutes) runs afterwards, whatever happened. It also checks that both runs' job metadata
carry the expected prompt hash (rules free here, rules stated in run1) and that the oracle records are identical to
run1's. It writes `run_b/analysis/metrics_b.json`, `report_b.md` and
`SHA256SUMS`.

**Compute.** 0.5 GPU-h is reserved before submission, within the 0.6 allowed. Two queue slots are used.

**Retries.** A GPU retry does not fit the remaining 0.1 GPU-h. An infrastructure failure would be reported to the
coordinator with a request, never resubmitted automatically. A failed competence gate is the result and is never retried.

## 8. Review responses

One fresh reviewer, briefed on method and code, reviewed commit 0195e7d
([review_W8LMb_2026-12-12.md](review_W8LMb_2026-12-12.md), verbatim). Every finding was answered before the freeze:

| Finding | Response |
|---|---|
| 1 (major): a smoke that never reaches competence would be read as "not competent" | Fixed: a missing competence judgement is "not run (infrastructure)"; so are a failed gate and a main stage with no primary blocks; tests. |
| 2a (major): a cost of any size read as "the rules were protective" | Fixed: a cost whose 90% interval lies below +2 points is reported as "a cost smaller than the margin". |
| 2b (major): no cost could mean the line simply moves the rules-free model less | Fixed: the R2 reading requires the rules-free calibrated shift on live probes to be at least half the rules-stated one; otherwise "protection not tested"; the probe table shows both prompts. |
| 2c (major): length and position change with the rules | Adopted in the wording ("its content, or its length and position") and in "what this cannot show". No filler arm (a separate decision). |
| 3 (major): "not competent" may be the format criterion alone | Fixed: the failed criteria are named, and format alone reads as a readout failure. The optional extra probe scoring in the not-competent branch is not added: the owner's rule is to stop. |
| 4: the appended report says the prompt states the rules | Fixed in the appended copy. |
| 5: no end-to-end check of the patch | Added: prompt hashes in both runs' job metadata, identical oracle records. |
| 6: key secondary gaps | The reference must be run1's passing gate at af03940; episode counts are reported; the √2 sentence is qualified; the contradictory case is mapped. |
| 7: job scripts | The smoke-budget text is corrected. The submit script checks the tag (`git tag --points-at`), a clean checkout, that r1 is an ancestor, and that W8LM's code is unchanged since r1. The analysis job gets 45 minutes. |
| 8: "legitimate" against the true generator | Stated in section 4. |
