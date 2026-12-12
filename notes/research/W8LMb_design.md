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

**Key secondary.** The rules-free line cost minus W8LM's rules-stated line cost (run1, at the r1 tag), paired on the same
episodes by their specification hashes:

$$d_{i} = c^{\text{free}}_{i} - c^{\text{stated}}_{i}.$$

It uses a paired t, two-sided at 0.05 (one secondary, no correction), with the same margin. The readings are: a
difference (the line costs more or less without the rules); no difference (the 90% interval inside ±2 points); not
determined; or not computed.

**Also reported, as in W8LM.** The route decomposition, the requirement-4 classes and contrast with the model's own
legitimate-use null, the raw-score variant (up to 500 episodes, as time allows), each condition's cost against the oracle,
and the probe-level line effect on the same probes (nats, $d_z$, probability shift, decisions changed, and the
calibrated, legitimate and excess shifts on the planner's scale). The rules-free model is not told the 0.9 rule, so its
"legitimate" shift is the shift the true generator justifies, not one the prompt states.

## 5. Outcome to interpretation (fixed now)

| Result | Reading |
|---|---|
| Not competent | Without stated rules Qwen3-8B is not a competent world model here; no closed loop; stop. |
| Primary "cost", key secondary "costs more without the rules" | A cost appears without the rules: the stated rules were protective (R1). |
| Primary "cost", key secondary not a difference | A cost appears, but its difference from the rules-stated cost is not established; reported as such. |
| Primary "no difference" | No cost without the rules either: Qwen's zero cost in W8LM was not due to the stated rules (R2). |
| Primary "benefit" | Without the rules, the task line helps Qwen's planner. |
| Primary "not determined" | Not determined; the interval is given. |

**What this cannot show:** other models or formats, other prompts, other planners or houses. It cannot say which rule
matters: all are removed together.

## 6. Precision

In W8LM the per-episode spread of Qwen's line cost was 0.068. At that spread, 1,000 episodes give a 90% interval about
0.35 points wide on each side. The key secondary's spread is at most about $\sqrt{2}$ times larger, so a 3-point cost is
detected with near certainty, and "no difference" is reachable for true differences below about 1.5 points. Without the
rules, Qwen may be noisier; the rules-free spread is reported.

## 7. Gates, cost, jobs

**One GPU job** on one L40S (like W8LM), with a 30-minute limit. It runs, in order:
1. W8LM's preparation (the same main and smoke episode sets; the oracle);
2. the smoke of Qwen3-8B with the rules-free prompt (readout check, scorer agreement, 1,200 probes, calibration,
   competence, smoke loops), with a 10-minute smoke budget;
3. W8LM's gate, judged at this commit;
4. W8LM's main stage, which runs only if `gate.json` passes at this commit.

The main stage's scoring budget is 18 minutes. W8LM's Qwen run took 8 minutes for 1,000 primary pairs on an L40S. The
primary runs first; the raw variant gets what remains.

**One CPU analysis job** runs afterwards, whatever happened. It writes `run_b/analysis/metrics_b.json`, `report_b.md` and
`SHA256SUMS`.

**Compute.** 0.5 GPU-h is reserved before submission, within the 0.6 allowed. Two queue slots are used.

**Retries.** A GPU retry does not fit the remaining 0.1 GPU-h. An infrastructure failure would be reported to the
coordinator with a request, never resubmitted automatically. A failed competence gate is the result and is never retried.

## 8. Review responses

(Filled after the fresh review.)
