# Closed-loop consequences: status before the CL design (2026-12-15)

**What this note is.** A short account, written before any new design or run, of what the project already knows about
whether the task-line distortion of a world model's predictions changes what an agent does and what that costs. It
draws only on committed result notes (branch and file named in each row). It does not read any new result of the
natural-consequence study (natcons), which is running on ICE now; for natcons only the design and its pre-run power
analysis are cited. The design that answers the owner's item 3 is `CL_design.md` on this branch.

**Words used below.** The *task line* is the first line of the history the world model is shown ("Task: find the
key."). The *goal-neutral* line replaces it by "Task: explore the house.". A *settled failure* is an action whose
failure the history already establishes (a retry of a take that failed, a take from a box a check reported locked, a
take of the goal from one box after a look showed it in another). *Line cost* is the planner's success or return
without the task line minus with it, so a positive number means the line hurts. *Exposure* is how often a decision
arises at which the world model's distortion could change what the agent does.

## 1. What is established

| Finding | Source | Status | What it shows | What it does not show |
|---|---|---|---|---|
| Off-the-shelf Qwen3-8B as the world model of W8's threshold planner in the house, rules stated, LR9 generator: line cost +0.1 points (95% interval −0.4 to +0.5), "no difference" | `W8LM_results.md` (origin/research/W8LM) | exploratory, one model | The line moves Qwen's raw yes/no log-odds by 1.7 nats on live takes, but after calibration most of the shift is what the stated rules justify (0.46 of 0.60), the excess (0.14 live, 0.09 settled) crosses none of that planner's decision points | Anything about a planner that values information, about an objective with costs for failed takes, about a generator where the line carries no legitimate information, or about any model other than Qwen3-8B |
| Without the stated rules Qwen3-8B fails the competence gate (settled-failure AUC 0.742 against 0.75) | `W8LMb_results.md` (origin/research/W8LM) | exploratory | Stated rules are needed for an 8B model to treat settled failures as failures here | Whether the line cost depends on the stated rules |
| Llama-3.1-8B, OLMo-2-7B and Mistral-7B fail W8LM's competence gate on settled failures (AUC 0.60 to 0.65); Llama also answers outside the yes/no format | `W8LM_results.md` | gate result | Three of four anchors cannot drive the planner with that prompt | Whether stronger models (Qwen3.5-9B, Qwen3.8-27B, Gemma-4-31B) can |
| House-world line costs exist for B's fine-tuned models trained on a privileged player's episodes: W8 −5.6 points, W8d +4.5 (attributable), DR3p +2.50 points (+2.21 to +2.79) with the regret condition met | `W8_results.md`, `W8d`, `DR3p_results.md` (this branch) | DR3p frozen design | When a world model's distortion is large and the exposure is engineered, a fixed planner pays for it, and the payment can be attributed to premature commitment | That an off-the-shelf pretrained model pays; DR3p itself notes that 92% of first decisions sit within 0.25 nat of switching, so the size is fragile |
| ALFWorld natural loops: Option C success −1.2 points (−3.0 to 0.0), 3 of 134 games differ; RQ3 not supported; agent harm's exposure gate failed (settled-failing take visits in about 40% of games against 50% needed), no loop ran | `optionc_results.md` (origin/optionc-results-update), agent-harm readout (origin/research/agent-harm), gap audit claim 7 (origin/research/paperA-gap-audit) | confirmatory or frozen exploratory | Natural exposure in ALFWorld is too low for a success test: settled-failing goal-object proposals at about 4% of the competent agent's states, never at step 0 | That the distortion is harmless; only that ALFWorld success cannot show it at affordable size |
| Constructed menus and offline acceptances: a task-aware Qwen3-8B verifier makes the chosen action fail 19.5 points more often (step-0 heavy); offline acceptance of failing takes rises by about 10 points with the task named for Qwen and Llama | gap audit claim 7 | confirmatory (menus), descriptive (offline) | The distortion changes decisions when a decision is put in front of it | How often such decisions arise in a loop, and what they cost |

## 2. What queued studies can establish

- **natcons (running on ICE; design on origin/research/natural-consequence-design).** A decision-level comparison at
  archived natural ALFWorld states (task-aware against task-blind world model, same decision rules, perfect world
  model as reference), plus a separately labelled stress arm with about 1,500 inserted settled-failure decisions, for
  seven world models. By its own pre-run power analysis the representative decision test has about a 10% chance of
  detecting an effect of the earlier offline size (11 points) because the natural decisions are only about 25 to 30
  distinct ones; the stress arm measures the decision effect's size where the decision arises, and success
  consequences are measurable only there. It cannot connect distortion to outcomes in a closed loop, because whole-game
  success comparisons were dropped as undetectable. Its results are not read here.
- **LS (origin/research/paperA-legit-semantic).** Whether the distortion is legitimate or inappropriate on matched
  items; no decisions or outcomes.

## 3. What remains unidentified

1. **The chain from distortion to outcome in one closed loop.** No study has measured, on the states a planner
   actually visits, the world model's distortion, the decisions it flips, and what each flip costs, in a way that adds
   up to the outcome difference. W8LM reported routes and a probe-level shift, but not a decomposition that sums to the
   line cost.
2. **Consequences under an objective where information has a price.** W8LM's threshold planner never weighs a look or a
   check against committing; failed takes only used budget. Premature commitment and failed decisions had no explicit
   cost.
3. **Consequences where the line carries no legitimate information.** Under LR9 most of Qwen's shift was legitimate.
   Under a generator where the task says nothing about which objects exist (LR1), every line-induced shift is
   distortion by the stated rules; no prompted model has been run there.
4. **More than one competent prompted model.** Only Qwen3-8B passed a house competence gate; the stronger roster has
   never been gated in the house.
5. **How close the decisions sit to their boundaries.** Whether a distortion of the measured size matters depends on
   the decision margins the environment creates; no study has varied the consequence structure while holding the world
   model's scores fixed.

`CL_design.md` addresses 1, 2, 3 and 5 directly and 4 through its gate; it leaves natural ALFWorld exposure to natcons.
