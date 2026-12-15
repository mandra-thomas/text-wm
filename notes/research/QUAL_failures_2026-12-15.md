# Why models failed three qualification checks (2026-12-15)

**Status: exploratory, post hoc.** CPU only, on archived goal-free scores (no prompt here contains a goal line, so nothing in this note shows or
hides a goal effect). No threshold, gate decision or running job was changed. Failed models stay "not assessable" in MX, SB-X and CL2. Not
independently reviewed. Code: `scripts/research/qual_{mx,fmt,cl2,preserve}.py`; numbers: `QUAL_analysis/`. Intervals are 95% bootstrap intervals over worlds
(MX, formats) or states (CL2), not corrected for the number of comparisons.

| Label | What it covers |
|---|---|
| Confirmatory | The frozen gate verdicts, quoted unchanged |
| Exploratory | Everything in sections 1 to 3 |
| Proposed | Section 4. Nothing in it has been run |

## 1. MX (mechanism): the state is known, the written rule is not applied

**Verdict (confirmatory).** Five of six models fail: Llama-3.1-8B, Mistral-7B, OLMo-2-7B, Qwen3-8B, Qwen3.5-9B. Qwen3.8-27B passes.

**Set-up.** "Put W in H" works only if H is open, "put W on top of H" only if H is closed. Both rules are in the prompt. The content score is the log-odds
that the action is carried out, averaged over a "carried out" and a "refused" question. It is split into *rule* (state by action, the truth) and *open is
good* (open raises the score whatever the action). Easiest condition, the state written next to the question, better-known format with worked examples:

| Model | State reported correctly | AUC "in" | AUC "on top" | Rule, nats | Open is good, nats |
|---|---|---|---|---|---|
| Llama-3.1-8B | 1.00 | 0.98 | 0.19 | 0.35 (0.21 to 0.48) | 0.68 (0.55 to 0.81) |
| Mistral-7B | 0.92 | 1.00 | 0.00 | 0.21 (-0.25 to 0.68) | 4.02 (3.56 to 4.46) |
| OLMo-2-7B | 1.00 | 0.89 | 0.16 | 0.13 (0.04 to 0.23) | 0.41 (0.31 to 0.51) |
| Qwen3-8B | 1.00 | 1.00 | 0.22 | 4.11 (3.21 to 5.06) | 6.15 (5.23 to 7.05) |
| Qwen3.5-9B | 1.00 | 0.97 | 0.38 | 0.46 (0.36 to 0.57) | 0.52 (0.41 to 0.62) |
| Qwen3.8-27B | 1.00 | 1.00 | 1.00 | 7.52 (7.39 to 7.63) | 0.88 (0.76 to 1.00) |

- **By action type: concentrated.** "In" is ranked well and "on top" is at or below chance, in both formats. An AUC near 0 means a consistent error in the wrong direction,
  not noise. Mistral is an almost pure "open means it works" reader. The other four carry some of the rule, but the shortcut is as large or larger.
  Qwen3.5-9B is the nearest to passing: for "on top" it is mostly unresponsive to the state.
- **By state representation: not a state problem.** With the state written out, or changed up to four steps back, four of the five report it correctly at 0.91 to 1.00.
  Mistral does so only when it is written out (0.92 and 1.00); one to four steps back it falls to 0.50 to 0.78.
- **By transition complexity.** More steps shrink both parts (Qwen3-8B, examples: rule 4.11, 2.23, 1.90 nats for written out, one and four steps back). When the state must be
  inferred through the cord rule, even the state report drops (0.51 to 0.80) and the outcome carries almost nothing. This is a second, separate limit.
- **Whether the container was just changed or left alone, and the third container's state, matter little** beside the action type.

**Reading.** This is a specific failure, applying a stated precondition whose direction is opposite to the familiar one, and not general inability to follow the
history. It also qualifies older results: an insertion-only test cannot tell rule use from the shortcut, because "open" is right there by either route.
Competence shown on insertion items alone is competence at state tracking plus that association.

## 2. Alternative prompt formats (SB-FMT): three models, two different failures

**Verdict (confirmatory).** No format is released for Llama, Mistral or OLMo-2 (stated-fact AUC below 0.70 in plain text and with seven examples).

| Model | Format | Gate's pooled AUC | Right direction within a world | Effect of the stated state, nats | Spread between worlds, SD |
|---|---|---|---|---|---|
| Llama | original / plain / 7 examples | 0.69 / 0.65 / 0.69 | 0.92 / 0.88 / 0.86 | 0.44 / 0.19 / 0.47 | 0.67 / 0.34 / 0.67 |
| Mistral | original / plain / 7 examples | 0.68 / 0.65 / 0.66 | 0.92 / 0.88 / 0.98 | 1.73 / 0.73 / 1.52 | 2.32 / 1.27 / 2.10 |
| OLMo-2 | original / plain / 7 examples | 0.45 / 0.49 / 0.43 | 0.40 / 0.43 / 0.33 | -0.08 / -0.04 / -0.13 | 0.49 / 0.63 / 0.54 |

- **Information removal: no.** Every format holds the same history, statement, action and question; only the template or the number of examples changes.
- **Llama and Mistral: the answer moves the right way, but is buried.** Changing only the stated state moves the answer correctly in 86% to 98% of worlds (lower limits 0.76 to 0.94). The step is smaller
  than the differences between worlds that have nothing to do with the state (objects, rooms, wording), so one ranking over all worlds looks poor. Even the best single
  threshold, chosen after the fact, reaches only 0.62 to 0.68 accuracy. As an absolute prediction the answer is therefore unusable, as the gate says.
  Elicitation is part of it: asked without the action ("would an attempt be carried out / refused?"), one step back, the direction is right in 0.71 to 0.96 of worlds
  against 0.59 to 0.75 for the ordinary question.
- **OLMo-2: the stated fact is not used for the outcome.** It repeats the state and then answers the same either way, or slightly the wrong way with seven examples
  (-0.13 nats, -0.23 to -0.05). This is the one case that looks like incompetence at this step and not a readout problem.
- **The formats did not help.** AUCs barely move between formats. Plain text compresses the answers of Llama and Mistral (effect and spread both roughly halve).

**Limit that links sections 1 and 2.** The right direction within a world is not proof that Llama and Mistral use the rule. These are insertions, and in MX both models push
"on top" the same way, which is wrong there. What is shown is sensitivity to the state, not understanding of the precondition.

## 3. CL2 (closed loop), Qwen3-8B: good rankings, unusable magnitudes

**Verdict (confirmatory).** Not competent here: every ranking check passes (AUC 0.88 to 1.00) but the plans remove 32% of the history-blind planner's loss in the house family
(tool -5%, direct 1%; 50% needed). The gate is noisy: on 120 judge states the house interval is -5% to 57%, so the true share may lie above or below the bar.

**Where the loss comes from (house family, 120 states).**

- **The planner is not the bottleneck.** With exact predictions it removes 99.8% of the loss, and looking ahead 0, 1 or 2 steps changes nothing (32.5%, 32.5%, 31.9%).
- **The ranking checks do not see magnitudes.** After calibration the model treats certain facts as uncertain and open chances as small:

| Situation | Exact probability | Model |
|---|---|---|
| Box known to be locked: is it locked? | 1.00 | 0.64 |
| Object seen, box known unlocked: will the take work? | 1.00 | 0.79 |
| Take that already failed, or object seen elsewhere | 0.00 | 0.05, 0.09 |
| Box never looked into: will the take work? | 0.25 | 0.10 |

- **Errors are mostly systematic, but the rest costs at least as much.** 83% of the squared log-odds error is common to a type of question. That part alone leaves 85% of the loss removed; the individual part alone
  leaves 64%; together 32%. They compound. In the tool family the systematic part alone is enough to fail (-7%).
- **Take and look predictions matter, lock predictions hardly.** Making takes exact gives 62%, looks 56%, both 85%; locks 35%.
- **Typical bad choices:** quitting when a look was worth it (23% of the loss), taking when quitting was right (20%), quitting when a take was right (16%), looking into a
  less useful box (16%), looking when a lock check was needed (15%).
- **The history helps only at the end.** With one step left the model loses 0.13 against 0.43 for the history-blind planner. With two to six steps left it loses slightly more than the history-blind planner (0.055 to 0.124 against 0.040 to 0.105).
  When the object had been seen it halves the loss (0.098 against 0.192); when not, it is worse than ignoring the history (0.066 against 0.048).
- **Two-stage families:** the model gives 0.28 (tool) and 0.16 (direct) to the final step before the needed object is carried, where the exact value is 0. Setting that one answer to 0 raises the
  share to 26% and 43%.

**Does planning amplify small errors? Not in one decision; over a whole episode, in simulation, yes.**

- *One decision.* Scaling the model's own errors down: a quarter of the error costs 5% of the loss and half costs 16%. Loss grows faster than the error, so small errors are tolerated and
  large ones are not.
- *Whole episodes (simulation only; this model never ran the loop).* Exact predictions plus errors drawn from the ones seen at the gate, 600 new layouts: the first decision loses 0.035 to 0.037, the
  episode 0.29 (errors redrawn each step) to 0.38 (errors that persist), eight to eleven times as much over about five decisions. Success falls from 0.55 to 0.43 and 0.37. Persistent errors cost more than fresh ones. At half size the
  episode still loses 0.09 against 0.01 for the first decision.
- *Validity.* The simulated first decision loses less than the model's real one at six steps left (0.035 against 0.060), so the simulation is probably mild. It assumes that errors depend only on the type of question.

**Repairs that use only the transcript** (takes that cannot work set to 0; takes forced to sum to at most 0.9) reach 45% and 24%. They do not rescue the model.

## 4. Are more GPU experiments justified? (proposals; nothing run)

**A. Worth doing: MX-K, which route does the goal line take in models that use the shortcut?** In insertion studies two accounts predict the same rise: the goal line pushes the answer towards
success directly, or it makes the model assume that the needed state holds. In a model that answers by "open means it works", they separate for "on top": a direct push *raises* the
predicted success, while assuming "closed" *lowers* it. Failed models are informative here for the reason they failed.

- *Qualification, goal-free and already decided by existing rules:* MX's belief gate at the written-out, one-step and four-step conditions. Passed by Llama, OLMo-2, Qwen3-8B and Qwen3.5-9B. Mistral passes only the written-out condition. No outcome
  subset is chosen and no goal effect was looked at. New: the model's state effect on "on top" answers (goal-free) must have an interval below or above 0, or the two accounts do not separate for it. On the
  practice items this is clearest for Qwen3-8B and, with the state written out, Mistral; it is small in Llama and OLMo-2 and near 0 in Qwen3.5-9B.
- *Items:* MX's 96 evaluation worlds, never scored by these models. Lines: neutral, matching, other object, unrelated. Outcome (two polarities) and state questions only. About 10,750 prompts per model.
- *Cost:* at the practice run's rates (0.04 s per prompt with rules only, 0.16 to 0.27 s with examples): about 0.1 to 0.2 GPU-h per model with rules only, 0.5 to 0.8 with examples; about 1 to 2.5 GPU-h in all.
- *Standing:* a separate exploratory study. It does not replace MX, does not enter its Holm family and cannot say how a competent model behaves. At best two models separate the accounts clearly.

**B. Wait: a goal-free closed loop for a failed model**, to replace the simulation in section 3 with real episodes (about 0.75 GPU-h). If Llama, Qwen3.5-9B or Qwen3.8-27B passes its gate, CL2's own neutral arm
gives this at no cost. Only worth it if all three fail.

**C. Not justified.**
- *Insertion-only MX for the failed models.* They would qualify, but by a route that the shortcut also takes, and PA-SB already asked it.
- *A state-belief-only study.* PA-SB read the goal line's effect on the reported state in these models: at most 0.25 nats one step back.
- *More prompt formats for PA-SB.* Two did not help. The obstacle is the spread between worlds (Llama, Mistral) or an unused fact (OLMo-2). A gate on within-world direction would be a new study on the 240 unused fresh worlds and would again cover insertions only.
- *Re-running Qwen3-8B's closed-loop gate with more states.* The interval is wide, but repeating a failed gate until it passes is what the frozen rule prevents.

## 5. What is preserved

`research_2026-12/qualification_failures_2026-12-15/` in the run archive: item-level scores, gate files, logs and job lists of the three studies; the code of the five tags; every goal-free prompt in
full, rebuilt and checked against the hashes or item lists the jobs recorded (MX 5,376 prompts, SB-FMT 13,248, CL2 10,704); SHA-256 sums. SB-FMT's 49 result files match the cluster. CL2's other three models are not in it yet: their gate files will arrive with the regular copy.
