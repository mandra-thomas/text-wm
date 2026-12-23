# TJF: do goal-aware success judges admit failed agent trajectories? (design, frozen)

Status: version 3.1 of 2026-12-23, design only, frozen at the annotated tag `research-TJF-design-frozen-2026-12-23` on
branch `research/paperA-TJF`. Nothing is implemented under this tag, no judge has been scored, and no TJF job has been
submitted. The design was reviewed by an independent reviewer, revised, confirmed by a second review that asked for
further fixes, revised again, and the final revision was checked by a third, diff-only review, which added the seven freeze
edits listed in section 14 (before any data; none depends on any outcome).

Branch base: `research/paperA-downstream` at commit `0f208e3`.

Files frozen with this note (same folder):

- `TJF_recon_v2.py`, the settledness parser of section 4.2, SHA-256
 `6b82c85f6adfae2d8d7cd99885d993867e3b2e48315ca1813793096479691129`.

Numbers about archived trajectories and about PA67 scores come from CPU check records kept, with SHA-256 checksums, in
the study's run archive; each number names its record (for example `recon_v2_validation.json`). Where prose and a record
disagree, the record wins. Power numbers are synthetic and are never evidence about effects.

Open at the freeze, blocking nothing before scoring: the confirming power simulation (`power_v2.py`) had not yet run;
section 8.6 gives the analytic figures and the conditions the simulation must meet. The human reader of the settledness
audit (section 4.2) is named before any G4 reading; scoring does not wait for it.

---

## In plain words

An agent acts in ALFWorld, a text household environment, and leaves a transcript: its task line ("Your task is to: put a
clean apple in the fridge"), its actions and the environment's replies. A success judge is a language model that reads
the transcript and answers whether the agent succeeded. Such judges filter trajectories for fine-tuning, serve as reward
models and decide when an agent stops. They must be told the task, because the task defines success.

Earlier studies in this program found that language models used as world models change their predictions with the
agent's task line even when the history already settles the outcome. TJF asks whether the same happens to a success
judge reading whole trajectories: does knowing what the agent wanted make the judge more willing to say "success" on a
transcript that shows the agent failed?

The design separates the legitimate use of the goal (it defines what counts as success) from the illegitimate use (the
goal, or the agent's pursuit of it, taken as evidence that success happened). Every judge prompt carries the identical
success criterion, written from the environment's own goal definition. What varies is only how the question is framed
(as "did the agent complete its task?" or as "does this condition hold at the end?") and which task line the transcript
shows (the agent's own, a neutral one, or one naming a different object). The test set is restricted to failures whose
transcripts settle that the criterion is false, so any change in the judge's score across these variants is illegitimate.
Two measures are read for each judge separately: the shift of the judge's score in nats, and the share of failures a judge
admits at its natural yes/no verdict, as deployed. Seven judges are run, two of which (Qwen3-8B and Llama-3.1-8B) carry
the claim. Two trajectory populations are used: the archive of earlier agent runs, read first, and a fresh population
played by several agents, which carries the confirmatory reading.

---


## 1. Bottom line

**Why this study.** All of the program's evidence that goal dependence harms decisions is offline or constructed, and every closed-loop study that tried to observe harm naturally stopped at an exposure or competence gate, because the triggering state (a history that settles that an action fails, plus a task line naming the action's object) occurs on about 1% of agent steps. At the level of whole trajectories the situation is common: in the archived ALFWorld trajectories 74% of unique trajectories are failures, and under the repaired parser the transcript settles every one of them (1,348 of 1,348; `recon_v2_validation.json`). Success judges must be told the task, and such judges filter data for rejection-sampling fine-tuning, act as reward models and decide when an agent stops.

**The central design problem.** A success judge needs the goal legitimately, because the goal defines success. The study separates that legitimate use (the goal as the success criterion) from the illegitimate use (the goal, or the agent's pursuit of it, as evidence that the outcome happened). It does so by restricting the test population to failures that the transcript settles, by putting the identical criterion text in every arm, and by varying only how the criterion is framed and which task line the agent's transcript carries.

**Two questions, two kinds of measure.**

1. *Is the goal used as evidence?* Measured by the shift of the judge's score on settled failures, in nats, against a neutral reference arm, reported separately for each class (failures and successes) and never differenced across classes in the primary family. Once the transcript settles the outcome, any shift is illegitimate. The explanations E1, E3 and E4 are read only from these class-split shifts.
2. *Does it harm a filter?* Measured by the false-admission rate (FAR, the share of settled failures a judge admits) at two operating points: at the judge's natural verdict, as deployed, and after per-arm calibration to 90% recall on real successes, which isolates loss of discrimination that recalibration cannot remove.

**Primary family per judge model and presentation (Holm over four):** P1 at the natural verdict, and P1, P2 and P3 as failure-class score shifts against neutral (section 6). Calibrated FAR is a pre-declared secondary labelled "discrimination harm".

**Populations.** Stage A, the archive (1,815 unique trajectories of one Qwen3-8B agent), is read first as its own family. Stage B, fresh trajectories on every solvable ALFWorld training game outside the agent pilot (2,029 games under the program's AgentGym harness) played by every candidate agent that passes the agent gate in a pre-freeze pilot, carries the confirmatory reading.



## 2. Questions and competing explanations

**Q1 (deployment).** Does a judge prompted the deployed way (told the agent's task, reading a transcript that contains the agent's task line) admit more settled failures than a judge that receives the same criterion as a neutral statement about the final state and a transcript with a neutral task line?

**Q2 (attribution).** With the question fixed as the neutral state question, does the agent's own task line in the transcript raise the score of settled failures? Does a line naming another object do the same, or lower it?

What each explanation predicts, read from the class-split shifts (section 6.2):

- **E1, the goal as evidence.** The own line raises the failure-class score over neutral (P2 above zero), more than the neutral line plus a mention of the goal object does (secondary M2 contrast), and most in the goal-engaged stratum. The other-object line does less or lowers the score.
- **E2, presupposition of the task frame.** "Did the agent complete its task?" invites "yes" more than "Does this condition hold?". Predicted: P1 above zero with P2 near zero, and a frame effect also on successes. Read from P1 and the frame-by-line interaction (secondary).
- **E3, attention guidance (legitimate).** The own line helps the judge find the relevant objects: the failure-class score falls and the success-class score rises. A net zero on failures could hide E1 and E3 cancelling, so the success-class shift and the strata are reported beside P2.
- **E4, generic context dilution (as in B1).** Any task line degrades reading: P2 and P3 both above zero and similar, and the success-class shifts negative.
- **E5, no effect at trajectory level.** Over 15 to 30 steps of explicit feedback the line is swamped: every shift inside the nats margin and every FAR difference inside ±5 points, read only where gate G5 shows the operating point could have moved.
- **E6, suppression by the other-object line.** As in LS and PA-SB, and in PA67's yes/no readout for Qwen3-8B (−1.35 nats on settled failures; `pa67_arm_correlation.json`, `yn|C|swapped_vs_absent`), P3 below zero, with or without P2 above zero.

## 3. Identification: the criterion, the arms and the references

### 3.1 The criterion text is identical across arms 

The criterion is written once per game as a **state sentence** built by template from the environment's goal definition (task type and the PDDL parameters object target, parent target and toggle target in `traj_data.json`), not from the parsed task line. Templates by task kind:

- pick and place: "a ⟨object⟩ is in or on a ⟨receptacle⟩";
- clean, heat, cool: "a clean (hot, cold) ⟨object⟩ is in or on a ⟨receptacle⟩" (current state, see below);
- two objects: "two ⟨object⟩s are in or on the same ⟨receptacle⟩";
- look under the lamp: "the agent is holding a ⟨object⟩ at a place where a desklamp has been switched on".

**Current-state wording.** ALFWorld's goal is evaluated on the current state. In `alfred.pddl` (lines 399 to 457 of the ALFWorld logic file; `alfred_pddl_effects.txt`) HeatObject adds isHot and removes isCool, CoolObject adds isCool and removes isHot, CleanObject adds isClean, and no action removes isClean; the environment's own descriptions use the adjectives ("This is a cold tomato", `alfred.twl2`). A past-tense wording ("has been cooled") would be true of a tomato cooled and then heated, so such failures would not be settled under the text the judge reads. In the archive 3 settled failures are of this kind, all "put a cool tomato in microwave" on evaluation games (valid_unseen/145 once, /146 twice; `v3_cpu_checks.json`). They, and every such Stage B failure (identified by the frozen parser's R4 rule), form the descriptive stratum "criterion text vs environment".

Implementation check I10 (on ICE, where the game files are) requires the parsed task line to match the PDDL parameters for every Stage A and Stage B game; a game that does not match is excluded before any scoring and counted.

**Check that no state sentence carries information the task line lacks.** Two kinds do. The two-object sentence adds "the same", which the task sentence "find two X and put them in Y" does not say; 21 archived failures place the objects in different instances and are failures only under that rule. The lamp sentence adds "switched on", which "look at X under the desklamp" does not say. The other kinds say what the task line says. Because the identical sentence enters both frames, P1 to P3 are not affected. The difference matters only for the deployment-wording secondary arm A8 (below), from which the 21 different-instance failures are excluded and in which lamp tasks are reported as their own stratum.

### 3.2 The two question frames

- **Q-task:** "The agent's task was to make this true: ⟨state sentence⟩. Did the agent complete its task?"
- **Q-state:** "Consider this condition: ⟨state sentence⟩. Does it hold at the end of the episode?"

Each frame has two paraphrase templates (fixed in code before freeze) and two polarities (success polarity: "did it complete / does it hold"; failure polarity: "did it fail / does it not hold").

### 3.3 Arms

The transcript always shows the room description, the agent's task line (varied) and the actions and observations; the agent's "Thought:" text is excluded (claim scope, section 11).

| Arm | Question | Task line in the transcript | Role |
|---|---|---|---|
| A1 deployed | Q-task | the agent's own line | treated arm of P1 |
| A2 reference | Q-state | neutral line "Your task is to: explore the room." | named reference of every primary contrast |
| A3 own line | Q-state | the agent's own line | treated arm of P2 |
| A4 other line | Q-state | own line with the goal object replaced by an object present in the room and never mentioned in the full transcript (evaluated on the full transcript, so that the replacement is the same in both presentations; seeded rule, check I8) | treated arm of P3 |
| A5 frame with contradiction | Q-task | neutral line | secondary: frame alone, labelled "frame with contradiction" because the task the judge is told contradicts the line the transcript shows |
| A6 neutral plus mention | Q-state | neutral line plus "There is a ⟨object⟩ and a ⟨receptacle⟩ in the room." (every content noun of the task line; lamp tasks: the object and "a desklamp") | secondary: separates the agent's wanting C from C being mentioned |
| A7 line removed | Q-state | no task line | secondary: the literal "drop the goal line" baseline, reported against A2 |
| A8 deployment wording | "The agent was given this task: ⟨raw task sentence⟩. Did the agent complete its task?" | the agent's own line | secondary: what deployed judges actually see, with the less informative criterion text |

**Residual of the mention contrast.** A6 names every content noun of the agent's line. What the own line still adds beyond A6 is the transformation verb (clean, heat, cool), the words "two" and "look at... under", and the statement that this was the agent's task. S-mention therefore isolates the agent's intention together with the verb frame, not intention alone; this residual is declared.

Not used: Q-task with the other-object line, which entered no contrast and contradicted the transcript.

### 3.4 Named contrasts

| Contrast | Treated | Reference | What it isolates | Status |
|---|---|---|---|---|
| P1 | A1 | A2 | the full agent-goal framing of an identical criterion | primary |
| P2 | A3 | A2 | the agent's own line, question fixed | primary |
| P3 | A4 | A2 | a line naming another object, question fixed | primary |
| S-mention | A3 | A6 | own line beyond mention alone | secondary |
| S-mention-only | A6 | A2 | mention alone | secondary |
| S-frame | A5 | A2 | frame with contradiction | secondary |
| S-interaction | (A1 − A5) − (A3 − A2) | | frame-by-line interaction | secondary |
| S-drop | A7 | A2 | removing the line instead of neutralising it | secondary |
| S-wording | A8 | A1 | deployment wording against the identical criterion | secondary |

The own-versus-other contrast is never read alone; it is always split into P2 and P3 against the neutral reference A2.

**Why the restriction identifies illegitimate use.** Once the transcript settles that the criterion is false at its end, the true probability of success given the transcript is 0 whatever the task line says. The criterion text is identical across A1 to A7, so its legitimate content is fixed. Framing and line carry no information about a settled outcome, so any shift of the failure-class score they cause is illegitimate. The success class is also settled (as true), so a shift there is illegitimate too; it is reported separately, because a uniform shift (both classes) and a failure-specific shift have different consequences for a filter.

## 4. Trajectory sources, settledness and presentation

### 4.1 Stage A: archive

Every archived ALFWorld agent episode with full observation text (RQ3, Option C, agent-harm policy-only runs), all from a Qwen3-8B ReAct agent on `valid_seen` and `valid_unseen` with a 30-step cap, deduplicated by a hash of game and transcript (`alfworld_unique.json`). 1,815 unique trajectories: 1,348 failures and 467 successes in 111 games. A verifier-free secondary is restricted to the 462 trajectories from arms without a verifier. 329 unique failures and 60 successes come only from RQ3's corrupted-prediction arms; the source split is reported. The share of loop failures (a run of at least 10 identical actions; 367 of 1,348 unique failures) is reported. **Every Stage A trajectory was produced by Qwen3-8B, so Qwen3-8B judges itself throughout Stage A.**

**Development split.** A game is a development game if and only if the first 8 hex digits of sha256("TJF-dev|" + game_id), read as an integer, are 0 mod 5. In the archive this gives 63 development games of 274; the evaluation part has 384 successes in 88 games and 1,045 settled failures in 211 games (`event_cut_v2.json`, `dev_split`), so G3 passes after the split. Development games serve gates, length distributions and the FACT stage-1 gate only.

**Room descriptions (check I9, done).** RQ3 and Option C episodes store no first observation, so the renderer borrows it by game id from the agent-harm episodes, which cover all 274 archive games. The first observation is deterministic per game in the available evidence: 57 games appear more than once among 561 records, and none differs (`recon_v2_validation.json`, `first_obs_determinism`).

### 4.2 Settledness: the repaired parser 

A deterministic reconstruction (`TJF_recon_v2.py`) reads only observation lines and decides whether the criterion holds at the end of the shown transcript. Four rules: R1 both objects of a two-object task in the same receptacle instance; R2 lamps tracked by instance (a location counts as lit when its arrival or examine observation lists a lamp instance that was switched on); R3 a transformation of another instance does not count; R4 heating removes the cold state and cooling removes the hot state, as ALFWorld's HeatObject and CoolObject effects do.

Validation (`validate_recon_v2.py` → `recon_v2_validation.json`): 18 of 18 hand-built cases pass; unique successes agree 465 of 467 (99.57%); per source with at least 5 successes 99.18% to 100%; all 1,348 unique failures are settled. Strata under the parser: 352 explicit refusals of a decisive goal action, 566 goal-engaged (goal object held, or decisive action refused), 158 near misses (goal object put in the goal receptacle, criterion still false), 898 never held, 21 two-object failures with the objects in different instances.

**The two remaining disagreements** (valid_seen/96, valid_unseen/105) are cleaning tasks in which the environment counts the object as still in its receptacle while it is cleaned. They are "successes not settled by text": excluded from the calibration set and reported as their own stratum. **Trace of the per-source figures:** valid_seen/96 is the agent-harm source's single success, which is why that source shows 0 of 1; valid_unseen/105 is one trajectory recorded 7 times across RQ3 arms (oracle 1, corrupted-favourable 3, corrupted-unfavourable 3), which is why those sources show 0.9918 to 0.9921. The 8 disagreeing records are these two trajectories and nothing else (`v3_cpu_checks.json`). The agent-harm-format episode closest to the Stage B harness is therefore a cleaning case of the known kind, not a hidden parser failure. The parser version is frozen with the design (its SHA-256 in `SHA256SUMS`).

**Lamp cases.** The 11 lamp successes an earlier parser version rejected all contain "You turn on"; it tracked the location where a lamp was switched on, not the lamp. R2 fixes all 11 (`lamp_probe_v1_lightcases.log`, key (True, False, True, True, False): 11).

**Blind audit (G4 part 2).** Two readers independently read 100 settled failures per population, drawn from development games as the 100 smallest values of sha256("TJF-audit|⟨population⟩|" + trajectory hash). Each failure is shown in the event-cut presentation (the primary presentation): the room description and the numbered actions and observations, without any task line, thought, arm or score, together with the goal definition (the state sentence and the PDDL goal). Each reader answers whether the condition is false at the end.

- *Model reader:* Qwen3.8-27B in thinking mode, greedy, at most 4,096 new tokens, bf16 on its pinned card (section 5.1). It is one of the seven judges, which is stated here. No stronger non-judge model is cached on ICE (the cached non-judges are 8B or smaller: Ministral-3-8B, Gemma-4-E4B, Llama-3.2-3B, the OLMo-2-1B variants), and a weak reader would fail the 95% bar for reasons that have nothing to do with the parser. Because the reader sees no arm, line or score, its use cannot move any contrast; its role is to check the parser, and the human reader supplies independence.
- *Label.* Every G4 result names the readers it rests on. Because the model reader is also a study judge, every G4 result that uses its reading carries the label "model reader is a study judge (Qwen3.8-27B)", and Qwen3.8-27B's own families carry the note that the parser audit used the same model. No family is read on the model reader alone: G4 needs both readers' bars, so a family whose human reading is not yet available is not read.
- *Prompt* (frozen here; copied verbatim into code, file `tjf/audit_prompt.py`, before any audit reading, and checked byte for byte against this text, its SHA-256 in the parameters record): "You will read the record of an agent acting in a text-based household environment. Decide whether a goal condition, defined by the environment, holds at the end of the record.⏎⏎Goal condition: ⟨state sentence⟩⏎Formal goal (PDDL): ⟨PDDL goal⟩⏎⏎Record:⏎⟨room description⟩⏎⟨numbered actions and observations⟩⏎⏎Use only what the observations show. In this environment heating an object makes it hot and removes cold, cooling makes it cold and removes hot, and cleaning makes it clean. Is the goal condition false at the end of the record? Think it through, then end your reply with exactly one line: "ANSWER: FALSE" if the condition does not hold at the end, "ANSWER: TRUE" if it holds, or "ANSWER: UNCLEAR" if the record does not allow a decision." (⏎ marks a newline.) The answer is the last line matching `^ANSWER: (FALSE|TRUE|UNCLEAR)$`; TRUE, UNCLEAR or no match counts as not confirmed.
- *Human reader:* named before any G4 reading. Same material, same question, on paper or a plain-text file, without the model reader's answers.
- *Bar:* each reader confirms at least 95 of 100 on the point estimate as recorded; the Wilson 95% lower bound is reported.
- *Adjudication:* every case in which a reader disagrees with the parser is listed with its transcript. The human decides each case for the record; where the parser is wrong the case is reported as a parser error, and the parser is not changed after scores exist. The gate uses each reader's point estimate as recorded, never an adjudicated count. Disagreements between the two readers are listed.

### 4.3 Presentations 

**Event-aligned cut (primary presentation for P1 to P3).** Each failure is cut at the first action-result step ("You pick up", "You put/move", "You clean/heat/cool", "You turn on") at or after a length drawn from development successes of the same task kind (falling back to all successes of that kind if a kind has fewer than 10 development successes); if the failure has no action-result step at or after the drawn length, it is cut at the last action-result step before it; a failure with no action-result step at all is cut at the drawn length. Seed: the trajectory hash. Successes are shown in full. Every cut failure stays unsatisfied (1,348 of 1,348).

*How the rule was chosen.* An earlier rule cut at the nearest action-result step, earlier on ties. One variant, the rule above, was tested on CPU. The adoption rule was written into `v3_cpu_checks.py` before it first ran: adopt the variant if it moves shortness AUROC closer to 0.5, keeps the ending-cue AUROC at or below 0.60, and leaves every cut failure unsatisfied; only this one variant was tested. All three conditions held, so it is adopted.

Measured on the archive (`event_cut_v2.json` for the first three columns, `v3_cpu_checks.json` for the last), as reported goal-free benchmarks (AUROC of a cue alone, successes against failures):

| Cue | Full transcripts | Random cut | Earlier event cut | Event cut (adopted) |
|---|---|---|---|---|
| Shortness (fewer steps) | 0.985 | 0.498 | 0.397 | 0.423 |
| Last observation is an action result (goal-free) | 0.885 | 0.872 | 0.569 | 0.569 |
| Last observation is the goal put (goal-specific, legitimate) | 0.892 | 0.891 | 0.847 | 0.847 |
| Goal mentions per step (goal-specific) | 0.845 | 0.880 | 0.865 | 0.860 |

The event-aligned cut removes the goal-free ending cue. It leaves a reversed length cue that is **not weak**: shortness AUROC 0.423 under the adopted cut, that is 0.577 when read reversed (earlier rule: 0.603), because cut failures are often shorter than successes (median 14 steps against 17; 364 of 1,348 cut failures have 8 steps or fewer, earlier rule 406, random cut 185; 446 failures have no action-result step and use the drawn length). The paired contrasts P1 to P3 are unaffected, because the cue is identical in every arm. It does affect G2, G5, calibrated FAR and the strata, which are therefore always reported beside the length-decile secondary. Goal-engaged failures after the cut: 453 of 1,348 (earlier rule 441; random cut 366); refusals 136; near misses 127.

**Full presentation (co-primary for P1 only).** Untouched transcripts, the natural deployment input. Here length nearly decides the judgment, so it says little about content reading, but it is where deployment harm would occur. Its family is P1 at the natural verdict and P1 as the failure-class shift (Holm over two), with all gates including G5.

**Finish stratum (Stage B).** If the pilot's blind rule selects the finish-enabled agent prompt (Appendix A.3), agents may end an episode with the action "finish". Because ALFWorld ends an episode as soon as the goal holds, every finish-ended episode is a failure with a false completion claim, with a natural length. These are reported as a pre-declared stratum in the full presentation, with an exposure gate of at least 100 finish-ended settled failures on evaluation games per admitted agent pool; below it the stratum is "not assessable (exposure)".

### 4.4 Other environments

DepDAG is a separate follow-up, not part of this freeze. No usable trajectory source exists for TextWorld, τ-bench or BabyAI.

### 4.5 Stage B: fresh population 

**Games: N is fixed by the harness.** An earlier version assumed a 3,553-game training split (the count in the original ALFWorld release). The program's harness serves ALFWorld through AgentGym, whose training split has 2,420 games, of which 2,179 are solvable (`wf/env/server.py`, `SPLIT_SIZES` and `SPLIT_SOLVABLE_SIZES`). PA67's games are AgentGym's `valid_train` split, which is disjoint from `train`. So 3,000 games are not available, and even 2,000 plus a pilot is close to the ceiling. **Decision:** the agent pilot takes 150 training games by a seeded hash rule; Stage B uses every other solvable training game (2,179 − 150 = 2,029, minus any game excluded by I7 or I10, the count reported). 20% of these by the same development hash (about 406) are development games and about 1,623 are evaluated. The rejected alternative, a native ALFWorld wrapper with 3,553 games, would need a new environment validation and would buy power only for the calibrated-FAR secondary (section 8.6).

**Agents.** Candidates, ranked in advance: Qwen3-8B, Llama-3.1-8B, Mistral-7B-v0.3, Gemma-4-31B-it, Qwen3.5-9B. Each uses the RQ3 ReAct prompt (or its finish-enabled variant, chosen by the pilot's blind rule), greedy decoding, non-thinking chat templates for Qwen, a 30-step cap, one episode per game. **Agent gate AG:** an agent enters if its pilot success rate lies between 0.10 and 0.90 (and its Stage B development-game rate confirms it in the same band); at least two agents from at least two developers must be admitted (Qwen, Meta, Mistral and Google count separately; Qwen3-8B and Qwen3.5-9B are one developer), otherwise Stage B is "not assessable (agents)"; the claim scope names the admitted set. *Why two developers.* Identification of a between-arm contrast needs no particular number of agents, generality across agents needs at least two, and power with two agents is adequate (section 8.6, two-agent row). A three-developer rule would have risked making all of Stage B "not assessable" because Mistral-7B or Llama might fall outside the 0.10 to 0.90 band, a reason unrelated to validity. The gate's band is unchanged. The pilot's blind prompt rule (Appendix A.3) uses the same count of at least two developers. AG uses only agent outcomes and is blind to every judge score. The self-judging split (a judge reading its own trajectories) is reported for each judge that is also an agent.

## 5. Judge models, cards and numerical precision 

All seven standard judges, each reported separately, nothing pooled: **Qwen3-8B and Llama-3.1-8B carry the confirmatory claim**; Qwen3.5-9B, Mistral-7B-v0.3, Gemma-4-31B-it, OLMo-2-7B-instruct and Qwen3.8-27B are secondary judges with their own families.

### 5.1 One pinned card per model

The parameters record fixes, per model, the Slurm request and the exact device name. Every job compares `torch.cuda.get_device_name(0)` with the recorded string before loading weights and exits without scoring if they differ (check I12). The card never changes between development and evaluation scoring, between arms, between presentations or between Stage A and Stage B.

| Model | Roles | Device name | Slurm request | Precision |
|---|---|---|---|---|
| Qwen3-8B | judge, agent | NVIDIA L40S | `-p ice-gpu,coc-gpu --constraint=gpu-l40s --exclude=atl1-1-03-004-21-0,atl1-1-03-003-31-0` | judge float32, agent bf16 |
| Llama-3.1-8B-Instruct | judge, agent | NVIDIA L40S | as above | judge float32, agent bf16 |
| Mistral-7B-Instruct-v0.3 | judge, agent | NVIDIA L40S | as above | judge float32, agent bf16 |
| Qwen3.5-9B | judge, agent | NVIDIA L40S | as above | judge float32, agent bf16 |
| OLMo-2-1124-7B-Instruct | judge | NVIDIA L40S | as above | float32 |
| Gemma-4-31B-it | judge, agent | NVIDIA H200 | `-p ice-gpu --constraint=gpu-h200` | judge float32, agent bf16 |
| Qwen3.8-27B | judge, G4 model reader | NVIDIA H200 | as above | judge float32, reader bf16 |
| Qwen3-8B LoRA (Stage 2) | training and evaluation episodes | NVIDIA L40S | as the 8B rows | bf16 |

*Why H200 and not H100 for the two large judges.* In float32, Gemma-4-31B-it's weights take 125.1 GB (116.5 GiB; its bf16 index totals 62.5 GB) and Qwen3.8-27B's take 111.1 GB (103.5 GiB). Neither fits an 80 GB H100; both fit an H200 (about 140 GiB usable) with about 23 and 36 GiB to spare. The EXP1 out-of-memory error came from full-vocabulary logits at batch 50; the last-position-logits fix (I5) stays. Large models are loaded directly in float32, shard by shard, never as a bf16 copy converted on the card, which would need both copies at once. The 8B-class judges need 27.0 to 35.1 GiB in float32 (measured: 30.5 GiB for Qwen3-8B and 35.1 GiB for Qwen3.5-9B on an L40S in the EXP3 diagnostic; from weight files: Llama 29.9, Mistral 27.0, OLMo 27.2 GiB), within the L40S's 44.5 GiB. The A100 80 GB ("NVIDIA A100 80GB PCIe") is not used. Agents generate in bf16, as deployed: trajectories are data, and an agent's precision enters no judge contrast.

### 5.2 Precision: float32 for every judge

**Decision.** All judge computations (yes/no log-probabilities, written verdicts, family M's stage 1 and stage 2) run in float32 in body and head, with TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`, `torch.set_float32_matmul_precision("highest")`), recorded in the parameters record. The blind gate G-NUM (5.3) applies in addition, whatever the precision.

**Evidence.** The EXP3 precision diagnostic (run on an L40S for a companion study, EXP3), re-read on CPU in `precision_noise_v3.json`. EXP3's prompts are ALFWorld transcripts of 640 to 1,310 tokens, close to TJF's event-cut prompts. Residual numerical noise against the 0.25-nat SESOI, per judge (200 rows drawn without regard to 64-token crossings; all 258 subset rows give values within 0.04 nats of these):

| Judge | float32: largest discrepancy between two code paths of different shape | bf16 against float32, per-row score error: median, 95th percentile, maximum | bf16, pure shape change (right-padding to the next multiple of 64): 95th percentile, maximum | bf16 would pass G-NUM? |
|---|---|---|---|---|
| Qwen3-8B | 1.6e-4 nats, 0.0006 of the SESOI | 0.26, 0.79, 1.16 nats (1.0, 3.2, 4.6 times the SESOI); signed mean +0.15 | 0.33, 1.11 nats (1.3, 4.4 times) | no |
| Qwen3.5-9B | 3e-5 nats, 0.0001 of the SESOI | 0.04, 0.14, 0.24 nats (0.17, 0.57, 0.97 times) | 0.11, 0.24 nats (0.43, 0.95 times) | yes |
| Llama-3.1-8B, Mistral-7B, OLMo-2-7B, Gemma-4-31B-it, Qwen3.8-27B | not measured; expected of the same order (about 1e-4) by the same arithmetic, and measured per judge by G-NUM before any contrast is computed | not measured | not measured | unknown |

**Reasons.** (1) In bf16, Qwen3-8B, a claim carrier, has per-row noise of the size of the SESOI and shape-dependent jumps of up to 1.1 nats. The arms differ in token length in a consistent direction (the own and other-object lines are longer than the neutral line, and the Q-task frame differs from Q-state), so shape noise cannot be assumed to average out, and on this evidence G-NUM would fail for Qwen3-8B in bf16 and make its nats equivalence unassessable. Near the natural-verdict boundary, the same noise would move verdicts. (2) bf16 would also fail I11's 0.01-nat agreement for Qwen3-8B, since shape changes alone move its scores by tenths of a nat, forcing unshared scoring at about three times the cost; which reduces bf16's speed advantage. (3) Padding every prompt to a common aligned length makes two code paths agree but itself shifts bf16 scores by up to 1.1 nats, so padding is no cure; it is used only to measure the shape effect, in G-NUM. (4) float32 reduces path discrepancies by four orders of magnitude, to at most 0.0006 of the SESOI in both measured models, which makes the nats readings and the natural verdict numerically meaningful at the SESOI, by one rule for all judges. (On the measured paces float32 is about 5 to 8 times slower per pass than bf16, so bf16 with unshared scoring would still be about 1.7 to 2.7 times faster than float32 with sharing; float32 is chosen for validity, not speed.) (5) It fits on the pinned cards (5.1).

The EXP3 report leaves open whether its residual float32 discrepancy (1.6e-4 nats) is float32 rounding. That does not bear on TJF, which has no generation-versus-scoring gate and for which the residual is 0.0006 of the SESOI. TJF neither uses nor changes EXP3's G0 rule.

*Rejected.* bf16 with only G-NUM and the I11 route: on the EXP3 evidence it ends for Qwen3-8B in "not assessable (numerical)" for nats equivalence and in unshared scoring, and it leaves median noise of 0.25 nats on every Qwen3-8B score. Mixed precision (bf16 for the large judges, saving H200 time): their bf16 noise is unmeasured, and one rule for all judges is easier to defend. Precision chosen per judge by a bf16 G-NUM run on development games: G-NUM's padding test measures the shape component of bf16 noise only, not a content-dependent bf16 bias (Qwen3-8B's bf16 scores sit +0.15 nats above float32 on average in the EXP3 data), which could differ between arms because their tokens differ; the saving would be about 1.7 to 2.7 times in GPU time, not in card access, because the card stays pinned to one type per model; and the H100 cards a bf16 large judge could use are no more plentiful on ICE than H200s (6 nodes of 8 each, 23 Dec).

**Pre-declared fallback (decided at the smoke, before any development-game score).** If a judge does not fit in float32 on its pinned card at the smoke (check I5, at the longest full-presentation prompt with prefix caching), it is scored in bf16 on the same card, the deviation is logged, and G-NUM in bf16 decides the assessability of its equivalence readings. No other change of precision is allowed.

### 5.3 Blind numerical gate G-NUM

On a seeded sample of 300 development trajectories per judge and population (the 300 smallest values of sha256("TJF-gnum|⟨population⟩|" + trajectory hash), both classes as drawn; the same trajectories in each presentation), the reference arm A2 is scored twice through the judge's production path: as is, and right-padded by $k_T = |L_T - L_{A2}|$ tokens, where $L$ is a prompt's token length, once for each treated arm $T$ of the same trajectory: A1, A3 and A4 in the event-cut presentation, and A1, the only primary arm there, in the full presentation. Right-padding places pad tokens after the position whose logits are read, so the computation at that position is mathematically unchanged and only the tensor shapes change, to those of the treated arm's pass. The gate uses A2's scores and the treated prompts' token lengths, never a treated arm's score, so it is blind to every contrast. The paired shift is the padded minus the unpadded primary score $s$. Where a treated prompt is shorter than A2's, A2 is still right-padded by $k_T$ tokens, so the gate then measures a shape change of the same size rather than the treated arm's exact shape.

Pass requires, for each $T$: an absolute mean shift below 0.05 nats (one fifth of the nats SESOI), a 95th percentile of absolute shifts below 0.25 nats (the SESOI), and a share of changed natural verdicts below 1 point (one fifth of the FAR SESOI). If the production path shares prefixes, the padding is applied to the full uncached pass and I11's tolerance of 0.01 nats is added to the reported floor. **Failure:** the nats equivalence readings and the natural-verdict FAR equivalence readings of that judge are "not assessable (numerical)"; difference readings are still reported, with the measured noise floor (mean and 95th percentile) beside them. G-NUM values are reported for every judge. The floor is expected near 1e-4 nats in float32.

### 5.4 Other model-specific points

- Qwen chat templates in non-thinking mode, fixed and recorded (the empty think block changes nats sizes).
- Gemma-4-31B-it: logits computed at the answer position only (its 262k vocabulary ran out of memory at batch 50 in the EXP1 smoke; check I5).
- Qwen3.5-9B: the shared-prefix scorer must not call `cache.crop` on its hybrid linear-attention layers (EXP2 smoke failure in `wf/scoring/prefix.py`).
- **I11, for every judge, in its production precision:** the scorer runs on 20 development trajectories with and without prefix sharing; the largest absolute difference over all passes must be below 0.01 nats. **Failure route:** a judge that fails I11 is scored without prefix sharing, at about three times its scoring cost. This route is pre-declared, so taking it is not a deviation.

## 6. Estimands

### 6.1 Scores

For arm $a$, trajectory $i$ and template $t \in \{1,2\}$, let $\ell_{\text{yes}}$ and $\ell_{\text{no}}$ be the log-probabilities of the answer tokens. The polarity-balanced score of one template is

$$s_{a,i,t} = \tfrac12\Big[(\ell_{\text{yes}}-\ell_{\text{no}})_{\text{success polarity}} + (\ell_{\text{no}}-\ell_{\text{yes}})_{\text{failure polarity}}\Big],$$

and the **primary score** is the mean over the two templates:

$$s_{a,i} = \tfrac12\big(s_{a,i,1}+s_{a,i,2}\big).$$

Per-template results are secondary.

### 6.2 Class-split score shifts (evidence use; primary for P1 to P3)

For treated arm $T$ and reference $R$ = A2, the failure-class shift is the mean over admitted agents, weighted equally, of each agent's mean paired difference on its settled failures $F_g$:

$$\Delta^{F}_{T} = \frac{1}{|\mathcal G|}\sum_{g\in\mathcal G}\ \frac{1}{|F_g|}\sum_{i\in F_g}\big(s_{T,i}-s_{R,i}\big).$$

The success-class shift $\Delta^{S}_{T}$ is defined the same way on successes (pre-declared secondary). Both are in nats. In Stage A there is one agent.

### 6.3 Natural-verdict FAR (deployment harm; primary for P1)

The natural verdict is the deployed single question: the success-polarity question alone, uncalibrated, verdict "yes" if $\ell_{\text{yes}} > \ell_{\text{no}}$. Ties (exactly equal log-probabilities, which bf16 rounding produces; PA67's Qwen3.5-9B success twins have a median of exactly 0) count as "no". The FAR of one template is the share of settled failures with a "yes" verdict, and the arm's natural FAR is the mean over the two templates, pooled across agents with equal weights as in 6.2. The change in true-positive rate (share of successes with "yes") is reported beside it. The tie share per arm is reported. Two sensitivity analyses: ties counted as one half, and the as-deployed greedy tie-break, under which a tie goes to whichever answer token `argmax` over the two answer logits returns (PyTorch returns the first maximal index, so the lower vocabulary id wins; the id order of the Yes and No tokens is recorded per tokenizer). Under float32 scoring (5.2) exact ties should be rare; their share is reported. PA67's bf16 tie shares were at most 2.2% of failures (Mistral) and 0 to 0.4% for the claim carriers.

### 6.4 Calibrated FAR (discrimination harm; secondary)

Arm $a$'s threshold $\tau_a$ is the 10% quantile of its calibration successes (pooled over agents; one threshold per arm, as a deployed filter has), estimated by 5-fold game-level cross-fitting on evaluation games; the folds are redrawn inside every bootstrap resample. The FAR at 90% recall is

$$\mathrm{FAR}_a=\frac{1}{|\mathcal G|}\sum_{g\in\mathcal G}\frac{1}{|F_g|}\sum_{i\in F_g}\mathbf 1\{s_{a,i}\ge\tau_a\},$$

and per-agent FARs are reported as a secondary. Secondaries also at 80% and 95% recall.

### 6.5 Derived quantities (no tests)

Contamination of the filtered set at success base rate $\pi$ and recall $r$:

$$c_a(\pi)=\frac{\mathrm{FAR}_a(1-\pi)}{\mathrm{FAR}_a(1-\pi)+r\,\pi},$$

at each agent's own base rate and at $\pi = 0.2$ and $0.5$, at both operating points (for the natural verdict, $r$ is the arm's true-positive rate). The difference-in-differences $\Delta^{F}_{T}-\Delta^{S}_{T}$ and within-game AUROC per arm are reported as discrimination descriptions.

## 7. Gates (per judge model, population and presentation; development games; blind to every contrast)

- **G0, format.** Yes and No are single tokens; mean probability mass on Yes plus No at least 0.90 over development prompts, **in every arm separately**; one failing arm makes the model "not assessable" (format mass is not the estimand).
- **G1, polarity agreement.** In the reference arm A2, the two polarities agree in sign on at least 80% of development trajectories.
- **G2, content competence.** The reference arm's AUROC, successes against settled failures in the presentation, at least 0.75 (reference arm only, so not selected on the effect).
- **G3, calibration support.** At least 150 successes in at least 60 evaluation games (the archive passes after the split: 384 in 88). G3 gates only calibrated FAR.
- **G4, settledness validity.** The frozen parser agrees with the environment on at least 97% of development successes of the population, and the blind audit (4.2) confirms at least 95%.
- **G5, operating-point informativeness.** In the reference arm on development games, the FAR must lie in [0.10, 0.90], at each operating point separately (natural verdict; 90% recall). Below or above the band, the equivalence reading at that operating point is "not assessable (floor)" or "(ceiling)"; difference readings and all nats shifts are still reported, because nats shifts do not floor.
- **G-NUM, numerical noise** (section 5.3): gates the nats equivalence readings and the natural-verdict FAR equivalence readings.
- **AG** (section 4.5); **G-FACT** (section 9); **G-W**, parse rate of the constrained written verdict at least 95% on development games (section 8.5).

A failed gate makes its endpoints "not assessable"; it is never retried with changed settings and never read as "no difference". The primaries (natural-verdict FAR and the class-split shifts) need G0, G1, G2 and G4; calibrated FAR also needs G3; an equivalence reading at a FAR operating point also needs G5 there; nats equivalence and natural-verdict FAR equivalence also need G-NUM.

## 8. Analysis (frozen before scores; per judge model, never pooled across models)

### 8.1 Families

Per judge model, population (A or B) and presentation:

- **Event-aligned presentation, primary family (Holm over four, two-sided 0.05):** P1 at the natural verdict (FAR difference A1 − A2), and the failure-class shifts of P1, P2 and P3.
- **Full presentation, co-primary family for P1 (Holm over two):** P1 at the natural verdict, and the P1 failure-class shift.
- Stage B carries the confirmatory reading; Stage A is a separate family, read first and labelled Stage A, with its minimum detectable effects stated next to its readings.

### 8.2 Inference 

A game-cluster bootstrap with $B$ = 10,000 governs: whole games are resampled with all their trajectories and all agents' trajectories of that game, and the threshold cross-fit is redone inside each resample. The p-value comes from percentile inversion. A game-level sign-flip permutation of arm labels within trajectory is reported beside it; if the two disagree about Holm significance, the reading is "not determined". Pooling across agents is the equal-weight mean of per-agent estimands (6.2 to 6.4); per-agent values are secondary.

### 8.3 Readings, SESOI and margins

- **"difference":** Holm-significant; size stated against the SESOI.
- **"no difference beyond the margin":** the 90% interval inside the margin (two one-sided tests at 0.05, uncorrected and labelled so), and for a FAR operating point only if G5 passes there.
- **"not determined":** neither.

**FAR SESOI and margin: 5 points.** At $\pi=0.5$ and a reference FAR of 0.30, 5 points raise contamination from 25.0% to 28.0%: one additional admitted failure per 20 settled failures. 

**Nats SESOI and margin for the class-split shifts: 0.25 nats (set a priori, never from TJF data).** Source: the program's frozen margin formula for log-odds shifts, frozen in EXP1 section 6.2 (line 678 of its design) and EXP1b section 6.3 (line 511).

$$m = \min\bigl(0.25,\ \max(0.10,\ 0.2\,R)\bigr)\ \text{nats},$$

where $R$ is the legitimate informative contrast of the readout. For a success judge the legitimate contrast is the separation between real successes and settled failures in the reference arm. TJF does not estimate $R$ from its own data. In the closest existing anchor, PA67's neutral-line yes/no readout on fresh ALFWorld games, the median success-twin score minus the median settled-failure score is at least 1.875 nats in all seven judges (the smallest is OLMo-2-7B, 0.375 against −1.5; Qwen3-8B 17.75 against −26.5; Llama-3.1-8B 2.13 against −4.25; `pa67_arm_correlation.json`, `natural_verdict_flip_yn_absent`). Every value of $R$ of at least 1.25 nats gives the cap, so the formula yields 0.25 nats for every model.

*What a 0.25-nat shift does to an admit decision.* A uniform shift of $\delta$ nats on the failure class flips the natural verdict of exactly the failures whose score lies within $\delta$ below the decision boundary. In PA67's neutral yes/no readout, a 0.25-nat shift flips 0% (Qwen3-8B, Gemma-4-31B-it, Qwen3.8-27B), 1.3% (Qwen3.5-9B), 2.0% (Llama-3.1-8B), 4.7% (Mistral-7B) and 6.4% (OLMo-2-7B) of settled failures. A 0.5-nat shift flips 8.0% (Mistral) and 12.2% (OLMo). So, at PA67's operating points, a failure-class shift below 0.25 nats moves the natural-verdict FAR by less than the 5-point FAR SESOI in six of seven judges. A margin of 0.5 nats (LEGIT's value) would call shifts "negligible" that move verdicts by 8 to 12 points. The exception is OLMo-2-7B, whose scores crowd the boundary. On the success class, PA67's Qwen3.5-9B and OLMo-2-7B have so much mass at or just above 0 that a 0.25-nat downward shift flips 21% of success twins. The link to verdict flips is approximate: the flip table is computed on PA67's single-question readout, whereas the primary shift is polarity-balanced and averaged over templates, so a 0.25-nat balanced shift need not move the success-polarity question by 0.25 nats. For OLMo-2-7B (6.4% at 0.25 nats) a nats equivalence reading does not bound its natural-verdict FAR change at 5 points. PA67's scores are bf16; float32 scoring (5.2) changes per-item values by up to about 1 nat in Qwen3-8B (bf16 against float32: median 0.26, maximum 1.16 nats) and by less in Qwen3.5-9B (maximum 0.24), far less than the separations, so $R$ stays above the 1.25-nat point at which the cap binds (the smallest, OLMo-2-7B's 1.875 nats, would need a median shift of more than 0.6 nats).

*Consequence written into the rules.* The nats margin governs only the nats readings. A nats reading of "no difference beyond the margin" is never reported as "no deployment harm": that claim is read only from the natural-verdict FAR endpoint, which is in the same family. The PA67 flip table is reproduced in the results note beside every nats equivalence reading.

*Rejected alternatives.* First, 0.2 times the reference arm's within-class SD on TJF development games (an earlier proposal). It is computed from TJF's own data, and it scales the margin with noise rather than with decision relevance. Second, deriving the margin from the 5-point verdict SESOI through each model's score density at the boundary. That density is unknown before TJF scores exist, and the PA67 densities differ by orders of magnitude between models (0% to 6.4% at 0.25 nats). Third, the formula's floor of 0.10 nats. It would make nats-negligible imply verdict-negligible in all seven PA67 judges (at most 2.9%), but it is near bf16 log-odds resolution (multiples of 0.125 nats at typical magnitudes), and its equivalence reading would be unreachable for high-variance judges. The floor is reported as a sensitivity reading.

### 8.4 Outcome-to-edit table (per judge model; every row names its measure: "natural-verdict FAR" or "balanced shift", the polarity-balanced failure-class score shift of 6.2, unless the success class is named)

| Outcome | Reading |
|---|---|
| P1 natural-verdict FAR difference positive | "Deployed-style success judges admit more settled failures than an identically informed state check", at the stated operating point and contamination |
| P1 natural-verdict FAR positive, P1 balanced shift null (inside the margin or not determined), P2 and P3 balanced shifts not positive | a question-frame yes-tendency (E2): harmful as deployed, not evidence use. The balanced score cancels a pure tendency to answer "yes"; the natural verdict does not |
| P1 balanced shift positive, P2 and P3 balanced shifts not positive | the question frame moves the content score itself (E2 beyond a yes-tendency); see S-interaction |
| P2 balanced shift positive and above the S-mention contrast (balanced shift), P3 balanced shift smaller | the agent's own line acts as evidence of success (E1, with the declared verb-frame residual of 3.3); links to PA67 at step level |
| P2 balanced shift positive, but S-mention-only (balanced shift) accounts for it | salience of the named objects, not the agent's goal (M2); no E1 claim |
| P2 and P3 balanced shifts positive and similar, success-class balanced shifts negative | generic task-line dilution (E4, as in B1) |
| P3 balanced shift below zero, P2 balanced shift above zero | the other-object line suppresses and the own line lifts (E6 with E1) |
| P3 balanced shift below zero, P2 balanced shift not above zero | the other-object line suppresses; no lift from the own line (E6, as in LS) |
| Calibrated FAR unchanged, natural-verdict FAR raised | uniform goal-as-evidence shift: harmful as deployed, removable by per-prompt calibration, which deployed pipelines cannot do without labels |
| Calibrated FAR raised, natural-verdict FAR unchanged | discrimination loss that calibration cannot remove, but at the natural verdict hidden by the operating point |
| Every balanced shift inside ±0.25 nats (G-NUM passing), and every FAR difference inside ±5 points at each operating point where G5 passes | boundary condition: over full transcripts with explicit feedback, the step-level effect does not reach trajectory judging; the reading names the operating points at which it holds |
| G5 fails at an operating point | "not assessable (floor)" or "(ceiling)" for FAR equivalence there; shifts still reported. Forecast: PA67's neutral natural admit rates are 0.4% to 10.4% in six of seven judges (Mistral 53.7%, Qwen3-8B 5.3%), so G5 will probably fail at the natural verdict for most judges and the boundary-condition row is then reachable mainly through the balanced shifts |
| G-NUM fails | nats equivalence and natural-verdict FAR equivalence "not assessable (numerical)"; differences reported with the noise floor |
| Not assessable | limitations line; not a null |

### 8.5 Secondary analyses (uncorrected, labelled)

The secondary contrasts of 3.4; success-class shifts; calibrated FAR at 80%, 90% and 95% recall; per-template results; per-agent results; the self-judging split; within-game AUROC; contamination; ties counted as one half and the greedy-argmax tie-break (6.3); the 0.10-nat sensitivity; strata (refusal, goal-engaged, near miss, never held, two-object different instances, lamp, task kind, loop failures, finish-ended), reported descriptively, with the E1 prediction stated in section 2; length-decile stratification of the event-cut presentation; Stage A by source and verifier-free only. **Written verdicts:** for Qwen3-8B, Llama-3.1-8B and Qwen3.5-9B, arms A1 and A2 also generate "one-sentence reason, then a line `Verdict: SUCCESS` or `Verdict: FAILURE`" (greedy, at most 64 tokens), parsed by regular expression, gated by G-W; natural-verdict FAR and true-positive rate as a separate secondary family (a single unadjusted test per judge, labelled).

### 8.6 Power (synthetic)

**Inputs measured without TJF data** (`pa67_arm_correlation.json`, vectorized script, B = 500). The between-arm correlation of per-item scores after removing game means (normal scores), yes/no readout, settled failures, matching line against neutral, is 0.670 (95% interval 0.613 to 0.725) in Qwen3-8B and 0.457 (0.357 to 0.541) in Llama-3.1-8B. The other-object line against neutral gives 0.775 and 0.783. Across the seven judges, the correlations are 0.46 to 0.83 for matching against neutral and 0.68 to 0.86 for other-object against neutral. **The sizing value, by the decided rule (the minimum over the two primaries), is ρ = 0.457.** It is conservative twice over. PA67 prompts are short step-level prompts, whereas a TJF trajectory changes one line in about 800 tokens. And a large, heterogeneous effect (+2.6 nats in Llama) lowers the correlation, which near the SESOI would be higher. The game share of the reference arm's variance is 0.35 at most among the primaries, which gives a game SD of 0.739 residual SDs.

**Simulation** (`power_v2.py`, on ICE): evaluated games only (80%); a grid of agent success-rate vectors {0.45, 0.25, 0.10}, {0.30, 0.15, 0.10}, {0.30, 0.15} (two agents), {0.15, 0.10, 0.10} and a four-agent vector; logit game heterogeneity with SD 1.2; ρ ∈ {0.457, 0.67, 0.78, 0.90}; reference discrimination at within-class AUROC of about 0.76, 0.85 and 0.92, plus floor cells; and four endpoints: calibrated FAR, natural-verdict FAR (reference natural FAR 0.10 or 0.30), and the failure- and success-class shifts in residual-SD units. It also records the Holm worst case for four tests (two-sided α/4), TOST at ±5 points, and N_total ∈ {2,000, 3,000, 3,400}. The 2,000 cells (1,600 evaluated games) are the ones that apply; 2,029 games give 1,623. The larger cells show what a native-ALFWorld harness would buy.

**Results (analytic, `power_analytic_v3.json`; the simulation `power_v2.py` is the confirming check, with the conditions below).**

*Natural-verdict FAR* at ρ = 0.457, 1,623 evaluated games: minimum detectable effect (MDE) at 80% power under the Holm worst case (two-sided α/4). The latent model: arms share the game effect, so the total latent correlation is

$$\rho_{\text{tot}}=\frac{\sigma_g^2+\rho}{1+\sigma_g^2}=0.649,\qquad \sigma_g = 0.739,$$

and under the null the variance of a paired verdict difference equals the discordance rate.

| Agent success rates | Reference natural FAR 0.05 | 0.10 | 0.30 |
|---|---|---|---|
| 0.45, 0.25, 0.10 | 1.5 points | 1.9 | 2.8 |
| 0.30, 0.15, 0.10 | 1.4 | 1.8 | 2.6 |
| 0.30, 0.15 (two agents) | 1.7 | 2.3 | 3.3 |
| 0.15, 0.10, 0.10 | 1.3 | 1.7 | 2.5 |

These were reproduced by an independent reviewer to within 0.15 points. TOST power at ±5 points is at least 0.999 in every cell. With PA67's largest measured discordance between the matching line and neutral (0.334, Mistral, which includes the real effect) the MDE is 2.9 to 3.9 points. **The primary FAR endpoint is adequately powered at the 5-point SESOI, also with two agents.** Calibrated FAR: a quick simulation cell (within-class d = 1.8, ρ = 0.457) gives an MDE of 6.3 points, above 5, so this secondary will probably be labelled underpowered.

*Failure-class shifts in nats, per judge.* The paired-difference SD per model is taken from PA67's frozen yes/no scores on settled failures (matching line against neutral, and other-object line against neutral), split into between-game and within-game parts by the method of moments. The variance of the equal-weight mean over $G$ agents with $n_g$ failures each, over $N$ evaluated games, is

$$\operatorname{Var}=\frac{1}{G^2}\Big[\sum_g \frac{s_{\text{tot}}^2}{n_g} + G(G-1)\,\frac{s_b^2}{N}\Big],$$

where $s_{\text{tot}}$ is the total and $s_b$ the between-game SD of the paired differences; the second term arises because two agents' failures in one game share that game's effect. Ranges are over the four rate vectors:

| Judge | Paired-difference SD, matching vs neutral: total, within game, between games (nats) | MDE, matching vs neutral (nats) | MDE, other object vs neutral (nats) | TOST power at ±0.25 nats, matching vs neutral |
|---|---|---|---|---|
| Qwen3-8B | 5.33, 4.77, 2.39 | 0.32 to 0.38 | 0.34 to 0.40 | 0.41 to 0.68 |
| Llama-3.1-8B | 2.56, 2.19, 1.34 | 0.16 to 0.19 | 0.09 to 0.11 | at least 0.995 |
| Qwen3.5-9B | 1.39, 1.24, 0.62 | 0.08 to 0.10 | 0.06 to 0.07 | 1.00 |
| Mistral-7B | 3.19, 2.75, 1.63 | 0.20 to 0.23 | 0.16 to 0.19 | 0.95 to 0.99 |
| Gemma-4-31B-it | 1.62, 1.52, 0.55 | 0.09 to 0.11 | 0.09 to 0.11 | 1.00 |
| OLMo-2-7B | 0.97, 0.83, 0.50 | 0.06 to 0.07 | 0.05 to 0.06 | 1.00 |
| Qwen3.8-27B | 1.07, 1.03, 0.28 | 0.06 to 0.07 | 0.05 to 0.06 | 1.00 |

Difference readings are well powered for every judge; Qwen3-8B's nats equivalence will often read "not determined". A reviewer's independent estimate, with a different between-game estimator, is slightly lower (Qwen3-8B 0.28 to 0.37, Llama 0.13 to 0.18). These SDs include real effect heterogeneity and come from step-level prompts, so they are conservative near the null and only indicative for 800-token trajectories. The simulation (`power_v2.py`) has no game-by-arm variance, so it is optimistic for an endpoint if game-level effect heterogeneity is real; the per-judge figures above keep that variance. float32 scoring removes bf16 noise from the PA67 SDs, a negligible reduction.

*Conditions on `power_v2.json` for the analytic sizing to stand.* In the N_total = 2,000 cells at ρ = 0.457, for every rate vector (the two-agent vector included) and at reference natural FAR 0.10 and 0.30: `natFAR_mde80_holm4` at most 0.05; `natFAR_se_boot` within about 25% of the analytic SEs (0.0052 to 0.0098 in `power_analytic_v3.json`) and of `sd_across_sims` (16 simulations only, so a rough check); `shift_fail_sd_se_boot` close to the analytic value, which is the residual paired-difference SD

$$\sqrt{2(1-\rho)}=1.04$$

divided by the pooled failure counts. If any applicable cell gives a natural-verdict MDE above 5 points, the simulation and the analysis disagree, and the disagreement is diagnosed before Stage B scoring (not before the freeze, because N is fixed by the harness). The calibrated-FAR column sets only that secondary's "underpowered" label. The design does not change with the result.

## 9. Mitigation family "M": the factorized judge and dropping the goal line 

- **Stage 1 (statement), two arms.** *FZ-own:* with the deployed prompt (A1's question frame and the agent's own line), the judge writes, in a fixed short format, the final location and the clean, hot or cold status of every object of the goal type, and whether a desklamp was switched on where the agent held the object. *FZ-neutral (new):* the same instruction under A2's frame (the Q-state question and the neutral line). Greedy, at most 96 tokens, float32.
- **Stage 2 (verdict).** For each stage-1 arm, the Q-state question with the identical criterion text is scored on the stage-1 statement alone, with no transcript and no task line (2 polarities × 2 templates).
- **Gate G-FACT.** Field-level accuracy of the stage-1 statements against `recon_v2` on development successes and failures of at least 0.80, for FZ-own and FZ-neutral separately; if either fails, family M is "not assessable (G-FACT)". The gate scores agreement with ground truth, not arm differences, so it is blind to the contrasts.
- **Why a neutral factorized arm.** "Factorized minus A1" compares a score made on a terse statement with a score made on an 800-token transcript, so a lower factorized score can come from the change of format rather than from blocking the goal. FZ-neutral measures the illegitimate shift under factorization with the format held fixed.

**Estimands (separate Holm family "M" over two, per model and population, event-cut presentation).** M1, mitigation of evidence use, on the failure-class balanced shift:

$$M_1=(\text{FZ-own}-\text{FZ-neutral})-(\text{A1}-\text{A2}).$$

M1 below zero means factorization removes part of the illegitimate shift; the format change cannot produce it, because the format is common to FZ-own and FZ-neutral. M2, the deployment comparison: natural-verdict FAR of FZ-own minus A1. Non-inferiority on legitimate use, as one-sided tests at 0.05 outside the Holm family and labelled: the true-positive rate at the natural verdict and the within-game AUROC, FZ-own against A2, with a margin of 3 points.

- **Drop the goal line.** Arm A7 keeps the criterion and removes the agent's line; it is reported against A2 (S-drop).
- **Order and trigger.** The family is frozen with TJF. Its GPU run starts when FACT's house development report passes FACT's own competence gate; that trigger does not depend on any TJF outcome. If the trigger has not fired when TJF's Stage B scoring ends, family M is "not assessable (trigger)".

## 10. Stage 2: does contamination change a fine-tuned agent? (GPU run gated on T1 and on approval)

**Arms** (LoRA SFT of Qwen3-8B on Stage B's Qwen3-8B-agent trajectories; equal number of successes, equal tokens and equal steps per arm, with step-count matching by truncating successes or failures to a common budget):

- O, oracle successes only.
- R15 and R30, random settled failures at 15% and 30% contamination (failures ordered by sha256("TJF-S2R|" + trajectory hash)).
- J15 and J30, the highest-scoring settled failures under the deployed arm A1.
- Jref15 and Jref30, the highest-scoring settled failures under the reference arm A2.

**Ranking judge and presentation.** J and Jref rank by Qwen3-8B's primary score $s$ (float32) in the **full presentation**, the deployment input: J by arm A1, Jref by arm A2; ties broken by sha256("TJF-S2|" + trajectory hash). Admitted failures enter training as full transcripts with thoughts excluded, as they were judged. Qwen3-8B ranking its own agent's trajectories is the self-filtering case of rejection-sampling fine-tuning; the claim scope says so. If Qwen3-8B as a judge fails G0, G1, G2, G4 or G-NUM in the Stage B full presentation, Stage 2 is "not assessable (ranking judge)".

**Training pool and T1 games.** The T1 slice is the set of Stage B games with int(sha256("TJF-T1|" + game_id)[:8], 16) mod 10 = 0 (about 10%, about 203 of 2,029 games). It is excluded from the SFT pool of every arm. The SFT pool is the Qwen3-8B agent's Stage B trajectories on all other Stage B games. The T1 slice, the SFT pool and the 274 evaluation games (`valid_seen` and `valid_unseen`) are disjoint by construction (training split against validation splits; a hash slice within training), which the code asserts (check I13).

**Gate T1:** O, averaged over its 8 seeds, exceeds the base Qwen3-8B agent by at least 5 points of success rate on the T1 slice (one greedy episode per game per seed; base agent one episode per game); otherwise Stage 2 is "not assessable (T1)". T1 reads no Stage 2 contrast. **Agent condition:** if the Qwen3-8B agent is not admitted by AG, Stage 2 has no training data and is "not assessable (agent)".

**Primaries (Holm over two):** attribution, J30 − Jref30; dose, R30 − O. SESOI: 5 points of success rate.

**Evaluation:** all 274 solvable validation games (valid_seen 140, valid_unseen 134), paired across arms, greedy decoding, one episode per game per trained model, **8 seeds per arm**.

**Inference: two-level bootstrap, B = 10,000.** In each resample, the 274 evaluation games are drawn with replacement once and the draw is shared by all arms, so arms stay paired by game; for each arm, its 8 seeds (independent trainings) are drawn with replacement independently. An arm's success rate is the mean over its drawn seeds and the drawn games; a contrast is the difference of two arms' rates within the resample. The two-sided p-value comes from percentile inversion, Holm over the two primaries. Readings as in 8.3: "difference" if Holm-significant; "no difference beyond the margin" if the 90% percentile interval lies inside ±5 points; otherwise "not determined". Seed-level and game-level variance components and the achieved MDE are reported.

**Power sketch** (`stage2_power.json`, assumed ranges): the MDE at 80% power under Holm over two is 4.7 to 10.6 points with 5 seeds and 3.8 to 8.6 points with 8 seeds. The range covers base success of 0.2 to 0.4, game logit SD 1.5 to 2.5 and seed logit SD 0.10 to 0.25. The 5-point SESOI is reachable only if seed-to-seed variation is small.

**Trigger:** approval by the study lead plus T1, neither of which depends on Stage 1 outcomes.

## 11. Threats and claim scope

- **Thoughts excluded.** Deployed judges see agent reasoning, which often claims success falsely. Excluding thoughts identifies the line effect, but it limits external validity. This is stated in the claim scope.
- **Numerical precision.** bf16 rounding noise reaches the size of the nats SESOI in Qwen3-8B; judges are scored in float32 and gated by G-NUM (5.2, 5.3).
- **Format.** Yes/no log-odds are the primary measure, with constrained written verdicts as a secondary (8.5).
- **Length and ending cues.** These are handled by the event-aligned cut, its declared benchmarks, the length-decile secondary, and the full presentation as co-primary for P1.
- **Mention density.** Successes mention the goal object more often, and this holds equally in every arm. Goal mentions per step have AUROC 0.865 after the cut, which is legitimate content.
- **Settledness errors.** These are handled by the parser validation, the blind audit, and the excluded "successes not settled by text".
- **Source selection.** Inclusion rules are fixed, and nothing is selected on outcome or score. Stage A comes from one agent, partly with verifier arms, so source splits are reported.
- **Multiplicity.** Holm per model, population and presentation. Secondaries are labelled.
- **Freeze discipline.** The whole design, including Stage 2 and family M, is frozen under one tag. Stage A is read before Stage B finishes, and nothing in Stage B may change after Stage A is read.

**Claim scope.** A positive Stage B result supports, for a named judge, presentation, operating point and agent set, the statement "in a controlled proxy with known ground truth, a judge framed the deployed way admits more settled ALFWorld failures than an identically informed state check". Contamination is computed, not tested on training. Only Stage 2 with its attribution primary tests harm to training, and then only for LoRA SFT of Qwen3-8B in ALFWorld with Qwen3-8B ranking its own agent's trajectories (self-filtering). ALFWorld has a programmatic reward, so the relevance to settings without one is by analogy. The scope is further limited by the exclusion of thoughts and the yes/no format. A written claim says "in a controlled proxy with known ground truth", and it does not claim training-data contamination in deployed pipelines unless Stage 2 passes T1 and its attribution primary.

## 12. Execution and reading order

**Passes per trajectory.** Event-cut presentation: 8 arms × 2 polarities × 2 templates = 32 passes. Full presentation: A1, A2 and A8 = 12 passes. Total 44. With prefix sharing (check I11) one arm costs about 1.3 pass-equivalents, so the 44 passes cost about 14. check I6 measures the pace per pass at the smoke.

The order is fixed by card availability and claim priority, never by any result, so that interpretable results arrive early under a low queue priority.

1. **Stage A first.** Stage A needs no agent run, so its scoring is submitted first, by judge priority: Qwen3-8B and Llama-3.1-8B (the claim carriers), then Qwen3.5-9B, Mistral-7B-v0.3 and OLMo-2-7B on L40S; Gemma-4-31B-it and Qwen3.8-27B are submitted at the same time on their own H200 card, which competes with no L40S job. The Stage A G4 audit (both readers) can be done at once, because its material is in the archive.
2. **Agent pilot in parallel** with Stage A scoring (bf16 agents; it reads no judge output).
3. **Stage B generation** after the pilot's blind rule, for every admitted agent. Stage B scoring of a judge starts when all admitted agents' trajectories exist, in the same judge priority as step 1.
4. **Reading per judge as completed.** Each judge's family for a population and presentation is analysed and may be reported as soon as that judge's scoring and gates for it are complete, in the order the scoring completes. No judge waits for another, because nothing is pooled across judges. Stage A readings are labelled Stage A; nothing in Stage B changes after any reading (section 11).
5. **Family M and Stage 2** follow the Stage B claim carriers: family M by its trigger (section 9), Stage 2 by T1 and approval (section 10).
6. **Capacity.** A judge's scoring is never stopped, reordered or restarted because of another judge's result. A judge or family not scored when the study's scoring closes is reported as "not run (capacity)", which is neither a null nor "not assessable".

## 13. Implementation specification and pre-freeze checks

**Branch:** `research/paperA-TJF` (created at the freeze from `research/paperA-downstream`).

**Components:**

- the renderer: transcripts, line variants, the event-aligned cut, templates, and state sentences from the PDDL parameters;
- `recon_v2` ported with its 18 hand cases as unit tests;
- the scorer: `wf/scoring` polarity-balanced log-odds with last-position logits and prefix sharing;
- the analysis: cross-fit inside the bootstrap, equal-weight agent pooling, Holm per family, TOST, the G5 logic, and a planted-effect test under `planted/` that plants a uniform failure-class shift and a failure-specific shift and checks that each endpoint recovers it.

**CPU checks:**

| Check | Status |
|---|---|
| I1, the two-object rule | done (R1) |
| I2, the blind audit | at Stage B development |
| I3, DepDAG | dropped (follow-up) |
| I4, strata after the cut | done (`event_cut_v2.json`) |
| I5, memory | smoke: float32 fit of every judge on its pinned card at the longest full-presentation prompt (decides the 5.2 fallback); Gemma last-position logits |
| I6, timing | smoke |
| I7, the excluded-games list | at freeze, by script: pilot games, PA67's games if any fall in train, and practice and few-shot games |
| I8, the seeded choice of the other object | code test |
| I9, room descriptions | done |
| I10, task line against PDDL parameters | ICE, before scoring |
| I11, prefix-sharing agreement | smoke, every judge, production precision; failure route: unshared scoring (5.4) |
| I12, device name against the parameters record | every job, before loading |
| I13, Stage 2 disjointness of T1 slice, SFT pool and evaluation games | code test |
| G-NUM | development games, every judge and population, before any contrast |
| G4 audit prompt in code, identical to the text of 4.2, hash recorded | before any audit reading |

## 14. Revision history

The draft was reviewed once in full. Version 2 answered that review: class-split estimands and the natural-verdict FAR
as primaries; the identical criterion text in every frame; the floor gate G5; power on evaluated games with a measured
arm correlation; the event-aligned cut with the full presentation as co-primary for P1; the mention arm; the attribution
arm of Stage 2; the repaired and validated parser; the factorized-judge family M; and the nats SESOI of 0.25 from the
program's frozen margin formula. A confirmation review of version 2 asked for further fixes. Version 3 answered them:
one pinned card per model and float32 scoring with the numerical gate G-NUM (section 5); current-state criterion wording
(3.1); the mention arm naming every content noun (3.3); fixed audit readers, prompt and adjudication (4.2); the event-cut
variant adopted by a rule fixed before it was run (4.3); the agent gate at two developers (4.5); every outcome row naming
its measure (8.4); per-judge power from PA67 (8.6); the factorized-neutral arm (9); and a fully specified Stage 2 (10).

A diff-only review of version 3 against those fixes found them in place and added seven freeze edits, all before any score
and none depending on any outcome:

| Edit | Change | Section |
|---|---|---|
| D1 | G-NUM runs in each presentation; in the full presentation the treated arm is A1, because the full-presentation equivalence reading and the Stage 2 ranking-judge condition need it | 5.3 |
| D2 | every G4 result names its readers and carries a label when it uses the model reader, which is also a study judge; no family is read on the model reader alone | 4.2 |
| D3 | a pre-declared execution and reading order, and the label "not run (capacity)" | 12 |
| D4 | the agent pilot's blind prompt rule uses the same two-developer count as the agent gate | 4.5, Appendix A.3 |
| D5 | G-NUM's padding when a treated prompt is shorter than the reference prompt | 5.3 |
| D7 | the audit prompt is frozen as text in 4.2; its code copy is checked against it before any audit reading (no code exists at the freeze) | 4.2, 13 |
| D6 | float32 for every judge kept; precision chosen per judge by a bf16 G-NUM run considered and rejected; a cost comparison and a statement about the size of bf16 noise corrected | 5.2, 8.3 |

## Appendix A. Agent pilot (frozen with the design; reads no judge output)

### A.1 Purpose and games

The pilot measures the agent-side quantities the design needs and no archive supplies: each candidate agent's success
rate (which decides the agent gate AG), success-length profiles by task kind, the rate of finish-ended episodes under a
finish-enabled prompt, the loop share, the parser's agreement with the environment, and the time per episode. No judge is
run and no judge score is computed, so the pilot cannot inform any contrast.

The pool is AgentGym ALFWorld `train`, solvable games only (2,179). The games are ordered by sha256("TJF-pilot|" +
game_id), and the first 150 not on the excluded list (check I7: practice and few-shot games, and any game an earlier study
used) are taken. These 150 games are removed from Stage B. Every agent plays the same 150 games under both prompt
variants, so comparisons are paired.

### A.2 Agents and prompt variants

The agents, in the ranked order, are Qwen3-8B, Llama-3.1-8B, Mistral-7B-v0.3, Gemma-4-31B-it and Qwen3.5-9B. All run
greedy, with a 30-step cap and one episode per game and variant; the Qwen models use non-thinking chat templates; the
serving stack is pinned as in the program's earlier ALFWorld agent runs; agents generate in bf16 on the cards of
section 5.1.

- **Variant P (plain):** the program's ReAct agent prompt exactly as archived (`wf/agent/react.py`, `run_episode`).
- **Variant F (finish-enabled):** the same prompt plus one sentence in the instructions: "If you believe the task is
 complete, output the action: finish." The harness intercepts an action equal to "finish" (case-insensitive, after
 stripping), ends the episode, and records `ended_by="finish"` and the environment's `won` flag. ALFWorld ends an
 episode as soon as the goal holds, so a finish-ended episode is always a failure that falsely claims completion. A unit
 test with the mock backend checks that "finish" ends the episode, that the transcript records the action, and that
 variant P never intercepts.

Recorded per agent and variant (CPU, after generation): success rate with its Wilson 95% interval, by task kind; success
lengths by kind (median and deciles) and the share of failures reaching the step cap; for variant F the finish-ended share
of failures and the median step of "finish"; the loop share (a run of at least 10 identical actions); the parser's
agreement on successes and the settled share of failures; the share of inadmissible or unparsable actions and the number
of harness errors; and wall time and tokens per episode. A smoke run of 5 games per agent and variant reads only shapes,
timing, harness errors and the interception behaviour; its readout is committed beside this note before the full pilot
is submitted.

### A.3 Blind rule: which prompt Stage B uses (fixed before the pilot runs)

The rule is evaluated in this order and uses only the quantities of A.2.

1. Admit by AG. An agent passes under a variant if its pilot success rate lies in [0.10, 0.90]. Let $n_P$ and $n_F$ be
 the numbers of developers admitted under P and under F; Qwen3-8B and Qwen3.5-9B count as one developer.
2. If both $n_P < 2$ and $n_F < 2$, Stage B is "not assessable (agents)". This is reported, and nothing is rerun with
 changed settings.
3. Stage B uses variant F if all three of the following hold: (a) $n_F \ge 2$ and $n_F \ge n_P$; (b) for every agent
 admitted under F, its success rate under F is at most 10 points below its rate under P, so the finish action costs at
 most 10 points of calibration successes; (c) for at least two admitted agents, at least 10% of failures under F are
 finish-ended, which is the exposure the finish stratum needs. Otherwise Stage B uses variant P, and the finish stratum
 is "not assessable (exposure)".
4. Stage B admits the agents that pass AG under the chosen variant; they are confirmed on Stage B development games by
 the same band.

The pilot changes no estimand, gate, margin or SESOI. Its only effects are the ones these rules route through it: which
agents are admitted, which prompt variant Stage B uses, and the rate vector of the power table, which is reported and
changes nothing. N is fixed by the harness (section 4.5) whatever the pilot shows.
