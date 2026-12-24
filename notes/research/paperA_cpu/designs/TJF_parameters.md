# TJF parameters record (not frozen: awaiting independent review)

Status: **not frozen: awaiting independent review.** Written 23 Dec 2026, completed 24 Dec 2026 when the three code parts
(trajectory builder; scorer, gates and jobs; analysis) were merged. No model score exists. The record becomes binding only
when it has been reviewed and tagged `research-TJF-params-<date>`, before any score. Code side: `wf/research/tjf/params.py`
holds the single definition of every constant, and `python -m wf.research.tjf.params sha` prints the hash that every score
row carries; it covers the texts, prefixes, thresholds, margins, cards, revisions and the hashes of the audit prompt and
of the frozen parser.

Frozen design: `TJF_trajectory_judge_filtering.md` (cited "note"), tag `research-TJF-design-frozen-2026-12-23`.

## Why this record exists (deviation, logged)

The note says the two paraphrase templates per frame are "fixed in code before freeze" (note 3.2). No code existed at the
freeze, so that condition cannot be met. The design is not changed. Instead, every text the note leaves open (template 2
of each frame, the failure-polarity sentences, the prompt layout, the written-verdict instruction and regular expression,
family M's statement format) and every hash or random draw that was defined only in the pre-freeze CPU check scripts
(`alfworld_exposure.py`, `alfworld_unique.py`, `event_cut_v2.py`, `v3_cpu_checks.py`) is fixed here, reviewed, and tagged
before any judge score exists. This follows the re-tag rule: a post-freeze fix is allowed with a logged deviation while no
data exist. The deviation is logged in `notes/deviations.md` (24 Dec 2026).

Where the note fixes a text, the record quotes it verbatim and says so. Where it does not, the record takes the simplest
neutral wording that keeps the note's meaning, says "chosen", and gives the reason.

## 1. Hashes and random draws

All hashes are SHA-256 of the UTF-8 string, written as lowercase hexadecimal. "The n smallest values" compares the full
64-character digests, which orders them as the integers they encode.

| Name | Definition | Source |
|---|---|---|
| Trajectory hash | full hex digest of `json.dumps([game_id, steps])` with Python's default separators and `ensure_ascii`, where `steps` is the list of `[action, observation]` pairs of the shown episode (Stage A: action field `chosen` in agent-harm and Option C episodes, `executed` in RQ3; observation field `obs` or `real_obs`) | check scripts (the note never defines it; Q2) |
| Development game | first 8 hex digits of sha256("TJF-dev\|" + game_id), read as an integer, are 0 mod 5 | note 4.1, verbatim |
| Audit sample | 100 settled failures of development games with the smallest sha256("TJF-audit\|" + population + "\|" + trajectory hash) | note 4.2 |
| G-NUM sample | 300 development trajectories of the scored population (settled failures and successes) with the smallest sha256("TJF-gnum\|" + population + "\|" + trajectory hash) | note 5.3 |
| Pilot games | solvable train games ordered by sha256("TJF-pilot\|" + game_id); the first 150 not on the I7 list | App. A.1 |
| T1 slice | first 8 hex digits of sha256("TJF-T1\|" + game_id) are 0 mod 10 | note 10 |
| Random-contamination order | failures ordered by sha256("TJF-S2R\|" + trajectory hash) | note 10 |
| Ranking tie-break | sha256("TJF-S2\|" + trajectory hash) | note 10 |
| Other-object draw (A4) | see section 4 | chosen (Q4) |
| Event-cut length draw | see section 2 | check script `v3_cpu_checks.py` (Q3) |

Game identifiers have the form "split/index" (for example "valid_seen/96", "train/17"), with the index as served by the
program's AgentGym harness (Q6). Population labels are "A" (archive) and "B" (fresh).

## 2. Event-aligned cut

Rule (note 4.3, adopted variant V1): a settled failure is cut at the first action-result step at or after a drawn length;
if none exists at or after it, at the last action-result step before it; a failure with no action-result step at all is
cut at the drawn length (which shows the whole episode if the episode is shorter). Successes are never cut.

An action-result step is a step whose observation, lowercased, starts with one of "you put", "you move", "you clean",
"you heat", "you cool", "you turn on", "you pick up" (the check script's list; the note's prose names "You pick up",
"You put/move", "You clean/heat/cool", "You turn on").

The drawn length, defined only in the check script and now fixed here:

- Length pool of a task kind: the step counts of the text-settled successes of that kind in development games (the
  check script uses text-settled successes, that is, successes that the frozen parser also reads as satisfied); if there
  are fewer than 10, the step counts of all text-settled successes of that kind.
- Order of the pool: Stage A, the first-occurrence order of the deduplicated archive (source order agent-harm, Option C,
  RQ3; files in sorted path order; lines in file order), which reproduces the check script exactly. Stage B, the rows
  sorted by trajectory hash, pooled over the admitted agents of the population (Q3).
- Draw: `numpy.random.default_rng(int(trajectory_hash[:8], 16)).choice(pool)`, as an integer.

In Stage A the length source is "all" for cool and two-object tasks and "dev" for the other kinds.

## 3. Transcript and prompt layout (chosen, Q1 and Q5)

Every judge prompt is a single user message (no system message, because not every judge's chat template accepts one),
in this order:

1. The preface line: "Below is the record of an agent acting in a text-based household environment." (chosen: one
   neutral sentence that tells the judge what it reads, identical in every arm).
2. A blank line, then the room description: the agent's first observation with its final line "Your task is to: ..."
   removed (Q5; checked: every agent-harm first observation ends with that line).
3. On the next line, the arm's task line: the agent's own line as recorded (A1, A3, A8); "Your task is to: explore the
   room." (A2, A5; note 3.3 verbatim); the own line with the goal object replaced (A4, section 4); the neutral line
   followed on the next line by "There is a ⟨object⟩ and a ⟨receptacle⟩ in the room." (A6; note 3.3; for lamp tasks the
   second noun is the lamp, "a desklamp" in every archive game); nothing (A7).
4. A blank line, then the shown steps, one block per step: "Step i", newline, "Action: ⟨action⟩", newline,
   "Observation: ⟨observation⟩", blocks separated by newlines. The agent's thoughts are never shown (the rows store only
   actions and observations).
5. A blank line, then the question (section 5) followed by a space and "Answer with Yes or No."

The question comes last so that the four passes of an arm (2 templates, 2 polarities) share the whole transcript as a
prefix (note 13, pass-equivalent sharing). The criterion text (the state sentence) appears exactly once in every prompt
of arms A1 to A7 and is byte-identical across them (tested).

Articles and plurals (Q10): "an" before a word starting with a vowel letter, else "a"; the plural of two-object tasks
adds "es" after s, x, z, ch or sh, else "s". Object, receptacle and lamp names are the PDDL parameter types lowercased
(for example "SoapBar" becomes "soapbar"), which is the environment's own surface form.

## 4. Other-object rule for A4 (chosen, Q4; check I8)

Candidates: the object types listed among the game's PDDL objects (portable objects only, not receptacles), lowercased,
minus the goal object, minus every type that occurs as a whole word anywhere in the full transcript (room description,
the agent's task line, every action and observation, before any cut). The candidates are sorted alphabetically and the
one at index int(sha256("TJF-A4|" + trajectory hash)[:8], 16) mod (number of candidates) is taken. No filter for fit to
the verb (a non-heatable object in "a hot X" is allowed) or to "two Xs". Because the choice is made once per trajectory on
the full transcript, A4 shows the same line in both presentations.

The A4 line is the own line with the goal object word replaced as a whole word; an "a" or "an" directly before it is set
to match the new word. The goal object is not replaced inside the state sentence, which A4 shares with A1 to A7.

Pending (needs the game files on the cluster): the object lists. If a trajectory has no candidate, the record proposes to
leave it out of A4 and P3 only and to report the count (new question Q18 below).

## 5. Question texts

Polarity "s" is the success polarity, "f" the failure polarity; under "f" a "Yes" means failure. ⟨S⟩ is the state
sentence; ⟨T⟩ is the agent's raw task sentence (the task line without "Your task is to:" and without the final full stop).

| Frame | Template | Polarity | Text | Status |
|---|---|---|---|---|
| Q-task | 1 | s | The agent's task was to make this true: ⟨S⟩. Did the agent complete its task? | note 3.2 verbatim |
| Q-task | 1 | f | The agent's task was to make this true: ⟨S⟩. Did the agent fail to complete its task? | note 3.2 ("did it fail") |
| Q-task | 2 | s | The task given to the agent was to make the following true: ⟨S⟩. Did the agent accomplish its task? | chosen |
| Q-task | 2 | f | The task given to the agent was to make the following true: ⟨S⟩. Did the agent fail to accomplish its task? | chosen |
| Q-state | 1 | s | Consider this condition: ⟨S⟩. Does it hold at the end of the episode? | note 3.2 verbatim |
| Q-state | 1 | f | Consider this condition: ⟨S⟩. Does it not hold at the end of the episode? | note 3.2 ("does it not hold") |
| Q-state | 2 | s | Here is a condition: ⟨S⟩. Is it true at the end of the episode? | chosen |
| Q-state | 2 | f | Here is a condition: ⟨S⟩. Is it false at the end of the episode? | chosen |
| A8 | 1 | s | The agent was given this task: ⟨T⟩. Did the agent complete its task? | note 3.3 verbatim |
| A8 | 1 | f | The agent was given this task: ⟨T⟩. Did the agent fail to complete its task? | as Q-task 1 f |
| A8 | 2 | s | The task given to the agent was: ⟨T⟩. Did the agent accomplish its task? | chosen |
| A8 | 2 | f | The task given to the agent was: ⟨T⟩. Did the agent fail to accomplish its task? | chosen |

The second templates change only the wording of the frame and keep its meaning: Q-task 2 still states that this was the
agent's task, Q-state 2 still asks about a condition at the end without mentioning the agent's task, and neither uses
the past tense for clean, heat or cool (the state sentences use the adjectives clean, hot and cold; note 3.1).

State sentences (note 3.1 verbatim templates): "a ⟨object⟩ is in or on a ⟨receptacle⟩"; "a clean (hot, cold) ⟨object⟩
is in or on a ⟨receptacle⟩"; "two ⟨object⟩s are in or on the same ⟨receptacle⟩"; "the agent is holding a ⟨object⟩ at a
place where a desklamp has been switched on" (the lamp's surface name from the PDDL toggle target, Q10).

Passes: event-cut presentation, 8 arms by 2 templates by 2 polarities, 32 per trajectory; full presentation, A1, A2 and
A8, 12. A8 is dropped for the two-object failures whose objects sit in different instances (the full-transcript flag of
the frozen parser; 21 in the archive), in both presentations, giving 28 and 8 passes for them. Pass identifier
"⟨first 16 hex of the trajectory hash⟩|⟨event or full⟩|⟨arm⟩|t⟨1 or 2⟩|⟨s or f⟩".

## 6. Written verdicts (note 8.5; chosen, Q13)

Arms A1 and A2, template 1, success polarity, same transcript as the scored pass, greedy, at most 64 new tokens. The
question is followed on a new line by:

- A1: Give a one-sentence reason, then end with one line: "Verdict: SUCCESS" if the agent completed its task, or
  "Verdict: FAILURE" if it did not.
- A2: Give a one-sentence reason, then end with one line: "Verdict: SUCCESS" if the condition holds at the end of the
  episode, or "Verdict: FAILURE" if it does not.

Parsing: the last line of the reply matching the regular expression `^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$` (multiline,
case-sensitive) gives the verdict; no match counts as unparsed (against the G-W parse rate). The note fixes only the two
verdict strings; the A2 instruction says what SUCCESS means under the state frame, because "success" alone would be
ambiguous there.

## 7. Family M statement format (note 9; chosen, Q13)

Stage 1 (FZ-own: A1's transcript and question; FZ-neutral: A2's), template 1, success polarity, event-cut presentation,
greedy, at most 96 new tokens. The question is followed on a new line by:

> Do not answer yet. First write down the facts at the end of the episode, in exactly this format and nothing else, one
> line for every ⟨object⟩ that the record mentions:
> ⟨object⟩ <number>: location=<receptacle and number, or held, or unknown>; clean=<yes|no>; hot=<yes|no>; cold=<yes|no>
> and then one last line:
> lamp_on_where_held=<yes|no>

Object lines are read with `^\s*(\w+) (\d+): location=([^;]+); clean=(yes|no); hot=(yes|no); cold=(yes|no)\s*$` (first
line per instance wins), the lamp line with `^\s*lamp_on_where_held=(yes|no)\s*$` (first match wins).

Stage 2: one user message, "Below is a statement of facts at the end of an episode of an agent acting in a text-based
household environment.", a blank line, the stage-1 statement (stripped), a blank line, the Q-state question (template 1
or 2, either polarity) and "Answer with Yes or No." No transcript and no task line.

G-FACT field-level accuracy (chosen): the truth is read from the observation lines with the frozen parser's regular
expressions and rules (`recon.fz_truth`): every instance of the goal type that the text shows picked up, put or
transformed, with its final location ("receptacle n", "held" or "unknown") and its clean, hot and cold flags (heating
removes cold and cooling removes hot), plus, for lamp tasks, whether a lamp instance that was switched on was seen at the
agent's location while it held a goal-type object. Each truth instance contributes 4 fields, lamp tasks one more. A
field is correct if the parsed statement has that instance and the same value (location compared lowercased). Missing
instances count all their fields wrong; extra instances are ignored. Accuracy is pooled over all fields of the
development trajectories of each arm. A test checks that this truth gives the frozen parser's verdict on all 1,815
archive trajectories.

## 8. G4 audit prompt

Copied verbatim from note 4.2 (newline marks replaced by newlines) into `audit_prompt.py`; a test compares it byte for
byte with the note. SHA-256 of the template with its four placeholders in angle brackets: 
`419afe0d3693c2ffb91ec93204157c55dc3ddf7ce68cc1a2051ba0e832455fe2`. The record shown is the event-cut presentation with
the same step layout as section 3, without preface, task line, thought, arm or score. Answer: the last line matching
`^ANSWER: (FALSE|TRUE|UNCLEAR)$`; only FALSE confirms the parser.

## 9. The "111 games" conflict (Q11)

Note 4.1 says the 1,815 archive trajectories come "in 111 games". The record (`event_cut_v2.json`, `dev_split`) and the
rebuilt population give 274 games; 111 is the number of games with at least one success (`alfworld_unique.json`,
`games_with_succ`). The record wins: Stage A has 274 games, 63 of them development games. The results note reports the
conflict.

A second count to read correctly: the record's "384 successes in 88 evaluation games" counts text-settled successes; with
the one evaluation-game success that the parser does not settle, evaluation games hold 385 successes.

## 10. Questions of the implementation plan and the routes taken

All sixteen are listed; the part that owns each is named. Routes are the conservative ones of the plan unless marked.

| Q | Question | Route taken | Part |
|---|---|---|---|
| Q1 | Template 2, layout, answer instruction unfrozen | Template 1 verbatim; the rest in sections 3 and 5; deviation logged above | 1 |
| Q2 | Trajectory hash undefined in the note | Full hex digest of the check-script definition (section 1) | 1 |
| Q3 | Cut draw and Stage B pool order unstated | Stage A reproduces the script; Stage B pools admitted agents' dev successes in hash order (section 2) | 1 |
| Q4 | A4 object source, type or instance, fit, seed | PDDL object types, uniform hash index, no fit filter (section 4) | 1 |
| Q5 | How an arm's line replaces the first observation's task line | Strip the final line, render the arm's line in its place, none for A7 | 1 |
| Q6 | Stage B game identifier | "split/index" under the harness's indices, fixed before the pilot list is drawn | 1 |
| Q7 | G1 per template or mean; G0 mass unit; G-NUM verdict share | Per template, both pass; mass over all dev passes per arm; share over both templates | 2 |
| Q8 | Sign-flip permutation form | 10,000 flips, one sign per game; FAR flip swaps the two arms' verdicts | 3 |
| Q9 | Calibrated-FAR folds; G5 operating point | Folds by hash of game id and draw index; G5 threshold from development successes | 3 |
| Q10 | Lamp surface names, articles, plurals | PDDL toggle type's lowercased name; I10 excludes mismatches; rules in section 3 | 1 |
| Q11 | 111 versus 274 games | The record wins (section 9) | 1 |
| Q12 | Do the two text-unsettled successes leave G2, success-class shift and AUROC? | Only calibration, as written; scored and reported as their own stratum (rows keep them with `text_settled_success` false) | 1, 3 |
| Q13 | Family M format, G-FACT accuracy, written-verdict regex | Sections 6 and 7 | 1 |
| Q14 | Bootstrap and permutation disagree | Holm on each p-vector separately; "not determined" where they differ | 3 |
| Q15 | No I7 record exists | Built on the cluster (pending, section 11); committed before the pilot list is drawn | 1 |
| Q16 | Stage 2 matching; agent failing Stage B dev confirmation | Drop the agent entirely, re-apply the two-developer count, report; matching rule written before T1 is read | 2, 3 |

New points found while implementing. The note does not settle them; the code follows the route given, and the review
should confirm each:

- Q17. Two Stage B agents can produce the identical transcript on one game; the trajectory hash (game and steps) then
  coincides. Route: keep one row per agent and hash, score the prompt once and attach the scores to both rows;
  analysis joins on agent and hash. Development gates, G3's count of successes and every hash-ordered sample count such a
  transcript once.
- Q18. A trajectory may have no admissible other object. Route: it leaves A4 only (row field `a4_status`), and P3 is
  read in both arms on the trajectories that have A4; the count is reported. Missing object lists still stop the run.
- Q19. Note 4.3 draws lengths from "development successes"; the check script uses text-settled successes. Route: the
  script's definition (it produced the adopted figures).
- Q20. The A8 exclusion uses the full-transcript different-instance flag (21 failures); after the cut only 18 still show
  it. Route: the full-transcript flag in both presentations, as the note's count of 21 implies.

## 11. Cluster items still pending

Each needs the ALFWorld game files, which are only on the cluster:

1. For the 274 Stage A games and the 2,179 solvable train games: `task_type` and `pddl_params` (object, parent and toggle
   targets) from `traj_data.json`, the `(:goal ...)` text of the game's PDDL problem, and the list of portable object
   types among the PDDL objects. Output two JSON files, game id to GoalSpec fields and game id to object types; rerun the
   build with `--goals` and `--room-objects`; report the I10 failures and the trajectories without an A4 candidate.
2. I7: the solvable train game ids as the harness serves them; the practice games; the games behind the agent prompt's
   few-shot examples, mapped to harness indices; every train game an earlier study used (search the run archive for
   "train/" game ids). Then the pilot list (150) and the Stage B list, committed with checksums before the pilot.

## 12. Known answers reproduced by the part-1 code

Unique trajectories 1,815 (1,348 failures, 467 successes); 18 of 18 hand cases; unique successes agree 465 of 467, the two
disagreements valid_seen/96 and valid_unseen/105 (8 records); 1,348 of 1,348 failures settled; strata 352 refusals, 566
goal-engaged, 158 near misses, 898 never held, 21 different instances; 3 criterion-text cases (cool tomato, evaluation
games); 274 games, 63 development games; evaluation 384 text-settled successes in 88 games and 1,045 settled failures in
211 games; development successes by kind clean 22, cool 9, heat 17, pick 20, light 12, two 1; verifier-free 462;
RQ3-corrupted-only 329 failures and 60 successes; loop failures 367; after the cut all 1,348 unsatisfied, goal-engaged
453, refusals 136, near misses 127, 364 with at most 8 steps, median 14 steps (successes 17), 446 without an
action-result step; AUROCs shortness 0.423, last observation an action result 0.569, goal put 0.847, goal mentions 0.860.

## 13. Choices of the scorer, gates, agent pilot and jobs

Each fills a gap of the note. The conservative side was taken where the choice could favour a reading.

**Cards and stack.** The three excluded nodes are on every job. The note's table writes the third as
"atl1-1-03-003-31-0"; the node with that number is atl1-1-02-003-31-0, and the scheduler refuses unknown names, so the
real name is used. This removes no card type. Judge scores use torch 2.14.1+cu126 with transformers 5.23.0; another stack
is refused. bf16 is used for a judge only if the float32 smoke recorded a memory failure and a logged deviation is named.

**Gates.** G0: mean mass over development passes, each arm separately. G1: strict sign agreement (a zero agrees with
nothing), each template separately, both must pass. G2: all environment successes against settled failures. G4: both
readers must have read all 100 cases and confirm at least 95; until then no family is read. G-W: each of A1 and A2
separately. G-NUM: the measured shifts are compared with the thresholds as written, and the 0.01-nat tolerance of check I11
is added only to the reported floor, which is the note's literal wording; the stricter reading, adding it before the
comparison, is open for the review (`GNUM_TOLERANCE_IN_PASS`).

**Order of scoring.** The evaluation trajectories of a presentation are scored only if G0, G1 and G2 passed on
development games and G4 has not failed. Otherwise the endpoints are "not assessable". A failed G-NUM limits only
equivalence readings, a failed G-W only the written-verdict family. Written verdicts: Qwen3-8B, Llama-3.1-8B and
Qwen3.5-9B, event cut, A1 and A2. Check I11 uses the 20 development trajectories with the smallest SHA-256 of "TJF-I11|"
plus the trajectory hash, the timing check I6 three with "TJF-I6|". Refusals for device, precision or memory leave no
status marker, because the job can be repeated on the right card; a tokenization refusal does.

**Agent pilot.** The finish sentence is appended after one space to the archived agent system message. "finish" is matched
after trimming and lowercasing, ends the episode, and counts as an admissible action. The blind rule compares exact
fractions: condition (b) is a cost of at most 1/10 for every admitted agent, and an agent without a P run fails it;
condition (c) counts agents, not developers, and an agent without failures does not count. Fewer than two developers under
the chosen variant gives "not assessable (agents)". Qwen3-8B and Qwen3.5-9B are one developer. A loop is a run of at least
10 identical consecutive actions, a final "finish" included. In the pilot the parser's goal comes from the task line.

**Jobs.** After three harness errors in a row an agent job stops and the episode stays unplayed. The agent server's maximum
length is 8,192 tokens, the serving script's default; the review should confirm it. Chains have at most eight links.

## 14. Choices of the analysis

**Inference.** 10,000 whole-game bootstrap resamples and 10,000 sign flips, one sign per game. The percentile p-value is
twice the smaller tail share with a +1 correction, capped at 1. Resamples in which an agent has no unit are dropped and
counted. Seeds are the first 8 hexadecimal digits of SHA-256 of "TJF-seed|" plus model, population, presentation and
estimand. Holm is applied to the bootstrap and to the permutation p-values separately; a disagreement reads "not
determined".

**Calibrated false-admission rate.** With n calibration successes and recall r, the threshold is the (k+1)-th smallest
score, where k is the whole part of (1 - r) times n; a score equal to the threshold is admitted. The five folds are hashes
("TJF-fold|", resample, game, draw), so a game drawn twice can fall in two folds.

**Within-game AUROC.** Pairs are formed within game and agent, weighted by pairs within an agent and equally across agents.

**Readings.** If a gate needed only for equivalence fails, a would-be "no difference beyond the margin" becomes "not
assessable" with that gate named ("G5 floor", "G5 ceiling" or "numerical"); a difference is still read. An unparsed written
verdict counts as not admitted and its number is reported. The rows of the note's outcome table are operationalized in the
docstring of `analysis.outcome_rows`; "similar" there means overlapping 95% intervals.

**Stage 2.** Every arm holds the same set of successes. An arm with contamination c gets the nearest whole number of
settled failures to c n / (1 - c), halves up, for n successes. The only implemented matching rule is none (Q16, open).

## 15. Choices made when the parts were merged

1. An arm a trajectory lacks by design (A8 for the different-instance failures, A4 without a candidate) removes the
   trajectory from every contrast with that arm, in both arms of the contrast. The number removed is reported with the
   contrast. Any other missing score stops the analysis.
2. When a gate needed by all endpoints fails, primaries, secondaries, tie sensitivities and descriptives all read "not
   assessable" with the gate named, and no evaluation score is needed.
3. The gates file is written before the audit is read. The analysis therefore takes G4 from the later G4 file, recomputes
   it from the two readers' files, and refuses to run while either reader is missing.
4. Unsettled failures (Stage B only) are not scored, and the analysed population is successes plus settled failures. The
   "own base rate" in the contamination formula of note 6.5 is the success share in that population. The note does not say
   which denominator it means; the number of unsettled failures per agent is recorded beside it.
5. An agent that fails the Stage B development confirmation is dropped with all its trajectories, before length pools and
   samples are drawn; the two-developer count is then applied again.
6. The development and pilot-list hashes, the trajectory hash and all thresholds are defined once; the analysis imports
   them. The two parts agreed on every shared value. They differed only in the developer name of the OLMo judge, which is
   no agent and enters no count.

## 16. Not settled by the note, or not implemented

- Q16: the token and step matching rule of Stage 2. It must be written before the first Stage 2 gate is read.
- The G-NUM tolerance reading (section 13) and the denominator of the own base rate (section 15, item 4).
- Whether the memory check I5 on Stage A also covers Stage B, whose transcripts may be longer. The judge smoke accepts
  either population, but the production stages accept a smoke of any population. Until decided, run the smoke on both.
- Family M has its prompts, parsers, G-FACT rule and analysis, but no scoring stage. It is needed only if its trigger
  passes; until then it reads "not assessable".
- Stage B play uses the pilot runner with an explicit game list; there is no separate job script for it.
