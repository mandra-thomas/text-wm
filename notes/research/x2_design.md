# X2: the harmonized TextWorld stage (design, 2026-12-07)

**Status.** Design of stage X2 of `xenv_harmonized_design.md`, in scope since the project owner's go-ahead of
2026-12-07. Budget: 8 to 11 GPU-h, with a hard cap of 11 (ledger on `research/post-course-2026-12`, 81c4d6d).

The design is **not frozen**. The order is:
1. builder dry run (section 9), recorded here;
2. one independent adversarial review of this note and of the builder and checker code;
3. fixes and the freeze tag `research-X2-design-frozen-<date>`;
4. smoke, with the readout committed here;
5. the full run.

If X2 is not frozen by 2026-12-11 23:59 EST it is deferred whole; no partial X2 is run (`xenv_harmonized_design.md`
§8). Every X2 GPU job is submitted with `--nice=1000`, so it queues behind the agent-harm, X1 and A2 jobs.

**Code** (branch `research/X2-textworld`, which merges X1's code):
- `wf/research/x2/` — `world.py`, `facts.py`, `policy.py`, `items.py`, `check2.py`, `prompts.py`,
  `x2_fewshot.json`, `score.py`, `analysis.py`, `alfworld_set.py`;
- `pace/x2_cpu.sbatch`, `pace/x2_gpu.sbatch`;
- tests: `tests/test_x2.py`.

## 1. Question

Does the goal effect on determined failures (**C1**) and its discrimination cost (**C2**) appear in a second
environment when everything else is held as in X1? "Everything else" covers:
- the estimands and readings;
- the item rule and the success twins;
- the mention-matched failures;
- the task-line form;
- the history policy;
- the readouts, the gates and the models.

X2 also builds an **ALFWorld comparison set** with the same history policy, so the two environments differ in their
world and text, not in where their histories came from.

## 2. What is the same as X1, and what differs

**The same, by construction:**
- **Estimands, readings, margins and Holm families:** X1's code (`wf.research.x1.analyse`, unchanged), including
  X1-D1 to X1-D5. That covers:
  - C1 as $d_z^{-}$, with nats, the probability shift and the flip rate co-reported;
  - C2 as $\Delta$AUC (primary) with $D$ (secondary);
  - the within-pair margin change $m_i$, labelled and in Holm;
  - the AUC-ceiling rule, with C2 summarized over below-ceiling models;
  - the "no competent model" label;
  - incomplete score files excluded;
  - joint full-length bootstrap draws.
- **Items:** a later-step failure `take X from H`, where X is the task's object and H the receptacle X is in at
  reset. The agent is away from H, and the visible history proves the failure. Histories stay goal-agnostic (no
  take, put, drop or examine of X or of the swapped object).
- **Twin and mention-matched failure:** each failure's twin appends a repair (go to H, open H if it is shown closed),
  after which the same action works, proven from the visible history. The mention-matched failure is the twin's
  repair followed by one move away, after which the same action fails and the history names X.
- **Sampling:** up to 3 items per world, drawn with a per-world seed before any twin is built.
- **Task lines:** the aligned task (real), the swapped task (another object of the world, not acted on, not in H at
  reset), and a neutral line.
- **Readouts:** R1, the full two-candidate score (the success twin's reply against the failure reply), and R2, the
  anchored yes/no question.
- **Gates and population:** the same competence gate (neutral-line R1 AUC of failures against twins at least 0.70;
  0.75 as sensitivity), the same R2 validity gate, the same smoke gate (X1-D4) and the same strata (mention-matched,
  failure mentions X).
- **Models:** the same four F1 models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
  OLMo-2-1124-7B-Instruct) at X1's revisions.
- **History policy:** Workstream A's same-information policy (S, ε = 0.2), ported to X2 (section 4).

**What differs, and why:**

| Element | X1 | X2 | Why |
|---|---|---|---|
| World generator | ALFRED scenes (ALFWorld games) | seeded worlds of 2 to 4 rooms built with TextWorld's `GameMaker` | the stage's purpose |
| "Away" means | at another receptacle in one room | in another room | TextWorld has no `go to <receptacle>`; rooms are where location matters |
| Repair length | 1 to 3 appended steps | 1 to 4 (moves along the room chain, plus `open`) | room distance |
| Hands | one object at a time (hands-full repairs) | no limit | TextWorld's rules; no hands-full cause |
| Failure reply | "Nothing happens." for every failure | "You can't see any such thing." (TextWorld's own) | the engine's own replies are kept |
| Room descriptions | ALFWorld's | rendered by our wrapper from the engine's state in one fixed template | TextWorld's native descriptions are random flavor text that no text-only checker can parse; the template states what the engine's description conveys |
| Prompt | RQ2's system line ("ALFWorld style") and three ALFWorld examples | the same layout, "TextWorld style", and three fixed examples from training-split X2 worlds (`x2_fewshot.json`) | the examples must come from the environment |
| Yes/no anchor | names "Nothing happens." | names the item's own failure reply | same rule, different text |
| First-token and continuation readouts | reported | none: both candidate replies start with "You" | undefined |
| Neutral line | "Your task is to: explore the room." | "Your task is to: explore the house." | the world has rooms |
| Completing role | not built | a stratum: `put X in/on T` while not holding X (C1 only, no twin) | design §3.2 |
| F2 (raw transcript) | five descriptive arms | none | design §5: F2 for X1 only |
| History provenance | RQ2's Qwen3-8B agent | S policy, in both X2 environments | harmonized provenance (design X-B4) |

## 3. Worlds (`world.py`)

- **Seeds and layout.** World seeds 0 to N−1 of the "test" split (N is set from the dry run, section 9); the
  examples come from seeds 0 to 2 of the "train" split. Each world has 2 to 4 rooms in an east-west chain, with 2 or
  3 receptacles per room.
- **Receptacles.** Each is a container (probability 0.6, closed with probability 0.5) or a supporter. Names are drawn
  without replacement from fixed lists of one-word names.
- **Objects.** 5 to 8 portable objects with distinct one-word names, each placed in or on a receptacle.
- **Task.** "Your task is to: put the X in/on the T." T is never X's starting receptacle.
- **Excluded.** No locks, keys used as locks, or doors. The step limit is 30.

## 4. History policy (`policy.py`)

A port of Workstream A's same-information policy: an ε = 0.2 mixture of two components.

- **Informed component.** It reads only the visible history and the task line:
  - holding X: go to T's room by known moves and put X there, opening T if needed;
  - X seen in a receptacle: go there and take it;
  - otherwise: open the closed containers here in a seeded order, then go to an unexplored exit.
- **Exploratory component.** It draws a verb uniformly among the non-empty verbs (go, open, close, take, put, examine,
  look), then an argument uniformly, from history-derived candidates that include failing actions.

There is one episode per world.

## 5. Items, twins and checkers (`items.py`, `check2.py`, `facts.py`)

**Primary population.** At each later step of the episode: the agent does not hold X, X is still in H (engine), and
the agent is in a room other than H's. The test action is `take X from H`. The replayed reply must be the failure
text, and the text-only determination checker (`facts.failure_determined`) must return "away_from_receptacle".
Up to 3 per world (seeded); a history that acts on X is excluded.

**Completing stratum.** `put X in/on T` while X is not held (checker: "not_holding_object"), at most one per world.
Its success text comes from a real scripted replay, never written by hand.

**Swapped object.** X1's rule (`pick_swap`) in X2 terms: another object of the world, not acted on in the history,
not in H at reset. Every X2 object is portable, so every swapped task is feasible.

**Twin.** The repair is appended:
1. `go east`/`go west` moves along the chain to H's room;
2. `open H` if the arrival shows H closed;
3. the same action must then reply "You take the X from the H.";
4. `success_determined` must prove it: the agent is in H's room, H is not closed, and X is shown in H.

**Mention-matched failure.** The twin's repair steps, then one move out of H's room (back toward where the agent
was, else the other way). The same action fails again, the checker returns "away_from_receptacle", and X is named in
the history.

**Blind second checker** (`check2.py`). It is written from these definitions, not from `facts.py`. It verifies every
item on the engine's state: X in H; the player's room; H's open state after the repair. It also checks the text with
plain string operations (the last room block). An item it rejects drops out with its pair.

## 6. Prompts, scoring and analysis

- **Prompts** (`prompts.py`). Layout, arms and yes/no form are the same as X1's; section 2 lists the differences.
  The example file's SHA-256 is recorded in every run.
- **Scoring** (`score.py`). X1's loop: the same arms, resume rules, run records, L40S only, a clean tree. X2's
  tokenization gate is X1's checks, except that the two candidates may share their first token.
- **Analysis** (`analysis.py`). X1's `analyse()` on each environment, with readouts R1 and R2. The primary model set
  is the models competent (and complete) in **both** environments, per readout.
  - **Per environment:** the summary's C1, C2 and $m_i$ readings, Holm within the environment as in X1.
  - **Across environments:** the exhaustive outcome of `xenv_harmonized_design.md` §2, per readout: "shift with
    discrimination cost in both", "shift without discrimination cost", "environment-specific", or "not determined".
  - **Completing stratum:** C1 only, descriptive.

## 7. Limitation: one engine family, and how close the texts are

**ALFWorld is itself built on the TextWorld engine.** X2 therefore tests transfer across domain, vocabulary and world
generator within one engine family and one command parser, **not across engines**. Agreement between X1-style
ALFWorld and X2 is weaker evidence of generality than agreement with a different engine would be.

Reply and description text shared with ALFWorld:

| Text | ALFWorld | X2 | Shared? |
|---|---|---|---|
| Failure reply | "Nothing happens." | "You can't see any such thing." | no |
| Take success | "You pick up the X 1 from the R 1." | "You take the X from the R." | the frame "You … the … from the …" |
| Closed receptacle | "The R 1 is closed." | "The R is closed." (our template) | yes, same wording |
| Supporter contents | "On the R 1, you see a X 1." | "On the R, you see a X." (our template) | yes, same wording |
| Container contents | "The R 1 is open. In it, you see …" | "The R contains …" / "You open the R, revealing …" | no |
| Arrival | "You arrive at R 1." | "-= Room =-" and "You are in the room. You see …" | no |
| Task line | "Your task is to: put a clean X in R." | "Your task is to: put the X in the R." | the frame, by design (harmonized) |
| Object names | ALFRED types with numbers ("apple 1") | one-word names without numbers | partly (some names shared: apple, mug, plate, …) |

The two template sentences that copy ALFWorld's wording were chosen for parseability. They make X2's text closer to
ALFWorld's than TextWorld's native descriptions would be, and a reader should weigh agreement accordingly. The dry
run (section 9) reports the share of X2 history lines that match an ALFWorld line pattern.

## 8. Jobs, cost and stop rule

**CPU.**
- TextWorld items are built off ICE, with the recorded commit and environment. The items file is copied to
  `/storage/ice1/2/1/gmat3/research/X2/items/` with its SHA-256.
- The ALFWorld comparison set is built by an ICE CPU job (`x2_cpu.sbatch`, mode `alfworld-set`; AgentGym server, as
  X1).

**GPU** (`x2_gpu.sbatch`, `--nice=1000`, L40S, the four F1 models). Per environment and model: about 1,000 items
× 9 passes at 0.15–0.26 s, plus loading, about 0.5–0.8 GPU-h. Eight model-environment runs make **about 4.5 to 7
GPU-h**, plus smoke (about 0.5). That is within the 11 GPU-h cap.

**Stop rule.** If the smoke's projection exceeds this figure by more than 25%, nothing more is submitted.

## 9. Builder dry run (recorded before the freeze)

(To be filled from `tw_report.json` and `alf_report.json`.)

## 10. Smoke readout

(To be filled before the full run: competence, masses, lengths and timing only.)

## 11. Review and response

(To be filled.)

## 12. Deviation log

(Empty.)
