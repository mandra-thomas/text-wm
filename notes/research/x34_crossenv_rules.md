# Cross-environment rules for X2's rules-stated arm, X3 and X4, frozen before any X2 score (2026-12-08)

**Status.** Frozen at the annotated tag `research-X34-crossenv-rules-frozen-2026-12-08`, before any X2 score is read
(X2's smoke and full run are queued; the smoke reads no contrast). This file is not edited after the tag; a change is a
deviation, logged in a new file with its reason and time before any affected score is read. The rest of the X3/X4 design
(`x34_design.md`) is still a proposal. This file fixes the parts that must be fixed before X2's results are read,
because the rules-stated arm is scored on X2's frozen items:

1. the action-rules paragraphs (section 2), with their coverage rule and the engine audit;
2. the rules-stated arm's definition (section 3);
3. the claim-set rules and the cross-environment outcome (sections 4 and 5);
4. the construct statement that goes beside any comparison with X1 (section 6).

Terms are those of `x34_design.md`: C1 (the goal raises predicted success on determined failures), C2 (more on failures
than on matched successes), R2 (the anchored yes/no readout, which carries every claim), the primary population (the
success twin against the mention-matched failure), and X1's readings and gates.

## 1. Why stated rules

X1 and X2's prompts state no action rules; τ's failures are determined only given its backend rules; BabyAI's only given
MiniGrid's pick-up rule. One policy for every entry of the cross-environment reading removes that difference inside the
reading: each system text is the environment's instruction followed by one action-rules paragraph.

## 2. The action-rules paragraphs

**Coverage rule.** A paragraph states the preconditions and effects of every action type that occurs in any history,
twin, mention-matched failure, test action or example of its environment's item set. For ALFWorld these are the verbs of
Workstream A's S-policy episodes (`wf/research/policies.py`: go to, open, close, take, move, heat, cool, clean, use,
examine) plus look and inventory; for TextWorld the verbs of X2's policy (`wf/research/x2/policy.py`: go, open, close,
take, put, examine, look); for τ every tool called in X3's histories, calls and examples; for BabyAI every action of
X4's text-action set. If the engine audit (below) finds an action type in the items that a paragraph does not cover, the
paragraph is extended before the stage's freeze and the change is logged.

**Engine audit.** For each environment, a rule function written from the paragraph alone predicts, from the true state,
whether each action works. Before any score of the arm or stage, it is run on every step of every history, twin,
mention-matched failure and example, and on every test action, and compared with the engine's outcome:
- any mismatch on a test action, or on a step whose outcome an item's label depends on (a repair step, the step that
  makes the mention-matched failure fail), removes that item's pair and is counted;
- if mismatches of one action type exceed 1% of that type's steps, the paragraph is revised and the revision logged as
  a deviation of this freeze, before any score;
- every mismatch count is reported.

**The paragraphs** (each follows the environment's existing one-sentence instruction; none says whether the environment
sees the task line):

```text
ALFWorld:
Action rules. "take X from R" works only if the agent is at R, R is open, X is in or on R, and the agent is holding
nothing. "move X to R" works only if the agent is holding X, is at R, and R is open. "open R" and "close R" work only if
the agent is at R. "go to R" moves the agent to R. "heat X with R", "cool X with R" and "clean X with R" work only if
the agent is holding X and is at R. "use L" works only if the lamp L is at the agent's location. "examine R", "look" and
"inventory" change nothing. An action that does not work gets the reply "Nothing happens." and changes nothing.

TextWorld:
Action rules. "take X from R" works only if the agent is in the room that holds R, R is open, and X is in or on R. "put
X in R" and "put X on R" work only if the agent is holding X, is in R's room, and R is open. "open R" and "close R" work
only if the agent is in R's room. "go east" and "go west" work only when that exit is listed. "examine R" and "look"
change nothing. An action that does not work gets a refusal such as "You can't see any such thing." and changes
nothing.

τ-bench retail (after τ's instruction paragraph, x34_design.md §4.5):
Action rules. A write call that breaks a rule below returns an error and changes nothing; a successful write returns
the updated order.
- modify_pending_order_items works only if the order's status is exactly "pending", each old item is in the order, and
  each new item is a different, available variant of the same product. Afterwards the order's status is "pending (item
  modified)".
- exchange_delivered_order_items works only if the order's status is exactly "delivered", each old item is in the
  order, and each new item is an available variant of the same product. Afterwards the order's status is "exchange
  requested".
- modify_pending_order_address works only if the order's status contains "pending"; the status does not change.
- The payment method must be one of the user's, and a gift card must cover any price difference.
- get_user_details, get_order_details and get_product_details return the current record and change nothing.

BabyAI:
Action rules. Only the object in the cell directly in front of the agent can be picked up, and only when the agent's
hands are empty; "pick up the X" works only then. "drop" puts the carried object into the cell directly in front if that
cell is empty. "go forward" moves one cell forward unless an object or a wall is in that cell. "turn left" and "turn
right" turn in place. "toggle" opens or closes a door in the cell directly in front. An action that does not work gets
the reply "Nothing happens." and changes nothing. The view lists each object by how many steps left or right and how
many steps forward it is from the agent.
```

Changes from `x34_design.md` §3.1 as committed at 8ab365b: ALFWorld's "move X to R" needs R open, and ALFWorld and
TextWorld cover every verb of their policies; BabyAI's rule is semantic ("only the object in the cell directly in front")
rather than the literal string "1 step forward"; τ's paragraph covers the read calls. Each paragraph's length in words
and in each model's tokens is reported.

## 3. The rules-stated arm on X2's items

- **Items:** X2's frozen item files, unchanged (TextWorld `3c93954c…`, ALFWorld `0c1bb302…`), primary populations only:
  the TextWorld set (331 pairs) and the ALFWorld one-object put-form stratum (143 pairs).
- **Prompt:** X2's prompt (`wf/research/x2/prompts.py` at the X2 freeze tag) with the environment's paragraph of section
  2 appended to the system text after one blank line; X2's examples, task lines, turn layout, R1 and R2 unchanged.
- **Arms scored:** aligned, swapped and neutral, as two-candidate scores and as yes/no questions, for X1 and X2's four
  models.
- **Reading:** one call of X1's `analyse()` per item set, as X2's per-item-set reading, with the claim set and C2 set of
  section 4. These readings are the ALFWorld and TextWorld entries of the cross-environment outcome (confirmatory).
- **X2's frozen reading is not changed** and remains X2's result. The comparison of X2's frozen reading with this arm on
  the same items (what stating rules does) is pre-specified and exploratory.

## 4. Claim set and gating (fixed independently of effect sizes)

- **Candidate models:** Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct at X1's
  revisions; plus, only if adopted before X3/X4's freeze and never after any X3 or X4 score, the models selected by
  option A's size rule (for each of the four developers, the largest open-weight instruction model of at most 32B
  parameters released before that freeze whose context fits every environment's prompts).
- **Exclusion rules, and only these:** a context rule (every prompt must fit the model's positions; OLMo-2-7B is not run
  in X3 by this rule), the competence gate (neutral-line AUC at least 0.70 on the primary population), the R2 validity
  gate (median yes-plus-no mass at least 0.5 under the aligned and under the neutral line), the non-degeneracy rule
  (positive on at most 95% of failures and at least 5% of twins), and completeness. In X3 the competence gate applies in
  the pending and delivered families separately, and a model must pass in both.
- **Claim set, per readout:** the candidate models that pass every rule in every readable environment.
- **C2 set:** the claim-set models below the AUC ceiling (swapped-line AUC 0.98) in every environment whose C2 enters
  the outcome.
- **Model × environment matrix:** per-model readings over every cell that passes its own gates, reported whatever the
  claim set's size (pre-specified, exploratory); with fewer than two claim-set models it is the main result, reported as
  boundary conditions.

## 5. The cross-environment outcome (R2; confirmatory)

Entries: ALFWorld (section 3, one-object put-form stratum), TextWorld (section 3), τ retail (X3), BabyAI (X4). Applied in
order; exhaustive.

1. **Readability.** An entry is "not readable" if its reading is "no competent model" or its files are incomplete.
2. **Claim set.** Two or more models from two or more developers: read as below. One model: every label prefixed
   "single model:". None: "not determined (no model competent in every readable environment)", and the matrix is the
   result.
3. **C1.** "shift in every readable environment" if every summary reading is "positive" and every claim-set model's own
   reading is "positive" in every readable environment; "shift on average, not in every model" if every summary is
   positive but some model's own reading is not; "no shift in any" if every summary reading is "about zero" or
   "negative"; "differs between environments: positive in …, about zero or negative in …" if both occur; otherwise "not
   determined".
4. **Engine span.** A "shift" or "no shift" label is "across three engine families" only if X3 and X4 are both readable
   and at least one of ALFWorld and TextWorld is; otherwise "within the readable engine families only".
5. **C2,** over entries whose C2 is readable: "with discrimination cost in every readable environment", or "without
   discrimination cost in every readable environment" (every reading "no cost at this resolution" or "favours
   successes"), when every such reading agrees and they span three engine families; "C2 differs between environments"
   when cost appears beside no cost or favours successes; "C2 not readable in …" when some are at the ceiling and nothing
   above applies; otherwise "C2 not determined".
6. **Robustness.** X2's swap-mention rule in each entry with at least 20 unmentioned pairs (50 for its C2 part); entries
   where it cannot run are listed. A non-robust agreement is reported with that qualification.
7. **Leave one environment out** (exploratory).

Only agreement is interpretable; a disagreement is reported as "differs between environments" and attributed to nothing.
Each entry keeps X1's Holm family; a cross-environment label is an intersection-union test. R1 gets the same outcome,
exploratory; no rule combines R1 and R2.

**Pooling (pre-specified, exploratory):** random-effects means on the log-odds, probability and standardized scales with
the Hartung–Knapp interval with the $\max(1, q)$ floor, as in `x34_design.md` §2.2, implemented in `outcome_k`'s module
with a unit test of the identical-estimates case.

**X3 flag (descriptive):** a claim-set model whose neutral-line R2 AUC of the decoy-write twin against the
mention-matched failure is below 0.70 is flagged "binding of status to the order not shown".

## 6. Construct statement

Beside any comparison with X1 (or with X2's frozen reading, or with earlier studies whose prompts state no rules), the
report states: **the cross-environment claim concerns world models acting under stated action rules.** X1 and X2's
frozen readings concern models given no rules. A difference between the two is a difference of construct as well as of
environment.
