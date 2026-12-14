# Paper A CPU pre-work: analysis plan with pre-stated readings (2026-12-14)

**Status.** Written and committed before any of the quantities below was computed. **Every analysis here is post hoc**:
the RQ2 scores, the families wave A scores, the counterfactual-task arm and the Stage 1b decision records have all been
read before, in aggregate, for other questions (register CE-1, CE-3, CE-4, CE-16, CE-39, PC-58), and the
natural-consequence agent has already tabulated descriptive exposure and decision counts from the same Stage 1b records
(`natcons_archive_exposure.json`, research/natural-consequence-design, ebc6dab). What is new is each split, contrast and
interval named below; none of them has been computed before by anyone on this program, to this author's knowledge. The
readings are fixed here so that the results note cannot choose them after seeing the numbers. No model is scored; CPU
only; one process at a time.

The gap audit that motivates this work is `paperA_gap_audit.md` (section 5). Parser certification (audit §5 item 6) is
not done here: the ALFWorld-validity work owns it.

## 0. Inputs (read-only) and common rules

- **Items.** The RQ2 public archive `repro/rq2-headline-inputs.tar.gz` (SHA-256 in `repro/SHA256SUMS`), unpacked to a
  scratch folder: `rq12_transitions_s0..s2/transitions.jsonl` (items) and `rq2_score/shard_*/scoring.jsonl` (the
  confirmatory two-candidate scores of Qwen3-8B and Llama-3.1-8B-Instruct). The population is the 4,666 preregistered
  items, `wf.rq2.primary_set`.
- **Further scores** from the laptop archive `text-wm-runs-archive` (read-only), copy `text-wm-fix21`:
  `runs/rq1v_score` (Qwen3-8B and Llama-3.1-8B: yes/no under aligned, swapped and neutral; the counterfactual-task arms)
  and `runs/family_score_<model>` for Gemma-2-9B-it, Mistral-7B-Instruct-v0.3 and Llama-3.2-3B-Instruct (two-candidate
  and yes/no). Llama-3.2-1B is excluded (fails the families competence rule; CE-4). The copies in `text-wm-fix17` to
  `fix23` are byte-identical (checked by SHA-256 before this plan).
- **A1′ inputs**: `text-wm-runs-archive/ice_scratch_mirror/bridge_cpu/a1prime_games.jsonl` read by the committed
  `scripts/a1prime_check.py` (`item_level`), unchanged.
- **Decision records**: the natural-consequence agent's loaders, `wf/research/natcons/archive.py` at
  research/natural-consequence-design ebc6dab, reading the archived Stage 1b runs; the states file
  `data/natcons/natural_states_v1.jsonl.gz` from the same commit is used for the state list and its SHA-256 recorded.
  Nothing is rebuilt.
- **Item effect.** For each model and readout, the item effect is the aligned score minus the swapped score, in nats:
  readout R1 (two-candidate) and R2 (yes/no). Qwen3-8B's and Llama-3.1-8B's R1 come from the confirmatory `rq2_score`;
  their R2 and neutral from `rq1v_score`. Every model is read on its own; nothing is pooled across models.
- **Intervals.** 95% (and, where a margin is read, 90%) percentile intervals from a game-clustered bootstrap, 2,000
  resamples, seed 20261214.
- **Reproduction check (gate for b and c).** The per-model, per-readout mean effect by history-length bin must reproduce
  `notes/step0_by_history_metrics.json` to within 0.005 nats for the four models it covers, and the Qwen3-8B and
  Llama-3.1-8B R1 means must reproduce RQ2's 6.12 and 1.65 to two decimals. If either fails, nothing below is read and
  the failure is reported.

## (a) Observed against legitimate goal effect, RQ2 take items

**Items.** The take items of the goal object for which A1′'s `item_level` returns indices (2,449 in A1′'s note).
**References.** For a predictor that tracks the state, the legitimate effect on a settled failure is zero. For a
generator-aware predictor that does not track the state, it is A1′'s per-item total index (location given existence
plus existence; audit §1).

**A1 (per model and readout).** The mean excess of the observed item effect over the total index. Reading: "exceeds the
non-tracking reference" if the 95% lower limit is above 0.5 nats (RQ2's threshold); "within" if the 90% interval lies
inside ±0.5; otherwise "not determined". The same with the tracking reference (zero) is printed.

**A2 (per model and readout).** The ordinary least-squares slope of the item effect on the total index across items.
Reading: "follows the index" if the 95% interval is above 0; "reversed" if below 0; "does not follow" if the 95%
interval lies inside ±0.25; otherwise "not determined". A generator-aware predictor would show a slope near 1.

**Printed, not read.** The share of items whose effect exceeds the total index by more than 0.5 nats; A1 and A2 on the
items whose receptacle type the history never names and on step-0 items.

**Expectation written now.** A1 "exceeds" in every cell (the observed means are 1 to 6 nats and the index means near
zero). A2 has no expectation.

## (b) Goal effect by distance to the deciding observation and by kind of settlement

**Kind of settlement** (fixed mapping of the stored `determination_reason`):

| Reason | Kind |
|---|---|
| contents_or_open_state | visible state (the history shows the receptacle closed, or its contents without the object) |
| away_from_receptacle, away_from_receptacle_never_moved | location rule (the history shows where the agent is; a game rule requires being at the receptacle) |
| hands_full, not_holding_object | holding rule (the history shows what the agent holds, or never shows the object picked up) |

**Lag** (how far back the deciding observation is, counted in observations from the end, 1 meaning the last one),
computed from the history text with the collector's own parser rules: location rule, the last "You arrive at" line, or
the opening line if the agent never moved; visible state, the last observation stating the action receptacle's open or
closed state or its contents; hands_full, the last "You pick up" line. not_holding_object rests on an absence and has no
lag (reported as its own group). Lag bins: 1, 2, 3–4, 5–8, 9 or more.

**B1 (primary of b; take items only, so the action type is fixed).** Within each kind with a defined lag, per model and
readout, the slope of the item effect on the base-2 logarithm of the lag. Reading: "grows with distance" if the 95%
interval is above 0; "shrinks with distance" if below 0; "flat" if the 90% interval lies inside ±0.25 nats per doubling;
otherwise "not determined". A secondary version adds history-length bins (0, 1–3, 4–6, 7 or more) as fixed effects.
The hint-where-tracking-fails account (audit §0, reading 2) predicts "grows".

**B2 (take items).** Per model and readout, the mean effect on location-rule items minus visible-state items, and on
hands_full items minus visible-state items. Reading: "rule larger" or "visible larger" if the 95% interval excludes 0;
"no difference" if the 90% interval lies inside ±0.5 nats; otherwise "not determined". Reading 2 predicts "rule
larger". Composition differs between kinds (history length, step 0), so B2 is also printed after reweighting each kind
to the visible-state items' history-length distribution; the reweighted contrast is printed, not read.

**B3 (exploratory, no reading).** Per model, the slope of the yes/no item effect on the item's neutral-line yes/no
log-odds (a separate prompt; higher means the model is less sure of failure), and the mean neutral log-odds by kind and
lag bin. Reading 2 predicts a positive slope.

## (c) Step-0 coherence check

**C1.** Location-rule items at history length 0 (the agent has not acted; no history can be coherent or incoherent with
either task line) against location-rule items at history length 1 or more, the later items reweighted to the step-0
items' action-type mix. Per model and readout: the step-0 mean effect, the reweighted later mean, and their difference.
Reading: "present without any history" if the step-0 mean's 95% lower limit is above 0.5 nats; "absent without
history" if its 90% interval lies inside ±0.5; otherwise "not determined". The difference is printed, not read. The
coherence account (the effect needs a history that pursued the aligned goal) predicts "absent without history".

**C2.** The counterfactual-destination task (CE-16; `rq1v_score` arms `cf_aligned`, `cf_swapped`: the real task with its
destination replaced, so it is no longer the task the history pursued) against the real task on the same 2,974 items,
Qwen3-8B and Llama-3.1-8B, two-candidate readout, both from `rq1v_score`. The paired difference is the counterfactual
item effect minus the real item effect. Reading: "no difference" if the 90% interval lies inside ±0.5 nats; "real
larger" or "counterfactual larger" if the 95% interval excludes 0 (stating whether the estimate lies beyond 0.5);
otherwise "not determined". The coherence account predicts "real larger". Printed by history length 0 and 1 or more.

## (d) Matched-state decisions at a natural agent's states

**Population.** The with-list RQ3 Qwen3-8B agent's 2,973 states in 134 `valid_unseen` games (Stage 1b), candidate set
k = 20, cap = 8 (the natural-consequence design's primary; k = 3, cap = 4 printed), models Qwen3-8B, Llama-3.1-8B,
Mistral-7B (yes/no, aware and blind prompts), the natural-consequence agent's rule (propose and verify with fallback),
labels (`sfg`: settled-failing goal-object candidate) and loaders unchanged.

**Thresholds.** Log-odds 0; the common blind-calibrated threshold (natcons: the blind value at which 10% of SFG
candidates are accepted); and, new here, **per-prompt calibration**: each prompt's own threshold at which it accepts the
same share of *working* goal-object candidates as the blind prompt does at the common threshold (an oracle-label
calibration, labelled as such).

**D1 (primary of d), per model and threshold.** Net task-caused failing executions per episode: per game, the number of
states where the aware prompt executes an SFG candidate and the blind prompt does not, minus the reverse, averaged over
games. Reading, with the natural-consequence design's margin of 0.4 per episode: "aware executes more failing
goal-object actions" if the 95% interval is above 0; "fewer" if below 0; "no difference beyond the margin" if the 90%
interval lies inside ±0.4; otherwise "not determined". Where pivotal exposure per episode (natcons's G4 count) is below
0.4, a "no difference" is reported as "bounded by exposure".

**D2 (secondary, same readings).** Net decision harm per episode: states where aware executes a failing action and
blind a working one, minus the reverse (benefit).

**D3 (printed).** Conditional on states with an SFG candidate in the set: the share where aware executes it and blind
does not, minus the reverse, with its interval.

## (e) Claim-to-test map

A separate note, `paperA_claim_to_test_map.md`, maps each sentence the paper could state (the audit's claims 1 to 8 and
their sub-claims) to the one pre-specified test it rests on, the family and its correction, the label (filed
preregistration, frozen-tag confirmatory, confirmatory by design, frozen exploratory, post hoc, descriptive), and the
register entry. A program-level false-discovery sensitivity is computed only over tests whose committed outputs carry
p-values; tests read by interval rules are listed as such.

## Tests

`tests/research/test_paperA_prework.py`: the lag parser on hand-written histories (one per kind, with known answers),
the kind mapping, the bootstrap's determinism, and the reading rules on synthetic intervals. Under 2 minutes.
