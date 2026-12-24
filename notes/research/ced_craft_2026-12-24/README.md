# CED-Craft development replay

[Protocol](protocol.md) describes the two questions. Can the change in local regret be forecast using only reference verifier scores on a new menu? Does a calibration-based combination of the omitted and task-conditioned scores improve the selected action compared with either component? The second question has access to both scores. Each result concerns a single choice on a logged, engineered menu. It does not measure a policy rollout.

## Validation without archive access

Use the project Python environment from the repository root. The commands below only require the checked-in code and its ordinary Python dependencies. Choose a new directory for each run.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q tests/test_ced_craft*.py
python -m wf.research.ced_craft planted --out "$FRESH_SYNTHETIC_DIR"
(cd "$FRESH_SYNTHETIC_DIR" && shasum -a 256 -c SHA256SUMS)
~~~

[Planted output](planted/analysis/report.md) uses 60 newly generated fitting games and 16 synthetic evaluation games. No archive or language model is used. The simulator produces exact action outcomes. The test generator adds a noisy feasibility signal and a favorable shift when an action mentions the displayed goal. The two model identifiers exercise the two output paths with different signal strength. They are placeholders in this fixture. The scores, decisions, intervals and directions of the planted contrasts provide no empirical evidence about either language model. The automated synthetic command intentionally supplies its own pins. The empirical workflow requires separate external records.

The tests change held-out targets and labels, compare forecast bytes, isolate all menus from the held-out donor game, and verify equal weighting when matching-candidate counts differ. They also check mandatory optimizer holds, operating ties, scalar choices, synthetic exclusions before decoding, corrupted input rejection, wrong roles and chronology, one-class events, unavailable intervals and pooled AUROC by explicit replication.

## Empirical custody and command sequence

Use this sequence only after independent review and a recorded source freeze. The custodian sets the two private input locations and a fresh private directory for the projected panels. The projector validates source hashes, completion metadata, qualification, split membership and prompt identities before releasing the separate views. Each role should receive only the input files listed in its command. The commands enforce schemas and SHA-256 identity. They do not provide operating-system isolation or prove a chronological commitment by themselves.

~~~sh
python -m wf.research.ced_craft project --dspa "$DSPA" --excluded "$EXCLUSION_LIST" --out "$PANELS"
~~~

Keep projected inputs private. Preserve the five printed input hashes in a separate record and assign their literal values to FIT_SHA, BLIND_VIEW_SHA, NEUTRAL_VIEW_SHA, CURRENT_VIEW_SHA and OUTCOME_SHA. The custody record binds the source inventory, admitted games, menu counts and per-model calibration audits. Prepare a fresh directory LOCKS for the three immutable forecast files. Run one command at a time. After each, record the printed digest outside this directory with a timestamp and source revision before releasing the next view. In particular, the next command must use that recorded value. Reading a digest back from an untrusted prediction file does not establish chronology.

~~~sh
python -m wf.research.ced_craft predict blind \
  --fit "$PANELS/fit/panel.json" "$FIT_SHA" \
  --view "$PANELS/blind/panel.json" "$BLIND_VIEW_SHA" \
  --out "$LOCKS/blind.json"
~~~

Record BLIND_SHA for the omission-reference forecasts. No other evaluation score is needed here.

~~~sh
python -m wf.research.ced_craft predict neutral \
  --fit "$PANELS/fit/panel.json" "$FIT_SHA" \
  --view "$PANELS/neutral/panel.json" "$NEUTRAL_VIEW_SHA" \
  --previous "$LOCKS/blind.json" "$BLIND_SHA" \
  --out "$LOCKS/neutral.json"
~~~

Record NEUTRAL_SHA for the neutral-reference forecasts. The next step sees all four conditions but receives no evaluation outcomes.

~~~sh
python -m wf.research.ced_craft predict current \
  --fit "$PANELS/fit/panel.json" "$FIT_SHA" \
  --view "$PANELS/current/panel.json" "$CURRENT_VIEW_SHA" \
  --previous "$LOCKS/blind.json" "$BLIND_SHA" \
  --previous "$LOCKS/neutral.json" "$NEUTRAL_SHA" \
  --out "$LOCKS/current.json"
~~~

Record CURRENT_SHA for the contemporaneous forecasts, correction scores and picks. Only then release the evaluation labels. The evaluator checks the externally supplied prediction digests, the entire chain and the implied reference-only views before reading the outcome file.

~~~sh
python -m wf.research.ced_craft evaluate \
  --fit-sha "$FIT_SHA" \
  --current "$PANELS/current/panel.json" "$CURRENT_VIEW_SHA" \
  --previous "$LOCKS/blind.json" "$BLIND_SHA" \
  --previous "$LOCKS/neutral.json" "$NEUTRAL_SHA" \
  --previous "$LOCKS/current.json" "$CURRENT_SHA" \
  --outcomes "$PANELS/outcomes/panel.json" "$OUTCOME_SHA" \
  --out "$ANALYSIS"
(cd "$ANALYSIS" && shasum -a 256 -c SHA256SUMS)
~~~

## Reading outputs

The blind and neutral files contain the learner-only transforms and fitted regression coefficients, game split, rank-aligned donor support and forecasts for each directed comparison. The current file also contains all calibration coefficients, mixture start diagnostics, fixed and gated controls, thresholds, prediction vectors and policy choices. The file binds its model payload and records the prior forecast digests. All files use the same ordered menu identifiers. Within a menu, array positions run from candidate zero at rank one through candidate four at rank five.

The report gives selected comparisons from the full metrics file. The per-game file stores sums and denominators for every ordinary statistic, including paired contrasts. Pooled detector AUROC uses a matrix of positive-versus-negative concordances indexed by game, with ties worth half. Resampling multiplies both game multiplicities for each cell. Unavailable statistics and suppressed intervals must stay visible. Loss differences subtract the comparator from the named method. A reduction in feasibility error and a reduction in regret are separate outcomes.

All fitting and policy logic belongs to the frozen source. Preserve any failure message and halt on a rejected input, missing lock or failed consistency check. A missing calibration component blocks dependent learned methods. A failed mixture start leaves the native and prespecified controls available. Any revised experiment requires its own prospective record.
