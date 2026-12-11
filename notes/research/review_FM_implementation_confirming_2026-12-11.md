<!-- Confirming implementation check of FM at commit d431208 (diff to 87ac285 read), verbatim. Response: FM_design.md section 13.3. -->

# FM confirming check of the fixes (d431208; diff to 87ac285 read, not run)

**Verdict: both BLOCKING findings are resolved and I found no new BLOCKING bug.** I recommend fixing N1–N3 before tagging; each is a few lines.

**Basis.** At d431208 all 42 tests passed. I ran a synthetic chat-mode stage 2 through analysis and report (it renders, strict JSON) and checked X2's stored scores against the S1 gate. As asked, I stopped my tokenizer rerun before it produced output. The tokenizer evidence below is your ICE record `FM_check_tokens.json`, which I read but did not reproduce. No Slurm job was run; chain behaviour is from reading.

## The 18 findings

| # | Status | Note |
|---|---|---|
| 1 Q1 tokenization | Resolved | The check requires exactly think block + answer. ICE dry run (9071408): 0 problems in Q1, Q4, Z1, Z2 and every other cell, four models. Z3 postdates it but has F3's prompts. |
| 2 Projection | Resolved | Highest passing s/unit: main1 0.0707 (13 + 4 − … cells as at 87ac285: see N5), main2 0.074, expand 0.081, against my estimate of about 0.063. |
| 3 Stuck dependents | Resolved | |
| 4 No report on failure | Partly | The note is now written. One failed model still discards everything (N1). |
| 5 Commit guard | Resolved | |
| 6 Silent cancel | Resolved | |
| 7 Attribution | Resolved | |
| 8 Identity tolerance | Resolved | 0.25 max, 0.10 mean, all 30 units required. |
| 9 Dry run recorded | Partly | Passes, but the JSON is untracked; commit it. |
| 10, 11, 12, 13 | Resolved | |
| 14 CPU freeze guard | Partly | Tag and dirty count are logged, not enforced. Acceptable. |
| 15 Metadata overwrite | Not resolved, declined | Acceptable: rows carry cell and format. |
| 16, 17, 18 | Resolved | |

**Test gaps:** template check, gate CLI, completeness and empty claim set are covered. X2 identity on real items is in `fm_info_check.py`. Scorer resume remains untested.

## New findings

**N1. SHOULD-FIX: a failure in `main2` or in an exploratory cell destroys the primary reading.** `complete.py:28-35`, `design.py` JOBS.
- Stage 1 needs every cell of all four models. From X2's stored neutral-line scores, Llama says Yes to 99.7% of failures and Mistral to 100%, so both fail S1's 95% rule and cannot enter the claim set. Yet a `main2` timeout stops the Qwen/OLMo reading and cancels the expansion.
- Qwen's exploratory cells (Q1, Q4, Z1–Z3) block it too. In `main1` they run before OLMo's S1–S4, so a timeout loses OLMo's primary cells first.
- **Fix:** stop only if S1–S4 of `STAGE2_MODELS` are incomplete; otherwise proceed and list what is missing (`analyse()` already marks cells incomplete). Put OLMo first in `main1`. This changes a pre-specified rule, so log it in the design.

**N2. SHOULD-FIX: a failed `sbatch` does not stop the submit script.** `fm_submit.sh:20-26`.
- Bash turns `set -e` off inside `$(sub …)`. I reproduced this with a failing stub: the script continued with an empty id and wrote `smoke ` to `chain.txt`. Later jobs get `afterok:` with no id, which Slurm should reject, and the script ends with status 0. With the shared 50-job cap this is plausible.
- **Fix:** `id=$(… sbatch …) || { echo "submit failed: $1" >&2; exit 1; }`, then `[[ "$id" =~ ^[0-9]+$ ]] || exit 1`. The outer `set -e` then fires.

**N3. SHOULD-FIX: the STOPPED note can be false.** `complete.py:42-46`.
- It always says "No effect was computed or read". After a failed expansion, stage 1 has been analysed and `report.md` exists.
- **Fix:** for stage 2 write "The stage-1 report stands; no stage-2 effect was computed."

**N4. MINOR: chat-mode report wording.** `report.py:145-147` says "No model passed the gate in every cell", although F1 and F4 were never scored. Say so when `expansion.mode == "chat"`.

**N5. MINOR: design text.**
- 6.3 says "no material effect" needs an interval including zero; `label` (`analysis.py:195`) also returns it when the interval excludes zero but Holm fails. Align the text.
- Section 13.1 still uses the old labels and simulation.
- JOBS now sums to 148 min, so headroom is 32 min. A resubmitted `main1` cannot have its full 56.

**N6. MINOR: retry is incomplete.** After a main-job failure, `expand` has been cancelled and `analyse2` has already exited, so the coordinator must resubmit `analyse1`, `expand` and `analyse2`. Section 10 names only the analysis job, and `fm_submit.sh` refuses a second run. Write the commands down.

**N7. MINOR: missing X2 scores crash the gate** (`analysis.py:465`), so no `gate.json` is written. It fails closed, but the note will not say why.

## Chain paths

| Path | Jobs | On disk at the end |
|---|---|---|
| Smoke fails | main1 and main2 cancelled (invalid dependency); analyse1 runs, writes STOPPED, exits 1; expand cancelled; analyse2 exits 0 | `smoke/`, `gate.json` (absent if the smoke timed out or crashed), `STOPPED_incomplete.md`, `chain.txt` |
| A main job fails or times out | analyse1 waits for both, writes STOPPED, exits 1; expand cancelled; analyse2 exits 0 | `runs/` with partial scores, STOPPED; no metrics or report (N1) |
| Rule says no | analyse1 finishes stage 1 and cancels expand; analyse2 starts, reads `expand.json`, exits 0 without writing, so overlapping with analyse1 is harmless | stage-1 metrics, `expand.json`, `report_stage1.md`, `report.md`, `SHA256SUMS` |
| Same, but `scancel` fails | expand's own guard does no work; analyse2 exits 0 | same |
| Mode chat | expand scores F2 and F3; analyse2 checks only those and runs stage 2 | plus `metrics_stage2.json`; `report.md` replaced (N4) |
| Mode full | as above with F1–F4 | same, with attribution |
| Expansion fails | analyse2 writes STOPPED, exits 1 | stage-1 outputs and checksums intact; STOPPED with the false sentence (N3) |
| analyse1 crashes after `expand.json` with expand true | expand cancelled; analyse2 writes STOPPED | `metrics_stage1.json`, `expand.json`; possibly no report |

In every path no job is left queued, assuming ICE honours `--kill-on-invalid-dep`, and no failed gate is bypassed.

My scratch worktree and files are removed, and no process of mine is still running.

**Correction to row 2:** at 87ac285 `main1` is 13 cells (Qwen 9, OLMo 4); with the 56-minute limit and 60 s load floors its ceiling is 0.0707 s/unit.

