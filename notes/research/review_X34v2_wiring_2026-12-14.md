# X34 v2 wiring review (2026-12-14)

(Saved as delivered by a fresh reviewer given only file paths and the intended behaviour; review of commit 91a4009.)

I reviewed commit 91a4009 against its parent 3d959e9. Nothing I found blocks submission. The item subsets for the derived runs are correct. I found three major issues, all about operation and priority, and several minor ones.

## What I checked and found correct

**Coverage of the planned arms.** I ran a synthetic key-matched build: 2,000 U items with 5 match keys, one key short of N0 items so that some U items are unmatched, plus 600 I0 and 600 I1 items, in shuffled file order. On it, `subset_items` split the file as follows:
- The core (`v2core`) holds 2,400 items and the extension (`v2ext`) 2,499.
- Core and extension share no item, and together they hold every record in the file.
- The robustness subset (`v2rob`) holds 1,000 items, all inside the core. This holds because the 500 robustness U items are the first entries of the core's matched-U list, and `n0_for` assigns N0 items first come first served in that order.
- `analysis.primary_item_set(records, [])` returns exactly the core.

**`n0_for` cannot fail on the core.** The build marks a U item as matched only if it is among the first `taken_by_key` U items with its key, in world order. So every matched core U item has an N0 item to draw.

**Scoring a derived run.** `run_items` imposes the run's own readouts and refuses a variant the run does not allow. `_score_run_locked` refuses saved keys outside the plan, so a derived run cannot score outside its subset. Each derived run keeps its own folder, lock, `done.json` (which records its readouts) and `run_meta`. Pins and manifests resolve to the base file v2. `gates_ok` uses the base file and the tokenization check named for the run (`v2` for the core and extension, `v2rob__<variant>` for robustness).

**Other checks.**
- Scoring and costing need no MiniGrid: I imported `items` and `prompt_variants` with minigrid, gymnasium and scipy blocked.
- `bash -n` passes on all four changed shell scripts.
- `tests/research/test_x34v2_score.py` and `tests/research/test_x34v2_pipeline.py` pass (29 tests).
- The cost arithmetic is right: the core under R1 and R2, the extension under R2, and the robustness runs under R2 with three lines, with one model load per job.

## Findings

**W1 (major). The plain run `v2` can still be scored, and the handoff still tells the operator to do it.**
- Where: `wf/research/x34v2/score.py:100` (`run_items` passes any run not in `DERIVED` through unchanged), `pace/x34v2_submit.sh:158` and following (`submit_scoring`), and `notes/research/X34v2_HANDOFF.md:89`, which still shows `X34V2_RUNS="v2 x4_designed" ... score`.
- What goes wrong: the tokenization check `v2__primary` passes for the plain run, so it is accepted. It then scores R1 and R2 on all U, N0, I0 and I1 items into `scores/v2/primary`.
- Why it matters: that run costs roughly 1.5 to 2 times the planned v2 scoring. The readout never reads that folder; `read_run` joins only the `v2core` and `v2ext` folders. If `--runs` names `v2`, the completeness map looks for `scores/v2/.../done.json`, and the readout returns "no model scored" even though the scores exist.
- Fix: in `run_items` (which both `cmd_eval` and `cmd_tokcheck` call), refuse any run that is the base of a derived run, unless the call is the tokenization check of that base file. Add the same refusal in the submit helper's pin step. Update the handoff to use `v2core v2ext`.

**W2 (major). The R2 extension is scored before v1's runs inside each model's job.**
- Where: `pace/x34v2_config.sh:26`, `SCORE_RUNS="v2core v2ext x4_designed x4_crossed x3_designed x3_symmetric"`. `cmd_eval` scores the runs in that order.
- What goes wrong: under the time guard, or when the deadline cuts a resubmission (2026-12-16 21:00, about two days away), the extension (about 2,500 items × 3 lines) uses up the time before `x4_designed`, `x4_crossed` and the two `x3_*` runs.
- Why it matters: the v2 reading needs `x4_designed`. Its failure items enter `analyse_model`, and T1's label comes from it. Without it the account reading becomes "not read by v1". The power study's §4.1 treats the extension as the expendable part and has a fallback rule for an unfinished extension, so it should come last.
- Fix: `SCORE_RUNS="v2core x4_designed x4_crossed x3_designed x3_symmetric v2ext"`, or at least move `x4_designed` ahead of `v2ext`. Which runs rank where is the owner's call; record it.

**W3 (major). The final readout leaves out the robustness reading.**
- Where: `wf/research/x34v2/readout.py:347` reads robustness only if `"v2rob" in a.runs`. The `readout` stage at `pace/x34v2_submit.sh:260` defaults to `SCORE_RUNS`, which lacks `v2rob`, and `readout.py`'s own default list (line 237) lacks it too.
- What goes wrong: the documented final step, `X34V2_FINAL=1 ... readout`, never computes `robustness_secondary`. Robustness is read only by the readout the `robust` stage submits. That one is not in final mode, so if anything is incomplete it writes status only.
- Why it matters: the pre-specified secondary check may never be read in a final readout unless the operator knows to set `X34V2_RUNS`.
- Fix: read robustness whenever `scores/v2rob/<variant>` exists, independent of `--runs`, while keeping `v2rob` out of the completeness map unless it is named. Or make the `readout` stage's default include `${ROBUST_RUN}` once any `score:<variant>:*:v2rob` key is logged in `jobs.txt`.

**W4 (minor). The `robust` stage decides to skip the tokenization check on a weaker test than the job script uses.**
- Where: `pace/x34v2_submit.sh:139` tests only `g["pass"] is True`. `pace/x34v2_cpu.sbatch` also checks the items SHA and the commit, and `submit_scoring` re-checks the SHA but not the commit.
- What goes wrong: a passing check left from an older commit (for example after a re-tag) is reused. Every robustness job is then refused at run time by `check-gates`, after waiting in the queue.
- Fix: use the same test as `cpu.sbatch` (pass, `items_sha256` equal to the build gate's SHA, `commit` equal to `git rev-parse HEAD`). Ideally `submit_scoring`'s tokenization assertion should also check the commit.

**W5 (minor). Robustness jobs are ordered only against primary jobs queued at that moment.**
- Where: `pace/x34v2_submit.sh:205`.
- What goes wrong: if `robust` runs before `score`, or a primary job is resubmitted after `robust` (`X34V2_RESUBMIT=1 ... score`), the robustness jobs run in parallel with or ahead of primary work. `may_submit` limits concurrency per model and variant only.
- Why it matters: the robustness spec (§3, "Order") says a job that runs out of time loses robustness passes before any primary pass. That is not guaranteed near the deadline.
- Fix: refuse `robust` unless every smoke-passing model's primary score key is logged. In the deadline rule, say that primary resubmissions take priority; for example, cancel queued robustness jobs of that model before resubmitting.

**W6 (minor). If submitting the second variant fails, the first variant's jobs get no readout.**
- Where: `pace/x34v2_submit.sh:134`–`156`.
- What goes wrong: an `exit 1` from the second `submit_scoring` call, or from its tokenization-check submission, leaves the first variant's tokenization check and scoring jobs queued, with no readout and no message listing them.
- Fix: before exiting, print `ids_all`, or cancel them.

**W7 (minor). The v2-specific readout logic is keyed inconsistently.**
- Where: `wf/research/x34v2/readout.py:304` (join keyed on `run == "v2"`) versus lines 337 and 347 (keyed on `kind == "v2"`).
- What goes wrong: an extra file registered with analysis kind `v2` would be cut by `primary_item_set` to a core based on world seeds. Its robustness lookup would load `v2rob` scores against the wrong SHA and raise, so the whole run would be reported as an error.
- Fix: apply `primary_item_set` and the robustness block only when `run == "v2"`.

**W8 (minor). `report.md` does not say which item set v2 was read on.**
- Where: `wf/research/x34v2/readout.py:194`–`210` (`_md`).
- Why it matters: whether a model was read on the full build or on the core changes the power of its result (82% against 36% for a true T3 of 0.2). The report shows neither `primary_item_set.mode` nor the robustness readings, and those sit only in `metrics.json`.
- Fix: print the mode and item count per model, and the robustness reading per model and variant.

**W9 (minor). The 600-U core is defined by four separate constants.**
- Where: `score.CORE_U`, `prompt_variants.CORE_U`, the `n0_for`-based default `items.core_subset(n_u=600)`, and `analysis.primary_item_set(n_core=600)`. All are 600 today.
- Why it matters: the test monkeypatches only `S.CORE_U`. A future change to one constant would silently make the scored core differ from the readout's fallback core, or put the robustness subset outside the scored core.
- Fix: define one constant (for example in `items.py`), import it everywhere, and add a test asserting they are equal.

**W10 (minor). The settled-class quota is not recorded with the jobs, and the handoff is stale.**
- Where: `pace/x34v2_submit.sh:84` and `:97` (`cfg`), and `notes/research/X34v2_HANDOFF.md:84`.
- What goes wrong: `X34V2_PER_CLASS_SETTLED` reaches the build and gate jobs only through `--export=ALL`, so it is not written to `jobs.txt`. The handoff still describes `X34V2_PER_CLASS=900` as "per-class count", although it now sets only the U quota.
- Fix: add `"X34V2_PER_CLASS_SETTLED=${PER_CLASS_SETTLED}"` to both `cfg` arrays, and update the handoff, including the `robust` stage and `X34V2_ROBUST_TIME`.

**Nit.** In `wf/research/x34v2/cost.py:115`, `--robustness-factor 1.2` also inflates `notes_reworded`, whose prompts are about as long as the primary's. This is conservative, so harmless, but the comment attributes the factor to `fewshot_gap` only.
