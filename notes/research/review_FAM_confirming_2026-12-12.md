# FAM: confirming review (method and code), 2026-12-12

The same reviewer agent as `review_FAM_method_code_2026-12-12.md`, asked to check the revision at commit 5e4ec10. Saved verbatim below: first the full review it sent to the FAM agent, then its hand-back summary to the coordinator. The response is in `FAM_design.md`, section 18.

---

## Full review (as sent to the FAM agent)

FAM confirming review (commit 5e4ec10): freeze after the listed fixes. Finding 1 below is the one that matters.

Verdict: **freeze after the listed fixes**. The 32 tests pass. Findings 1 to 17 of the first review are fixed, or answered acceptably, in code and in the design note. One new problem matters: the spread conditions accept a backbone in which no individual item shows the effect. That problem was already in B2's conditions, not created by the relaxation, but the revision does not close it, and it goes to the heart of what FAM claims.

I checked the following:
- **Positive control.** OLMo's runs now read "replicated" on seeds 3 to 8 and 3 to 10 (a test checks this). The verdict-level resampling looks sound.
- **Verdict rules.** S is now in the competence and optimisation rules, there are new rules for generator dependence and run provenance, and "acquired but not spread" now requires F3's 95% lower bound to be at least 0.810.
- **Infrastructure stops.** The calibration gate returns "incomplete" (exit 75) for unfinished runs, and the analysis waits on missing or incomplete gate results.
- **Bash.** The stable symlink is passed as `--base`, so resume works across jobs; the trap removes the symlink only if it points into this job's own `$LOCAL`. The gate now runs before the exploratory scoring, with `crc` and `exit $crc` handled correctly under `set -e`. The `OPATH` lookup is guarded, and the base scoring is bounded by `timeout`. The first time estimate comes from the calibration runs' `run_wall_sec`, and retried runs are not timed. The robustness subset now runs after seeds 3 to 5. The analysis job checks the freeze tag and a clean tree.

## 1 (Major, new in effect). A planted backbone with no item-level dissociation is called "replicated" (verified)

I planted a P arm in which half of the retry items are fully registered (settled neutral log-odds of −6) and carry no goal effect. The other half are not registered at all (settled neutral log-odds equal to the twin's) and carry a +4 goal effect. Everything else is as in a null planting with excess +1.5. The script is `neg.py` in `/private/tmp/claude-501/s/713173697456/scratchpad/fam_review/`. The result:
- P's mean registration is 1.75, above ln 2;
- F1 is +1.99 and reads "difference";
- F4 is 0.00 and reads "no difference": not a single item is dissociated;
- both spread claims are met;
- the verdict is **replicated**.

The conditions use only means. Mean registration and mean goal effect can come from disjoint items, which is exactly the "not settled for the model" account that the conditions are meant to rule out.

The relaxed conditions themselves are not the source. Condition 3 now averages over the worlds where both arms learned the dynamics, and condition 4 asks the comparator's mean registration to reach ln 2. Neither admits a spurious spread, because the substantive conditions on P (a positive Holm difference, P's own retry effect above 0, P's registration interval above ln 2) are unchanged. This hole is inherited from B2.

**Fix.** Add a fifth spread condition, or a verdict rule before "replicated", fixed before data. For example:
- P's dissociated share on retries has a 95% interval above 0, or F4 is a positive difference; or
- P's mean goal effect on retry items with an item-level registration of at least ln 2 has a 95% interval above 0.

Then check that OLMo's runs still pass. The reference file lacks per-item data, so that check needs B2's score files. If it can only be done on the cluster, state it as a pre-registered condition with a planted negative-control test like `neg.py`, and add a test of exactly this planting.

## 2 (Minor). A fetch provenance failure is now labelled infrastructure

If the calibration job dies at the SHA-256 or revision check (exit 2), no smoke-gate file exists. `chain_state` then says "smoke gate result missing", which is classed as infrastructure, and the analysis waits until 16 December 19:30. A provenance mismatch is never retried, so this should be a stop with its own reason. Write a small marker file in `fetch()` on exit 2, and have `chain_state` read it.

## 3 (Minor). The verdict resampling overstates its precision

The resampling draws subsets without replacement from 12 seeds. Six-seed subsets overlap heavily, so "99.9% spread against both comparators" overstates how reliable a fresh six-seed draw would be. Add a with-replacement or parametric version, or reword the statement as "among subsets of OLMo's twelve seeds".

## 4 (Minor). A dirty tree can stop the analysis job permanently

The analysis job now exits 2 on a dirty tree or a missing tag. It then never submits `FAM-final`, so the analysis would never run. Low risk, but either log it loudly or let the `FAM-final` submission happen regardless.

## 5 (Note). Resuming after a calibration "incomplete" is manual

A resubmission after the calibration gate reports "incomplete" has to resubmit both the calibration and main jobs by hand; `FAM_submit_chain.sh` refuses because `JOBS` already exists. Make sure `FAM_runs.md` gives the exact commands and says the pending `FAM-final` job stays in the queue (3 slots in total).

Finding 18 (calibrating PR) not being adopted is acceptable as argued.

---

## Hand-back summary (to the coordinator)

**FAM confirming review (commit 5e4ec10): freeze after the listed fixes.** The full review has also been sent to the FAM agent (a49bc698af1f3dcbb).

**One-line verdict for the coordinator:** not yet fit to freeze. One major fix is needed: the spread conditions must require item-level dissociation, because a planted model with no dissociated item is currently called "replicated".

(The rest of the hand-back repeats findings 1 to 5 above in the same substance.)
