# Lexsem diagnostic: per-item scores and CPU recomputation

**What this backs.** The frozen lexical/semantic diagnostic (tag `lexsem-design-frozen-2026-11-26`, commit 46e255b;
results in `notes/lexsem_results.md`). It covers 450 failed ALFWorld actions, 300 at later steps and 150 at step 0,
scored in ten arms with their floor rescorings. In the report it backs:

- Figure 3: the cells `qwen_plain.first.later`, `qwen_plain.yn.later` and `llama_chat.yn.later`, with their `G`,
  `A.numerator_nats` and `delta_nats.<sentence>` values.
- The lexsem sentence rows of Table 2. "There is a X somewhere in the room" is 129% of Qwen's effect and 93% of
  Llama's. The other rows are the homonym, the description, the denial (−42% and −68%), word-listing (95% and 44%)
  and "Ignore the X".
- The statement that no single account was picked out in any of the 30 gated model × readout × step cells.

The run compares every quantity in `notes/lexsem_metrics.json.gz` and `notes/lexsem_metrics_gate2_off.json.gz`. That
includes all ten arms, the floors, the cross-arm family analyses, the bridge and the archived stage-0 comparison.

**Command** (from the top level of the extracted ZIP, with the Python environment from `repro/requirements-rq2.txt`):

    python repro/secondary/lexsem/recompute.py           # one line per compared quantity (about 290,000 lines)
    python repro/secondary/lexsem/recompute.py --quiet   # only non-matching quantities, Figure 3 values, summary

**Expected summary line:**

    lexsem: 289615 compared, 289577 match (max relative difference 1.0e-12); 38 ill-conditioned interval values not matched (reported as ILLCOND); 0 mismatch; ... s

The exit status is 0. The run takes 35 to 50 s on a laptop CPU (Apple silicon), and about 60 s if every line is
printed.

**What runs.** The study's own frozen analysis, `wf.lexsem_analysis.run`, from this repository's main. The files
`wf/lexsem_analysis.py`, `wf/lexsem_family.py`, `wf/lexsem_rules.py` and `wf/lexsem.py` are byte-identical between
the freeze tag (46e255b) and main. The script runs the analysis twice, each time in a subprocess:

1. The first run makes the same call as `python -m wf.lexsem_analysis --dir runs/lexsem --stage0-index <index>`
   (the original analysis was CPU job 7365054). Its output is compared with `notes/lexsem_metrics.json.gz`.
2. The second run makes the same call as `scripts/lexsem/sensitivity_gate2.py` (gate 2's first-token mass rule
   switched off). Its output is compared with `notes/lexsem_metrics_gate2_off.json.gz`.

The bootstrap uses the original seed (20260924) and 2,000 draws. `data/` has no environment or commit files, so two
checks are skipped: the environment check (`require_env=False`) and the commit check (`--expect-commit`). Neither
check changes any number. `data/SOURCES.json` records the commit of every source file instead.

**How quantities are compared.** A value counts as a match if it is identical or within a relative difference of
1e-9. Strings, booleans and nulls must be identical. About 18,000 numbers per file differ in their last bits (relative
difference up to 1e-12). Running the original code on the original, unreduced run files on the same laptop gives
outputs that are byte-identical to this script's (both files). That run shows the same last-bit differences from
the committed files, so the differences come from the machine's floating-point arithmetic (the bootstrap's BLAS matrix
products), not from the data reduction.

19 values per file are reported as **ILLCOND** and not counted as matches. All of them are in the
Qwen3-8B-Base first-token arm, which failed gate 1 and so is reported "not read". Each one is an interval endpoint or
undefined-draw count of a bootstrap ratio for which some draws had a denominator of exactly zero
(`n_draws_undefined` > 0). Whether a sum comes out at exactly zero depends on those last bits, so the endpoints can
move (for example, a committed 15.45 against a recomputed 16.00, and a count of 2 undefined draws against 5). The
script prints both values for each of them. Their point estimates match, and every reading and every other key
matches.

**What `data/` holds** (2.5 MB, gzip with fixed headers, built by `extract.py`). It contains only numbers and opaque
identifiers:

- Per arm: the item id, the game id (`valid_unseen/k`), the stratum, and, for each condition key and readout format,
  the stored log-probabilities and logits (lp_a, lp_b, z_a, z_b) at full precision. For the success text and the
  failure text it also holds the sum of the per-token log-probabilities, which is the only way the analysis uses them.
- Items: the few-shot flag, a "the action is take" flag, the scene-prevalence numbers, and a salted hash of the
  object name. The hash is used to look up the recognition checks.
- The recognition checks: form, object hash, and whether the check passed.
- The 1,350 rows of the archived stage-0 index that the analysis reads.

Nothing in `data/` is prompt text, sentence text, action text or an object name.

**Models included.** Qwen3-8B (plain text and the empty-think-block format), Qwen3-4B (both formats), Qwen3-14B (both
formats), Qwen3-8B-Base, Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct, and Llama-3.1-8B base. This study used no
Word2World checkpoint, so nothing is excluded and every committed number is covered.
