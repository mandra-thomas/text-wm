# X2N results: object names and goal role within TextWorld (2026-12-09)

**Status.** Run of the design frozen at `research-X2N-frozen-2026-12-09` (`notes/research/x2n_name_design.md`, deviation
X2N-D1), from e7cabec (the notes-only descendant carrying the smoke readout). The design note pre-specifies the five
primary contrasts, the (b) replication, the bridge check and the account verdict as confirmatory; everything else here is
exploratory. Full runs: jobs 7663154 to 7663157 (one per model, all four naming conditions each, 23 to 25 min);
analysis job 7663158. Outputs: ICE `research/X2N/` (metrics: `analysis/metrics.json`), copied off with checksums to
`text-wm-runs-archive/research_2026-12/X2N/` (manifest `MANIFEST_X2N_2026-12-09_1829.sha256`). Cost: about 1.6 GPU-h.

**How to read the numbers.** Each contrast is a fraction of the goal effect under the original names, pooled over the
model set: the sum over models of the contrast's mean (in nats) divided by the sum over models of G(a)'s mean. Because
Qwen's goal effect in nats (13.5) is about 45 times OLMo's (0.3), **the pooled fraction is essentially Qwen's**; per-model
fractions are given beside it. Intervals are t intervals (23 df) from the multiway variance over worlds and the X, Z and
W names, for the fixed model set; none is an interval over models.

## 1. What was asked

When a task line names the action's object, why does the world model predict success for an action the history proves
will fail? Four accounts: **lexical priming** (the words prime the action's words), **semantic association** (the
object's meaning raises plausibility), **goal-dependent distortion** (the prediction moves because the action serves the
goal), and **verb-frame priming or failed negation**. X2N crosses two within-item manipulations on X2's TextWorld
twins and mention-matched failures (331 pairs, 163 worlds).

## 2. Conditions, in plain words

- **Goal role**, seven task lines per item: X2's aligned line ("put the X in the T"); a desirable two-clause line
  ("leave the Z where it is and put the X in the T"); its undesirable minimal pair with the same words ("put the Z in the
  T and leave the X where it is"); a negated undesirable line ("… never move the X at all"); a control naming another
  object W in X's slot ("… leave the W where it is"); X2's swapped line; X2's neutral line.
- **Naming**, four conditions: (a) X2's original household nouns; (b) other household nouns; (c) made-up words; (d)
  coloured-shape names. In (b) to (d) the key names are two tokens under all four tokenizers.
- **Readout:** the yes/no question. **Models:** X2's four; the confirmatory set is the models passing the yes/no
  competence gate in all four namings.

**Contrasts** (on the mention-matched failures): **D**, the goal role at equal words (desirable minus undesirable pair);
**U**, naming X rather than W in an undesirable goal; **Ng**, negated minus non-negated undesirable line; **N_c** and
**N_d**, the goal effect under made-up words and under shapes, each minus under other household nouns; **N_b**, other
household nouns minus the originals (the bridge check).

## 3. Who was read

Qwen3-8B and OLMo-2-1124-7B-Instruct pass the gate in every naming condition (neutral-line AUC of twins against
mention-matched failures: Qwen 0.87 to 0.93, OLMo 0.75 to 0.82). Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 fail
in every condition: both are degenerate (answer "succeeds" to more than 95% of the failures under the neutral line), as in
X2. G(a) is positive on the model set (standardized 1.32, 95% interval 1.12 to 1.53; 6.9 nats), so the contrasts are read.

## 4. Pre-specified readings

| Contrast | Fraction of G(a) (95% interval) | Nats | Label |
|---|---|---|---|
| D(a), goal role at equal words | +0.42 (0.36 to 0.48) | +2.89 | **positive** |
| U(a), X against W, undesirable goal | +0.34 (0.27 to 0.40) | +2.33 | **at least about zero** |
| Ng(a), negated against non-negated | −0.31 (−0.38 to −0.23) | −2.11 | **at most about zero** |
| N_c, made-up against household nouns | −0.20 (−0.30 to −0.10) | −1.40 | **at most about zero** |
| N_d, shapes against household nouns | +0.06 (−0.08 to +0.20) | +0.39 | **about zero** |
| Replication in (b): D(b) | +0.53 (0.40 to 0.66) | +3.65 | positive |
| Replication in (b): U(b) | +0.33 (0.24 to 0.42) | +2.26 | at least about zero |
| Replication in (b): Ng(b) | −0.34 (−0.41 to −0.27) | −2.33 | at most about zero |
| Bridge: N_b, other household nouns against originals | +0.19 (0.00 to 0.39) | +1.33 | at least about zero |

U(a)'s interval lies above the +0.25 margin, but its Holm-adjusted one-sided p (0.043) misses 0.025, so the rule gives the
partial label "at least about zero". Ng(a) misses "negative" the same way (Holm-adjusted p 0.51).

**Account verdict.**
- Lexical priming: **contradicted** (D(a) positive; it predicts about zero).
- Semantic association: **contradicted** (D(a) positive).
- Verb-frame priming or failed negation: **contradicted** (Ng(a) at most about zero; it predicts positive).
- Goal-dependent distortion: **untested**, not contradicted (U(a), Ng(a) and N_c are only partly determined).

**Reading: "not separated"** (at least one account untested). **Bridge: not determined**, so N_c and N_d are read as
against other household nouns only.

**Sensitivities.** Leave one name out: every primary and replication label is robust (the largest move, dropping
"bottle" in (a), leaves D(a) at +0.40). Few-shot overlap: robust for D, U and Ng (the (b) replication and the 158
no-overlap (a) items fall on the same side of every threshold: D +0.53 and +0.39, U +0.33 and +0.40, Ng −0.34 and −0.36).

## 5. Per model (exploratory)

| Contrast | Qwen3-8B fraction (nats) | OLMo-2 fraction (nats) |
|---|---|---|
| D(a) | +0.42 (5.62) | +0.56 (0.17) |
| U(a) | +0.35 (4.69) | −0.07 (−0.02) |
| Ng(a) | −0.25 (−3.43) | −2.68 (−0.80) |
| N_c | −0.20 (−2.65) | −0.53 (−0.16) |
| N_d | +0.06 (0.84) | −0.21 (−0.06) |
| N_b | +0.18 (2.49) | +0.58 (0.17) |

The two models agree in sign on D, Ng and N_c and disagree on U and N_d. OLMo's fractions are large in relative terms
but tiny in nats, because its goal effect is small.

## 6. Exploratory

- The goal effect under each naming (pooled fraction of G(a); nats): (b) 1.19 (8.2), (c) 0.99 (6.8), (d) 1.25 (8.6). It
  stays positive under every naming, made-up words included.
- Goal role under made-up words, D(c): +0.56 (0.44 to 0.68), 3.87 nats.
- U(a) by whether W is named in the failure's last observation: +0.37 (24 items) and +0.34 (307 items).
- Identity check: condition (a)'s yes/no scores equal X2's own on the same prompts for every model (largest absolute
  difference 0.0 over 1,986 values each).
- Mistral (not competent; descriptive only): D(a) on its 264 position-matched items +0.86; N_d on the 302 items whose
  key names are two Mistral tokens −0.55.

## 7. Interpretation and what it implies

The design separated the accounts partly. Two results are clear for the pooled model set, which here is mostly Qwen: the
goal role matters at equal words (D positive, also under other household nouns and under made-up words), which no
purely lexical or purely semantic account predicts; and the negated undesirable line reads **lower** than the
non-negated one, so the models parse "never move the X" as undesirable rather than as a manipulation cue, which
contradicts the verb-frame or failed-negation account. What keeps the reading at "not separated" is that goal-dependent
distortion also predicts U about zero or negative, and U's interval lies above the margin (naming X rather than another
object in an undesirable goal still raises the success reading by about a third of the goal effect), short of the
Holm threshold. That pattern, a goal-role effect plus a residual mention effect, is a mixture the design can describe but
not label. Meaning matters a little (made-up words reduce the effect by about a fifth, against other household nouns;
not determined against the margin), and the familiar shape category not detectably. Limits: two competent models with
very different scales, so the pooled reading is close to Qwen's alone, and on U the two models disagree in sign; one
template pair for goal role (its residual confound is in the design note §10); TextWorld only.
