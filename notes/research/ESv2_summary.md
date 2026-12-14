# ES-v2 in brief

**Status.** NOT frozen. NOT approved. Nothing run on a GPU. Design, simulation and CPU code only, written unattended on
2026-12-13 and 2026-12-14. One independent methodological review (verdict "not ready": two blocking, six major and four
minor findings) is saved verbatim in `review_ESv2_method_2026-12-14.md`. Every finding is accepted and answered in
[ESv2_design.md](ESv2_design.md), section 11. The fixes have **not** been re-checked by a reviewer.

**What it is.** Small language models are fine-tuned as world models of a simulated house and asked whether a take will
succeed. The task line (the goal) moves their predictions. The question is how that goal term behaves as evidence
against success grows. Four accounts compete:
- it stays the same and is outweighed (counteraction);
- it fades with evidence (attenuation);
- it fades where the training data are thin (data-limited learning);
- it drops where the history settles the outcome (suppression).

The earlier attempt, ESp, used repeated looks into one box as graded evidence; the models read the first look and barely
the rest, so nothing could be tested. ES-v2 makes four changes:
- it uses one observation per probe, from sensors of known reliability;
- it trains new models on data in which each sensor occurs;
- it randomizes, per training seed, how often each sensor occurs, so that data support is not tied to strength;
- it adds an object-specific sensor whose single "empty" reply settles the outcome for one object and leaves it open
  for the other, so that settled and open can be compared with identical histories.

Four training distributions cross "the goal is informative" with "the logging agent's choices reveal hidden
information".

**What it can conclude.**
- Counteraction: the selection-based goal term survives, within margins, both across open evidence strengths and at the
  same token's settled query.
- Attenuation across the open range.
- Whether the open-range goal term follows data exposure at fixed strength.
- Whether legitimate goal use is kept.
- As a secondary, in the full version only: whether the two sources of goal dependence add.

**What it cannot conclude.**
- **It cannot say "suppression."** A goal term that fades faster at stronger evidence, a goal term learned only where
  the data show successes (the settled query has none), and a readout that collapses below the open range all produce
  the same drop at the settled query. A drop is therefore reported with its mechanism open. The review established
  this.
- Whether models read accumulated evidence (ESp's failure is sidestepped, not explained).
- Anything about pretrained models without this training, natural agent data, mechanism or other worlds.

**Gates.** All are contrast-blind and are read from the null arm's neutral line, scored and frozen before any goal line
is scored:
- the slope of registration on exact evidence weight, with its 95% interval above 0.7;
- the decisive cells registered beyond the strongest primary sensor in 80% of seeds;
- the object-specific sensor read object by object.

A 4-seed pilot chooses the training size (40,000 episodes, else 80,000); if neither passes, the study stops. Further
checks: no goal effect in the null arm, the coupling learned, legitimate use learned.

**Power.** Simulated with seed variance from committed DR3/ESp metrics (failed-retry SDs for settled cells, open-cell SDs
rising as support thins). Establishing counteraction needs about **64 seeds per arm**: 0.95, or 0.50 to 0.65 under
pessimistic inputs. 32 seeds detect a 1-nat settled drop (0.97) and attenuation of slope −0.15 (0.95). 16 seeds detect
only large effects.

**Cost** (projected from measured DR3 and ESp rates):

| Version | Arms × seeds | GPU-hours |
|---|---|---|
| detection only | 3 × 16 | 7.6 to 14.9 |
| minimal | 3 × 32 | 14.4 to 28.0 |
| full | 4 × 64 | 37.3 to 71.7 |

The unallocated budget is 7.4 GPU-hours and ICE access ends on 17 December, so this is a future experiment. The
64-seed version fits better on ES-1's from-scratch CPU platform.

**Needs the owner's decision.**
- Whether a design that cannot read suppression is worth running.
- The platform (CPU from-scratch or Qwen3-1.7B-Base) and any GPU allocation.
- The object-specific sensor as the primary settlement comparison.
- The gate thresholds and pilot sizes.
- Dropping ES's context and reversed arms.
- A hold-out variant that could address the zero-support limit.
- A re-check of the post-review fixes before implementation.
