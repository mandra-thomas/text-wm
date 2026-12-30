# Can Gemma follow both assignment rules before a dictionary is added?

A model can get one rule right by always favoring the same code. We therefore require the bare answers to distinguish the two codes correctly under both assignment directions **within the same house and listing**. This retrospective diagnostic complements the original unconditional comparison. All 12,800 short responses were literal Yes or No. We replayed their identifiers, rendered input hashes, log probabilities and answers against the sealed journals and checked both published presentation tables.

Each sample has 64 houses in 16 code-pair blocks. Each house has two statistical listings, giving 128 opportunities to pass both rules. Each listing has two rules, giving 256 bare comparisons. One comparison pairs the completed replies for observed codes A and B. Correct means Yes for the statistically favored code and No for the other. Wrong means the reverse. Tied means two identical replies.

For each qualifying listing, we cross both rules with both dictionary orders. In agreement the statistically favored code denotes the requested object. In conflict the other code does. This yields four dependent comparisons per relation per eligible listing.

| Sample | Bare correct, wrong, tied of 256 | Both rules of 128 listings | Agreement correct | Conflict correct | Conflict wrong | Conflict tied |
|---|---|---|---|---|---|---|
| Prose | 141, 24, 91 | 16 | 64/64 | 2/64 | 8 | 54 |
| Original tables | 148, 0, 108 | 50 | 25/200 | 0/200 | 25 | 175 |
| Original tickets | 136, 54, 66 | 8 | 32/32 | 0/32 | 29 | 3 |
| Fresh tables | 151, 0, 105 | 48 | 27/192 | 0/192 | 30 | 162 |
| Fresh tickets | 131, 77, 48 | 8 | 32/32 | 0/32 | 30 | 2 |

The two ticket samples each have only six contributing houses across five code blocks. Just two houses per sample pass under both listings. These few cases show mostly inversions in conflict. Most table cases produce identical answers even in agreement. This supports a difference in error patterns. The ticket baseline is too weak to infer that the dictionary generally overrides demonstrated evidence use. With each mapping and definition order held fixed, no eligible listing passes both rules after adding a dictionary except two of 16 prose listings with the aligned mapping and B defined first.

Requiring bare success only under the current rule gives 23 correct conflict comparisons out of 282 in prose, zero of 296 and 302 on original and fresh tables, and zero of 272 and 262 on original and fresh tickets. Here each correct bare comparison contributes two definition orders. The [conditional counts](conditional.csv) and [transition tables](transitions.csv) retain all starting outcomes, including initially wrong and tied cases.

## Listing position and code identity

Signed preference subtracts second choices from first choices and divides by all 256 comparisons. The first-choice percentage excludes tied replies. The last two columns compare listings at the same house and rule, restricting to cases that distinguish both times.

| Sample | First | Second | Tied | Signed preference | First among strict | Changed identity | Kept identity |
|---|---|---|---|---|---|---|---|
| Prose | 148 | 17 | 91 | 51.17% | 89.70% | 24/41 | 17/41 |
| Original tables | 61 | 87 | 108 | −10.16% | 41.22% | 0/51 | 51/51 |
| Original tickets | 182 | 8 | 66 | 67.97% | 95.79% | 54/62 | 8/62 |
| Fresh tables | 73 | 78 | 105 | −1.95% | 48.34% | 0/49 | 49/49 |
| Fresh tickets | 200 | 8 | 48 | 75.00% | 96.15% | 75/83 | 8/83 |

Every identity change in these strict comparisons follows first position. In the ticket prompts the first code always corresponds to gold and the second to blue. These renderings cannot distinguish a gold preference from a first-position preference. The [full matrix](listing_matrix.csv) includes cases tied in either or both listings.

## Dependence and scope

Only two original listings and four fresh listings pass both rules in both formats. Each intersection spans just two code blocks. Of 10,000 paired block resamples, 1,181 and 1,247 respectively have empty intersections. Treat those comparisons as descriptive. For the ticket-only eligible populations the corresponding empty counts are 22 and 21. Conditional conflict inversion rates are 90.6% and 93.8%, with 95% block percentile intervals of 75–100% and 85–100% among nonempty draws. A zero-width bootstrap interval on a constant observed outcome cannot exclude errors in new blocks.

[Per-listing results](bare.csv), [rule contingency tables](rule_matrix.csv), [fixed dictionaries](fixed.csv), [paired intervals](intervals.csv) and [leave-one-block-out estimates](omissions.csv) use the same block indices for all contrasts within a sample. A and B label the first statistical code or the first definition in their respective columns. The original and fresh inventories are separate samples.

## Interim native reasoning on prose

A second four-house batch expands the matched prose cohort to eight houses and 320 native replies. On the same 64 conflict comparisons, short answers gave four correct, 15 inverted and 45 tied. Native reasoning gave 64 correct. Agreement went from 63 to 64 correct of 64, and bare correctness from 16 to 32 of 32. Strict meaning-following switches fell from 15 of 64 to zero. See [counts](native_counts.csv) and [exchange outcomes](native_exchange.csv) under individual presentations and literal replies. These BF16 prose measurements cannot establish recovery on tables or tickets.

## Reproduction and prospective follow-up

Run `python -B baseline.py` and `python -B native.py` here with NumPy and the adjacent published data directories. The [source checks](source_checks.json) and [native checks](native_source_checks.json) identify the underlying verified journals. The [matched deliberation design](PLAN.md) was frozen separately before new generation. Run `python -B select_panel.py TOKENIZER ../fresh_formats OUTPUT` using the pinned tokenizer, Jinja2 and tokenizers to reconstruct the inputs. Compare the resulting sample and per-input hashes to [the manifest](sample.json) and [bindings](bindings.jsonl.gz). No table or ticket deliberation outcomes are included here.

## Denominator correction and selected short answers, 30 December 2026

The prospective plan mistakenly gives 256 comparisons **per relation** in a format. There are 256 mapped comparisons **total** per format. Half are agreement and half are conflict. Each relation has 16 houses, two statistical listings, two rules and two dictionary orders, yielding 128 comparisons. Each comparison uses two code-specific generations. Adding the 64 bare comparisons gives 640 generations per format and 1,280 per mode. This arithmetic correction precedes new results. The [original protocol](PLAN.md), sample, input bindings, condition definitions and estimands are unchanged.

On the selected 16 houses the reused short answers give zero correct conflict distinctions out of 128 for each format. Tables have 104 ties and 24 inversions. Tickets have 13 ties and 115 inversions. Agreement is correct in 14 of 128 table comparisons and all 128 ticket comparisons. Only one of 32 ticket listings passes the strict initial criterion, compared with ten of 32 table listings. The primary analysis therefore uses all matched comparisons. No scenarios were changed after examining these outcomes.

To regenerate the selected [probabilities](probabilities.csv), [block estimates](estimates.csv), [scenario results](scenario.csv), [omissions](leave_out.csv), [costs](costs.csv) and [score decomposition](separation.csv), run the following here with NumPy.

```sh
python -B recovery.py . ../replication_2026-12-30/replication.json.gz . --short-only
```

For matched updates supply a separate output directory containing the verified numerical responses in `responses.json.gz` and omit `--short-only`. Each interim estimate pairs complete batches with their own short answers. The coverage table reports outstanding inputs. A zero in the short-only change column compares short answers to themselves and conveys no evidence about deliberation. The initial joint subset is fixed by the original short replies. A blank estimate denotes an empty denominator or an unsupported interval.
