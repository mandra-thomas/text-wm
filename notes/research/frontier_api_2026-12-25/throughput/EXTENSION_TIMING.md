# How much of the API campaign is left?

This snapshot at **12:13:32 UTC on 25 December 2026** updates the [earlier timing study](README.md). Both providers now have sealed core plans. Counts are unique requests still to dispatch, after checking each planned draw against every existing reservation. A truncated answer consumes its draw. It can fail a scientific screen even though its service time is counted. No estimates below require repeat calls.

## Work that can advance at the snapshot

**DeepSeek** — 14,144 released static core requests remain, alongside 768 requests in individually eligible extension panels. At the measured rates, 14,912 requests need 57.5 min of active service or 2.42 h at the observed elapsed rate. The current extension stages fit together at their admission estimates.

**OpenAI** — All 832 released static core requests have finished. There are 1,376 requests in individually eligible extension panels. At the measured rates, 1,376 requests need 15.9 min of active service or 49.9 min at the observed elapsed rate. Their combined admission estimates exceed current capacity. This timing is conditional on later financial checks.

Each eligible extension is the first unfinished stage after its preceding gates have passed. Its admission estimate fits the current financial margin when assessed alone. These stages compete for that margin. Funding-deferred stages fail even that individual check. Later stages require additional scientific decisions. Held core and repair columns refer to separate household retrieval experiments under wording review.

| Model and reasoning | Released core | Held core | Eligible extension | Funding deferred | Later stages | Repair review |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek Flash, disabled | 2,832 | 64 | 24 | 0 | 420 | 1,608 |
| DeepSeek Flash, high | 3,066 | 64 | 104 | 0 | 4,868 | 1,808 |
| DeepSeek V4 Pro, disabled | 5,166 | 64 | 536 | 0 | 3,972 | 1,808 |
| DeepSeek V4 Pro, high | 3,080 | 64 | 104 | 0 | 4,868 | 1,808 |
| GPT-6 Luna, disabled | 0 | 64 | 888 | 0 | 3,328 | 1,808 |
| GPT-6 Luna, high | 0 | 64 | 104 | 0 | 4,868 | 1,808 |
| GPT-6.1 Terra, disabled | 0 | 0 | 72 | 0 | 4,224 | 1,808 |
| GPT-6.1 Terra, high | 0 | 0 | 104 | 0 | 4,868 | 1,808 |
| GPT-6.2 Sol, low | 0 | 0 | 104 | 0 | 4,868 | 1,808 |
| GPT-6.2 Sol, high | 0 | 0 | 104 | 0 | 4,868 | 1,808 |
| GPT-6.3 Astra, low | 0 | 0 | 0 | 104 | 4,868 | 1,808 |
| GPT-6.3 Astra, high | 0 | 0 | 0 | 104 | 4,868 | 1,808 |
| **DeepSeek total** | 14,144 | 256 | 768 | 0 | 14,128 | 7,032 |
| **OpenAI total** | 0 | 128 | 1,376 | 208 | 36,760 | 14,464 |

The released DeepSeek core contains 5,136 crafting, 6,912 source and 2,096 prediction draws. OpenAI completed its first retrieval tier and its admitted decision and prediction panels. All main-study reservations reconcile to the registered core and extension panels, including completed stages.

Both DeepSeek models completed all 312 fresh measurement diagnostics with reasoning disabled. Both passed the prospective first-position score screen. Behavior remains diagnostic. The revised scheduler allows up to five independently checked slices **per setting per visit**, starting at eight requests and continuing in groups of up to 96. Both checks have zero outstanding requests. The original house score gates remain closed for all four candidates.

Flash with reasoning disabled failed the assignment-role screen and one wording screen, excluding 4,352 future draws. Luna and Terra with reasoning disabled failed the poster screen. Across all OpenAI settings, 1,288 future draws are excluded by failed gates. None of these exclusions is a temporary scheduling delay.

## Service time and scheduling

Only main-study requests enter the rates. Active seconds are the union of recorded start-to-finish intervals within a provider, counting overlap once. Elapsed seconds run from its first main request through the snapshot, including work on other models, publication, pauses and waiting. Outstanding reservations count toward neither rate numerator nor remaining draws. The provider rates describe the observed mixture of models and reasoning settings. They do not measure each model in isolation.

| Provider | Timed calls | Truncated | Outstanding | Active seconds | Elapsed seconds | Active calls/s | Elapsed calls/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek | 6,359 | 799 | 1 | 1471.11 | 3708.69 | 4.32 | 1.71 |
| OpenAI | 976 | 1 | 0 | 678.00 | 2124.34 | 1.44 | 0.46 |

The OpenAI eight-worker benchmark comprised 1 cohort with 24 calls in 18.29 seconds, or 1.31 calls per second. At four workers, 75 benchmark cohorts averaged 1.33 calls per second in aggregate. These mixes differ. The small eight-worker sample does not establish a speedup. At 64 workers, 10 DeepSeek cohorts averaged 4.77 calls per second. The projections below use all timed main-study requests.

Each time pair gives the active estimate first and the elapsed-rate estimate second. Review and deferred rows are scenarios only. A time pair applies after release and excludes waiting for scientific or funding decisions. Services for different studies share capacity.

| Study and status | DeepSeek calls | DeepSeek time | OpenAI calls | OpenAI time |
|---|---:|---:|---:|---:|
| Core crafting | 5,136 | 19.8 min / 49.9 min | 0 | — |
| Core source | 6,912 | 26.7 min / 1.12 h | 0 | — |
| Core prediction | 2,096 | 8.1 min / 20.4 min | 0 | — |
| Direct measurement validation | 0 | — | 0 | — |
| Assignment-role screens and controls | 648 | 2.5 min / 6.3 min | 1,248 | 14.4 min / 45.3 min |
| Poster screens and primary judgments | 120 | 0.5 min / 1.2 min | 128 | 1.5 min / 4.6 min |
| Second retrieval tier under review | 256 | 1.0 min / 2.5 min | 128 | 1.5 min / 4.6 min |
| Retrieval repair under review | 7,032 | 27.1 min / 1.14 h | 14,464 | 2.79 h / 8.75 h |
| Funding-deferred screens | 0 | — | 208 | 2.4 min / 7.5 min |
| Conditional assignment-role stages | 11,776 | 45.4 min / 1.91 h | 32,896 | 6.35 h / 19.89 h |
| Conditional poster stages | 2,352 | 9.1 min / 22.9 min | 3,864 | 44.7 min / 2.34 h |

The 6 latest completed checkpoint intervals were 8.12, 2.44, 6.91, 14.36, 7.94, 11.34 minutes. The median was 8.03 minutes. To illustrate sensitivity, the range below uses the second shortest and second longest measured intervals. This small sample includes interruptions. It cannot establish a confidence interval or a reliable completion deadline.

## Calendar time under the current scheduler

The controller caps a core cycle at 768 requests per provider and can shorten the slower side when both have active core work. The assignment-role and poster studies each advance one panel slice per provider in a cycle. A new panel starts with eight calls. Pilots can continue immediately, while larger panels wait until the next cycle. Subsequent slices contain at most 64 role calls or 32 poster calls. Multiple studies can share a cycle. The largest visit count controls the scheduling estimate.

| Provider | Core cycles | Role visits | Poster visits | Median-cadence time | Cadence sensitivity |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 19 | 10 | 4 | 2.54 h | 2.19–3.59 h |
| OpenAI | 0 | 19 | 4 | 2.54 h | 2.19–3.59 h |

These are cycle counts for the currently eligible stages if they retain funding and are served without intervening work. New stages can take priority as earlier panels qualify. Core completions may shorten later cycles. OpenAI can continue independent extensions while its core waits for retrieval validation. Its remaining extensions can therefore progress even though an unrelated core endpoint is on hold.

If all remaining screens passed and all funding checks cleared, including currently deferred screens, the assignment-role study would dominate the static extensions.

- DeepSeek would need 202 role visits and 84 poster visits. The longer sequence would take 27.05 h at the median checkpoint interval.
- OpenAI would need 558 role visits and 138 poster visits. The longer sequence would take 74.71 h at the median checkpoint interval.

Slower model mixes, host downtime and off-peak scheduling can extend the calendar. No unsubmitted asynchronous jobs are assumed here.

## Funding and adaptive games

The financial check protects future core draws, including the held retrieval tier. It now releases the forecast for each verified paid or fully reserved request instead of counting that draw again until the entire panel closes. It also counts the remaining game commitments once. A panel enters the next slice only if the larger of its remaining cost forecast and next slice reservation fits at that time.

| Provider | Eligible stages USD | Funding-deferred stages USD | Later stages USD | Repair review USD | Eligible estimates fit together |
|---|---:|---:|---:|---:|---:|
| DeepSeek | 0.93 | 0.00 | 25.21 | 5.47 | Yes |
| OpenAI | 1.81 | 4.94 | 167.54 | 55.44 | No |

These estimates describe the admission screen. Actual charges depend on the responses. They are recalculated as calls settle. A panel can pause even after passing its first screen. No expected finish date is assigned to an unfunded or scientifically held panel.

The eight-game DeepSeek crafting study has four settings with up to 192 new continuation calls each. Opening draws already dispatched are DeepSeek Flash (disabled) 364 of 364, DeepSeek Flash (high) 229 of 364, DeepSeek V4 Pro (disabled) 228 of 364, DeepSeek V4 Pro (high) 225 of 364. The observed openings include 0 invalid answers. Strict opening completeness and sequential history control continuation. Up to 768 additional draws correspond to 3.0 min / 7.5 min before sequential waits. OpenAI has no sealed eight-game study.

Only after successful eight-game completion can a disabled-reasoning DeepSeek setting enter [the six-policy experiment](../rollout_extension/PROTOCOL.md). The 18-game development check uses a separate competence rule. The 36-game subset is mutually exclusive with the 180-game evaluation. Each phase must reserve its complete worst case before starting. The following maxima account for identical opening prompts. Service times use the provider mixture solely as a reference.

| Phase | Maximum distinct requests | DeepSeek time at maximum | Flash reserve USD | Pro reserve USD | Minimum cycles at maximum |
|---|---:|---:|---:|---:|---:|
| Development | 829 | 3.2 min / 8.1 min | 0.94 | 4.09 | 4 |
| 36 games | 9,396 | 36.2 min / 1.52 h | 10.69 | 46.66 | 37 |
| 180 games | 47,493 | 3.05 h / 7.69 h | 54.40 | 237.42 | 186 |

Each 256-call slice advances one set of ready menus for a setting. The cycle estimates are lower bounds at the maximum call count because choices depend on prior actions. At the snapshot, DeepSeek Flash can individually cover development and 36 games, while DeepSeek V4 Pro can individually cover development. Recheck at admission because commitments change. The original calibrated score experiment remains unassessable for these hosted models.

## Planning beyond inference

The registered panels already have executable implementations. No additional implementation delay is assumed for the eligible draws. For a genuinely new control or a required repair, allow 2–6 hours for implementation and fixture tests. After a decisive panel closes, allow 2–4 hours for an independent reconstruction, missingness checks and interpretation, then a further 4–8 hours to integrate and verify the manuscript. These are planning allowances in analyst hours, separate from measured service and checkpoint times. Review can overlap later inference. An unresolved wording issue, an unsuccessful pilot or a funding hold can remove an endpoint entirely.

The released static workload is compatible with same-day results under the measured conditions. A complete all-model campaign within three to five days cannot be promised. That scenario requires additional scientific passes, funding clearance and enough sequential visits. See the [current milestones](../extensions/RESULTS.md) for later changes.

Table checksum (SHA-256 over all lines beginning with a vertical bar, in order, each with a single line feed) is `81df16288baa41741a6a9a7511923be68d59f45c2cb44bb85d7e3e2ec99d332e`.
