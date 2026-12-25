# Measured API throughput and remaining work

Each row counts a saved response with a start and finish timestamp. Median and 95th-percentile latency include network and service time. Active requests per second divides completed calls by the union of their service intervals. Elapsed throughput also includes time spent on other settings, holds, analysis and publication. Tokens include input and output; output tokens include any reported reasoning tokens. Idle time for one setting can be productive time for another.

| Provider / model / effort | Responses | Median / p95 seconds | Peak overlap | Active / elapsed requests per second | Active input + output / output-only tokens per second | Idle seconds within setting span |
|---|---:|---:|---:|---:|---:|---:|
| deepseek/deepseek-flash/high | 970 | 1.69 / 9.99 | 28 | 1.76 / 0.33 | 1504.7 / 893.5 | 2385.1 |
| deepseek/deepseek-flash/none | 1900 | 1.10 / 1.50 | 23 | 3.82 / 0.65 | 1310.2 / 8.0 | 2438.7 |
| deepseek/deepseek-v4-pro/high | 688 | 17.35 / 34.60 | 52 | 0.60 / 0.23 | 920.5 / 685.1 | 1813.7 |
| deepseek/deepseek-v4-pro/none | 1068 | 1.84 / 2.84 | 32 | 2.07 / 0.36 | 664.5 / 3.5 | 2414.5 |
| openai/gpt-6-luna/high | 178 | 1.45 / 5.00 | 4 | 0.93 / 0.04 | 447.6 / 107.4 | 4113.5 |
| openai/gpt-6-luna/none | 290 | 1.25 / 1.75 | 4 | 1.58 / 0.07 | 581.4 / 10.2 | 4143.7 |
| openai/gpt-6.1-terra/high | 177 | 2.85 / 17.00 | 4 | 0.40 / 0.04 | 268.2 / 95.4 | 3866.5 |
| openai/gpt-6.1-terra/none | 290 | 1.50 / 2.00 | 4 | 1.42 / 0.07 | 579.1 / 7.8 | 4119.7 |
| openai/gpt-6.2-sol/high | 178 | 1.34 / 1.79 | 4 | 1.30 / 0.04 | 576.2 / 12.8 | 4165.2 |
| openai/gpt-6.2-sol/low | 182 | 1.35 / 2.35 | 8 | 0.22 / 0.04 | 97.4 / 1.2 | 3500.7 |
| openai/gpt-6.3-astra/high | 178 | 1.95 / 2.39 | 4 | 0.97 / 0.04 | 418.6 / 13.0 | 4118.5 |
| openai/gpt-6.3-astra/low | 181 | 1.80 / 3.35 | 4 | 0.86 / 0.04 | 361.4 / 4.4 | 4108.3 |

## Concurrency measurements

The live benchmark uses new approved scientific draws. The controller replenishes a free worker as soon as a request finishes. Results at each width depend on the assigned mixture of short and reasoning-enabled calls. The maximum across all settings is a provider-wide limit. Earlier waves used four workers with a barrier after each group, and serial technical screens. The former implementation also paused at the launchd boundary after 256 new calls. Automatic transport retries are disabled. Errors and unresolved requests are counted in the numerical companion and remain in the spending ledger.

| Provider | Worker limit | Cohorts | Requests | Elapsed seconds | Requests per second |
|---|---:|---:|---:|---:|---:|
| deepseek | 4 | 1 | 12 | 3.6 | 3.337 |
| deepseek | 8 | 1 | 24 | 4.3 | 5.643 |
| deepseek | 16 | 1 | 48 | 4.8 | 10.093 |
| deepseek | 32 | 1 | 64 | 8.8 | 7.273 |
| deepseek | 64 | 6 | 2304 | 470.9 | 4.893 |
| openai | 4 | 56 | 1112 | 841.6 | 1.321 |

## Core workload remaining

Counts are unique unreserved requests from the sealed scientific roster at the snapshot time. A request shared between panels is assigned to its first registered panel. The reference duration sums remaining rows divided by the measured active rate for each model and effort. This is the service time if the stream had that rate to itself. Workstreams share capacity. It excludes future funding, unqualified panels, dynamic trajectory choices, editorial review and launch delays.

| Workstream | Unique static requests still to dispatch | Reference service hours |
|---|---:|---:|
| deepseek / ALFWorld retrieval | 256 | 0.05 |
| deepseek / House generated predictions | 2,096 | 0.28 |
| deepseek / Matched histories | 0 | 0.00 |
| deepseek / Source reliability | 7,788 | 1.61 |
| deepseek / Workshop menus | 5,796 | 1.26 |
| openai / ALFWorld retrieval | 206 | 0.05 |
| openai / House decisions | 32 | 0.02 |
| openai / House generated predictions | 16 | 0.00 |

Elapsed completion must also allow for intervals during which the Mac is asleep, approval or grant expiry, scientific qualification, and manual review. Adaptive game episodes depend on observed transitions. Their frozen call upper bounds and the per-panel denominators are in the numerical companion. A provider Batch has its own queue and up-to-24-hour completion window.

## Wall-clock forecast

The reference service hours above are based on each configuration’s own measured rate, including its earlier low-concurrency observations. The following range instead uses achieved provider throughput at the largest measured worker setting, with a twofold slowdown allowance for a different prompt mix, host contention and publication. It applies to the currently unreserved static roster as a whole, with both providers running independently. It cannot time a closed-loop path before the trajectory is known.

- deepseek has 15,936 static core calls left to dispatch. At the measured 4.89 calls/s, the planning range is 0.9–1.8 hours of wall time. This excludes scientific holds, asynchronous provider queue time and manual review.
- openai has 254 static core calls left to dispatch. At the measured 1.32 calls/s, the planning range is 0.1–0.1 hours of wall time. This excludes scientific holds, asynchronous provider queue time and manual review.

### Scheduler overhead and review

| Phase | Measured invocations | Median seconds | Maximum seconds |
|---|---:|---:|---:|
| archive_results.py | 4 | 20.44 | 28.56 |
| document_results.py | 4 | 10.08 | 33.64 |
| extension_release.py | 4 | 9.66 | 12.15 |
| extensions.py | 10 | 24.18 | 121.59 |
| publish.py | 4 | 34.80 | 50.55 |
| batch_api.py | 4 | 3.88 | 7.19 |
| controller.py | 4 | 88.13 | 365.47 |

Controller and extension phases include inference. Publication, documentation and restore verification are measured separately. Worker overhead is the local wall time around reservation, database access and final commit after subtracting the recorded transport interval. It is available in the JSON where instrumented. The group idle time above includes priority decisions and time spent on other models; attributing all of it to orchestration would overstate the overhead.

The first 16-game Flash retrieval comparison and the first OpenAI Batch results are already available. The original Flash house score route remains closed. Its new 192-draw paired cap validation must qualify before any new score claim. The repair wording controls and bounded crafting analyses have separate gates. A fresh design can take hours to validate even when its paid inference takes minutes. For submission planning, allow several hours of analyst time for independent reconstruction and a further working day for manuscript review after the decisive controls arrive. These are scheduling allowances, not measured inference durations or commitments from the manuscript owners.

Expansion to every condition within three to five days depends on scientific qualification, financial headroom, Mac availability and the outcome of sequential games. Whole native training interventions remain with PACE. Completion of a prespecified test can yield an inconclusive or unassessable result. No estimate assumes the grant will extend beyond its verified funding window.
