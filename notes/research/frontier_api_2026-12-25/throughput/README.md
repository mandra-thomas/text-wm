# Measured API throughput and remaining work

Each row counts a saved response with a start and finish timestamp. Median and 95th-percentile latency include network and service time. Active requests per second divides completed calls by the union of their service intervals. Elapsed throughput also includes time spent on other settings, holds, analysis and publication. Tokens include input and output; output tokens include any reported reasoning tokens. Idle time for one setting can be productive time for another.

| Provider / model / effort | Responses | Median / p95 seconds | Peak overlap | Active / elapsed requests per second | Active input + output / output-only tokens per second | Idle seconds within setting span |
|---|---:|---:|---:|---:|---:|---:|
| deepseek/deepseek-flash/high | 804 | 1.60 / 9.95 | 28 | 1.80 / 0.31 | 1410.9 / 776.8 | 2144.9 |
| deepseek/deepseek-flash/none | 1504 | 1.10 / 1.55 | 23 | 3.71 / 0.58 | 1283.3 / 6.6 | 2185.4 |
| deepseek/deepseek-v4-pro/high | 520 | 9.30 / 34.65 | 52 | 0.52 / 0.20 | 763.9 / 556.5 | 1618.0 |
| deepseek/deepseek-v4-pro/none | 838 | 1.85 / 2.95 | 32 | 1.96 / 0.32 | 641.1 / 3.7 | 2159.2 |
| openai/gpt-6-luna/high | 92 | 1.75 / 6.04 | 4 | 0.96 / 0.03 | 541.2 / 155.2 | 2853.2 |
| openai/gpt-6-luna/none | 200 | 1.30 / 1.75 | 4 | 1.94 / 0.35 | 737.2 / 13.8 | 470.0 |
| openai/gpt-6.1-terra/high | 92 | 1.60 / 7.60 | 4 | 0.86 / 0.03 | 427.4 / 83.2 | 2906.7 |
| openai/gpt-6.1-terra/none | 200 | 1.60 / 2.00 | 4 | 1.67 / 0.30 | 633.9 / 9.7 | 543.9 |
| openai/gpt-6.2-sol/high | 92 | 1.24 / 2.10 | 4 | 1.93 / 0.03 | 797.4 / 24.9 | 2999.9 |
| openai/gpt-6.2-sol/low | 92 | 1.25 / 682.97 | 8 | 0.13 / 0.03 | 50.8 / 0.7 | 2772.4 |
| openai/gpt-6.3-astra/high | 92 | 1.89 / 2.30 | 4 | 1.35 / 0.03 | 558.2 / 16.8 | 3029.0 |
| openai/gpt-6.3-astra/low | 92 | 1.80 / 3.58 | 4 | 0.89 / 0.03 | 359.5 / 4.7 | 2775.8 |

## Concurrency measurements

The live benchmark uses new approved scientific draws. The controller replenishes a free worker as soon as a request finishes. Results at each width depend on the assigned mixture of short and reasoning-enabled calls. The maximum across all settings is a provider-wide limit. Earlier waves used four workers with a barrier after each group, and serial technical screens. The former implementation also paused at the launchd boundary after 256 new calls. Automatic transport retries are disabled. Errors and unresolved requests are counted in the numerical companion and remain in the spending ledger.

| Provider | Worker limit | Cohorts | Requests | Elapsed seconds | Requests per second |
|---|---:|---:|---:|---:|---:|
| deepseek | 4 | 1 | 12 | 3.6 | 3.337 |
| deepseek | 8 | 1 | 24 | 4.3 | 5.643 |
| deepseek | 16 | 1 | 48 | 4.8 | 10.093 |
| deepseek | 32 | 1 | 64 | 8.8 | 7.273 |
| deepseek | 64 | 4 | 1536 | 319.3 | 4.810 |
| openai | 4 | 34 | 432 | 333.6 | 1.295 |

## Core workload remaining

Counts are unique unreserved requests from the sealed scientific roster at the snapshot time. A request shared between panels is assigned to its first registered panel. The reference duration sums remaining rows divided by the measured active rate for each model and effort. This is the service time if the stream had that rate to itself. Workstreams share capacity. It excludes future funding, unqualified panels, dynamic trajectory choices, editorial review and launch delays.

| Workstream | Unique static requests still to dispatch | Reference service hours |
|---|---:|---:|
| deepseek / ALFWorld retrieval | 256 | 0.06 |
| deepseek / House generated predictions | 2,096 | 0.30 |
| deepseek / Matched histories | 126 | 0.04 |
| deepseek / Source reliability | 8,038 | 1.81 |
| deepseek / Workshop menus | 6,188 | 1.44 |

Elapsed completion must also allow for intervals during which the Mac is asleep, approval or grant expiry, scientific qualification, and manual review. Adaptive game episodes depend on observed transitions. Their frozen call upper bounds and the per-panel denominators are in the numerical companion. A provider Batch has its own queue and up-to-24-hour completion window.

## Wall-clock forecast

The reference service hours above are based on each configuration’s own measured rate, including its earlier low-concurrency observations. The following range instead uses achieved provider throughput at the largest measured worker setting, with a twofold slowdown allowance for a different prompt mix, host contention and publication. It applies to the currently unreserved static roster as a whole, with both providers running independently. It cannot time a closed-loop path before the trajectory is known.

- deepseek has 16,704 static core calls left to dispatch. At the measured 4.81 calls/s, the planning range is 1.0–1.9 hours of wall time. This excludes scientific holds, asynchronous provider queue time and manual review.
- OpenAI has no sealed main roster in this snapshot. Pending scientific admission prevents a count-based main ETA. The fixed Sol practice Batch was collected; qualifying synchronous and independent Batch results can arrive on different schedules.

### Scheduler overhead and review

| Phase | Measured invocations | Median seconds | Maximum seconds |
|---|---:|---:|---:|
| archive_results.py | 3 | 20.00 | 20.89 |
| document_results.py | 3 | 10.00 | 10.16 |
| extension_release.py | 3 | 10.91 | 12.15 |
| extensions.py | 8 | 24.68 | 121.59 |
| publish.py | 3 | 25.45 | 50.55 |
| batch_api.py | 3 | 4.06 | 7.19 |
| controller.py | 4 | 88.13 | 365.47 |

Controller and extension phases include inference. Publication, documentation and restore verification are measured separately. Worker overhead is the local wall time around reservation, database access and final commit after subtracting the recorded transport interval. It is available in the JSON where instrumented. The group idle time above includes priority decisions and time spent on other models; attributing all of it to orchestration would overstate the overhead.

The first 16-game Flash retrieval comparison and the first OpenAI Batch results are already available. The original Flash house score route remains closed. Its new 192-draw paired cap validation must qualify before any new score claim. The repair wording controls and bounded crafting analyses have separate gates. A fresh design can take hours to validate even when its paid inference takes minutes. For submission planning, allow several hours of analyst time for independent reconstruction and a further working day for manuscript review after the decisive controls arrive. These are scheduling allowances, not measured inference durations or commitments from the manuscript owners.

Expansion to every condition within three to five days depends on scientific qualification, financial headroom, Mac availability and the outcome of sequential games. Whole native training interventions remain with PACE. Completion of a prespecified test can yield an inconclusive or unassessable result. No estimate assumes the grant will extend beyond its verified funding window.
