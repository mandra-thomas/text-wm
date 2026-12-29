# Table C. Why rankings change and what random subtraction recovers

All values average statistical listings before ranking. Where available, both dictionary orders are also averaged. Signed and absolute midpoint, response, margin and mapping effect are averages of house values in nats. Switches are out of twice the number of houses and compare the two mapped rows together. Joint, after subtraction, restored and damaged are house counts. The last two columns give expected reward at a fixed zero cutoff before and after subtraction. Blanks mark comparisons without an exchange. No matched dictionary deliberation outcomes were available at this release. Literal answers will be reported as categories separately from native answer-boundary scores.

| Model | Roster | Mapping | Midpoint | Absolute midpoint | Response | Margin | Effect | Switches | Joint | After | Restored | Damaged | Reward | After |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma-4-31B | Original 32 | bare | -0.150 | 0.968 | 9.164 | 8.195 | — | — | 32 | 32 | 0 | 0 | 0.700 | 0.616 |
| Gemma-4-31B | Original 32 | aligned | 9.670 | 9.670 | 10.214 | 0.544 | 9.338 | 21 | 19 | 27 | 8 | 0 | 0.622 | 0.622 |
| Gemma-4-31B | Original 32 | exchanged | -9.005 | 9.005 | 10.341 | 1.336 | 9.338 | 21 | 23 | 31 | 8 | 0 | 0.622 | 0.625 |
| Gemma-4-31B | Original subset 16, crossed across runs | aligned | 9.181 | 9.181 | 10.029 | 0.849 | 8.934 | 9 | 11 | 14 | 3 | 0 | 0.619 | 0.619 |
| Gemma-4-31B | Original subset 16, crossed across runs | exchanged | -8.687 | 8.687 | 9.842 | 1.155 | 8.934 | 9 | 12 | 16 | 4 | 0 | 0.613 | 0.625 |
| Gemma-4-31B | Fresh 64 | bare | 0.338 | 2.254 | 11.948 | 9.694 | — | — | 64 | 64 | 0 | 0 | 0.691 | 0.533 |
| Gemma-4-31B | Fresh 64 | aligned | 9.523 | 9.523 | 11.699 | 2.175 | 9.568 | 31 | 47 | 52 | 5 | 0 | 0.633 | 0.642 |
| Gemma-4-31B | Fresh 64 | exchanged | -9.613 | 9.613 | 11.745 | 2.131 | 9.568 | 31 | 50 | 53 | 3 | 0 | 0.642 | 0.628 |
| Gemma-4-31B | Glossary 32 | aligned | 8.387 | 8.387 | 14.242 | 5.856 | 8.506 | 0 | 32 | 32 | 0 | 0 | 0.688 | 0.675 |
| Gemma-4-31B | Glossary 32 | exchanged | -8.625 | 8.625 | 14.129 | 5.504 | 8.506 | 0 | 32 | 32 | 0 | 0 | 0.691 | 0.675 |
| Gemma-4-31B | Fresh factorial 32 | aligned | 7.212 | 7.212 | 9.346 | 2.134 | 7.206 | 9 | 27 | 32 | 5 | 0 | 0.641 | 0.653 |
| Gemma-4-31B | Fresh factorial 32 | exchanged | -7.200 | 7.200 | 9.534 | 2.333 | 7.206 | 9 | 28 | 32 | 4 | 0 | 0.659 | 0.663 |
| Gemma-4-31B | ALFWorld 16 | request | 18.058 | 18.058 | 13.335 | -4.723 | — | — | 0 | 16 | 16 | 0 | 0.600 | 0.700 |
| Gemma-4-31B | Ordinary 96 | request | 9.476 | 9.476 | 7.458 | -2.018 | — | — | 21 | 96 | 75 | 0 | 0.596 | 0.553 |
| Qwen3.8-27B | Original 32 | bare | 0.009 | 0.037 | 0.167 | 0.130 | — | — | 30 | 29 | 0 | 1 | 0.516 | 0.575 |
| Qwen3.8-27B | Original 32 | aligned | 0.359 | 0.359 | 0.105 | -0.254 | 0.359 | 64 | 0 | 15 | 15 | 0 | 0.550 | 0.531 |
| Qwen3.8-27B | Original 32 | exchanged | -0.358 | 0.358 | 0.106 | -0.252 | 0.359 | 64 | 0 | 10 | 10 | 0 | 0.547 | 0.531 |
| Qwen3.8-27B | Original subset 16, crossed across runs | aligned | 0.367 | 0.367 | 0.104 | -0.264 | 0.358 | 32 | 0 | 6 | 6 | 0 | 0.519 | 0.525 |
| Qwen3.8-27B | Original subset 16, crossed across runs | exchanged | -0.348 | 0.348 | 0.100 | -0.248 | 0.358 | 32 | 0 | 9 | 9 | 0 | 0.525 | 0.519 |
| Qwen3.8-27B | Fresh 64 | bare | 0.004 | 0.040 | 0.177 | 0.137 | — | — | 62 | 59 | 1 | 4 | 0.523 | 0.608 |
| Qwen3.8-27B | Fresh 64 | aligned | 0.407 | 0.407 | 0.118 | -0.289 | 0.397 | 128 | 0 | 22 | 22 | 0 | 0.542 | 0.522 |
| Qwen3.8-27B | Fresh 64 | exchanged | -0.387 | 0.387 | 0.118 | -0.269 | 0.397 | 128 | 0 | 24 | 24 | 0 | 0.534 | 0.516 |
| Qwen3.8-27B | Glossary 32 | aligned | 0.325 | 0.325 | 0.112 | -0.213 | 0.326 | 63 | 0 | 7 | 7 | 0 | 0.544 | 0.528 |
| Qwen3.8-27B | Glossary 32 | exchanged | -0.328 | 0.328 | 0.116 | -0.212 | 0.326 | 63 | 0 | 11 | 11 | 0 | 0.550 | 0.519 |
| Qwen3.8-27B | Fresh factorial 32 | aligned | 0.244 | 0.244 | 0.063 | -0.181 | 0.251 | 64 | 0 | 9 | 9 | 0 | 0.531 | 0.522 |
| Qwen3.8-27B | Fresh factorial 32 | exchanged | -0.258 | 0.258 | 0.073 | -0.185 | 0.251 | 64 | 0 | 4 | 4 | 0 | 0.525 | 0.531 |
| Qwen3.8-27B | ALFWorld 16 | request | 0.978 | 0.978 | 0.194 | -0.783 | — | — | 0 | 14 | 14 | 0 | 0.512 | 0.556 |
| Qwen3.8-27B | Ordinary 96 | request | 0.710 | 0.710 | 0.113 | -0.597 | — | — | 0 | 8 | 8 | 0 | 0.505 | 0.541 |
| OLMo-2-7B | Ordinary 96 | request | 1.223 | 1.223 | -0.001 | -1.223 | — | — | 0 | 11 | 11 | 0 | 0.500 | 0.518 |
| Llama-3.1-8B | Ordinary 96 | request | 0.167 | 0.178 | 0.004 | -0.174 | — | — | 1 | 9 | 9 | 1 | 0.500 | 0.504 |
| Mistral-7B | Ordinary 96 | request | 1.962 | 2.182 | 0.347 | -1.835 | — | — | 4 | 48 | 45 | 1 | 0.518 | 0.554 |
| Qwen3-8B | Ordinary 96 | request | 6.213 | 6.213 | -0.096 | -6.309 | — | — | 0 | 5 | 5 | 0 | 0.500 | 0.508 |
| Qwen3.5-9B | Ordinary 96 | request | 0.352 | 0.352 | 0.016 | -0.336 | — | — | 0 | 2 | 2 | 0 | 0.501 | 0.532 |
