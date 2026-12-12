# Answer test (pooled): results

Run answer-2 stopped partway when the OpenRouter balance ran low (HTTP 402). 86 of 150 questions finished all three setups and were tied back to their question by `harness/recover.py` (queue order, quoted numbers and words, prompt size). Each question had a pile of 10 company reports. Search is BM25 keyword search. Model anthropic/claude-sonnet-5.5, Jev typesafe/jev-1.14.

| Setup | Right answers | Needed pieces were in what it read | Avg tokens read | Cost per question | Median ms |
|---|---|---|---|---|---|
| Search, top 5 pieces | 72/86 (84%) | 74% | 881 | $0.0027 | 1090 |
| Search, top 15 pieces | 71/86 (83%) | 83% | 2409 | $0.0058 | 1141 |
| Search top 15, Jev keeps what's needed | 71/86 (83%) | not tied back | 393 | $0.0018 | 1109 |

By where the answer lives (right answers):

| Answer in | Search, top 5 pieces | Search, top 15 pieces | Search top 15, Jev keeps what's needed |
|---|---|---|---|
| table (36) | 33/36 | 33/36 | 32/36 |
| text (15) | 8/15 | 7/15 | 8/15 |
| both (35) | 31/35 | 31/35 | 31/35 |

Pairs: Jev setup right where top 5 wrong: 0; top 5 right where Jev wrong: 1. Jev right where top 15 wrong: 1; top 15 right where Jev wrong: 1.

Jev filter call: median 142 ms, mean $0.00013 over 140 calls.

Jev kept 1.41 of 15 pieces on average over all 140 Jev calls (1 piece 99 times, 2 pieces 32 times, 3 or more 9 times).

Matching: search_top_small: 112 of 130 logged replies matched confidently; search_top_big: 105 of 124 logged replies matched confidently; search_big_plus_jev: 103 of 120 logged replies matched confidently.

Total spend on this run (all logged calls, including the unfinished questions): $1.344.
