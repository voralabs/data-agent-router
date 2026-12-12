# Where to look: results

Data: TAT-QA dev (sha256 8da095a819af). Jev = typesafe/jev-1.14, model = anthropic/claude-sonnet-5.5.

| Who | Sees | Questions | Right place | Table right | Text right | Both right | Missed a source it needed | Median ms | Cost |
|---|---|---|---|---|---|---|---|---|---|
| jev | question + table + text | 1668 | 67.9% | 767/772 | 355/389 | 11/507 | 31.5% | 105 | $0.065 |
| jev | question only | 1668 | 58.9% | 744/772 | 225/389 | 13/507 | 38.7% | 102 | $0.029 |
| model | question + table + text | 300 | 59.0% | 95/100 | 78/100 | 4/100 | 39.3% | 475 | $0.508 |
| model | question only | 300 | 14.7% | 16/100 | 28/100 | 0/100 | 85.3% | 797 | $0.109 |

Same 300 questions only (fair comparison):

| Who | Sees | Right place | Missed a source it needed |
|---|---|---|---|
| jev | full | 63.3% | 36.7% |
| jev | qonly | 51.0% | 45.7% |
| model | full | 59.0% | 39.3% |
| model | qonly | 14.7% | 85.3% |

Total spend this stage: $0.711

Fair comparison, added Dec 12 after a check of the picks: the model's 37 "unparsed" picks (its reasoning used up the 5-token reply limit before it wrote a pick) are counted as wrong in the tables above. Leaving them out, on the same 263 questions:

| Who | Sees | Right place |
|---|---|---|
| jev | question + table + text | 174/263 (66.2%) |
| model | question + table + text | 177/263 (67.3%) |

The model said "both" 9 times out of 263. Its question-only row above is not usable for the same reason (194 of its 600 calls came back empty).
