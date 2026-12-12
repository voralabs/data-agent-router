# Data agent router

I'm Shyam. Mechanical engineer turned data science and AI person, and most of my work is getting agents to answer questions over messy company data: tables, PDFs and the paragraphs around them.

Every data agent I've built has the same habit. When it isn't sure where the answer is, it reads everything. More context feels safer, so search pulls back the top 15 or 20 pieces and the model wades through all of it. That costs tokens on every single question.

**This repo tests whether a decision model can do the sorting instead.** I used Jev (TypeSafe AI's decision model, on OpenRouter) in two ways: to say where an answer lives (the table, the text or both), and to look at the 15 pieces a search returned and keep only the ones that matter.

**Jev as a filter: same number right, about a sixth of the reading.** On 86 finance questions, each hidden in a pile of 10 company reports, Claude Sonnet 5.5 got 71 right reading the top 15 search results (2,409 tokens per question) and 71 right reading only what Jev kept (393 tokens). Jev kept 1.4 pieces on average and cost $0.00013 per question.

**Jev as a router: a tie with Sonnet, and both are blind to "both".** Asked where the answer lives, Jev was right 66% of the time and Sonnet 5.5 67%, on the same 263 questions, at about a fortieth of the cost. But questions that need the table and the text together are a third of the dataset, and Jev called "both" right on 11 of 507. Sonnet got 4 of 100 "both" questions right and said "both" only 9 times in 263. Don't use either as a router for that case.

**The honest limits.** It's a public dataset (TAT-QA), not my own data. The answer run stopped partway when my OpenRouter balance ran out, so the 86 questions were tied back to their answers after the fact from the call log (how is below). And a lot of the "needs both" labels in TAT-QA only need the text for the units ("in thousands"), so dropping that paragraph rarely costs a right answer here. On data where the text carries real facts, the filter could hurt more.

Found a question where the filter drops the answer? Open an issue with its question id.

## Run it

```bash
git clone https://github.com/<owner>/data-agent-router.git
cd data-agent-router
python -m unittest discover -s tests
export OPENROUTER_API_KEY=your-key-here
python -I harness/run.py
```

The tests need nothing but Python. `harness/run.py` reads `run.json`: `"stage": "route"` runs the where-to-look test, `"stage": "answer"` runs the answer test. It checks your OpenRouter balance first, picks the newest Jev and Sonnet versions on OpenRouter, runs two questions, prints the projected cost and stops if that's over `max_spend_usd`. The route test cost me $0.71 and the answer test $1.34.

To rebuild the tables and chart from the committed logs, with no model calls:

```bash
pip install -r requirements.txt
python -I harness/recover.py
python -I harness/chart.py .
```

## How it works

1. **Data.** TAT-QA dev: 1,668 questions over 278 tables and passages from company annual reports. Experts labeled each question as answered from the table, the text, or both.
2. **Where to look.** Jev gets a three-way choice (table, text, both) with one line of criteria each, and returns probabilities. Sonnet 5.5 gets the same question as a prompt.
3. **The pile.** For the answer test each question gets its own report plus 9 random others, split into pieces (one table, one piece per paragraph). BM25 keyword search ranks the pieces.
4. **Three setups, one change each.** Sonnet answers from the top 5 pieces, from the top 15, or from the top 15 after Jev drops what isn't needed (one Jev call with 15 yes/no questions, keep anything at 0.5 or above).
5. **Scoring.** Numbers count as right within 1.1%, allowing thousands, millions and percent; text answers must contain every expected item.

The key choice was asking Jev 15 small yes/no questions in one request instead of one big "which pieces?" question. Each piece gets it's own probability, the call takes about 140 ms, and output tokens are free.

## Results

Reading less didn't cost right answers. The top 5 setup got 72 of 86, top 15 got 71 and the Jev filter got 71, and the Jev setup disagrees with each of the others on only one or two questions. The suprise was how little Jev keeps: one piece on 99 of 140 calls.

<details>
<summary>Answer test (86 questions)</summary>

| Setup | Right answers | Avg tokens read | Cost per question | Median ms |
|---|---|---|---|---|
| Search, top 5 pieces | 72/86 (84%) | 881 | $0.0027 | 1,090 |
| Search, top 15 pieces | 71/86 (83%) | 2,409 | $0.0058 | 1,141 |
| Search top 15, Jev keeps what's needed | 71/86 (83%) | 393 | $0.0018 | 1,109 |

| Answer in | Top 5 | Top 15 | Jev filter |
|---|---|---|---|
| Table (36) | 33 | 33 | 32 |
| Text (15) | 8 | 7 | 8 |
| Both (35) | 31 | 31 | 31 |

Full output: `results/answer-summary.md`, per question: `results/answer-results.jsonl`.

</details>

<details>
<summary>Where-to-look test</summary>

| Who | Questions | Right place | Table right | Text right | Both right | Cost |
|---|---|---|---|---|---|---|
| Jev (sees question, table and text) | 1,668 | 67.9% | 767/772 | 355/389 | 11/507 | $0.065 |
| Jev, same 263 as Sonnet | 263 | 66.2% | | | | |
| Sonnet 5.5, parsed answers | 263 | 67.3% | | | | $0.51 for 300 |

Full output: `results/route-summary.md`.

</details>

<details>
<summary>Where it failed</summary>

| What | What went wrong | Why |
|---|---|---|
| Sonnet's where-to-look answers | 37 of 300 came back empty | Sonnet 5.5 can't turn reasoning off on OpenRouter, and its thinking used up the 5-token reply limit. I scored it on the 263 it did answer. Its question-only run is not usable for the same reason. |
| First answer run | Refused with HTTP 400 | Same cause. Fixed with low reasoning effort and a 2,000-token limit. |
| Second answer run | Stopped at HTTP 402 after $1.34 | The balance ran low with 8 calls in flight. The run only wrote results at the end, so it saved nothing per question. `harness/run.py` now logs the question id on every call and saves each question as it finishes. |
| Tying answers back | 86 of 150 questions recovered | `harness/recover.py` matches each logged reply to its question by queue order, the numbers and words it quotes, and prompt size, and keeps a question only if all three setups matched with confidence. Text questions ran last, so only 15 of them finished. |
| "Both" questions | Jev right on 11 of 507 | Many of these labels only need the text for the units, which may be why neither model reads them as "both". |

</details>

## Why not just use a bigger context window?

You can, and on 10 reports it works fine: top 15 was no worse than top 5. But you pay for those 2,400 tokens on every question. I only tested piles of 10 reports; on bigger piles I'd expect the gap to grow, but that's untested. A filter that costs a hundredth of a cent and runs in 140 ms cuts the bill before the expensive model reads anything. What I wouldn't do is use Jev or Sonnet to route between "table" and "text" stores, because neither one spots the questions that need both.

## Make it yours

Point `load_data()` in `harness/run.py` at your own questions and documents, keeping the same fields (question, answer, where it lives). The Jev wording is in `stage_answer`: change the criteria to match your data, e.g. "comes from a different customer" instead of "a different company". Watch the keep threshold (0.5). On the Other revenues question Jev gave the right table 0.98 and nothing else above 0.09; check your own spread before trusting 0.5.

## Write-up

Coming soon.

## License

MIT for the code. TAT-QA (NExTplusplus, CC BY 4.0) is downloaded at run time, not stored here.
