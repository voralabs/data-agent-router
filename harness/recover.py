"""Rebuild the answer test's per-question results from the call log (no model calls).

Why this exists: run answer-2 stopped partway when the OpenRouter balance ran low, before it
wrote answer-results.jsonl. Its call log (results/answer-calls.jsonl) kept every finished call,
but not which question each call was for. Everything except the model's replies is
deterministic (same seeds, same search), so this script ties each logged reply back to its
question using three signals:

1. Queue order. Questions ran first-in, first-out on 8 workers, so a question's calls sit at a
   predictable place in the log.
2. Content. Each reply quotes numbers from its sources and words from its question.
3. Size. The prompt's token count, against the length of each question's prompt.

A question counts only if all three of its setups matched confidently. Run:
    python -I harness/recover.py
Writes results/answer-results.jsonl and results/answer-summary.md.
"""
import json, os, re, random, sys, collections, importlib.util
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
RES = os.path.join(BUILD, "results")

# load the harness's own functions without opening its call log for writing
src = open(os.path.join(HERE, "run.py")).read().replace(
    'LOG = open(os.path.join(RES, f"{RUN[\'stage\']}-calls.jsonl"), "a")', 'LOG = open(os.devnull, "a")')
R = type(sys)("R")
R.__dict__["__file__"] = os.path.join(HERE, "run.py")
exec(compile(src.split('if __name__ == "__main__":')[0], "run.py", "exec"), R.__dict__)
RUN = R.RUN

d, qs, sha = R.load_data()
sample = R.stratified(qs, int(RUN["answer_per_label"]), 7)
rng = random.Random(11)
others = {}
for q in sample:
    pool = [i for i in range(len(d)) if i != q["ctx"]]
    others[q["qid"]] = rng.sample(pool, int(RUN["reports_in_pile"]) - 1)


def pieces(ci):
    c = d[ci]
    out = [(f"{ci}:T", "\n".join(" | ".join(x.strip() for x in row) for row in c["table"]["table"]))]
    out += [(f"{ci}:P{p['order']}", p["text"]) for p in c["paragraphs"]]
    return out


def gold_pieces(q):
    g = set()
    if q["answer_from"] in ("table", "table-text"):
        g.add(f"{q['ctx']}:T")
    if q["answer_from"] in ("text", "table-text"):
        g |= {f"{q['ctx']}:P{p}" for p in q["rel_paragraphs"]}
    return g


def prompt(q, chosen):
    src = "\n\n".join(f"[Source {i+1}]\n{txt}" for i, (_, txt) in enumerate(chosen))
    return (f"{src}\n\nQUESTION: {q['question']}\n\n"
            "Answer using only the sources above. They come from several companies' annual reports, "
            "so use the ones that fit the question. Keep any working to two short lines, then end with "
            "one line 'ANSWER: <answer>'. For numbers give the number only, no units, currency or % sign. "
            "For several items, separate them with '; '.")


top_small, top_big = int(RUN["top_small"]), int(RUN["top_big"])
Q = []
for q in sample:
    pile = []
    for ci in [q["ctx"]] + others[q["qid"]]:
        pile += pieces(ci)
    ranked = [pile[i] for i in R.bm25_rank(q["question"], [t for _, t in pile])]
    Q.append({"q": q, "small": ranked[:top_small], "big": ranked[:top_big], "gold": gold_pieces(q)})
    Q[-1]["p_small"], Q[-1]["p_big"] = prompt(q, Q[-1]["small"]), prompt(q, Q[-1]["big"])

L = [json.loads(l) for l in open(os.path.join(RES, "answer-calls.jsonl"))]
SETUPS = {"search_top_small": "p_small", "search_top_big": "p_big", "search_big_plus_jev": "p_big"}
STOP = set("what which were from that this with their have does change average percentage between total "
           "value values year years fiscal".split())
NUM = re.compile(r"\d[\d,]*\.?\d*")


def qwords(s):
    return {w for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOP}


def nums(s):
    return {x.replace(",", "").rstrip(".") for x in NUM.findall(s)}


def text(x):
    return x["resp"][0]["message"].get("content") or ""


# The first 8 log lines are the two smoke questions (sample 0 and 1), run one after the other.
assert [x["tag"] for x in L[:8]] == ["answer-jev", "answer-search_top_small", "answer-search_top_big",
                                      "answer-search_big_plus_jev"] * 2
matched = {0: {}, 1: {}}
for j in (0, 1):
    for k, name in enumerate(SETUPS):
        matched[j][name] = L[4 * j + 1 + k]
QW = [qwords(x["q"]["question"]) for x in Q]
rest = list(enumerate(L))[8:]
report = {}
for name, key in SETUPS.items():
    logs = [(i, x) for i, x in rest if x["tag"] == f"answer-{name}"]
    pos = np.array([i for i, _ in logs], float)
    pt = np.array([x["usage"]["prompt_tokens"] for _, x in logs], float)
    PN = [nums(x[key]) for x in Q]
    C = np.zeros((len(logs), len(Q)))
    for a, (_, x) in enumerate(logs):
        t = text(x)
        w, n = qwords(t.split("ANSWER:")[0]), nums(t)
        for j in range(len(Q)):
            C[a, j] = len(QW[j] & w) / max(1, len(QW[j])) + len(n & PN[j]) / max(1, len(n))
    ch = np.array([len(x[key]) for x in Q], float)
    use_size = name != "search_big_plus_jev"   # that prompt depends on Jev's picks, so no size check
    # start from content alone, then add queue order and size, refit, repeat
    cost = -C.copy()
    cost[:, :2] = 1e6
    for it in range(4):
        ri, ci = linear_sum_assignment(cost)
        good = C[ri, ci] >= np.percentile(C[ri, ci], 40)
        b = np.polyfit(ci[good], pos[ri[good]], 1)              # log position vs queue index
        dev = np.abs(pos[:, None] - np.polyval(b, np.arange(len(Q)))[None, :])
        spread = np.median(np.abs(pos[ri[good]] - np.polyval(b, ci[good]))) + 1
        cost = -C + 0.5 * np.maximum(0, dev / spread - 2)
        if use_size:
            s = np.polyfit(ch[ci[good]], pt[ri[good]], 1)
            rel = np.abs(pt[:, None] - np.polyval(s, ch)[None, :]) / pt[:, None]
            cost += 10 * np.maximum(0, rel - 0.03)
        cost[:, :2] = 1e6
    ri, ci = linear_sum_assignment(cost)
    srt = np.sort(cost, 1)
    conf = (cost[ri, ci] <= srt[ri, 0] + 1e-9) & ((srt[ri, 1] - srt[ri, 0]) > 0.15) & (C[ri, ci] >= 0.5)
    for a, j, ok in zip(ri, ci, conf):
        if ok:
            matched.setdefault(int(j), {})[name] = logs[a][1]
    report[name] = (len(logs), int(conf.sum()))

rows = []
for j, m in sorted(matched.items()):
    if len(m) < 3:
        continue
    x = Q[j]
    q = x["q"]
    row = {"qid": q["qid"], "queue_index": j, "answer_from": q["answer_from"], "answer_type": q["answer_type"],
           "gold": q["answer"], "found_small": x["gold"] <= {p for p, _ in x["small"]},
           "found_big": x["gold"] <= {p for p, _ in x["big"]}}
    for name in SETUPS:
        t = text(m[name])
        a = re.findall(r"ANSWER:\s*(.+)", t)
        pred = a[-1].strip() if a else (t.strip().splitlines()[-1] if t.strip() else "")
        row[name] = {"pred": pred, "right": R.correct(pred, q["answer"], q["answer_type"]),
                     "tokens_in": m[name]["usage"]["prompt_tokens"], "cost": m[name]["cost"], "ms": m[name]["ms"]}
    rows.append(row)

J = [x for x in L if x["tag"] == "answer-jev"]
kept = []
for x in J:
    p = [v["noul"] for v in x["resp"].values()]
    kept.append(max(1, sum(v >= 0.5 for v in p)))
with open(os.path.join(RES, "answer-results.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

n = len(rows)
names = {"search_top_small": f"Search, top {top_small} pieces", "search_top_big": f"Search, top {top_big} pieces",
         "search_big_plus_jev": f"Search top {top_big}, Jev keeps what's needed"}
jev_cost = float(np.mean([x["cost"] for x in J]))
jev_ms = int(np.median([x["ms"] for x in J]))
total = sum(x["cost"] for x in L)
out = ["# Answer test (pooled): results\n",
       f"Run answer-2 stopped partway when the OpenRouter balance ran low (HTTP 402). {n} of 150 questions "
       f"finished all three setups and were tied back to their question by `harness/recover.py` "
       f"(queue order, quoted numbers and words, prompt size). Each question had a pile of "
       f"{RUN['reports_in_pile']} company reports. Search is BM25 keyword search. Model {json.load(open(os.path.join(RES, 'answer-preflight.json')))['mid_model']['id']}, "
       f"Jev {json.load(open(os.path.join(RES, 'answer-preflight.json')))['jev']['id']}.\n",
       "| Setup | Right answers | Needed pieces were in what it read | Avg tokens read | Cost per question | Median ms |",
       "|---|---|---|---|---|---|"]
for k, label in names.items():
    right = sum(r[k]["right"] for r in rows)
    found = {"search_top_small": f"{np.mean([r['found_small'] for r in rows]):.0%}",
             "search_top_big": f"{np.mean([r['found_big'] for r in rows]):.0%}",
             "search_big_plus_jev": "not tied back"}[k]
    cost = np.mean([r[k]["cost"] for r in rows]) + (jev_cost if k == "search_big_plus_jev" else 0)
    ms = int(np.median([r[k]["ms"] for r in rows])) + (jev_ms if k == "search_big_plus_jev" else 0)
    out.append(f"| {label} | {right}/{n} ({right/n:.0%}) | {found} | {np.mean([r[k]['tokens_in'] for r in rows]):.0f} | ${cost:.4f} | {ms} |")
out += ["\nBy where the answer lives (right answers):\n", "| Answer in | " + " | ".join(names.values()) + " |", "|---|---|---|---|"]
for af in ("table", "text", "table-text"):
    G = [r for r in rows if r["answer_from"] == af]
    out.append(f"| {R.LABEL[af]} ({len(G)}) | " + " | ".join(f"{sum(r[k]['right'] for r in G)}/{len(G)}" for k in names) + " |")
ks = [r["search_top_small"]["right"] for r in rows]
kb = [r["search_top_big"]["right"] for r in rows]
kj = [r["search_big_plus_jev"]["right"] for r in rows]
out.append(f"\nPairs: Jev setup right where top {top_small} wrong: {sum(a and not b for a, b in zip(kj, ks))}; "
           f"top {top_small} right where Jev wrong: {sum(b and not a for a, b in zip(kj, ks))}. "
           f"Jev right where top {top_big} wrong: {sum(a and not b for a, b in zip(kj, kb))}; "
           f"top {top_big} right where Jev wrong: {sum(b and not a for a, b in zip(kj, kb))}.")
out.append(f"\nJev filter call: median {jev_ms} ms, mean ${jev_cost:.5f} over {len(J)} calls.")
out.append(f"\nJev kept {np.mean(kept):.2f} of {top_big} pieces on average over all {len(J)} Jev calls "
           f"(1 piece {kept.count(1)} times, 2 pieces {kept.count(2)} times, 3 or more {sum(k >= 3 for k in kept)} times).")
out.append("\nMatching: " + "; ".join(f"{k}: {v[1]} of {v[0]} logged replies matched confidently" for k, v in report.items()) + ".")
out.append(f"\nTotal spend on this run (all logged calls, including the unfinished questions): ${total:.3f}.")
open(os.path.join(RES, "answer-summary.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
