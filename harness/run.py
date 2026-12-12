"""W50 build: does Jev know where a data agent should look?

Stage "route": Jev and the newest mid-size model guess, per question, whether the answer
is in the table, the text or both (TAT-QA dev, expert labels).
Stage "answer": a pile of 10 company reports per question; search, optional Jev filter,
then the mid-size model answers.

Runs only in GitHub Actions. Needs OPENROUTER_API_KEY. Stdlib only.
"""
import json, os, re, sys, time, math, random, hashlib, urllib.request, urllib.error
import collections, concurrent.futures as cf, threading

BUILD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BUILD, "results")
os.makedirs(RES, exist_ok=True)
KEY = os.environ.get("OPENROUTER_API_KEY", "")
BASE = "https://openrouter.ai/api/v1"
DATA_URL = "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/master/dataset_raw/tatqa_dataset_dev.json"
RUN = json.load(open(os.path.join(BUILD, "run.json")))
BUDGET = float(RUN.get("max_spend_usd", 1.0))
MIN_BALANCE = float(RUN.get("min_balance_usd", 2.5))

lock = threading.Lock()
spent = 0.0
LOG = open(os.path.join(RES, f"{RUN['stage']}-calls.jsonl"), "a")


def log(msg):
    print(msg, flush=True)


def http(method, url, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
        "X-Title": "ai-trend-lab"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def call(url, body, tag, price_in, price_out, qid=None):
    """POST with retries; tracks spend; stops the run past the budget."""
    global spent
    with lock:
        if spent > BUDGET:
            raise SystemExit(f"Budget of ${BUDGET} reached; stopping.")
    for attempt in range(6):
        try:
            t0 = time.time()
            r = http("POST", url, body)
            ms = int((time.time() - t0) * 1000)
            u = r.get("usage", {})
            cost = u.get("cost")
            if cost is None:
                tin = u.get("input_tokens", u.get("prompt_tokens", 0))
                tout = u.get("output_tokens", u.get("completion_tokens", 0))
                cost = tin * price_in + tout * price_out
            with lock:
                spent += float(cost)
                LOG.write(json.dumps({"tag": tag, "qid": qid, "ms": ms, "cost": cost, "usage": u,
                                      "resp": r.get("answers") or r.get("choices")}) + "\n")
            r["_ms"] = ms
            r["_cost"] = cost
            return r
        except urllib.error.HTTPError as e:
            txt = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 524, 529) and attempt < 5:
                time.sleep(2 ** attempt + random.random())
                continue
            raise RuntimeError(f"HTTP {e.code} on {tag}: {txt}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(2 ** attempt)
                continue
            raise


# ---------- preflight: balance, models, prices (free) ----------
def preflight():
    info = {}
    try:
        c = http("GET", f"{BASE}/credits")["data"]
        info["credits_left"] = round(c["total_credits"] - c["total_usage"], 4)
    except Exception as e:
        info["credits_error"] = str(e)[:200]
    try:
        k = http("GET", f"{BASE}/key")["data"]
        info["key_limit_remaining"] = k.get("limit_remaining")
    except Exception as e:
        info["key_error"] = str(e)[:200]
    left = [v for v in (info.get("credits_left"), info.get("key_limit_remaining")) if isinstance(v, (int, float))]
    info["balance_used_for_check"] = min(left) if left else None
    log(f"balance check: {info}")
    models = http("GET", f"{BASE}/models")["data"] + http("GET", f"{BASE}/models?output_modalities=decisions")["data"]

    def ver(mid):
        return tuple(int(x) for x in re.findall(r"\d+", mid))

    jev = sorted([m for m in models if re.fullmatch(r"typesafe/jev-\d+(\.\d+)*", m["id"])], key=lambda m: ver(m["id"]))
    son = sorted([m for m in models if re.fullmatch(r"anthropic/claude-sonnet-\d+(\.\d+)*", m["id"])], key=lambda m: ver(m["id"]))
    if not jev or not son:
        raise SystemExit(f"Model lookup failed: jev={[m['id'] for m in jev]} sonnet={[m['id'] for m in son]}")
    J, S = jev[-1], son[-1]
    info["jev"] = {"id": J["id"], "price_in_per_m": float(J["pricing"]["prompt"]) * 1e6}
    info["mid_model"] = {"id": S["id"], "price_in_per_m": float(S["pricing"]["prompt"]) * 1e6,
                         "price_out_per_m": float(S["pricing"]["completion"]) * 1e6}
    log(json.dumps(info, indent=1))
    if info["balance_used_for_check"] is not None and info["balance_used_for_check"] < MIN_BALANCE:
        raise SystemExit(f"Balance ${info['balance_used_for_check']} is under ${MIN_BALANCE}; not running.")
    return info


# ---------- data ----------
def load_data():
    path = os.path.join(RES, "..", "data", "tatqa_dataset_dev.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        urllib.request.urlretrieve(DATA_URL, path)
    raw = open(path, "rb").read()
    d = json.loads(raw)
    qs = []
    for ci, c in enumerate(d):
        table = "\n".join(" | ".join(cell.strip() for cell in row) for row in c["table"]["table"])
        paras = {str(p["order"]): p["text"] for p in c["paragraphs"]}
        for q in c["questions"]:
            qs.append({"qid": q["uid"], "ctx": ci, "question": q["question"], "answer": q["answer"],
                       "answer_type": q["answer_type"], "answer_from": q["answer_from"],
                       "rel_paragraphs": [str(x) for x in q.get("rel_paragraphs", [])],
                       "scale": q.get("scale", ""), "table": table, "paragraphs": paras})
    return d, qs, hashlib.sha256(raw).hexdigest()


def stratified(qs, n_per, seed):
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for q in qs:
        by[q["answer_from"]].append(q)
    out = []
    for k in sorted(by):
        out += rng.sample(by[k], n_per)
    return out


LABEL = {"table": "table", "text": "text", "table-text": "both"}
CRIT = {
    "table": "The answer can be read or calculated from the table alone.",
    "text": "The answer is in the paragraphs of text alone.",
    "both": "The answer needs facts from both the table and the paragraphs of text.",
}


# ---------- stage: route ----------
def stage_route(info):
    d, qs, sha = load_data()
    J, S = info["jev"], info["mid_model"]
    jin = J["price_in_per_m"] / 1e6
    sin, sout = S["price_in_per_m"] / 1e6, S["price_out_per_m"] / 1e6
    sample_ids = {q["qid"] for q in stratified(qs, int(RUN.get("model_per_label", 100)), 50)}

    def jev_body(q, variant):
        if variant == "full":
            state = {"question": q["question"], "table": q["table"],
                     "paragraphs": "\n\n".join(q["paragraphs"].values())}
        else:
            state = {"question": q["question"],
                     "available": "One financial table and a few paragraphs of notes from a company's annual report."}
        return {"model": J["id"], "state": state, "questions": {"source": {
            "type": "choice",
            "instructions": "Where must an analyst look to answer the question: the table, the text, or both?",
            "criteria": CRIT}}}

    def model_body(q, variant):
        if variant == "full":
            ctx = f"TABLE:\n{q['table']}\n\nTEXT:\n" + "\n\n".join(q["paragraphs"].values())
        else:
            ctx = "Available: one financial table and a few paragraphs of notes from a company's annual report."
        prompt = (f"{ctx}\n\nQUESTION: {q['question']}\n\nWhere must an analyst look to answer this question?\n"
                  f"table: {CRIT['table']}\ntext: {CRIT['text']}\nboth: {CRIT['both']}\n"
                  "Reply with exactly one word: table, text, or both.")
        return {"model": S["id"], "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 5, "temperature": 0}

    jobs = []
    for q in qs:
        for v in ("full", "qonly"):
            jobs.append(("jev", v, q))
            if q["qid"] in sample_ids:
                jobs.append(("model", v, q))

    # smoke: first 3 Jev calls and 1 model call must work before the rest
    def run(job):
        who, v, q = job
        if who == "jev":
            r = call(f"{BASE}/systemone", jev_body(q, v), f"route-jev-{v}", jin, 0)
            a = r["answers"]["source"]
            return {"qid": q["qid"], "who": who, "variant": v, "gold": LABEL[q["answer_from"]],
                    "pick": a["choice"], "confidence": a.get("confidence"), "probs": a.get("probabilities"),
                    "ms": r["_ms"], "cost": r["_cost"]}
        r = call(f"{BASE}/chat/completions", model_body(q, v), f"route-model-{v}", sin, sout)
        txt = (r["choices"][0]["message"].get("content") or "").strip().lower()
        pick = next((w for w in ("both", "table", "text") if w in txt), "unparsed")
        return {"qid": q["qid"], "who": who, "variant": v, "gold": LABEL[q["answer_from"]],
                "pick": pick, "raw": txt[:40], "ms": r["_ms"], "cost": r["_cost"]}

    smoke = [j for j in jobs if j[0] == "jev"][:3] + [j for j in jobs if j[0] == "model"][:1]
    out = [run(j) for j in smoke]
    log(f"smoke ok: {[(o['who'], o['pick']) for o in out]}")
    rest = [j for j in jobs if j not in smoke]
    with cf.ThreadPoolExecutor(int(RUN.get("workers", 8))) as ex:
        for i, o in enumerate(ex.map(run, rest)):
            out.append(o)
            if i % 500 == 0:
                log(f"{i}/{len(rest)} spent ${spent:.3f}")
    with open(os.path.join(RES, "route-picks.jsonl"), "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    summarize_route(out, info, sha)


def summarize_route(out, info, sha):
    rows = []
    groups = collections.defaultdict(list)
    for o in out:
        groups[(o["who"], o["variant"])].append(o)
    lines = [f"# Where to look: results\n", f"Data: TAT-QA dev (sha256 {sha[:12]}). Jev = {info['jev']['id']}, model = {info['mid_model']['id']}.\n",
             "| Who | Sees | Questions | Right place | Table right | Text right | Both right | Missed a source it needed | Median ms | Cost |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (who, v), L in sorted(groups.items()):
        n = len(L)
        right = sum(o["pick"] == o["gold"] for o in L)
        per = {}
        for g in ("table", "text", "both"):
            G = [o for o in L if o["gold"] == g]
            per[g] = f"{sum(o['pick'] == g for o in G)}/{len(G)}"
        # harmful: the pick leaves out a source the answer needs
        need = {"table": {"table"}, "text": {"text"}, "both": {"table", "text"}}
        have = {"table": {"table"}, "text": {"text"}, "both": {"table", "text"}, "unparsed": set()}
        harmful = sum(not need[o["gold"]] <= have.get(o["pick"], set()) for o in L)
        ms = sorted(o["ms"] for o in L)[n // 2]
        cost = sum(o["cost"] for o in L)
        lines.append(f"| {who} | {'question + table + text' if v == 'full' else 'question only'} | {n} | {right/n:.1%} | {per['table']} | {per['text']} | {per['both']} | {harmful/n:.1%} | {ms} | ${cost:.3f} |")
        # same 300 questions for a fair Jev vs model comparison
    ids = {o["qid"] for o in out if o["who"] == "model"}
    lines.append("\nSame 300 questions only (fair comparison):\n")
    lines.append("| Who | Sees | Right place | Missed a source it needed |")
    lines.append("|---|---|---|---|")
    need = {"table": {"table"}, "text": {"text"}, "both": {"table", "text"}}
    have = {"table": {"table"}, "text": {"text"}, "both": {"table", "text"}, "unparsed": set()}
    for (who, v), L in sorted(groups.items()):
        L = [o for o in L if o["qid"] in ids]
        n = len(L)
        lines.append(f"| {who} | {v} | {sum(o['pick'] == o['gold'] for o in L)/n:.1%} | {sum(not need[o['gold']] <= have.get(o['pick'], set()) for o in L)/n:.1%} |")
    lines.append(f"\nTotal spend this stage: ${spent:.3f}")
    open(os.path.join(RES, "route-summary.md"), "w").write("\n".join(lines) + "\n")
    log("\n".join(lines))


# ---------- stage: answer (pooled) ----------
TOK = re.compile(r"[a-z0-9]+")
STOP = set("the a an of in on for to and or is was were what how much many did does do by from as at with that this which be are its their".split())


def toks(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP]


def bm25_rank(query, docs, k1=1.5, b=0.75):
    N = len(docs)
    dtoks = [toks(d) for d in docs]
    avg = sum(map(len, dtoks)) / N
    df = collections.Counter(t for dt in dtoks for t in set(dt))
    q = toks(query)
    scores = []
    for i, dt in enumerate(dtoks):
        tf = collections.Counter(dt)
        s = 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(dt) / avg))
        scores.append(s)
    return sorted(range(N), key=lambda i: -scores[i])


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def to_num(s):
    s = str(s).replace("$", "").replace("%", "").replace(",", "").strip()
    s = s.replace("(", "-").replace(")", "")
    try:
        return float(s)
    except ValueError:
        return None


def correct(pred, gold, atype):
    gold = [str(g) for g in (gold if isinstance(gold, list) else [gold])]
    p = pred.strip().lower()
    if atype in ("arithmetic", "count") or all(to_num(g) is not None for g in gold):
        g = to_num(gold[0]) if gold else None
        nums = [to_num(x) for x in NUM.findall(p.replace(",", ""))]
        nums = [x for x in nums if x is not None]
        if g is None or not nums:
            return False
        x = nums[0]
        for k in (1, 1e3, 1e-3, 1e6, 1e-6, 100, 0.01):
            if abs(x * k - g) <= max(0.011 * abs(g), 0.011):
                return True
        return False
    norm = lambda s: " ".join(toks(str(s)))
    return all(norm(g) and norm(g) in norm(p) for g in gold)


def stage_answer(info):
    d, qs, sha = load_data()
    J, S = info["jev"], info["mid_model"]
    jin = J["price_in_per_m"] / 1e6
    sin, sout = S["price_in_per_m"] / 1e6, S["price_out_per_m"] / 1e6
    n_per = int(RUN.get("answer_per_label", 67))
    sample = stratified(qs, n_per, 7)
    rng = random.Random(11)
    nreports = int(RUN.get("reports_in_pile", 10))
    top_small, top_big = int(RUN.get("top_small", 5)), int(RUN.get("top_big", 15))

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

    def ask_model(q, chosen, setup):
        src = "\n\n".join(f"[Source {i+1}]\n{txt}" for i, (_, txt) in enumerate(chosen))
        prompt = (f"{src}\n\nQUESTION: {q['question']}\n\n"
                  "Answer using only the sources above. They come from several companies' annual reports, "
                  "so use the ones that fit the question. Keep any working to two short lines, then end with "
                  "one line 'ANSWER: <answer>'. For numbers give the number only, no units, currency or % sign. "
                  "For several items, separate them with '; '.")
        r = call(f"{BASE}/chat/completions", {"model": S["id"], "messages": [{"role": "user", "content": prompt}],
                                              "max_tokens": int(RUN.get("answer_max_tokens", 2000)), "temperature": 0,
                                              "reasoning": {"effort": RUN.get("reasoning_effort", "low")}}, f"answer-{setup}", sin, sout, q["qid"])
        txt = r["choices"][0]["message"].get("content") or ""
        if not txt.strip():
            raise RuntimeError(f"empty answer on {setup}: finish={r['choices'][0].get('finish_reason')}")
        m = re.findall(r"ANSWER:\s*(.+)", txt)
        pred = m[-1].strip() if m else txt.strip().splitlines()[-1] if txt.strip() else ""
        u = r.get("usage", {})
        return pred, u.get("prompt_tokens", 0), r["_cost"], r["_ms"]

    def one(q):
        others = rng_choices[q["qid"]]
        pile = []
        for ci in [q["ctx"]] + others:
            pile += pieces(ci)
        order = bm25_rank(q["question"], [t for _, t in pile])
        ranked = [pile[i] for i in order]
        gold = gold_pieces(q)
        small, big = ranked[:top_small], ranked[:top_big]
        # Jev filter over the big list
        state = {"question": q["question"], "pieces": {f"p{i+1}": t for i, (_, t) in enumerate(big)}}
        qsj = {f"p{i+1}": {"type": "noul",
                           "instructions": f"Does piece p{i+1} hold facts needed to answer the question?",
                           "criteria": {"true": "It holds a number, name or statement the answer needs.",
                                        "false": "It is not needed, or comes from a different company or topic."}}
               for i in range(len(big))}
        jr = call(f"{BASE}/systemone", {"model": J["id"], "state": state, "questions": qsj}, "answer-jev", jin, 0, q["qid"])
        probs = [jr["answers"][f"p{i+1}"]["noul"] for i in range(len(big))]
        kept = [big[i] for i in range(len(big)) if probs[i] >= 0.5] or [big[max(range(len(big)), key=lambda i: probs[i])]]
        res = {"qid": q["qid"], "answer_from": q["answer_from"], "answer_type": q["answer_type"],
               "gold": q["answer"], "jev_ms": jr["_ms"], "jev_cost": jr["_cost"],
               "found_small": gold <= {pid for pid, _ in small}, "found_big": gold <= {pid for pid, _ in big},
               "found_jev": gold <= {pid for pid, _ in kept}, "n_kept": len(kept)}
        for name, chosen in (("search_top_small", small), ("search_top_big", big), ("search_big_plus_jev", kept)):
            pred, tin, cost, ms = ask_model(q, chosen, name)
            res[name] = {"pred": pred, "right": correct(pred, q["answer"], q["answer_type"]),
                         "tokens_in": tin, "cost": cost, "ms": ms}
        return res

    rng_choices = {}
    for q in sample:
        pool = [i for i in range(len(d)) if i != q["ctx"]]
        rng_choices[q["qid"]] = rng.sample(pool, nreports - 1)

    out = [one(sample[0]), one(sample[1])]
    log(f"smoke ok: {json.dumps(out)[:800]}")
    per_q = (spent) / 2
    log(f"probe: ${per_q:.4f} per question; projected ${per_q * len(sample):.2f} for {len(sample)} questions")
    if RUN.get("probe_only"):
        json.dump({"per_question_usd": per_q, "projected_usd": per_q * len(sample), "smoke": out},
                  open(os.path.join(RES, "answer-probe.json"), "w"), indent=1)
        return
    if per_q * len(sample) > BUDGET:
        raise SystemExit("Projected cost is over the budget; stopping before the full run.")
    sample = sample[1:]
    # results are written as each question finishes, so a stopped run keeps what it did
    rf = open(os.path.join(RES, "answer-results.jsonl"), "w")
    for o in out:
        rf.write(json.dumps(o) + "\n")
    with cf.ThreadPoolExecutor(int(RUN.get("workers", 8))) as ex:
        futs = [ex.submit(one, q) for q in sample[1:]]
        for i, fu in enumerate(cf.as_completed(futs)):
            try:
                o = fu.result()
            except Exception as e:
                log(f"question failed: {str(e)[:200]}")
                if "402" in str(e):
                    for f2 in futs:
                        f2.cancel()
                continue
            out.append(o)
            rf.write(json.dumps(o) + "\n"); rf.flush()
            if i % 40 == 0:
                log(f"{i}/{len(sample)-1} spent ${spent:.3f}")
    rf.close()
    n = len(out)
    L = [f"# Answer test (pooled): results\n",
         f"{n} questions, each with a pile of {nreports} company reports (its own plus {nreports-1} others). Search = BM25 keyword search. Model = {S['id']}, Jev = {J['id']}.\n",
         "| Setup | Right answers | Needed pieces were in what it read | Avg tokens read | Cost | Median ms |", "|---|---|---|---|---|---|"]
    names = {"search_top_small": f"Search, top {top_small} pieces", "search_top_big": f"Search, top {top_big} pieces",
             "search_big_plus_jev": f"Search top {top_big}, Jev keeps what's needed"}
    found = {"search_top_small": "found_small", "search_top_big": "found_big", "search_big_plus_jev": "found_jev"}
    for k, label in names.items():
        right = sum(o[k]["right"] for o in out)
        tin = sum(o[k]["tokens_in"] for o in out) / n
        cost = sum(o[k]["cost"] for o in out) + (sum(o["jev_cost"] for o in out) if k == "search_big_plus_jev" else 0)
        ms = sorted(o[k]["ms"] + (o["jev_ms"] if k == "search_big_plus_jev" else 0) for o in out)[n // 2]
        L.append(f"| {label} | {right}/{n} ({right/n:.0%}) | {sum(o[found[k]] for o in out)/n:.0%} | {tin:.0f} | ${cost:.3f} | {ms} |")
    L.append("\nBy where the answer lives (right answers):\n")
    L.append("| Answer in | " + " | ".join(names.values()) + " |")
    L.append("|---|---|---|---|")
    for af in ("table", "text", "table-text"):
        G = [o for o in out if o["answer_from"] == af]
        L.append(f"| {LABEL[af]} ({len(G)}) | " + " | ".join(f"{sum(o[k]['right'] for o in G)}/{len(G)}" for k in names) + " |")
    L.append(f"\nJev kept {sum(o['n_kept'] for o in out)/n:.1f} of {top_big} pieces on average.")
    L.append(f"\nTotal spend this stage: ${spent:.3f}")
    open(os.path.join(RES, "answer-summary.md"), "w").write("\n".join(L) + "\n")
    log("\n".join(L))


if __name__ == "__main__":
    if not KEY:
        raise SystemExit("OPENROUTER_API_KEY missing")
    info = preflight()
    json.dump({k: v for k, v in info.items()}, open(os.path.join(RES, f"{RUN['stage']}-preflight.json"), "w"), indent=1)
    if RUN.get("preflight_only"):
        sys.exit(0)
    {"route": stage_route, "answer": stage_answer}[RUN["stage"]](info)
    log(f"done, spent ${spent:.3f}")
