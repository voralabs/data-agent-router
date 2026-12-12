import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B = sys.argv[1]
rows = [json.loads(l) for l in open(f"{B}/results/answer-results.jsonl")]
n = len(rows)
K = [("search_top_big", "Search, top 15 pieces"), ("search_top_small", "Search, top 5 pieces"),
     ("search_big_plus_jev", "Search top 15, then Jev\nkeeps what's needed")]
tok = [np.mean([r[k]["tokens_in"] for r in rows]) for k, _ in K]
right = [sum(r[k]["right"] for r in rows) for k, _ in K]
plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(14.56, 8.16), dpi=100)
fig.patch.set_facecolor("#ffffff")
y = np.arange(len(K))[::-1]
cols = ["#84b9f3", "#84b9f3", "#257de0"]
for yi, t, c in zip(y, tok, cols):
    ax.barh(yi, t, height=0.5, color=c, edgecolor="#ffffff", linewidth=2)
for yi, t, rt in zip(y, tok, right):
    ax.text(t + 40, yi, f"{t:,.0f} tokens,  {rt}/{n} right", va="center", fontsize=22, color="#191919")
ax.set_yticks(y); ax.set_yticklabels([l for _, l in K], fontsize=22, color="#191919")
ax.set_xlim(0, 4300); ax.set_xticks([0,1000,2000,3000]); ax.tick_params(axis="x", labelsize=17, colors="#666666"); ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.set_xlabel("Average tokens the answering model read per question", fontsize=19, color="#666666", labelpad=12)
fig.text(0.02, 0.94, "Same right answers, a sixth of the reading", fontsize=32, weight="bold", color="#191919")
fig.text(0.02, 0.885, f"{n} finance questions, each hidden in a pile of 10 company reports (TAT-QA). Answers by Claude Sonnet 5.5.",
         fontsize=18, color="#666666")
fig.text(0.02, 0.03, "Jev (TypeSafe AI decision model) cost about $0.0001 per question to filter 15 pieces.", fontsize=16, color="#666666")
plt.subplots_adjust(left=0.3, right=0.97, top=0.82, bottom=0.17)
fig.savefig(f"{B}/results/chart-reading.png", dpi=100)
