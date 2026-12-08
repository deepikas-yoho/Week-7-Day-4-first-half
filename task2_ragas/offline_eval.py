"""NO-API-KEY fallback: lexical PROXIES of the four RAGAS metrics (not real RAGAS)."""
import csv, json, re
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
STOP = set("a an the of to in on for is are be by with and or at as it its that this from can may must per each".split())
tok = lambda s: [w for w in re.findall(r"[a-z0-9:,.]+", s.lower().replace(",", "")) if w not in STOP]
cov = lambda text, ctx: (sum(w in ctx for w in text) / len(text)) if text else 0.0

rows = json.loads((ROOT / "data" / "ragas_dataset.json").read_text(encoding="utf-8"))
claims = {}
for r in csv.DictReader(open(ROOT / "task1_faithfulness_by_hand" / "claim_table.csv", encoding="utf-8")):
    claims.setdefault(int(r["answer_id"]), []).append(r["claim"])

out = []
for i, r in enumerate(rows, 1):
    ctx_tokens = set(tok(" ".join(r["contexts"])))
    cl = claims.get(i) or [s for s in re.split(r"(?<=[.!?])\s+", r["answer"]) if s]
    faith = sum(cov(tok(c), ctx_tokens) >= 0.6 for c in cl) / len(cl)
    v = TfidfVectorizer().fit([r["question"], r["answer"]])
    rel = float(cosine_similarity(v.transform([r["question"]]), v.transform([r["answer"]]))[0, 0])
    gt = set(tok(r["ground_truth"]))
    hits = [cov(tok(c), gt) >= 0.2 or cov(list(gt), set(tok(c))) >= 0.5 for c in r["contexts"]]
    prec = sum((sum(hits[:k + 1]) / (k + 1)) for k in range(len(hits)) if hits[k]) / max(sum(hits), 1)
    rec = cov(list(gt), ctx_tokens)
    out.append({"question_id": i, "faithfulness": faith, "answer_relevancy": rel,
                "context_precision": prec, "context_recall": rec})

df = pd.DataFrame(out).round(3)
(ROOT / "results").mkdir(exist_ok=True)
df.to_csv(ROOT / "results" / "offline_proxy_scores.csv", index=False)
means = df.drop(columns="question_id").mean()
line = " | ".join(f"{k} {v:.2f}" for k, v in means.items())
print(df.to_string(index=False)); print("\n" + line + "   (offline proxies, not RAGAS)")
(ROOT / "results" / "offline_proxy_summary.txt").write_text(line + "\n", encoding="utf-8")
