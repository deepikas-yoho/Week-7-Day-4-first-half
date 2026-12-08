"""Run RAGAS: faithfulness, answer_relevancy, context_precision, context_recall.

    python ragas_eval.py --run 1
    python ragas_eval.py --run 2      # bonus: second run to measure variation

Judge LLM + embeddings are configured below (OpenAI by default; set OPENAI_API_KEY in .env).
"""
import argparse, json, os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate, EvaluationDataset
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig

try:  # ragas >= 0.2
    from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference, LLMContextRecall
    METRICS = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]
except ImportError:  # older API
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

ap = argparse.ArgumentParser()
ap.add_argument("--run", type=int, default=1)
args = ap.parse_args()

# ---- judge LLM + embeddings -------------------------------------------------
PROVIDER = os.getenv("PROVIDER", "openai").lower()
if PROVIDER == "gemini":
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    base_llm = ChatGoogleGenerativeAI(model=os.getenv("JUDGE_MODEL", "gemini-2.0-flash"), temperature=0)
    base_emb = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
elif PROVIDER == "groq":
    from langchain_groq import ChatGroq
    from langchain_huggingface import HuggingFaceEmbeddings
    base_llm = ChatGroq(model=os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile"), temperature=0)
    base_emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
else:
    base_llm = ChatOpenAI(model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"), temperature=0)
    base_emb = OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
llm = LangchainLLMWrapper(base_llm)
emb = LangchainEmbeddingsWrapper(base_emb)
# ---- dataset (assignment column names -> RAGAS names) -----------------------
rows = json.loads((ROOT / "data" / "ragas_dataset.json").read_text(encoding="utf-8"))
dataset = EvaluationDataset.from_list([
    {"user_input": r["question"], "response": r["answer"],
     "retrieved_contexts": r["contexts"], "reference": r["ground_truth"]}
    for r in rows
])

result = evaluate(dataset, metrics=METRICS, llm=llm, embeddings=emb,
                  run_config=RunConfig(timeout=180, max_workers=4))
df = result.to_pandas()

# normalise metric column names across ragas versions
rename = {}
for c in df.columns:
    lc = c.lower()
    if "faithful" in lc: rename[c] = "faithfulness"
    elif "relevan" in lc: rename[c] = "answer_relevancy"
    elif "precision" in lc: rename[c] = "context_precision"
    elif "recall" in lc: rename[c] = "context_recall"
df = df.rename(columns=rename)
df.insert(0, "question_id", range(1, len(df) + 1))

names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
means = {n: float(df[n].mean()) for n in names if n in df}

out = ROOT / "results"; out.mkdir(exist_ok=True)
df.to_csv(out / f"ragas_run{args.run}.csv", index=False)
(out / f"ragas_run{args.run}_summary.json").write_text(json.dumps(means, indent=2))
print(" | ".join(f"{k} {v:.2f}" for k, v in means.items()))

