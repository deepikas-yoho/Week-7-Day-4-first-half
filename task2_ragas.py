"""
Task 2 - RAGAS evaluation (+ Bonus: run twice and report variation).

Run:  python task2_ragas.py
Needs rag_outputs.json (10 rows) and, for the comparison, faithfulness_summary.csv from Task 1.

Written for ragas 0.2.x / 0.3.x. The assessment names the columns
question / answer / contexts / ground_truth; ragas 0.2+ calls them
user_input / response / retrieved_contexts / reference - mapped below.
"""
import json
import os

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)

load_dotenv()

# ---- judge LLM + embeddings -------------------------------------------------
judge_llm = LangchainLLMWrapper(
    ChatOpenAI(model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"), temperature=0)
)
judge_emb = LangchainEmbeddingsWrapper(
    OpenAIEmbeddings(model=os.getenv("EMBED_MODEL", "text-embedding-3-small"))
)

METRICS = [
    Faithfulness(),
    ResponseRelevancy(),                 # answer_relevancy
    LLMContextPrecisionWithReference(),  # context_precision
    LLMContextRecall(),                  # context_recall
]
NAMES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


def load_samples():
    with open("rag_outputs.json", encoding="utf-8") as f:
        rows = json.load(f)
    samples = [
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"],
            "reference": r["ground_truth"],
        }
        for r in rows
    ]
    return rows, EvaluationDataset.from_list(samples)


def run_once(dataset) -> pd.DataFrame:
    result = evaluate(dataset=dataset, metrics=METRICS, llm=judge_llm, embeddings=judge_emb)
    df = result.to_pandas()
    # normalise column names across ragas versions
    rename = {}
    for c in df.columns:
        lc = c.lower()
        if "faithful" in lc:
            rename[c] = "faithfulness"
        elif "relevan" in lc:
            rename[c] = "answer_relevancy"
        elif "precision" in lc:
            rename[c] = "context_precision"
        elif "recall" in lc:
            rename[c] = "context_recall"
    df = df.rename(columns=rename)
    return df[NAMES]


def fmt(scores: pd.Series) -> str:
    return " | ".join(f"{k} {scores[k]:.2f}" for k in NAMES)


def main():
    rows, dataset = load_samples()

    # ---------- run 1 ----------
    df1 = run_once(dataset)
    df1.insert(0, "id", [r["id"] for r in rows])
    df1.to_csv("ragas_run1_per_question.csv", index=False)
    avg1 = df1[NAMES].mean()
    print("\n=== RAGAS run 1 (averages over 10 questions) ===")
    print(fmt(avg1))

    # ---------- compare with manual faithfulness ----------
    try:
        manual = pd.read_csv("faithfulness_summary.csv").rename(
            columns={"answer_id": "id", "faithfulness": "manual_faithfulness"}
        )[["id", "manual_faithfulness"]]
        cmp_df = manual.merge(df1[["id", "faithfulness"]], on="id").rename(
            columns={"faithfulness": "ragas_faithfulness"}
        )
        cmp_df["abs_diff"] = (cmp_df["manual_faithfulness"] - cmp_df["ragas_faithfulness"]).abs().round(3)
        print("\n=== Manual vs RAGAS faithfulness (same 8 answers) ===")
        print(cmp_df.to_string(index=False))
        print(f"\nManual avg: {cmp_df['manual_faithfulness'].mean():.3f} | "
              f"RAGAS avg: {cmp_df['ragas_faithfulness'].mean():.3f} | "
              f"mean abs diff: {cmp_df['abs_diff'].mean():.3f}")
        cmp_df.to_csv("manual_vs_ragas.csv", index=False)
    except FileNotFoundError:
        print("\n(faithfulness_summary.csv not found - run Task 1 first for the comparison)")

    # ---------- BONUS: run 2 and variation ----------
    df2 = run_once(dataset)
    df2.insert(0, "id", [r["id"] for r in rows])
    df2.to_csv("ragas_run2_per_question.csv", index=False)
    avg2 = df2[NAMES].mean()
    print("\n=== RAGAS run 2 ===")
    print(fmt(avg2))

    var = pd.DataFrame({
        "run1": avg1,
        "run2": avg2,
        "abs_diff": (avg1 - avg2).abs(),
        "max_per_question_diff": (df1[NAMES] - df2[NAMES]).abs().max(),
    }).round(3)
    print("\n=== Variation between runs ===")
    print(var.to_string())
    var.to_csv("ragas_run_variation.csv")

    print("\nFinal (run 1):", fmt(avg1))


if __name__ == "__main__":
    main()
