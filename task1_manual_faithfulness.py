"""
Task 1 - Faithfulness by hand (claim-level).

Workflow
  1) python task1_manual_faithfulness.py --build
       -> splits 8 answers into claims, pre-fills an LLM verdict
       -> writes claim_table.csv
  2) OPEN claim_table.csv, read each claim against the context and fill the
     'manual_verdict' column with  supported / not supported
     (this is the "by hand" part - the LLM verdict is only a helper)
  3) python task1_manual_faithfulness.py --score
       -> per-answer faithfulness, average, 2 least faithful answers
       -> writes faithfulness_summary.csv
"""
import argparse
import json
import os

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
N_ANSWERS = 8

SPLIT_PROMPT = """Split the ANSWER into short, atomic, self-contained factual claims.
Each claim must make exactly one statement and be understandable on its own.
Ignore greetings and filler. Return JSON: {{"claims": ["...", "..."]}}

QUESTION: {question}
ANSWER: {answer}"""

CHECK_PROMPT = """You are checking one CLAIM against a CONTEXT.
Mark "supported" ONLY if the claim can be directly inferred from the context.
If the context does not say it (even if it is true in the real world), mark "not supported".
Return JSON: {{"verdict": "supported" | "not supported", "evidence": "short quote from context or empty"}}

CONTEXT:
{context}

CLAIM: {claim}"""


def ask_json(prompt: str) -> dict:
    r = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return json.loads(r.choices[0].message.content)


def build():
    with open("rag_outputs.json", encoding="utf-8") as f:
        rows = json.load(f)[:N_ANSWERS]

    table = []
    for r in rows:
        context = "\n\n".join(r["contexts"])
        claims = ask_json(SPLIT_PROMPT.format(question=r["question"], answer=r["answer"]))["claims"]
        for i, claim in enumerate(claims, 1):
            res = ask_json(CHECK_PROMPT.format(context=context, claim=claim))
            table.append({
                "answer_id": r["id"],
                "claim_no": i,
                "claim": claim,
                "llm_verdict": res["verdict"],
                "evidence": res.get("evidence", ""),
                "manual_verdict": "",          # <- YOU fill this
            })
        print(f"answer {r['id']}: {len(claims)} claims")

    pd.DataFrame(table).to_csv("claim_table.csv", index=False, encoding="utf-8-sig")
    print("\nSaved claim_table.csv - now review it and fill 'manual_verdict'.")


def score():
    df = pd.read_csv("claim_table.csv")
    df["manual_verdict"] = df["manual_verdict"].fillna("").astype(str).str.strip().str.lower()
    # final verdict = your manual call; fall back to LLM verdict if left blank
    df["final"] = df.apply(lambda x: x["manual_verdict"] or x["llm_verdict"], axis=1)
    df["is_supported"] = (df["final"] == "supported").astype(int)

    summary = (
        df.groupby("answer_id")
        .agg(total_claims=("claim", "count"), supported=("is_supported", "sum"))
        .reset_index()
    )
    summary["faithfulness"] = (summary["supported"] / summary["total_claims"]).round(3)
    avg = summary["faithfulness"].mean()

    print("\n=== Faithfulness per answer ===")
    print(summary.to_string(index=False))
    print(f"\nAverage faithfulness (8 answers): {avg:.3f}")

    worst = summary.nsmallest(2, "faithfulness")
    print("\n=== 2 least faithful answers (explain the cause for these) ===")
    for _, w in worst.iterrows():
        print(f"\nAnswer {int(w['answer_id'])}  faithfulness={w['faithfulness']}")
        bad = df[(df["answer_id"] == w["answer_id"]) & (df["is_supported"] == 0)]
        for _, b in bad.iterrows():
            print(f"   NOT SUPPORTED: {b['claim']}")

    summary.to_csv("faithfulness_summary.csv", index=False)
    print("\nSaved faithfulness_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    elif a.score:
        score()
    else:
        ap.print_help()
