"""
Step 0 - run YOUR existing RAG pipeline on the 10 questions and save
question / answer / contexts / ground_truth to rag_outputs.json.

Only edit run_pipeline(): connect it to your Week 7 answer() function.
"""
import json

# TODO: import your own pipeline, e.g.
# from rag_pipeline import answer


def run_pipeline(question: str):
    """Must return (answer_text: str, contexts: list[str]).
    contexts = the text of the chunks that were actually sent to the LLM."""
    # ---- EXAMPLE: adapt to whatever your answer() returns ----
    # result = answer(question, k=4)
    # return result["answer"], [c["text"] for c in result["chunks"]]
    raise NotImplementedError("Connect run_pipeline() to your RAG pipeline")


def main():
    with open("questions.json", encoding="utf-8") as f:
        questions = json.load(f)

    rows = []
    for q in questions:
        ans, ctxs = run_pipeline(q["question"])
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "answer": ans,
            "contexts": ctxs,
            "ground_truth": q["ground_truth"],
        })
        print(f"[{q['id']}] done")

    with open("rag_outputs.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(rows)} rows -> rag_outputs.json")


if __name__ == "__main__":
    main()
