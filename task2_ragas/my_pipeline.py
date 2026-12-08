"""Optional hook: plug in YOUR RAG pipeline from Week 7 Day 1-3.

build_dataset.py --use-pipeline calls rag_answer(question) and expects:
    (answer: str, contexts: list[str])
where `contexts` are the retrieved chunk texts that were actually sent to the LLM.
"""

def rag_answer(question: str):
    raise NotImplementedError(
        "Import your pipeline here, e.g.\n"
        "    from week_7_day_1 import answer_with_context\n"
        "    return answer_with_context(question, k=4)"
    )
