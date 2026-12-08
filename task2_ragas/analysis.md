# Task 2 - RAGAS: what each metric means in business terms

1. **Faithfulness** - "Is the bot making things up?" Low scores mean answers contain claims the knowledge base does not support: a legal/compliance and trust risk (e.g. promising an allowance that does not exist).
2. **Answer relevancy** - "Did the bot actually answer the question asked?" Low scores mean rambling or off-topic replies, so users re-ask or escalate to human support, raising cost per resolved query.
3. **Context precision** - "Is the useful evidence ranked at the top, without junk around it?" Low scores mean we pay for tokens of noise and risk distracting the model; fix with reranking, better chunking and filters.
4. **Context recall** - "Did retrieval find everything needed to answer fully?" Low scores mean the knowledge base or retriever is missing facts, so even a perfect LLM cannot answer completely; fix with better indexing, hybrid search or adding documents.

## Manual vs RAGAS faithfulness
Auto-generated after you run `compare.py` -> see `../results/comparison.md`. Typical reasons for a gap: RAGAS splits
claims differently from you (different claim counts), the judge LLM is sometimes lenient on "plausible" claims,
and RAGAS only covers whatever claims it extracted. Write 2-3 lines here with your actual numbers.

## Run-to-run variation (bonus)
RAGAS uses an LLM judge, so scores shift slightly between runs even at temperature 0. Report the table in
`../results/comparison.md` (difference of means and mean per-question difference).
