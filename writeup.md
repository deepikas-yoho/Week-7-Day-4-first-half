# Week 7 Day 4 - Write-ups (edit with your own numbers/observations)

## Task 1 - Two least faithful answers
- Answer __: faithfulness __ . Cause: (e.g. retrieved chunk was only partly relevant, so the LLM filled the gap from its own knowledge / added extra detail not in context).
- Answer __: faithfulness __ . Cause: (e.g. LLM combined two chunks and made an inference the context does not state / numbers were rounded or changed).

## Task 1 - Faithfulness vs correctness (4 lines)
1. Faithfulness asks: "is every claim in the answer supported by the retrieved context?" It does not look at the real world.
2. Correctness asks: "is the answer actually true / matches the ground truth?"
3. An answer can be faithful but wrong (the retrieved document itself is outdated or wrong), or correct but unfaithful (the LLM used its own knowledge, not the context).
4. For RAG we want both: faithfulness shows the model is grounded; correctness shows the retrieval + documents are right.

## Task 2 - What each metric means in business terms (4 lines)
1. Faithfulness: how often the bot sticks to company documents instead of making things up - low score = hallucination and legal/trust risk.
2. Answer relevancy: does the reply actually address what the customer asked - low score = frustrating, off-topic answers and more support tickets.
3. Context precision: how much of what we retrieve is useful (and ranked on top) - low score = wasted tokens/cost and noisy answers.
4. Context recall: did we retrieve everything needed to answer fully - low score = incomplete answers because the search missed key documents.

## Manual vs RAGAS faithfulness
Manual avg __ vs RAGAS avg __ . Differences because: RAGAS uses an LLM to extract claims (granularity differs from mine) and its own strictness on "inferable from context".

## Bonus - variation between runs
Run 1 vs run 2 differ by __ (see ragas_run_variation.csv). RAGAS is LLM-judged so scores are not fully deterministic; use averages over many questions and keep judge temperature 0.
