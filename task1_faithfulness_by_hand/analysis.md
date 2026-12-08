# Task 1 - Faithfulness by Hand

Average faithfulness (8 answers, macro) = **0.865** (pooled over all claims: 22/26 = 0.846).
Full claim table: `claim_table.csv` (rendered per-answer scores in `../results/manual_faithfulness.md`).

## The 2 least faithful answers

**#4 - Notice period (0.50).** Two of four claims ("company may waive the notice period", "unused notice is paid out")
are not in the retrieved chunks. The context only gave the 60-day and 15-day rules. The LLM completed the answer with
typical HR-policy boilerplate from its training data. Cause: the question invites a "complete" answer, the context was
thin, and the prompt did not force "say only what the context says".

**#2 - Remote work (0.67).** The "Rs 1,500 monthly internet allowance" claim is invented. The retrieved chunks covered
days per week, core hours and fully-remote approval but nothing about allowances. Cause: a closely related topic
(remote-work benefits) that the model "knows" from general knowledge, with a specific-sounding number that looks
authoritative but has no source. (#6 had the same pattern - "direct bank transfer" - but only one unsupported claim of four.)

## Faithfulness vs correctness (4 lines)
1. Faithfulness asks "is every claim backed by the retrieved context?"; correctness asks "is the claim true in the real world / vs ground truth?".
2. A claim can be correct but unfaithful (#6: salary by bank transfer is probably true, yet the context never says it).
3. A claim can be faithful but incorrect if the retrieved document is outdated or wrong - the model faithfully repeats a stale policy.
4. For RAG we need both: faithfulness shows whether the model is grounded, correctness/context recall shows whether retrieval and the knowledge base are right.
