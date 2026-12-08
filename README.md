# Week 7 - Day 4 (First Half): Faithfulness & RAGAS

```
week-7-day-4-firsthalf/
  data/eval_set.json                    10 questions: question, answer, contexts, ground_truth
  task1_faithfulness_by_hand/
    claim_table.csv                     claim-level table (8 answers, supported yes/no + evidence)
    faithfulness_by_hand.py             per-answer + average faithfulness
    analysis.md                         2 least faithful answers + faithfulness vs correctness (4 lines)
  task2_ragas/
    build_dataset.py                    builds data/ragas_dataset.json
    my_pipeline.py                      hook for YOUR pipeline (optional)
    ragas_eval.py                       4 metrics, judge LLM + embeddings, --run 1 / --run 2
    compare.py                          manual vs RAGAS, run-to-run variation (bonus)
    analysis.md                         metrics in business terms (4 lines)
  results/                              outputs are written here
```

## Run
```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        (add OPENAI_API_KEY)
run_all.bat
```
Expected output line: `faithfulness 0.xx | answer_relevancy 0.xx | context_precision 0.xx | context_recall 0.xx`

## Important
- The 10 answers/contexts in `data/eval_set.json` are **sample data** (a fictional company handbook) so everything runs end to end. The assignment asks for answers **from your own pipeline**: run `build_dataset.py --use-pipeline` after wiring `my_pipeline.py`, then redo `claim_table.csv` for your first 8 answers.
- RAGAS numbers are not included - they depend on your judge LLM, so run it and paste your real results into `task2_ragas/analysis.md`.
