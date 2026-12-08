"""Build the RAGAS dataset: question, answer, contexts, ground_truth (10 questions).

Default: uses data/eval_set.json as-is (sample answers/contexts).
--use-pipeline: re-generates answer + contexts with your own pipeline (my_pipeline.rag_answer),
keeping the questions and ground_truth from eval_set.json.
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "data" / "eval_set.json"
dst = ROOT / "data" / "ragas_dataset.json"

ap = argparse.ArgumentParser()
ap.add_argument("--use-pipeline", action="store_true")
args = ap.parse_args()

rows = json.loads(src.read_text(encoding="utf-8"))
if args.use_pipeline:
    from my_pipeline import rag_answer
    for r in rows:
        r["answer"], r["contexts"] = rag_answer(r["question"])

for r in rows:
    assert set(["question", "answer", "contexts", "ground_truth"]) <= set(r), r
dst.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Wrote {len(rows)} rows -> {dst}")
