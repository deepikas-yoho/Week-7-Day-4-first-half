"""Compare (a) RAGAS faithfulness vs manual faithfulness, (b) run 1 vs run 2 (bonus)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
names = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
md = []

r1 = pd.read_csv(R / "ragas_run1.csv")
man = pd.read_csv(R / "manual_faithfulness.csv")

# (a) manual vs RAGAS, first 8 questions (the ones labelled by hand)
m = man.merge(r1[["question_id", "faithfulness"]], left_on="answer_id", right_on="question_id")
m["diff"] = (m["faithfulness"] - m["manual_faithfulness"]).round(3)
md += ["## Manual vs RAGAS faithfulness (questions 1-8)", "",
       m[["answer_id", "manual_faithfulness", "faithfulness", "diff"]]
       .rename(columns={"faithfulness": "ragas_faithfulness"}).round(3).to_markdown(index=False), "",
       f"Average manual = {m['manual_faithfulness'].mean():.3f} | average RAGAS = {m['faithfulness'].mean():.3f} "
       f"| mean abs gap = {m['diff'].abs().mean():.3f}", ""]

# (b) variation between two runs
if (R / "ragas_run2.csv").exists():
    r2 = pd.read_csv(R / "ragas_run2.csv")
    rows = []
    for n in names:
        a, b = r1[n].mean(), r2[n].mean()
        per_q = (r1[n] - r2[n]).abs().mean()
        rows.append({"metric": n, "run1": round(a, 3), "run2": round(b, 3),
                     "abs_diff_of_means": round(abs(a - b), 3), "mean_abs_per_question_diff": round(per_q, 3)})
    md += ["## Run-to-run variation (bonus)", "", pd.DataFrame(rows).to_markdown(index=False), ""]

text = "\n".join(md)
print(text)
(R / "comparison.md").write_text(text, encoding="utf-8")
