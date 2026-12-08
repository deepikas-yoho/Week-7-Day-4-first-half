"""Task 1 - compute manual faithfulness from claim_table.csv.

faithfulness = supported claims / total claims  (per answer, then average)
Edit claim_table.csv (supported = yes/no) and re-run.
"""
import csv
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).parent
rows = list(csv.DictReader(open(HERE / "claim_table.csv", encoding="utf-8")))

per = OrderedDict()
for r in rows:
    d = per.setdefault(int(r["answer_id"]), {"q": r["question"], "sup": 0, "tot": 0})
    d["tot"] += 1
    d["sup"] += r["supported"].strip().lower() == "yes"

scores = {k: v["sup"] / v["tot"] for k, v in per.items()}
avg = sum(scores.values()) / len(scores)

lines = ["| # | Question | Supported | Total | Faithfulness |", "|---|---|---|---|---|"]
for k, v in per.items():
    lines.append(f"| {k} | {v['q']} | {v['sup']} | {v['tot']} | {scores[k]:.2f} |")
lines.append(f"| | **Average (macro)** | | | **{avg:.3f}** |")
total_sup = sum(v["sup"] for v in per.values()); total_all = sum(v["tot"] for v in per.values())
lines.append(f"\nMicro average (all claims pooled): {total_sup}/{total_all} = {total_sup/total_all:.3f}")
worst = sorted(scores.items(), key=lambda kv: kv[1])[:2]
lines.append("2 least faithful answers: " + ", ".join(f"#{k} ({v:.2f})" for k, v in worst))

out = "\n".join(lines)
print(out)
(HERE.parent / "results").mkdir(exist_ok=True)
(HERE.parent / "results" / "manual_faithfulness.md").write_text(out, encoding="utf-8")
(HERE.parent / "results" / "manual_faithfulness.csv").write_text(
    "answer_id,manual_faithfulness\n" + "\n".join(f"{k},{v:.4f}" for k, v in scores.items()), encoding="utf-8")
