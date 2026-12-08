# Week 7 Day 4 First Half - Faithfulness + RAGAS

Setup
    python -m venv venv && venv\Scripts\activate      (Windows)
    pip install -r requirements.txt
    copy .env.example .env   (add your OPENAI_API_KEY)

Run order
    1. Fill questions.json (10 questions + ground truth from YOUR documents)
    2. Edit run_pipeline() in collect_data.py, then:  python collect_data.py
    3. python task1_manual_faithfulness.py --build
       -> open claim_table.csv, fill manual_verdict
       python task1_manual_faithfulness.py --score
    4. python task2_ragas.py          (includes manual-vs-RAGAS comparison + bonus 2nd run)
    5. Fill writeup.md with your numbers
