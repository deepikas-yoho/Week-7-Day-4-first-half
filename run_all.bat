@echo off
REM Run from the project root after: pip install -r requirements.txt  and creating .env
python task1_faithfulness_by_hand\faithfulness_by_hand.py
python task2_ragas\build_dataset.py
python task2_ragas\ragas_eval.py --run 1
python task2_ragas\ragas_eval.py --run 2
python task2_ragas\compare.py
