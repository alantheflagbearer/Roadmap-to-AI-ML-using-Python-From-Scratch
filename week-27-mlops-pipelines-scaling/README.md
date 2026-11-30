# Week 27: MLOps II — Pipelines & Scaling (Days 182–188)

Week 26 served a trained model. Week 27 covers what happens before and around training at scale: a data pipeline that loads the raw files (ETL), a feature store, data-parallel training, mixed precision, and three ways to make a model smaller and faster: quantization, pruning and knowledge distillation. The data is UCI Adult (census incomes; B. Becker and R. Kohavi, 1996) as in Weeks 24–26. Days 182–187 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part, and Day 188 adds distillation and uses every part in one build. Everything runs on the CPU. See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 182 — Data pipelines: an ETL pipeline for the Adult files
[`day182_data_pipeline.py`](day182_data_pipeline.py) replaces Day 161's few-line loader with a pipeline. It extracts a raw file in chunks of 2,000 lines, checks every row against a written contract (a quarantine table keeps each rejected line with its reason), and loads the accepted rows into SQLite in one transaction per file. A ledger keyed by the file's sha256 makes reruns safe.

- **A silent bug in the raw files:** every test label ends in a full stop. A loader that forgets to strip it finds 0.0000 of test rows above $50K (the truth is 0.2457) and reports an accuracy of 0.8000 instead of 0.8421: wrong, yet believable.
- **Every row accounted for:** adult.data accepted 30,162, quarantined 2,400; adult.test accepted 15,060, quarantined 1,223. The pipeline's rows equal Day 161's column by column: True. A second run skipped both files, and the table fingerprint stayed 9dfe730816dda32c. With a ledger line deleted by mistake, the table's key refused the rerun.
- **Files arriving one by one:** a file sent twice was skipped; a process killed mid-load left 0 of its rows (SQLite's undo journal rolled it back); hours sent per day were rejected by a drift check (hours-per-week PSI 9.015), and a missing column by the quarantine limit (100.0% of rows quarantined). After the fixed files were resent, the table equals one clean load (2358d286f049a5ba, equal True). Not caught: every age one year too high (age PSI 0.0047).
- **Memory:** chunks of 2,000 lines peaked at 2.2 MB of Python memory, against 28.0 MB for a whole file in one chunk and 53.9 MB for Day 161's loader.

Study guide: [`day182_data_pipeline_complete_guide.pdf`](day182_data_pipeline_complete_guide.pdf) · Syntax walkthrough: [`day182_syntax_line_by_line.pdf`](day182_syntax_line_by_line.pdf) · [Run output](day182_run_output.txt)

Exercise: [`day182_exercise.py`](day182_exercise.py) holds `file_hash`, `extract`, `check_row`, `DriftCheck`, `Pipeline`, `read_table` and `table_hash`. Its hand checks: four lines against the contract, a ten-line file loaded (8 and 2), skipped on a rerun and refused at the default limit (20.0% of rows quarantined), and a PSI worked out on paper (8.2831). [Exercise output](day182_exercise_run_output.txt)

![The pipeline: ledger, extract, transform, load, quarantine and file checks](data_pipeline_diagram.png)
![The label bug, quarantine reasons, the table after each delivery, and memory](data_pipeline_results.png)
