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

## Day 183 — Feature stores: one definition, two stores, and the point-in-time join
[`day183_feature_store.py`](day183_feature_store.py) builds a toy feature store on SQLite. A feature view (a name, a version, the code and its settings) is registered once; materializing it writes an offline store (every value with the time it became true, for training) and an online store (the latest value per entity, for serving) in one transaction. The data is MovieLens 100k: predict whether a rating is 4 stars or more from the user's and the film's smoothed mean rating so far.

- **The registry:** both views hash to fceeed1fe716 and write 100,000 values each; online equals the last offline value: True. Changing the smoothing from k=5 to k=20 under the same version is refused (fceeed1fe716 -> da99934cf67b) and must become version 2.
- **Leakage in the join:** reading features strictly before each rating gives a test AUC of 0.7372. Letting a row also see values from its own second raises the offline AUC to 0.7710, yet the same model served honest features scores 0.7377; the latest values give 0.7654 offline and 0.7374 served. The leaky joins promise more than serving delivers. 50,561 of 100,000 ratings share their second with an earlier rating by the same user (a likely reason is that the site saved a user's ratings in batches, not tested here).
- **Freshness:** the same model served features 1 hour old has a log loss of 0.6176 instead of 0.5952 (30 days: 0.6286; no features at all: 0.6851). Users rate in bursts: with 1-hour-old features, 0.615 of test ratings come from a user with no history yet, against 0.023 when fresh.
- **Training/serving skew:** recomputing the user mean by hand without the smoothing changed every feature vector (1.000, up to 2.083 stars) but only 0.014 of decisions, and accuracy stayed 0.6895 both ways: skew can hide behind an unchanged accuracy.
- **Latency:** two online lookups took a median of 113.3 microseconds a request, recomputing from raw ratings 305.3. The point-in-time join of all ratings ran at 50,276 rows a second.
- **For Day 188:** Adult's one-hot features are stored as `adult_onehot:v1`; the store equals direct computation: True, and a logistic model on them reaches a validation accuracy of 0.8408.

Study guide: [`day183_feature_store_complete_guide.pdf`](day183_feature_store_complete_guide.pdf) · Syntax walkthrough: [`day183_syntax_line_by_line.pdf`](day183_syntax_line_by_line.pdf) · [Run output](day183_run_output.txt)

Exercise: [`day183_exercise.py`](day183_exercise.py) holds `FeatureStoreError`, `FeatureView`, `FeatureStore` and `running_mean`. Its hand checks: one user with three ratings read strictly before 20 (3.5833, log 2 = 0.6931) and inclusively at 20 (3.5625, 1.3863), the default for an unknown user, a view refused before registering, and k=20 refused under version 1. [Exercise output](day183_exercise_run_output.txt)

![One feature definition feeding an offline store for training and an online store for serving](feature_store_diagram.png)
![Three joins, freshness, serving latency, and skew between the store and a hand recomputation](feature_store_results.png)
