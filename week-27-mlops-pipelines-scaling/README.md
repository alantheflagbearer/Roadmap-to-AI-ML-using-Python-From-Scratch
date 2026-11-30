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

## Day 184 — Distributed training basics: data parallelism, simulated and real
[`day184_data_parallel.py`](day184_data_parallel.py) trains Day 126's network on Adult with K workers, each holding a full copy of the network and taking its own shard of every batch; a ring all-reduce adds their gradients so every copy takes the same step. The workers are simulated in one process first, so every message can be counted, and then run as real processes on this machine.

- **Same answer:** the all-reduced gradient matched one worker's gradient on the whole batch to 3.0e-08. With uneven shards the gradients must be weighted by rows: a plain mean of the workers' means was off by 3.2e-03 against 1.4e-07. After 3 epochs one worker and four scored the same log loss (0.336005), and the four replicas stayed bit-identical.
- **Ring against parameter server:** with 64 workers each ring worker sent 60,992 bytes per all-reduce, under twice the 30,980-byte vector; a parameter server's link would carry 3,965,440. The ring pays in rounds: 126 messages one after another, against 2.
- **Real processes:** a step of 8,192 rows on a wider network got 1.87x faster with 2 workers, 3.78x with 8 and only 3.82x with 12. The non-compute part grew from 0.98 ms to 3.89 ms, and the slowest of 12 workers took about twice its share.
- **Large batches:** K workers make the batch K times larger. Keeping one worker's learning rate, the validation log loss rose to 0.5281 at 256 workers (no skill: 0.5611). The linear rule with warm-up held up to 32 workers (0.3288) and diverged in 1 of 3 runs at 256; the square-root rule degraded slowest (0.3505 at 256).
- **Local SGD:** averaging weights every 64 steps instead of gradients every step cut the traffic from 51.51 MB to 0.81 MB at no loss (0.3286). Replicas trained apart from the same start averaged to 0.3287; from different starts, to 0.6110, worse than no model.

Study guide: [`day184_data_parallel_complete_guide.pdf`](day184_data_parallel_complete_guide.pdf) · Syntax walkthrough: [`day184_syntax_line_by_line.pdf`](day184_syntax_line_by_line.pdf) · [Run output](day184_run_output.txt)

Exercise: [`day184_exercise.py`](day184_exercise.py) holds `shard_sizes`, `flatten`, `unflatten`, `worker_grads`, `ring_allreduce`, `DataParallel`, `scaled_lr` and `train_dp`. Its hand checks: a ring of three workers (bytes sent [20, 20, 24]), uneven shards of 4 and 6 rows weighted (1.5e-08) and not (2.1e-02), one 2-worker step against one whole-batch step, local SGD's averaging, and the three learning-rate rules. [Exercise output](day184_exercise_run_output.txt)

![One data-parallel step: shards, replicas, ring all-reduce, the same step everywhere](data_parallel_diagram.png)
![Bytes per all-reduce, real speedup, large-batch learning rates, and local SGD](data_parallel_results.png)

## Day 185 — Mixed precision: float16 and bfloat16, emulated on a CPU
[`day185_mixed_precision.py`](day185_mixed_precision.py) emulates 16-bit arithmetic by rounding every result to float16 or bfloat16 (bfloat16 by rounding the bit pattern, ties to even), then trains Day 126's network on Adult with and without the three pieces of mixed precision training: float32 master weights, loss scaling and a dynamic loss scaler. A last section times real 16-bit arithmetic on this CPU.

- **Three formats:** float16 keeps more digits (spacing above 1 of 0.000977) but tops out at 6.55e+04; bfloat16 keeps float32's range with fewer digits (0.00781). Adding 0.1 thirty thousand times stalled at 256.0000 in float16 and 32.0000 in bfloat16, against 3,000.5764 in float32.
- **Inference is easy:** a trained network run in 16 bits changed 0 of 6,032 validation decisions; the log loss moved from 0.32799 to 0.32800 in bfloat16. Storage halves: 10.50 MB of data becomes 5.25 MB.
- **Training needs master weights:** at learning rate 0.1 every variant reached about the same log loss (pure bfloat16 0.3329, the rest 0.330). At 0.003 the steps are smaller than a 16-bit weight's spacing: pure float16 lost 0.912 of its updates (log loss 0.4096) and pure bfloat16 0.991 (0.5680), while float32 master weights matched float32 exactly (0.3747).
- **Loss scaling:** on one full-batch gradient, 0.059 of the loss gradients underflowed to 0 in float16 and the gradient error was 2.67e-02; a scale of 2^4 brought it to 1.13e-02, and 2^28 overflowed. bfloat16 needs no scale but its error was 3.46e-02. A dynamic scaler started at 2^24 skipped 6 steps and settled at 2^20.
- **Speed:** numpy has no fast float16 path here: a float16 matmul was 114.0x slower than float32. In PyTorch on this CPU a 2,048 x 2,048 matmul took 47.32 ms in float32 and 42.70 ms in bfloat16; adding 50M elements took 10.59 ms against 6.51 ms, where halving the bytes moved matters most.

Study guide: [`day185_mixed_precision_complete_guide.pdf`](day185_mixed_precision_complete_guide.pdf) · Syntax walkthrough: [`day185_syntax_line_by_line.pdf`](day185_syntax_line_by_line.pdf) · [Run output](day185_run_output.txt)

Exercise: [`day185_exercise.py`](day185_exercise.py) holds `to_bf16`, `round_to`, `from_bits`, `format_info`, `forward_lp`, `backward_lp`, `LossScaler` and `train_lp`. Its hand checks: bfloat16's ties to even ([1.0, 1.015625, 1.0078125]), the limits of both formats from their bits, float16's overflow at 65,520, a loss scaler that skips an overflowing step, and a step of 0.0001 that a 16-bit weight of 1 loses and a float32 master keeps. [Exercise output](day185_exercise_run_output.txt)

![One mixed-precision step: 16-bit compute, float32 master weights, loss scaling](mixed_precision_diagram.png)
![Training in 16 bits, loss scales, a dynamic scaler, and real speed on this CPU](mixed_precision_results.png)

## Day 186 — Quantization: fewer bits per weight, and what that does to size, speed and accuracy
[`day186_quantization.py`](day186_quantization.py) quantizes Day 184's Adult network from scratch: weights stored as small integers with a float scale, from 8 bits down to 2, per tensor or per column. It then runs the network entirely in integers (uint8 activations, int8 weights, int32 sums), fine-tunes through the rounding (quantization-aware training), and times PyTorch's int8 layers on this CPU.

- **Bits and error:** each bit removed roughly doubled the rounding error, from 6.27e-03 at 8 bits to 7.50e-01 at 2 bits on the first weight matrix (one scale per column). With one outlier weight, a single scale's error on the other weights rose to 8.60e-02; per column kept it at 1.25e-02.
- **Post-training quantization:** at 8 bits per column the network was 8,424 bytes instead of 30,980 (3.7x smaller, not 4x: scales and biases stay float32) with no change in log loss (0.3304 against 0.3305). 4 bits cost a little (0.3322); 2 bits broke it (0.4806).
- **Integer inference:** the integer sums were exact (5.2e-08 against float64), and network 1 in int8 scored 0.3281. Summing in int16 instead would overflow on 0.4156 of the last layer's sums and flipped 2,357 decisions. Clipping 0.1% of the activation range at calibration hurt (0.3321 against 0.3303).
- **Quantization-aware training:** at 4 bits QAT matched the float network given the same 2 extra epochs (0.3280 against 0.3275). A first comparison against the original float network made QAT look better than float; that was the extra training. At 2 bits QAT reached 0.3553 where post-training quantization gave 0.4806.
- **Speed:** numpy has no fast integer matrix product (71x slower than float32). PyTorch's int8 layers were 3.14x faster on a wide model with 256 rows, about even on the small Adult network, and slower on a single row (0.65x).

Study guide: [`day186_quantization_complete_guide.pdf`](day186_quantization_complete_guide.pdf) · Syntax walkthrough: [`day186_syntax_line_by_line.pdf`](day186_syntax_line_by_line.pdf) · [Run output](day186_run_output.txt)

Exercise: [`day186_exercise.py`](day186_exercise.py) holds `qparams`, `quantize`, `dequantize`, `quantize_net`, `dq_net`, `pack_bits`, `unpack_bits`, `net_bytes`, `calibrate`, `forward_int` and `train_qat`. Its hand checks: the scale and zero point of [-1, 2], five values quantized and clipped ([0, 85, 106, 255, 255]), 4-bit packing to the exact bytes ([24, 240]), one integer dot product (sum 100), 2-bit levels, and one aware step that moves the float weights but not the integers. [Exercise output](day186_exercise_run_output.txt)

![One layer in integers: quantized activations, int8 weights, int32 sums, rescaled](quantization_diagram.png)
![Error by bit width, accuracy after post-training and quantization-aware training, size, and int8 speed](quantization_results.png)

## Day 187 — Pruning: setting weights to zero, how many, which ones, and what it buys
[`day187_pruning.py`](day187_pruning.py) prunes Day 184's Adult network from scratch: weights set to zero by size, across all layers at once or layer by layer, against random choices; fine-tuning with the pruned weights held at zero; gradual pruning on a cubic schedule; a lottery-ticket style test of the mask against the weights; removing whole hidden units; and what the zeros save in storage and time.

- **One-shot pruning:** half the weights were nearly free (log loss 0.3305 to 0.3415). At 90% without retraining, one global ranking of all weights scored 0.4578, ranking each layer alone 0.4940, and random weights 0.6539, worse than predicting the base rate (0.5611). Global pruning at 90% kept 0.082 of the first layer and 0.500 of the 32-weight output layer.
- **Retraining:** with 4 epochs at learning rate 0.05, one-shot pruning then fine-tuning reached 0.3416 at 90% and gradual pruning 0.3388, against 0.3275 for the unpruned network given the same epochs. At 98% gradual pruning held 0.3595 where one cut gave 0.4894. At learning rate 0.01 the same 98% gradual run reached only 0.4602.
- **The mask or the weights:** retrained from a fresh start at 90%, the magnitude mask scored 0.3336 from the network's own start and 0.3408 from another start; a random mask with the same count per layer 0.3520, a random mask with the same share in every layer 0.4106. A first draft had only the last; most of the random mask's deficit was where it pruned, not what.
- **Structured pruning:** keeping a quarter of the hidden units (1,528 weights) scored 0.4662 before and 0.3327 after fine-tuning, against 0.3339 for unstructured pruning to the same count and 0.3308 for a network of that size trained from scratch. On this problem a small network trained directly was as good as a pruned large one.
- **Storage and speed:** stored dense, the 90%-pruned network still took 30,980 bytes; as CSR 7,252 (23%), as a bitmask plus values 4,404 (14%), with int8 values 2,497 (8%) at the same log loss (0.3371). On one 1,024 × 1,024 layer, scipy's CSR product was slower than dense at 50% (0.16x) and 90% (0.72x) zeros and faster at 99% (2.34x); PyTorch's CSR was faster from 90% (3.63x); removing whole units was 4.48x faster at 90%.

Study guide: [`day187_pruning_complete_guide.pdf`](day187_pruning_complete_guide.pdf) · Syntax walkthrough: [`day187_syntax_line_by_line.pdf`](day187_syntax_line_by_line.pdf) · [Run output](day187_run_output.txt)

Exercise: [`day187_exercise.py`](day187_exercise.py) holds `drop_smallest`, `prune_masks`, `random_like`, `apply_masks`, `sparsity_of`, `train_masked`, `prune_gradual`, `prune_units`, `to_csr` and `storage_bytes`. Its hand checks: dropping the two smallest of five scores, global against per-layer masks on six weights, pruned weights staying at 0 through 3 epochs of training, choosing which hidden unit to remove, and a 3 × 3 matrix's CSR arrays (row starts [0, 1, 1, 3]) and bytes (dense 48, CSR 52, bitmask 26). [Exercise output](day187_exercise_run_output.txt)

![Gradual magnitude pruning: rank, mask, fine-tune, repeat; then store and run](pruning_diagram.png)
![One-shot pruning, recovery with retraining, structured against unstructured, and sparse timings](pruning_results.png)

## Day 188 — Knowledge distillation, and the week's build: a small student taught by a large teacher, then compressed
[`day188_distillation_build.py`](day188_distillation_build.py) trains small networks (the students) on a larger model's probabilities (the teacher's) instead of, or as well as, the true labels. It is also the week's build, with no exercise file: the data comes through Day 182's pipeline and Day 183's feature store, the teacher's networks are trained data-parallel (Day 184), and the chosen student is trained in bfloat16 (Day 185), pruned (Day 187) and run in int8 (Day 186). The test file is read once, at the end.

- **The teacher:** five [87, 64, 32, 1] networks, each on 4 simulated workers, with their probabilities averaged. A first draft used Day 185's recipe untuned (log loss 0.3268) and a student trained on the labels alone beat it. Tuned on validation, the teacher reached 0.3160 while one network stayed near 0.3263; the spread between the networks rose with the gain (0.0206 to 0.0388).
- **Distillation by size:** with each method's learning rate tuned, the [87, 8, 4, 1] student went from 0.3343 on the labels to 0.3266 distilled, and [87, 16, 8, 1] from 0.3252 to 0.3201. The gradient matched finite differences (8.1e-11), and at T=1 it equals plain log loss against a blended label (1.9e-08), so earlier days' trainers can train a student unchanged.
- **The temperature:** T=4 made the soft gradient 2.87x larger, so at one shared learning rate it was mostly a larger step. At lr 0.1, T=4 looked best for [87, 8, 4, 1] (0.3359); at tuned rates T=1 reached 0.3266.
- **Few labels:** with 500 labelled rows, a student trained on them scored 0.3754; trained on the teacher's probabilities for all 24,130 rows, 0.3646, level with the teacher (0.3640). The teacher's answers rounded to 0 or 1 gave log loss 1.2406: the probabilities mattered, not just the extra rows.
- **The build:** bfloat16 training matched float32 over 3 seeds (0.3229 against 0.3222). Pruning 70% scored 0.3235 against 0.3216 for the unpruned student given the same extra epochs, and int8 kept 0.3235. The student took 849 bytes against the teacher's 154,900, and the float32 student ran 28.1x faster than the teacher on 256 rows; the int8 path was slower in numpy (0.246 against 0.024 ms).
- **The test file, once:** teacher 0.3186; student from the labels 0.3265; distilled 0.3240; final pruned int8 student 0.3252, against 0.3225 for the unpruned control.

Study guide: [`day188_distillation_build_complete_guide.pdf`](day188_distillation_build_complete_guide.pdf) · Syntax walkthrough: [`day188_syntax_line_by_line.pdf`](day188_syntax_line_by_line.pdf) · [Run output](day188_run_output.txt)

![The week's build: pipeline, feature store, data-parallel teacher, distilled student, bfloat16, pruning, int8, the test file once](distillation_diagram.png)
![The teacher's settings, students of three sizes, temperature against learning rate, few labels, the build's sizes, and the test file](distillation_results.png)
