# Week 26: MLOps I — Serving Models (Days 175–181)

Week 25 tuned a model and made its training reproducible. Week 26 takes that model out of the training script and serves it: saving and loading it in different formats, a REST endpoint built on Python's standard library, a container built and run in GitHub Actions, batch against real-time inference, versioning, an A/B test between model versions, and monitoring for drift. The model is Day 174's network for UCI Adult (census incomes; B. Becker and R. Kohavi, 1996), with Day 109's boosted trees alongside it. Days 175–180 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's serving part, and Day 181 adds drift monitoring and wires every part into one served model. See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 175 — Saving and loading models: a real comparison of formats
[`day175_model_serialization.py`](day175_model_serialization.py) saves two real models in five formats and checks what comes back. The models are Day 174's tuned network for UCI Adult (retrained from Day 174's log, matching its logged weights 770840edcfac) and Day 109's boosted trees. The formats are pickle, numpy's npz, JSON, a safetensors file written from scratch (an 8-byte length, a JSON header, raw bytes), and the safetensors library. The script writes [`adult_model_v1.safetensors`](adult_model_v1.safetensors), the bundle Day 176 will serve.

- **What pickle saves:** 7340024 bytes, against 72316 for safetensors. Day 109's model object keeps its training rows inside it; without them its pickle is 38451 bytes, about the size of the flat tree arrays.
- **All five formats are exact:** every array and string came back bit for bit, today's writer and the library read each other's files, and a new Python process gave the same test predictions (10cbae7130f7) from every file. The network's test log loss is 0.3331, as Day 174 logged.
- **A first-draft bug a round trip missed:** the trees' base score was first written with `repr` of a numpy float, which gives the text `np.float64(...)`. The file round trip still reported exact; only using the loaded model failed. Fixed with `repr(float(x))`.
- **Lossy saving:** 16-bit floats moved the network's probabilities by at most 3.72e-04, but the trees' by up to 1.20e-01, because 398 of 1358 thresholds moved and rows crossed them.
- **What else must be saved:** scaling learned from the test file changed 12 of 15060 decisions with no error; a single request scaled by itself gave 5 of its 12 values as not-a-number. One flipped bit loaded silently and moved a probability by 1.14e-02; the checksum in the bundle refused it. Loading a pickle ran code.

Study guide: [`day175_model_serialization_complete_guide.pdf`](day175_model_serialization_complete_guide.pdf) · Syntax walkthrough: [`day175_syntax_line_by_line.pdf`](day175_syntax_line_by_line.pdf) · [Run output](day175_run_output.txt)

Exercise: [`day175_exercise.py`](day175_exercise.py) holds `write_st`, `read_st`, `net_arrays`, `net_from`, `flatten_trees`, `predict_flat`, `preproc_state`, `apply_preproc`, `checksum`, `save_bundle` and `load_bundle`. Its hand checks work out one float's file to the byte (100 bytes, ending 0000803f), two small trees' predictions (0.6 and 1.6), a four-row table's coding against Day 161's, and a bundle refused after one bit becomes 1.5 -> 0.375. [Exercise output](day175_exercise_run_output.txt)

![The safetensors layout, and what the other formats are](serialization_diagram.png)
![File sizes, save and load times, and how lossy saving changed predictions](serialization_results.png)

## Day 176 — A REST endpoint from Python's standard library
[`day176_rest_endpoint.py`](day176_rest_endpoint.py) serves Day 175's [`adult_model_v1.safetensors`](adult_model_v1.safetensors) with nothing but `http.server` and `json`: `GET /health`, `GET /metadata` and `POST /predict` with `{"rows": [...]}`. The model is loaded once (0.6 ms), every reply carries the model's version (the bundle's checksum), and the server runs on 127.0.0.1 only.

- **HTTP changed nothing, batch size did:** over HTTP, 15060 of 15060 test probabilities were identical to the bit to this process's answers for the same 1,000-row pieces. Against all rows in one piece only 11769 of 15060 were, and 141 of 300 single-row answers (largest difference 7.26e-08): the math library adds the terms in a different order for very few rows (k=8 False, k=15 True), also with one BLAS thread. No label changed (0 of 15060).
- **Bad input:** on fourteen kinds of input, a naive endpoint gave 500s, replies containing NaN (not valid JSON), and silent answers for a boolean age, a negative age and an empty list. The validating endpoint refused every bad kind with a reason and recorded 0 unexpected errors, after its first draft crashed on an age of 1e308 (float32 overflow to infinity, then NaN); a limit of 1e6 fixed it.
- **Latency:** kept-alive connections had a median of 0.679 ms against 1.621 ms for a new connection per request; the model itself took about 0.094 ms. Nagle's algorithm on or off made no measurable difference on this loopback (on was slower in 146 of 300).
- **One slow client:** an idle connection held a single-threaded server's next request for 1009.2 ms; a threaded server answered it in 1.8 ms.

Study guide: [`day176_rest_endpoint_complete_guide.pdf`](day176_rest_endpoint_complete_guide.pdf) · Syntax walkthrough: [`day176_syntax_line_by_line.pdf`](day176_syntax_line_by_line.pdf) · [Run output](day176_run_output.txt)

Exercise: [`day176_exercise.py`](day176_exercise.py) holds `BadRequest`, `reject_constant`, `validate`, `Model`, `make_handler`, `serve` and `call`. Its hand checks start a live server and test a good row, a boolean (400), 10001 rows (413), NaN, two rows identical to the model in this process, and 404, 405, 411 and 413. [Exercise output](day176_exercise_run_output.txt)

![One request through the endpoint](rest_endpoint_diagram.png)
![Batch-size differences, bad input, latency, and one slow client](rest_endpoint_results.png)

## Day 177 — A container for the model server
[`day177_container.py`](day177_container.py) packs Day 176's server into a container image. There is no Docker on this PC, so a [`Dockerfile`](Dockerfile) and the workflow [`serve-container.yml`](../.github/workflows/serve-container.yml) have GitHub Actions build the image on every push, run it, send it the requests in [`day177_golden.json`](day177_golden.json) and stop it; [`day177_ci.sh`](day177_ci.sh) does the work, and its output is kept in [`day177_ci_output.txt`](day177_ci_output.txt). The base image is pinned by digest, numpy 2.2.6 by hash ([`requirements-serve.txt`](requirements-serve.txt)), and the server runs as an ordinary user.

- **Only what is needed:** an import trace in a new isolated Python found 6 repository files; with the model, the build folder held 151,536 bytes against 147.8 MB of repository, and all nine files had the same hashes on GitHub's runner as here.
- **Layers and cache:** the image is 201921591 bytes, of which the base is 129303679 and numpy 72459825; all the code and the model add 149349. A cold build took 9.64 s; after a one-line code change, 1.17 s, with every step before the code `CACHED`.
- **Same files, different last bits:** every label matched this PC's golden answers, but only 244 of 300 probabilities were identical to the bit. The runner was an AMD EPYC 9V74, where OpenBLAS chose its SkylakeX (AVX-512) kernels; forcing the Haswell kernels this PC uses gave 300 of 300. On this PC, forcing older kernels left 147 and 138 of 300 identical, and the SkylakeX ones could not run at all (0xC000001D, an illegal instruction).
- **Starting and stopping:** the server answered 0.70 s after `docker run`. Docker marked it healthy at 1.82 s, against 5.45 s in a first run with Docker's default 5 s checks during the start period. `docker stop` took 0.16 s with a SIGTERM handler (exit code 0, "stopped cleanly"), against 10.12 s and exit code 137 without one, because Python is process 1. A build folder missing one file crashed with `ModuleNotFoundError`.

Study guide: [`day177_container_complete_guide.pdf`](day177_container_complete_guide.pdf) · Syntax walkthrough: [`day177_syntax_line_by_line.pdf`](day177_syntax_line_by_line.pdf) · [Run output](day177_run_output.txt) · [Earlier container runs](day177_ci_output_earlier_runs.txt)

Exercise: [`day177_exercise.py`](day177_exercise.py) holds `NEEDED`, `stage`, `serve_forever`, `wait_healthy` and `blas_core`, and is the image's entry point (`--serve`, `--stage`, `--trace`, `--blas`). Its hand checks stage 9 files, start the staged copy in a clean isolated Python, and get one row's probability identical to the bit to the same row scored in-process. [Exercise output](day177_exercise_run_output.txt)

![From the repository to a running container](container_diagram.png)
![Layers, build times, docker stop, and the golden answers by OpenBLAS kernels](container_results.png)

## Day 178 — Batch against real-time inference
[`day178_batch_vs_realtime.py`](day178_batch_vs_realtime.py) uses Day 175's model three ways: a batch job that scores a whole CSV file in chunks, a server that answers each request as it comes (Day 176's handler), and a micro-batching server that holds requests for 2 ms and scores those that arrived together in one call. Each server runs in its own process, started from the exercise with `python -I`; the load test's 32 clients send requests on a random (Poisson) schedule and measure latency from each request's due time.

- **Cost per row:** one row scored alone took 41.50 microseconds; in the whole file, 2.55 per row: 16 times less. For one row, turning the fields into numbers took 33.04 microseconds and the network 7.48.
- **The batch job:** chunks of one row ran at 17,746 rows a second, chunks of 100 at 96,203, and chunks of 10,000 at 93,337 with 32.5 MB of peak memory. Chunks of 1,000 against 10,000 gave probabilities identical 11845 of 15060 and labels the same 15060 of 15060. A first draft scored the whole file as one chunk and was refused by the server's own 10,000-row limit.
- **Real-time:** one row per request over HTTP, median 0.527 ms and 1,658 rows a second; 1,000 rows in one request, 83,746 rows a second.
- **A 2 ms wait:** `queue.get(timeout=0.002)` really waited 10.51 ms on this PC, `time.sleep(0.002)` 2.63 ms, so the batcher sleeps and then takes what is queued.
- **Under load:** at 250 requests a second the plain server's median was 1.99 ms against 4.69 ms for micro-batching. At 5,000 a second (past capacity) the plain server answered 3,774 a second with a median of 524.34 ms, the micro-batching one 4,283 with 219.34 ms. Every label matched (plain 47250 of 47250, micro-batch 47250 of 47250); batching changed only last bits. Results near capacity moved between runs.
- **The listen backlog:** with Python's default of 5, each round had slow requests ([21, 14, 16, 19] over 400 ms, slowest [2047, 1524, 1514, 1025] ms); with 128, [0, 0, 0, 0].
- **Stale answers:** with 1506 of 15060 records changed (simulated), 205 stored decisions were wrong for today, and one probability moved by 0.832.

Study guide: [`day178_batch_vs_realtime_complete_guide.pdf`](day178_batch_vs_realtime_complete_guide.pdf) · Syntax walkthrough: [`day178_syntax_line_by_line.pdf`](day178_syntax_line_by_line.pdf) · [Run output](day178_run_output.txt)

Exercise: [`day178_exercise.py`](day178_exercise.py) holds `score_file`, `MicroBatcher`, `serve` and `load_test`, and starts the servers (`--serve --max-batch --wait-ms --backlog`). Its hand checks score a 3-row file, send two requests at once to a batcher that waits 200 ms (one batch of 2, each request getting its own row's answer), and put a light load on a plain server (50 requests, 50 answered with 200). [Exercise output](day178_exercise_run_output.txt)

![One model, three ways to use it](batch_realtime_diagram.png)
![Cost per row, the batch job, latency and throughput under load](batch_realtime_results.png)

## Day 179 — Model versioning: a registry, a gate, and switching without downtime
[`day179_model_versioning.py`](day179_model_versioning.py) keeps three versions of the model in a registry built from the standard library: one folder with each bundle stored under the hash of its bytes, an `index.json` of records (lineage, settings, measured quality, aliases) written by atomic rename, and an append-only `events.jsonl`. v1 is Day 175's bundle; v2 is the same settings and seed on 18130 rows instead of 3000; v3 is v2's weights saved with the occupation categories in another order (a simulated training–serving skew).

- **What names a version:** Day 175's checksum covers the arrays only, so v2 and v3 shared it (0a0aa811f6bca755); the hash of the whole file tells them apart.
- **Measured through the serving path:** validation log loss v1 0.3358, v2 0.3277. Training reported 0.3277 for v3 too, but sent through v3's own preprocessing it scored 0.3685.
- **Rebuilt from the record:** a fresh isolated Python given only the registry and v2's name rebuilt it with the same hash (the same as v2: True). The same record with seed 1 changed 258 of 6032 validation decisions.
- **Gate and rollback:** the gate (same schema, at most 0.002 worse) refused v3 and promoted v2; had it trusted training's number, v3 would pass. Rollback replays the event log; a second rollback was refused.
- **Switching under load** (500 requests a second): reloading the running server switched in 15 ms and 11 ms with errors 0, every unpinned request between the switches answered by v2 (915 of 915) and every pinned one by v1. Restarting the server failed 64 requests ([32, 32], one per client) and answered 536 more than 100 ms late.
- **Test file, once, after the choices:** v1 0.3331, v2 0.3271.

Study guide: [`day179_model_versioning_complete_guide.pdf`](day179_model_versioning_complete_guide.pdf) · Syntax walkthrough: [`day179_syntax_line_by_line.pdf`](day179_syntax_line_by_line.pdf) · [Run output](day179_run_output.txt)

Exercise: [`day179_exercise.py`](day179_exercise.py) holds `file_version`, `atomic_write`, `Registry` (register, promote, rollback, history), `Live`, `make_versioned_handler` and `serve_registry`, and starts the registry's server (`--serve --registry DIR`). Its hand checks register one bundle twice (one version), see the gate refuse a bundle made worse on purpose, promote and roll back a copy that differs only in a note, and get the right version's answer from a server for no version, a pinned version and an unknown one (404). [Exercise output](day179_exercise_run_output.txt)

![A registry of model versions, and a server that switches between them](versioning_diagram.png)
![The gate, the event log, and switching versions by reload and by restart](versioning_results.png)

## Day 180 — A/B testing models in production
[`day180_ab_testing.py`](day180_ab_testing.py) checks Day 179's choice of v2 over v1 on live traffic. A server process extends Day 179's endpoint: a request names its `user`, a SHA-256 hash of `experiment:user` picks the arm (A = production = v1, B = v2), the arm's version answers, and `{user, arm, version}` is appended to an exposure log. The 15,060 test rows play the users, one request each, sent by Day 178's open-loop load test; their labels are joined to the log afterwards.

- **Assignment by hash:** A 7582, B 7478 (sample ratio p-value 0.397); age, hours, sex and label balanced; another experiment's name keeps 0.503 of users in their arm. Round robin gave 0.751 of users both versions; by hash: 0.000.
- **The A/B test:** answered 15060 of 15060 at 2,016 a second, every answer bit for bit the logged arm's version (a first draft compared against batch answers and got False; Day 176's batch bits). Accuracy B − A +0.0106 [-0.0009, +0.0222], p 0.072: not significant. Both versions on the same users: +0.0068 [+0.0031, +0.0104], p 0.00028.
- **Users needed:** 44,702 per arm for 80% power (118,627 for log loss); the formula matches 2000 simulated experiments per size, and A/A tests alarm about 5% of the time.
- **Peeking:** stopping at the first significant look of 40 declared a difference in 0.313 of A/A experiments instead of about 0.05; for v1 against v2, 59 of 1368 early stops went the wrong way.
- **Sample ratio mismatch:** a simulated bug losing 280 of arm B's log lines turned p 0.072 into p 0.030; the arm counts flagged it (p 0.0016).

Study guide: [`day180_ab_testing_complete_guide.pdf`](day180_ab_testing_complete_guide.pdf) · Syntax walkthrough: [`day180_syntax_line_by_line.pdf`](day180_syntax_line_by_line.pdf) · [Run output](day180_run_output.txt)

Exercise: [`day180_exercise.py`](day180_exercise.py) holds `assign`, `srm_p`, `compare`, `users_needed`, `make_ab_handler` and `serve_ab`, and starts the experiment's server (`--serve --registry DIR --experiment JSON --log FILE`). Its hand checks work the arm counts, a sample ratio p-value, Welch's test on four users per arm and the users-needed formula out on paper, and see a server log the arm of a request that names its user and nothing for one that does not. [Exercise output](day180_exercise_run_output.txt)

![An A/B test of two model versions through the server](ab_testing_diagram.png)
![The A/B test against both versions on every user, power by users per arm, and peeking](ab_testing_results.png)

## Day 181 — Monitoring models in production, and the week's build
[`day181_monitoring.py`](day181_monitoring.py) monitors the served model with the population stability index (PSI) and the Kolmogorov–Smirnov test against the 6,032 validation rows, setting thresholds from no-drift windows of the fitting rows and checking them on the test rows. Then every part of the week runs as one served model. There is no exercise today: the lesson imports Days 175–180's parts and wires them together.

- **False alarms first:** with no drift, the popular rule "PSI above 0.1" alarmed in 0.994 of windows of 250 rows and in none of 4,000. Thirteen checks each at their own 99% alarmed in 0.111 of windows; thresholds calibrated by rank (every check equally strict) gave 0.013, 0.015 and 0.033 on the test rows. The test file differs slightly from the training file (KS flags age in 0.174 of windows).
- **Drift on real rows** (windows of 1,000): capital gain sent as 0, a country renamed USA and hours sent per day each alarmed in every window, on the field they broke; labels would need 9,020 and 1,263 rows to show the harm of two of them, and the renamed country changed accuracy by -0.0001. Younger users alarmed every time while accuracy rose by +0.0499: drift is not decay.
- **The week's build, live:** Day 179's registry (v1, v2, and v3 with the skew bug) behind one server running Day 180's A/B endpoint with a 20% canary, under Day 178's load test, with a request log the monitor reads after each window of 2,000 users. v3's canary answered as it did offline, so the gate stopped it (0.3685 against 0.3358); v2 passed and was promoted with a reload; an upstream bug (capital-gain 0.5701 (0.0063)) paged the data owner and changed no model. Errors 0 in every window.
- **First draft:** the canary compared arm B's answers with arm A's and would stop any new version (v2 against v1: 0.0913); undoing that then crashed on the gate. The canary now checks each version against its own answers on the reference rows.

Study guide: [`day181_monitoring_complete_guide.pdf`](day181_monitoring_complete_guide.pdf) · Syntax walkthrough: [`day181_syntax_line_by_line.pdf`](day181_syntax_line_by_line.pdf) · [Run output](day181_run_output.txt)

![The week's parts as one served model](monitoring_diagram.png)
![False alarms by rule, drift scenarios, and the live run](monitoring_results.png)
