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
