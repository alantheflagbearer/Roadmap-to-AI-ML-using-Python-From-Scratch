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
