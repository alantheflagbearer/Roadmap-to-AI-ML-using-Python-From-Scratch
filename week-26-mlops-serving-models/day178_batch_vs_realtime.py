"""
Day 178: Batch Against Real-Time Inference

The same model, Day 175's bundle, used three ways:

  batch       a job scores a whole file in chunks and writes the answers; nobody waits
              for one row, so what counts is rows per second and memory
  real-time   a server answers each request as it comes (Day 176's endpoint); what
              counts is how long one request waits
  micro-batch a server that holds each request for at most a few milliseconds and
              scores the requests that arrived together as one batch

  1. what one row costs, by how many rows are scored together (the model alone)
  2. a batch job over the test file: chunk size against speed and memory
  3. real-time over HTTP, one request at a time
  4. how long a short wait really waits; an open-loop load test (requests arrive at
     random times at a set rate) against the plain server and the micro-batching
     one, each in its own process; and the listen backlog
  5. what batch answers miss: scores computed last night, asked about today

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 177 used
import collections                                     # collections: Counter for batch sizes
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import csv                                             # csv: the batch job's input and output files
import http.client                                     # http.client: the clients
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the batcher's statistics file
import queue                                           # queue: requests waiting for the batcher, and work for the load test
import shutil                                          # shutil: removing temporary folders
import signal                                          # signal: SIGTERM, which docker stop sends
import socket                                          # socket: finding a free port
import subprocess                                      # subprocess: each server in its own process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: folders for the batch files
import threading                                       # threading: the batcher's worker, the load test's clients
import time                                            # time: every timing
import tracemalloc                                     # tracemalloc: peak memory of the batch job

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 176 and 177's exercises live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercises print their checks
    import day177_exercise as d177                      # Day 177: wait_healthy (and through it Day 176)
d176 = d177.d176                                        # Day 176: Model, validate, make_handler, call, FIELDS
d161 = d176.d161                                        # Day 161: load_adult, NUM, CAT
BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")  # Day 175's bundle


# =============================================================================
# THE PARTS (copied unchanged into day178_exercise.py)
# =============================================================================
def score_file(model, src, dst, chunk=1000):            # a batch job: CSV of raw rows in, CSV of answers out
    n, t0 = 0, time.perf_counter()                                                    # rows done, the clock
    with open(src, newline="", encoding="utf-8") as fi, open(dst, "w", newline="", encoding="utf-8") as fo:  # both files
        w = csv.writer(fo); w.writerow(["row", "probability", "label", "version"])     # the output's header
        rows = []                                                                     # the chunk being filled
        for r in csv.DictReader(fi):                                                  # one input row at a time
            rows.append({c: (float(r[c]) if c in d161.NUM else r[c]) for c in d176.FIELDS})  # numbers as numbers
            if len(rows) == chunk:                                                    # a full chunk
                n = _score_chunk(model, rows, w, n); rows = []                        # scored and written
        if rows:                                                                      # the last, shorter chunk
            n = _score_chunk(model, rows, w, n)                                       # scored and written
    return dict(rows=n, seconds=time.perf_counter() - t0)                             # what the job did


def _score_chunk(model, rows, w, n):                    # validate, score and write one chunk; returns rows done so far
    cols, _ = d176.validate({"rows": rows}, model.state)                              # the same checks as the server
    for i, p in enumerate(model.predict(cols)):                                       # one answer per row
        w.writerow([n + i, repr(float(p)), int(p > 0.5), model.version])              # every digit, the label, the version
    return n + len(rows)                                                              # rows done


class MicroBatcher:                                     # waits briefly so requests that arrive together are scored together
    def __init__(self, model, max_batch=64, wait_ms=2.0):  # the model, the largest batch, the longest wait
        self.model, self.max_batch, self.wait = model, max_batch, wait_ms / 1000      # settings
        self.q = queue.Queue(); self.sizes = collections.Counter()                    # waiting requests; batch sizes seen
        threading.Thread(target=self._worker, daemon=True).start()                    # one thread does all the scoring

    def __getattr__(self, name):                        # version, state and meta come from the model
        return getattr(self.model, name)                                              # so Day 176's handler can use this as a model

    def predict(self, cols):                            # called by each request's thread; blocks until its answers are ready
        item = [cols, threading.Event(), None]                                        # the rows, a signal, the answer
        self.q.put(item); item[1].wait()                                              # queued; wait for the worker
        return item[2]                                                                # this request's probabilities

    def _worker(self):                                  # forever: take a batch, score it, hand back each part
        while True:                                                                   # until the process ends
            items = [self.q.get()]; rows = len(items[0][0]["age"])                    # wait for the first request; its rows
            time.sleep(self.wait)                                                     # let others arrive (a lock's timeout is far coarser, section 4)
            while rows < self.max_batch:                                              # room for more
                try:                                                                  # another request already waiting?
                    it = self.q.get_nowait()                                          # take it without waiting
                except queue.Empty:                                                   # none
                    break                                                             # score what there is
                items.append(it); rows += len(it[0]["age"])                           # added to the batch
            cols = {c: np.concatenate([it[0][c] for it in items]) for c in items[0][0]}  # all rows, one array per field
            p = self.model.predict(cols); self.sizes[rows] += 1; k = 0                # scored once; size recorded
            for it in items:                                                          # each request
                m = len(it[0]["age"]); it[2] = p[k:k + m]; k += m; it[1].set()        # its own answers; wake its thread


def serve(bundle, host, port, max_batch=1, wait_ms=2.0, stats=None, backlog=128):  # a server process: plain (max_batch 1) or micro-batching
    model = d176.Model(bundle)                                                        # loaded once
    use = model if max_batch <= 1 else MicroBatcher(model, max_batch, wait_ms)        # what the handler calls
    cls = type("Server", (http.server.ThreadingHTTPServer,), {"request_queue_size": backlog})  # how many connections may wait to be accepted (Python's default is 5)
    srv = cls((host, port), d176.make_handler(use))                                   # a thread per connection
    signal.signal(signal.SIGTERM, lambda s, f: threading.Thread(target=srv.shutdown).start())  # stops cleanly, as on Day 177
    if stats and max_batch > 1:                                                       # write batch sizes for the load test to read
        def dump():                                     # every quarter second, the sizes so far
            while True:                                                               # until the process ends
                open(stats, "w").write(json.dumps(dict(use.sizes))); time.sleep(0.25)  # size -> how many batches
        threading.Thread(target=dump, daemon=True).start()                            # in the background
    print(f"serving model {model.version} on {host}:{port}, max batch {max_batch}, backlog {backlog}", flush=True)  # one line for the logs
    srv.serve_forever(); srv.server_close()                                           # until SIGTERM


def load_test(port, bodies, rate, seconds, clients=32, seed=0):  # open loop: requests start on a random schedule, done or not
    g = np.random.RandomState(seed)                                                   # the schedule's randomness
    when = np.cumsum(g.exponential(1 / rate, int(rate * seconds)))                    # Poisson arrivals: random gaps, mean 1/rate
    todo = queue.Queue(); [todo.put(i) for i in range(len(when))]                     # every request, in order
    out = [None] * len(when); t0 = time.perf_counter() + 0.1                          # results; the schedule's start

    def client():                                       # one kept-alive connection, taking the next scheduled request
        c = http.client.HTTPConnection("127.0.0.1", port)                             # its connection
        while True:                                                                   # until no request is left
            try:                                                                      # the next one
                i = todo.get_nowait()                                                 # in schedule order
            except queue.Empty:                                                       # all taken
                c.close(); return                                                     # done
            due = t0 + when[i]; time.sleep(max(0.0, due - time.perf_counter()))       # wait for its time
            sent = time.perf_counter()                                                # when it really went out
            try:                                                                      # send it
                s, r, _ = d176.call(c, "POST", "/predict", bodies[i % len(bodies)])   # one row
                p = r["probabilities"][0] if s == 200 else None                       # the answer
            except (OSError, http.client.HTTPException):                              # a broken connection
                s, p = -1, None; c = http.client.HTTPConnection("127.0.0.1", port)    # counted; a new connection
            end = time.perf_counter()                                                 # finished
            out[i] = (end - due, end - sent, s, p)                                    # from its due time, from sending
    th = [threading.Thread(target=client) for _ in range(clients)]                    # the clients
    [t.start() for t in th]; [t.join() for t in th]                                   # run them all to the end
    span = max(o[0] + when[i] for i, o in enumerate(out))                             # from the start to the last answer
    return out, len(out) / span                                                       # every result, and requests answered per second


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def free_port():                                        # a port nothing is using now
    with socket.socket() as s:                                                        # a socket
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]                           # the system picks one


def clean_env():                                        # almost nothing, as in a container (Windows needs these two)
    return dict({k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}, OPENBLAS_NUM_THREADS="4")  # plus threads


def cols_of(te, idx):                                   # test rows as validated columns, as the server would see them
    return {c: (te[c][idx].astype(float) if c in d161.NUM else te[c][idx]) for c in d176.FIELDS}  # numbers as float


def body_of(te, i):                                     # one test row as a request body
    return {"rows": [{c: (int(te[c][i]) if c in d161.NUM else str(te[c][i])) for c in d176.FIELDS}]}  # as a client sends it


def demo_cost(model, te):                               # section 1
    head("1. WHAT ONE ROW COSTS, BY HOW MANY ROWS ARE SCORED TOGETHER (THE MODEL ALONE)")  # section 1
    n = len(te["age"]); sizes = [1, 4, 16, 64, 256, 1024, n]                          # batch sizes
    C = {k: cols_of(te, np.arange(k)) for k in sizes}                                 # the first k rows
    per = {k: [] for k in sizes}                                                      # seconds per row, one value per round
    for rnd in range(7):                                                              # rounds, so a slow moment hits every size
        for k in sizes:                                                               # each size once per round
            reps = max(1, 20000 // k); t0 = time.perf_counter()                       # about 20,000 rows per measurement
            for _ in range(reps):                                                     # repeated
                model.predict(C[k])                                                   # the model only
            per[k].append((time.perf_counter() - t0) / (reps * k))                    # seconds per row
    print("  rows scored together   microseconds per row (median of 7)   rows per second")
    out = {}                                                                          # for the figure
    for k in sizes:                                                                   # one line each
        m = float(np.median(per[k])); out[k] = m                                      # the median
        print(f"  {k:>20d}   {m * 1e6:>34.2f}   {1 / m:>15,.0f}")
    print(f"  one row alone costs {out[1] / out[n]:.0f} times as much per row as the whole file at once")
    d175, d126 = d176.d175, d176.d126                                                 # the two halves of Model.predict
    print("  the same, split: turning the 12 fields into numbers, then the network (microseconds per row, median of 7)")
    for k in (1, 64, n):                                                              # three sizes
        a, b = [], []                                                                 # the two halves' times
        for rnd in range(7):                                                          # rounds
            reps = max(1, 20000 // k); t0 = time.perf_counter()                       # about 20,000 rows
            for _ in range(reps):                                                     # repeated
                X = d175.apply_preproc(model.state, C[k])                             # fields to numbers
            t1 = time.perf_counter()                                                  # between the halves
            for _ in range(reps):                                                     # repeated
                d126.forward(model.net, X, model.acts)                                # the network
            a.append((t1 - t0) / (reps * k)); b.append((time.perf_counter() - t1) / (reps * k))  # per row
        print(f"  {k:>20d}   fields to numbers {np.median(a) * 1e6:6.2f}   network {np.median(b) * 1e6:6.2f}")
    print("Actual output from this lesson's run.")
    return out                                                                        # for the figure


def write_input(te, path):                              # the test file as the batch job's input CSV
    with open(path, "w", newline="", encoding="utf-8") as f:                          # a new file
        w = csv.writer(f); w.writerow(d176.FIELDS)                                    # the header
        for i in range(len(te["age"])):                                               # every row
            w.writerow([te[c][i] for c in d176.FIELDS])                               # its 12 fields


def demo_batch(model, te, tmp):                         # section 2
    head("2. A BATCH JOB OVER THE TEST FILE: CHUNK SIZE AGAINST SPEED AND MEMORY")    # section 2
    src = os.path.join(tmp, "requests.csv"); write_input(te, src)                     # 15060 rows
    print(f"  input: {os.path.getsize(src):,} bytes, {len(te['age'])} rows")
    res = {}                                                                          # chunk -> (seconds, rows/s, peak MB)
    for chunk in (1, 10, 100, 1000, d176.MAX_ROWS):                                   # chunk sizes, up to the server's limit of 10000 rows
        dst = os.path.join(tmp, f"scores_{chunk}.csv")                                # its output
        t = min(score_file(model, src, dst, chunk)["seconds"] for _ in range(3))      # the fastest of three runs
        tracemalloc.start(); score_file(model, src, dst, chunk)                       # once more, measuring memory
        peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()                 # the most allocated at any moment
        res[chunk] = (t, len(te["age"]) / t, peak / 1e6)                              # recorded
        print(f"  chunk {chunk:>5d}: {t:6.2f} s, {res[chunk][1]:>9,.0f} rows per second, peak memory {peak / 1e6:6.1f} MB")
    a = [r for r in csv.reader(open(os.path.join(tmp, "scores_1000.csv")))][1:]      # chunks of 1000
    b = [r for r in csv.reader(open(os.path.join(tmp, f"scores_{d176.MAX_ROWS}.csv")))][1:]  # chunks of 10000
    same = sum(x[1] == y[1] for x, y in zip(a, b)); lab = sum(x[2] == y[2] for x, y in zip(a, b))  # compared
    print(f"  chunks of 1000 against chunks of {d176.MAX_ROWS}: probabilities identical {same} of {len(a)}, labels the same {lab} of {len(a)}")
    print(f"  first output line: {','.join(a[0])}")
    print("Actual output from this lesson's run.")
    return res                                                                        # for the figure


def start_server(port, max_batch=1, wait_ms=2.0, stats=None, backlog=128):  # a server in its own process, as in production
    cmd = [sys.executable, "-I", os.path.join(HERE, "day178_exercise.py"), "--serve", "--port", str(port), "--backlog",  # its command
           str(backlog), "--max-batch", str(max_batch), "--wait-ms", str(wait_ms)] + (["--stats", stats] if stats else [])  # its command
    p = subprocess.Popen(cmd, env=clean_env(), stdout=subprocess.DEVNULL)              # started, with almost no environment
    d177.wait_healthy(f"http://127.0.0.1:{port}"); return p                           # once it answers


def demo_realtime(te):                                  # section 3
    head("3. REAL-TIME OVER HTTP, ONE REQUEST AT A TIME")                              # section 3
    port = free_port()                                                                # a port
    p = start_server(port); c = http.client.HTTPConnection("127.0.0.1", port)         # the plain server and a client
    for i in range(200):                                                              # warm-up
        d176.call(c, "POST", "/predict", body_of(te, i))                              # not timed
    t = [d176.call(c, "POST", "/predict", body_of(te, i))[2] for i in range(2000)]    # 2000 rows, one per request
    big = {"rows": [body_of(te, i)["rows"][0] for i in range(1000)]}                  # 1000 rows in one request
    tb = sorted(d176.call(c, "POST", "/predict", big)[2] for _ in range(7))[3]        # its median of 7
    c.close(); p.terminate(); p.wait()                                                # stopped
    print(f"  one row per request, one client, kept alive: median {np.median(t) * 1e3:.3f} ms, 99th percentile "
          f"{np.percentile(t, 99) * 1e3:.3f} ms; {len(t) / sum(t):,.0f} rows per second")
    print(f"  1000 rows in one request: median {tb * 1e3:.1f} ms, {1000 / tb:,.0f} rows per second")
    print("Actual output from this lesson's run.")
    return float(np.median(t)), len(t) / sum(t), 1000 / tb                            # for the figure


def demo_load(model, te, tmp):                         # section 4
    head("4b. AN OPEN-LOOP LOAD TEST: PLAIN SERVER AGAINST MICRO-BATCHING")            # section 4b
    bodies = [body_of(te, i) for i in range(2000)]                                    # 2000 one-row requests
    alone = [float(model.predict(cols_of(te, np.array([i])))[0]) for i in range(2000)]  # each scored alone, in this process
    rates = [250, 500, 1000, 2000, 3000, 4000, 5000]                                  # requests per second offered
    kinds = [("plain", 1, 0.0), ("micro-batch", 64, 2.0)]                             # (name, max batch, wait ms)
    R = {}                                                                            # (kind, rate) -> numbers
    print("  server       offered/s  answered/s   p50 ms   p99 ms   max ms  errors  identical to alone  mean batch")
    for name, mb, wait in kinds:                                                      # each server
        port = free_port(); st = os.path.join(tmp, f"stats_{name}.json")        # its port and statistics file
        p = start_server(port, mb, wait, st if mb > 1 else None)                      # started in its own process
        load_test(port, bodies, 200, 1.0, seed=99)                                    # warm-up, not counted
        for rate in rates:                                                            # rising load
            before = json.load(open(st)) if mb > 1 and os.path.exists(st) else {}     # batch sizes so far
            out, done = load_test(port, bodies, rate, 3.0, seed=rate)                 # three seconds at this rate
            time.sleep(0.6)                                                           # let the statistics file catch up
            after = json.load(open(st)) if mb > 1 else {}                             # batch sizes now
            nb = {int(k): v - before.get(k, 0) for k, v in after.items()}             # this rate's batches
            mean_b = sum(k * v for k, v in nb.items()) / max(1, sum(nb.values())) if mb > 1 else 1.0  # rows per batch
            lat = np.array([o[0] for o in out]); err = sum(o[2] != 200 for o in out)  # latency from due time; errors
            same = sum(o[3] == alone[i % 2000] for i, o in enumerate(out) if o[3] is not None)  # identical to the row alone
            labs = sum((o[3] > 0.5) == (alone[i % 2000] > 0.5) for i, o in enumerate(out) if o[3] is not None)  # same label
            R[name, rate] = (done, *np.percentile(lat, [50, 99]) * 1e3, lat.max() * 1e3, err, same, labs, len(out), mean_b)  # recorded
            r = R[name, rate]                                                         # for printing
            print(f"  {name:11s} {rate:>9d} {r[0]:>11,.0f} {r[1]:>8.2f} {r[2]:>8.2f} {r[3]:>8.1f} {r[4]:>7d} "
                  f"{r[5]:>9d} of {r[7]:<5d} {r[8]:>9.2f}")
        p.terminate(); p.wait()                                                       # stopped
    print("  labels the same as the row scored alone: "
          + ", ".join(f"{n} {sum(R[n, r][6] for r in rates)} of {sum(R[n, r][7] - R[n, r][4] for r in rates)}" for n, _, _ in kinds))
    print("Actual output from this lesson's run.")
    return rates, R                                                                   # for the figure


def demo_waits():                                       # section 4, first part
    head("4a. HOW LONG A 2 MS WAIT REALLY WAITS ON THIS MACHINE")                       # section 4a
    q, e = queue.Queue(), threading.Event()                                           # an empty queue, an unset event
    ways = [("time.sleep(0.002)", lambda: time.sleep(0.002)),                         # the way the batcher waits now
            ("queue.get(timeout=0.002)", lambda: _try_get(q)),                        # the batcher's first draft
            ("Event.wait(0.002)", lambda: e.wait(0.002))]                             # another lock timeout
    for name, f in ways:                                                              # each way
        t = []                                                                        # 200 waits
        for _ in range(200):                                                          # measured one by one
            t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)         # how long it really took
        print(f"  {name:26s} median {np.median(t) * 1e3:6.2f} ms, 90th percentile {np.percentile(t, 90) * 1e3:6.2f} ms")
    print("Actual output from this lesson's run.")


def _try_get(q):                                        # queue.get with a 2 ms timeout on an empty queue
    try:                                                                              # nothing will come
        q.get(timeout=0.002)                                                          # so it times out
    except queue.Empty:                                                               # as expected
        pass                                                                          # done


def demo_backlog(te):                                   # section 4, last part
    head("4c. THE LISTEN BACKLOG: 32 CLIENTS CONNECTING AT ONCE")                     # section 4c
    bodies = [body_of(te, i) for i in range(2000)]                                    # requests
    res = {5: [], 128: []}                                                            # backlog -> one result per round
    for rnd in range(4):                                                              # rounds, alternating the two settings
        for bl in (5, 128):                                                           # Python's default, and a larger one
            port = free_port(); p = start_server(port, backlog=bl)                    # a new plain server
            out, _ = load_test(port, bodies, 2000, 2.0, seed=100 + rnd)               # 32 new connections, then 2000 a second
            lat = np.array([o[0] for o in out]); p.terminate(); p.wait()              # latencies; stopped
            res[bl].append((int((lat > 0.4).sum()), lat.max() * 1e3))                 # over 400 ms; the slowest
    for bl in (5, 128):                                                               # each setting
        print(f"  backlog {bl:>3d}: requests over 400 ms per round {[a for a, _ in res[bl]]}, slowest "
              f"{[round(b) for _, b in res[bl]]} ms")
    print("Actual output from this lesson's run.")


def demo_stale(model, te):                              # section 5
    head("5. WHAT BATCH ANSWERS MISS: SCORES COMPUTED LAST NIGHT, ASKED ABOUT TODAY")  # section 5
    n = len(te["age"]); g = np.random.RandomState(5)                                  # the test file; a fixed simulation
    night = model.predict(cols_of(te, np.arange(n)))                                  # last night's batch scores
    today = {c: te[c].copy() for c in d176.FIELDS}                                    # today's records
    moved = g.choice(n, n // 10, replace=False)                                       # a simulated 10% whose records changed
    for c in ("hours-per-week", "capital-gain", "marital-status"):                    # three fields that change in life
        today[c][moved] = te[c][g.randint(n, size=len(moved))]                        # each replaced by another person's value
    live = model.predict({c: (today[c].astype(float) if c in d161.NUM else today[c]) for c in d176.FIELDS})  # scored today
    diff = (night > 0.5) != (live > 0.5)                                              # decisions that changed
    print(f"  records changed (simulated): {len(moved)} of {n}; decisions that differ between last night's score and "
          f"today's: {int(diff.sum())} ({int(diff[moved].sum())} among the changed records)")
    print(f"  among the changed records, the largest change in probability: {np.abs(night - live)[moved].max():.3f}")
    print("Actual output from this lesson's run.")
    return len(moved), int(diff.sum())                                                # for the figure


# =============================================================================
# FIGURES
# =============================================================================
def plot(cost, batch, rt, rates, R):                    # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); ax = ax.ravel()                  # two rows of two
    ks = list(cost); ax[0].loglog(ks, [cost[k] * 1e6 for k in ks], "o-")              # microseconds per row
    ax[0].set_xlabel("rows scored together"); ax[0].set_ylabel("microseconds per row")  # labels
    ax[0].set_title("1. the model alone: cost per row by batch size")                 # title
    ch = list(batch); ax[1].bar([str(c) for c in ch], [batch[c][1] for c in ch], color="tab:blue")  # rows per second
    ax[1].set_xlabel("chunk size"); ax[1].set_ylabel("rows per second")               # labels
    a2 = ax[1].twinx(); a2.plot([str(c) for c in ch], [batch[c][2] for c in ch], "o-", color="tab:red")  # peak memory
    a2.set_ylabel("peak memory, MB (red)"); ax[1].set_title("2. the batch job: speed and memory by chunk size")  # labels
    for j, (name, col) in enumerate((("plain", "tab:gray"), ("micro-batch", "tab:green"))):  # each server
        ax[2].plot(rates, [R[name, r][1] for r in rates], "o--", color=col, label=f"{name} p50")  # medians
        ax[2].plot(rates, [R[name, r][2] for r in rates], "o-", color=col, label=f"{name} p99")   # 99th percentiles
        ax[3].plot(rates, [R[name, r][0] for r in rates], "o-", color=col, label=name)  # answered per second
    ax[2].set_yscale("log"); ax[2].set_xlabel("requests offered per second"); ax[2].set_ylabel("ms (log scale)")  # labels
    ax[2].set_title("4. latency under load, from each request's due time"); ax[2].legend()  # title
    ax[3].plot(rates, rates, ":", color="black", label="offered"); ax[3].legend()     # the line answered = offered
    ax[3].set_xlabel("requests offered per second"); ax[3].set_ylabel("requests answered per second")  # labels
    ax[3].set_title(f"4. throughput (batch job, chunks of {ch[-1]}: {batch[ch[-1]][1]:,.0f} rows/s)")  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "batch_realtime_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved batch_realtime_results.png")


def draw_diagram():                                     # the three ways, side by side
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 6.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 6.2); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, x1, y):                               # a left-to-right arrow
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.3))   # drawn between boxes
    rows = [(4.6, "batch", ["input file\n15060 rows", "chunks of\n1000 rows", "model\n(one call per chunk)", "output file\nprobability, label,\nversion"], "#dbe9f6"),  # the three ways
            (2.6, "real-time", ["one request\n(one row)", "HTTP + JSON\n+ validation", "model\n(one call per request)", "reply\nin about a\nmillisecond"], "#fff2cc"),  # the three ways
            (0.6, "micro-batch", ["requests from\nmany clients", "queue: wait 2 ms,\nthen take up to\n64 rows", "model\n(one call per batch)", "each request\ngets its own\nrows back"], "#e2f0d9")]  # the three ways
    for y, name, labels, col in rows:                                                 # one row of boxes each
        ax.text(0.1, y + 0.6, name, fontsize=11, fontweight="bold", va="center")       # its name
        for k, t in enumerate(labels):                                                # four boxes
            box(1.7 + k * 3.1, y, 2.5, 1.2, t, col)                                   # drawn
            if k:                                                                     # an arrow from the previous box
                arrow(1.7 + k * 3.1 - 0.6, 1.7 + k * 3.1, y + 0.6)                     # drawn
    ax.set_title("Day 178: one model, three ways to use it", fontsize=12)             # title
    fig.savefig(os.path.join(HERE, "batch_realtime_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved batch_realtime_diagram.png")


def main():                                             # every section in order
    t0 = time.time(); tmp = tempfile.mkdtemp()                                        # total time; a scratch folder
    model = d176.Model(BUNDLE); _, te = d161.load_adult()                             # the model; the raw test file
    cost = demo_cost(model, te)                                                       # 1
    batch = demo_batch(model, te, tmp)                                                # 2
    rt = demo_realtime(te)                                                            # 3
    demo_waits()                                                                      # 4a
    rates, R = demo_load(model, te, tmp)                                              # 4b
    demo_backlog(te)                                                                  # 4c
    demo_stale(model, te)                                                             # 5
    plot(cost, batch, rt, rates, R); draw_diagram()                                   # figures
    shutil.rmtree(tmp); print(f"total time {time.time() - t0:.0f} s")                 # tidy up
    head("WHAT COMES NEXT")                                                           # the preview
    print("Day 179: model versioning. Two versions of the model side by side, how a request says")
    print("which one it wants, and how to roll forward and back without stopping the server.")


if __name__ == "__main__":                              # run directly, not imported
    main()                                                                            # everything
