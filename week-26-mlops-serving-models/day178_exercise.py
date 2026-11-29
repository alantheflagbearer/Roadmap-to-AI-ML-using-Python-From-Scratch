"""
Day 178 Exercise -- Batch Against Real-Time Inference

The fourth of Week 26's parts for Day 181's served model.

    score_file(model, src, dst, chunk)     a batch job: CSV of raw rows in, CSV of answers out
    MicroBatcher(model, max_batch, wait)   holds requests up to wait_ms and scores them together
    serve(bundle, host, port, ...)         a server process, plain or micro-batching
    load_test(port, bodies, rate, ...)     open-loop load: requests start on a random schedule

    python day178_exercise.py --serve [--port P --max-batch K --wait-ms W --stats FILE --backlog N]

Checked by hand: a three-row file scored by the batch job matches the model on
the same three rows; two requests sent at the same moment to a batcher that
waits 200 ms come back from one batch of 2, with each request's own answer;
and a plain server under a light open-loop load answers every request.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 177 used
import argparse                                        # argparse: --serve and its options
import collections                                     # collections: Counter for batch sizes
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import csv                                             # csv: the batch job's files
import http.client                                     # http.client: the load test's clients
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the batcher's statistics file
import queue                                           # queue: waiting requests, and the load test's work
import signal                                          # signal: SIGTERM
import socket                                          # socket: a free port for the hand check
import subprocess                                      # subprocess: the hand check's server
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: the hand check's files
import threading                                       # threading: the batcher's worker, the clients
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # needed when run with python -I
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercise prints its checks
    import day177_exercise as d177                      # Day 177: wait_healthy (and through it Day 176)
d176 = d177.d176                                        # Day 176: Model, validate, make_handler, call, FIELDS
d161 = d176.d161                                        # Day 161: NUM, CAT
BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")  # Day 175's bundle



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


ROW = {"age": 39, "education-num": 13, "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,   # adult.data's first row
       "workclass": "State-gov", "marital-status": "Never-married", "occupation": "Adm-clerical",
       "relationship": "Not-in-family", "race": "White", "sex": "Male", "native-country": "United-States"}


def hand_check():                                       # the three checks
    model = d176.Model(BUNDLE); tmp = tempfile.mkdtemp()                              # the model; a folder
    rows = [ROW, dict(ROW, age=52), dict(ROW, age=25, sex="Female")]                  # three rows
    with open(os.path.join(tmp, "in.csv"), "w", newline="", encoding="utf-8") as f:   # the input file
        w = csv.writer(f); w.writerow(d176.FIELDS); [w.writerow([r[c] for c in d176.FIELDS]) for r in rows]  # header, rows
    res = score_file(model, os.path.join(tmp, "in.csv"), os.path.join(tmp, "out.csv"), chunk=2)  # chunks of 2 and 1
    got = [float(r[1]) for r in list(csv.reader(open(os.path.join(tmp, "out.csv"))))[1:]]  # the job's answers
    two = model.predict(d176.validate({"rows": rows[:2]}, model.state)[0]).tolist()   # rows 0 and 1 together
    one = model.predict(d176.validate({"rows": rows[2:]}, model.state)[0]).tolist()   # row 2 alone
    print(f"batch job: {res['rows']} rows; identical to the model on the same chunks: {got == two + one} (by hand 3, True)")
    mb = MicroBatcher(model, max_batch=64, wait_ms=200); out = [None, None]           # a batcher that waits 200 ms
    def ask(k):                                         # one request from its own thread
        out[k] = mb.predict(d176.validate({"rows": [rows[k]]}, model.state)[0])[0]    # one row
    th = [threading.Thread(target=ask, args=(k,)) for k in (0, 1)]; [t.start() for t in th]; [t.join() for t in th]  # together
    print(f"two requests at once: batches {dict(mb.sizes)} (by hand {{2: 1}}); answers {out[0]:.6f} and {out[1]:.6f}, "
          f"each its own row: {abs(out[0] - two[0]) < 1e-12 and abs(out[1] - two[1]) < 1e-12} (by hand True)")
    with socket.socket() as s:                                                        # a free port
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]                           # the system picks one
    p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--serve", "--port", str(port)],  # a plain server in its own process
                         stdout=subprocess.DEVNULL)                                   # a plain server in its own process
    try:                                                                              # always stop it
        d177.wait_healthy(f"http://127.0.0.1:{port}")                                 # until it answers
        out, done = load_test(port, [{"rows": [ROW]}], rate=50, seconds=1.0)          # about 50 requests in one second
        print(f"light load: {len(out)} requests, {sum(o[2] == 200 for o in out)} answered with 200 (by hand all)")
    finally:                                                                          # stop and tidy up
        p.terminate(); p.wait(); [os.remove(os.path.join(tmp, f)) for f in os.listdir(tmp)]; os.rmdir(tmp)  # done


if __name__ == "__main__":  # with --serve, a server; with no arguments, the hand checks
    ap = argparse.ArgumentParser(description="Day 178: batch and real-time serving")  # the options
    ap.add_argument("--serve", action="store_true"); ap.add_argument("--port", type=int, default=8000)  # a server, where
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--max-batch", type=int, default=1)  # 1: plain
    ap.add_argument("--wait-ms", type=float, default=2.0); ap.add_argument("--stats")  # batching settings
    ap.add_argument("--backlog", type=int, default=128)                               # connections that may wait to be accepted
    a = ap.parse_args()                                                               # read them
    if a.serve:                                                                       # a server process
        serve(BUNDLE, a.host, a.port, a.max_batch, a.wait_ms, a.stats, a.backlog)     # until SIGTERM
    else:                                                                             # by hand
        hand_check()                                                                  # the checks
