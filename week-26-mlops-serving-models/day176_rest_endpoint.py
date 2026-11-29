"""
Day 176: A REST Endpoint from Python's Standard Library

Day 175 saved Day 174's network as adult_model_v1.safetensors. Today serves it:
a small web server, built only from http.server and json, loads the file once
and answers prediction requests sent as JSON over HTTP.

  the endpoint  GET /health, GET /metadata, POST /predict with
                {"rows": [{"age": 39, "workclass": "Private", ...}, ...]};
                replies are JSON: probabilities, labels, warnings, the model
                version (the bundle's checksum) and the time spent in the model

  1. one exchange, byte by byte: what HTTP actually sends and receives
  2. the same answers: the whole test file over HTTP against the model in
     this process, and one row per request against whole batches
  3. bad requests: a naive endpoint against a validating one, on the same
     fourteen kinds of broken or unusual input
  4. latency: a new connection per request, a kept-alive connection, and
     the same with Nagle's algorithm left on
  5. one slow client: a single-threaded server against a threaded one

The server runs in a background thread of this process on a free port on
127.0.0.1, so nothing is exposed to the network. Every line of code below
carries its own comment, continuing Day 52's convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 and 175 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import http.client                                     # http.client: the client side of HTTP
import http.server                                     # http.server: the server side
import io                                              # io: StringIO, where imported output goes
import json                                            # json: request and response bodies
import math                                            # math: isfinite, isnan
import socket                                          # socket: a raw connection, to see the bytes
import subprocess                                      # subprocess: a check in a new process with one BLAS thread
import sys                                             # sys: the import path
import threading                                       # threading: the server and slow clients run beside the main code
import time                                            # time: latency

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # the folder this script lives in
ROOT = os.path.dirname(HERE)                            # the repository
for w in (HERE, os.path.join(ROOT, "week-19-unsupervised-learning-ii")):              # Day 175 and Day 126
    sys.path.insert(0, w)                                                             # on the import path
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercises print their checks
    import day175_exercise as d175                      # Day 175: load_bundle, net_from, apply_preproc
    import day126_exercise as d126                      # Day 126: forward, sigmoid
d161 = d175.d161                                        # Day 161: NUM, CAT, load_adult

BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")   # Day 175's bundle
FIELDS = d161.NUM + d161.CAT                            # the 12 inputs the model needs
MAX_ROWS = 10000                                        # rows per request, at most
MAX_BODY = 4_000_000                                    # bytes per request body, at most
MAX_NUMBER = 1e6                                        # numbers above this are refused (float32 overflows near 3.4e38; see section 3)
REQUESTS = 300                                          # single-row requests per latency setting
PER_KIND = 40                                           # requests per kind of bad input


# =============================================================================
# THE PARTS (copied unchanged into day176_exercise.py)
# =============================================================================
class BadRequest(Exception):                            # a request the server refuses, with the HTTP status to send
    def __init__(self, message, status=400):            # 400 Bad Request unless told otherwise
        super().__init__(message); self.status = status                               # the message and the status


def reject_constant(name):                              # json.loads calls this for NaN, Infinity and -Infinity
    raise BadRequest(f"{name} is not valid JSON")                                     # Python accepts them; the JSON standard does not


def validate(obj, state):                               # a parsed body -> (columns, warnings), or BadRequest
    if not isinstance(obj, dict) or not isinstance(obj.get("rows"), list) or not obj["rows"]:  # the envelope
        raise BadRequest('the body must be a JSON object with a non-empty list "rows"')  # refused
    rows = obj["rows"]                                                                # the rows
    if len(rows) > MAX_ROWS:                                                          # too many
        raise BadRequest(f"at most {MAX_ROWS} rows per request, got {len(rows)}", 413)  # 413 Payload Too Large
    cols = {c: [] for c in FIELDS}; unseen, extra = {}, set()                         # values per column; what to warn about
    for i, r in enumerate(rows):                                                      # every row
        if not isinstance(r, dict):                                                   # a row must be an object
            raise BadRequest(f"row {i} is not a JSON object")                         # refused
        missing = [c for c in FIELDS if c not in r]                                   # absent fields
        if missing:                                                                   # any
            raise BadRequest(f"row {i} is missing {', '.join(missing)}")              # named
        for c in d161.NUM:                                                            # number fields
            v = r[c]                                                                  # the value
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= MAX_NUMBER:  # true is an int in Python
                raise BadRequest(f"row {i}: {c} must be a number from 0 to {MAX_NUMBER:g}, got {json.dumps(v)}")  # refused
            cols[c].append(float(v))                                                  # kept as a float
        for c in d161.CAT:                                                            # category fields
            v = r[c]                                                                  # the value
            if not isinstance(v, str):                                                # must be text
                raise BadRequest(f"row {i}: {c} must be text, got {json.dumps(v)}")   # refused
            if v not in state["cat"][c]:                                              # never seen in training
                unseen[(c, v)] = unseen.get((c, v), 0) + 1                            # counted, not refused
            cols[c].append(v)                                                         # kept
        extra |= set(r) - set(FIELDS)                                                 # fields the model does not use
    warnings = [f"{c} {v!r} in {n} row(s) was not seen in training: no category column is set" for (c, v), n in unseen.items()]  # one line per unseen value
    warnings += [f"ignored field(s): {', '.join(sorted(extra))}"] if extra else []    # one line for all extras
    return {c: np.array(v) for c, v in cols.items()}, warnings                       # columns as arrays, as Day 161 codes them


class Model:                                            # the bundle, loaded once when the server starts
    def __init__(self, path):                           # read, check, unpack
        t0 = time.perf_counter()                                                      # the clock
        arrays, self.meta = d175.load_bundle(path)                                    # refuses a damaged file
        self.state = json.loads(self.meta["preproc"])                                 # the saved preprocessing
        self.net, self.acts = d175.net_from(arrays), self.meta["net_acts"].split(",")  # the network
        self.version = self.meta["checksum"]                                          # the bundle's checksum names this version
        self.load_ms = (time.perf_counter() - t0) * 1000                              # how long loading took

    def predict(self, cols):                            # columns -> probability of income above $50K
        X = d175.apply_preproc(self.state, cols)                                      # Day 161's coding, from saved numbers
        return d126.sigmoid(d126.forward(self.net, X, self.acts)[-1][:, 0].astype(float))  # as Day 175 computed it


def make_handler(model, nodelay=True, timeout=10):      # a request handler class bound to one model
    class Handler(http.server.BaseHTTPRequestHandler):  # one instance per connection
        protocol_version = "HTTP/1.1"                   # connections stay open between requests
        disable_nagle_algorithm = nodelay               # send small replies at once (section 4)
        crashes = []                                    # unexpected errors, for the experiments to count

        def setup(self):                                # called when a connection opens
            self.timeout = timeout; super().setup()                                   # an idle connection is closed after this many seconds

        def log_message(self, *args):                   # http.server prints a line per request by default
            pass                                                                      # quiet

        def reply(self, status, obj):                   # one JSON response with its length
            body = json.dumps(obj, allow_nan=False).encode()                          # strict JSON: no NaN can leave the server
            self.send_response(status)                                                # the status line
            self.send_header("Content-Type", "application/json")                      # what the body is
            self.send_header("Content-Length", str(len(body)))                        # where it ends, so the connection can be reused
            self.end_headers(); self.wfile.write(body)                                # headers, then the body

        def do_GET(self):                               # GET /health and GET /metadata
            if self.path == "/health":                                                # is the server up, and with which model?
                self.reply(200, dict(status="ok", version=model.version))             # small and fast
            elif self.path == "/metadata":                                            # what the model expects, and where it came from
                self.reply(200, dict(version=model.version, numbers=d161.NUM, categories=model.state["cat"],  # the metadata reply
                                     trained_by=model.meta["trained_by"], weights=model.meta["weights"],  # provenance
                                     data=model.meta["data"], run_id=model.meta["run_id"]))  # read from the bundle's metadata
            else:                                                                     # anything else
                self.reply(404, dict(error=f"no such path: {self.path}"))             # 404 Not Found

        def do_POST(self):                              # POST /predict
            try:                                                                      # every failure becomes a JSON reply
                if self.path != "/predict":                                           # the only POST path
                    raise BadRequest(f"no such path: {self.path}", 404)               # 404
                n = int(self.headers.get("Content-Length", -1))                       # the body's length
                if n < 0 or n > MAX_BODY:                                             # absent, or too large to read
                    self.close_connection = True                                      # the unread body would corrupt the next request
                    raise BadRequest(f"a Content-Length up to {MAX_BODY} is required", 411 if n < 0 else 413)  # refused
                try:                                                                  # parsing
                    obj = json.loads(self.rfile.read(n), parse_constant=reject_constant)  # NaN and Infinity refused
                except (ValueError, UnicodeDecodeError) as e:                         # broken JSON (JSONDecodeError is a ValueError)
                    raise BadRequest(f"the body is not valid JSON: {e}")              # refused
                cols, warnings = validate(obj, model.state)                           # checked fields
                t0 = time.perf_counter(); p = model.predict(cols)                     # the model, timed
                ms = (time.perf_counter() - t0) * 1000                                # milliseconds in the model
                self.reply(200, dict(version=model.version, probabilities=p.tolist(),  # the answer:
                                     labels=[">50K" if x > 0.5 else "<=50K" for x in p.tolist()],  # a label per row
                                     warnings=warnings, model_ms=round(ms, 3)))       # the answer
            except BadRequest as e:                                                   # the client's mistake
                self.reply(e.status, dict(error=str(e)))                              # 4xx with the reason
            except Exception as e:                                                    # the server's mistake
                Handler.crashes.append(repr(e))                                       # recorded for the experiments
                self.reply(500, dict(error="internal error"))                         # nothing internal leaks to the client

        def do_PUT(self):                               # methods the API does not have
            self.reply(405, dict(error="use GET /health, GET /metadata or POST /predict"))  # 405 Method Not Allowed
        do_DELETE = do_PATCH = do_PUT                   # the same answer
    return Handler                                                                    # the class, not an instance


def serve(handler, threaded=True, port=0):              # start a server in a background thread; port 0 picks a free one
    cls = http.server.ThreadingHTTPServer if threaded else http.server.HTTPServer    # a thread per connection, or one at a time
    srv = cls(("127.0.0.1", port), handler)                                           # this machine only
    threading.Thread(target=srv.serve_forever, daemon=True).start()                   # serve until shutdown
    return srv                                                                        # srv.server_address[1] is the port


def call(conn, method, path, body=None):                # one request on an open connection -> (status, parsed reply, seconds)
    raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()  # objects become JSON; bytes are sent as they are
    t0 = time.perf_counter()                                                          # the clock
    conn.request(method, path, raw, {"Content-Type": "application/json"} if raw is not None else {})  # send
    r = conn.getresponse(); data = r.read()                                           # the whole reply
    return r.status, json.loads(data), time.perf_counter() - t0                       # json.loads accepts NaN, so a naive server's NaN shows


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def rows_of(te, idx):                                   # test-file rows as the JSON a client would send
    return [{c: (int(te[c][i]) if c in d161.NUM else str(te[c][i])) for c in FIELDS} for i in idx]  # numbers as numbers, text as text


def raw_exchange(port, request):                        # send bytes on a raw socket; return everything the server sends back
    with socket.create_connection(("127.0.0.1", port)) as s:                          # a TCP connection
        s.sendall(request); s.settimeout(2); out = b""                                # the request; wait at most 2 s for silence
        while b"\r\n\r\n" not in out or len(out) < out.index(b"\r\n\r\n") + 4 + int(out.split(b"Content-Length: ")[1].split(b"\r\n")[0]):  # until headers and the whole body are in
            out += s.recv(65536)                                                      # until the whole body has arrived
    return out.decode()                                                               # as text


def demo_exchange(model, srv, te):                      # section 1
    head("1. ONE EXCHANGE, BYTE BY BYTE")                                             # section 1
    port = srv.server_address[1]                                                      # where the server listens
    print(f"  model loaded once in {model.load_ms:.1f} ms: version {model.version}; serving on 127.0.0.1:{port}")
    out = raw_exchange(port, b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")       # the smallest request
    print("  request : GET /health HTTP/1.1 | Host: localhost")
    print("  response: " + " | ".join(x for x in out.split("\r\n") if x and not x.startswith("Date")))  # Date changes every run
    body = json.dumps(dict(rows=rows_of(te, [0]))).encode()                           # one test row
    req = (b"POST /predict HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "  # the request line and headers
           + str(len(body)).encode() + b"\r\n\r\n" + body)                            # headers, a blank line, the body
    out = raw_exchange(port, req)                                                     # sent
    print(f"  request : POST /predict, {len(req)} bytes, of which the body is {len(body)}:")
    print(f"            {body.decode()[:96]}")
    print(f"            {body.decode()[96:]}")
    reply = json.loads(out.split("\r\n\r\n", 1)[1])                                   # the reply's body
    print(f"  response: {out.split(chr(13))[0]}, {len(out)} bytes; probability {reply['probabilities'][0]!r}, label "
          f"{reply['labels'][0]}, warnings {reply['warnings']}")
    c = http.client.HTTPConnection("127.0.0.1", port); s, meta, _ = call(c, "GET", "/metadata"); c.close()  # the metadata
    print(f"  GET /metadata: {s}; {len(meta['numbers'])} numbers and {len(meta['categories'])} category fields "
          f"({sum(len(v) for v in meta['categories'].values())} categories); weights {meta['weights']}, run {meta['run_id']}")
    print("Actual output from this lesson's run.")


def by_rows(model, cols, size):                         # in-process predictions, size rows per call
    n = len(cols["age"])                                                              # rows
    return np.concatenate([model.predict({c: v[i:i + size] for c, v in cols.items()}) for i in range(0, n, size)])  # in pieces


def demo_same(model, srv, te):                          # section 2
    head("2. THE SAME ANSWERS: OVER HTTP AGAINST THE MODEL IN THIS PROCESS")             # section 2
    cols = {c: te[c] for c in FIELDS}; n = len(te["y"])                               # the raw test file
    ref = model.predict(cols)                                                         # the in-process answer, all rows in one call
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])                # one kept-alive connection
    got, t0, sent = [], time.perf_counter(), 0                                        # answers; clock; bytes sent
    for i in range(0, n, 1000):                                                       # 1,000 rows per request
        body = json.dumps(dict(rows=rows_of(te, range(i, min(n, i + 1000))))).encode(); sent += len(body)  # the request
        s, r, _ = call(c, "POST", "/predict", body); got += r["probabilities"]        # the answers
    secs = time.perf_counter() - t0; got = np.array(got)                              # total time; as an array
    same = by_rows(model, cols, 1000)                                                 # in this process, the same 1,000-row pieces
    print(f"  whole test file in {-(-n // 1000)} requests of up to 1000 rows: {n} probabilities, {sent / n:.0f} bytes sent per row, "
          f"{n / secs:,.0f} rows per second")
    print(f"  identical to the bit: to this process in the same 1000-row pieces {int((got == same).sum())} of {n}; "
          f"to this process in one piece {int((got == ref).sum())} of {n}")
    one = []                                                                          # single-row answers
    for i in range(REQUESTS):                                                         # the first rows, one per request
        s, r, _ = call(c, "POST", "/predict", dict(rows=rows_of(te, [i]))); one.append(r["probabilities"][0])  # answered alone
    c.close(); one = np.array(one); d = np.abs(one - ref[:REQUESTS])                  # against the one-piece answers
    alone = by_rows(model, {k: v[:REQUESTS] for k, v in cols.items()}, 1)             # in this process, one row per call
    print(f"  the first {REQUESTS} rows one per request: identical to this process one row per call {int((one == alone).sum())} "
          f"of {REQUESTS}; to the one-piece answer {int((d == 0).sum())} of {REQUESTS}, largest difference {d.max():.2e}")
    X = d175.apply_preproc(model.state, cols); W = model.net[0][0]                    # the coded test file; the first layer's weights
    scan = {k: np.array_equal((X[:k] @ W)[:1], (X @ W)[:1]) for k in (1, 2, 4, 8, 15, 16, 64, 1000)}  # row 0's first layer, k rows at a time
    print("  row 0's first layer computed k rows at a time, identical to all rows at once: "
          + ", ".join(f"k={k} {v}" for k, v in scan.items()))
    p = subprocess.run([sys.executable, __file__, "--rows-check"], capture_output=True, text=True,  # a child process
                       env=dict(os.environ, OPENBLAS_NUM_THREADS="1"))                # the same comparison with one BLAS thread
    print(f"  with one BLAS thread (a new process): one row per call identical to one piece {p.stdout.strip()} of {REQUESTS}")
    print(f"  labels changed by any of this: {int(((got > 0.5) != (ref > 0.5)).sum())} of {n}; the closest probability to 0.5 "
          f"is {np.abs(ref - 0.5).min():.1e} away")
    print("Actual output from this lesson's run.")
    return ref, d                                                                     # for the figure


def rows_check():                                       # child: one row per call against one piece, printed as a count
    m = Model(BUNDLE); _, te = d161.load_adult(); cols = {c: te[c] for c in FIELDS}   # the model and the test file
    print(int((by_rows(m, {k: v[:REQUESTS] for k, v in cols.items()}, 1) == m.predict(cols)[:REQUESTS]).sum()))  # the count


def make_naive_handler(model):                          # what a first endpoint often looks like: parse, predict, reply
    class Naive(http.server.BaseHTTPRequestHandler):    # no validation
        protocol_version = "HTTP/1.1"                   # the same connection handling as the real one
        disable_nagle_algorithm = True                  # the same speed

        def log_message(self, *args):                   # quiet
            pass                                                                      # nothing

        def do_POST(self):                              # read, predict, reply; any exception becomes a 500
            try:                                                                      # the usual catch-all
                obj = json.loads(self.rfile.read(int(self.headers["Content-Length"])))  # Python's defaults
                cols = {c: np.array([r[c] for r in obj["rows"]]) for c in FIELDS}     # whatever arrived
                with np.errstate(all="ignore"):                 # numpy's overflow warnings silenced to keep the output readable
                    p = model.predict(cols)                                           # the NaN, if any, still reaches the client
                body = json.dumps(dict(probabilities=p.tolist())).encode(); status = 200  # Python writes NaN if there is one
            except Exception as e:                                                    # anything
                body = json.dumps(dict(error=repr(e))).encode(); status = 500         # reported as a server error
            self.send_response(status); self.send_header("Content-Length", str(len(body))); self.end_headers()  # headers
            self.wfile.write(body)                                                    # body
    return Naive                                                                      # the class


BAD = [                                                  # (kind, should be accepted?, change to a list of 5 rows, or bytes to send)
    ("unchanged rows (control)", True, lambda R, g: R),  # nothing changed
    ("a field missing", False, lambda R, g: (lambda f: [{k: v for k, v in R[0].items() if k != f}] + R[1:])(FIELDS[g.randint(12)])),  # one random field removed
    ("age as text \"39\"", False, lambda R, g: [dict(R[0], age=str(R[0]["age"]))] + R[1:]),  # a number sent as text
    ("age null", False, lambda R, g: [dict(R[0], age=None)] + R[1:]),  # JSON null
    ("age true", False, lambda R, g: [dict(R[0], age=True)] + R[1:]),  # a boolean
    ("age negative", False, lambda R, g: [dict(R[0], age=-R[0]["age"])] + R[1:]),  # below zero
    ("age NaN", False, lambda R, g: [dict(R[0], age=float("nan"))] + R[1:]),  # json.dumps writes NaN
    ("age 1e308", False, lambda R, g: [dict(R[0], age=1e308)] + R[1:]),  # finite, but too large for float32
    ("sex as a number", False, lambda R, g: [dict(R[0], sex=1)] + R[1:]),  # a category as a number
    ("unseen category", True, lambda R, g: [dict(R[0], workclass="Astronaut")] + R[1:]),  # allowed, with a warning
    ("an extra field", True, lambda R, g: [dict(R[0], fnlwgt=226802)] + R[1:]),  # allowed, with a warning
    ("rows not a list", False, lambda R, g: R[0]),  # one object instead of a list
    ("rows empty", False, lambda R, g: []),  # nothing to predict
    ("cut-off JSON", False, lambda R, g: json.dumps(dict(rows=R)).encode()[:-7]),  # the last 7 bytes missing
]


def outcome(status, reply):                             # one reply as one of five outcomes
    if status == 500:                                                                 # the server failed
        return "500 server error"                                                     # a bug
    if status >= 400:                                                                 # refused
        return "4xx refused"                                                          # with a reason
    p = reply.get("probabilities", [])                                                # the answers
    if any(isinstance(x, float) and math.isnan(x) for x in p):                        # NaN is not JSON and not a probability
        return "200 with NaN"                                                         # silently broken
    return "200 answered"                                                             # an answer


def demo_bad(model, srv, te):                           # section 3
    head("3. BAD REQUESTS: A NAIVE ENDPOINT AGAINST A VALIDATING ONE")                  # section 3
    naive = serve(make_naive_handler(model))                                          # a second server
    g = np.random.RandomState(0); res = {}                                            # fixed random choices
    conns = {"naive": http.client.HTTPConnection("127.0.0.1", naive.server_address[1]),  # the naive server's connection
             "validating": http.client.HTTPConnection("127.0.0.1", srv.server_address[1])}  # one connection each
    for kind, ok, change in BAD:                                                      # each kind of input
        for _ in range(PER_KIND):                                                     # several random requests
            R = rows_of(te, g.choice(len(te["y"]), 5, replace=False)); x = change(R, g)  # five random test rows, changed
            body = x if isinstance(x, bytes) else json.dumps(dict(rows=x)).encode()   # what is sent
            for name, c in conns.items():                                             # both servers
                try:                                                                  # a refused connection is an outcome too
                    s, r, _ = call(c, "POST", "/predict", body); o = outcome(s, r)    # sent
                except (http.client.HTTPException, ConnectionError):                  # the server hung up
                    o = "no reply"; c.close()                                         # the connection is reopened on next use
                res.setdefault((kind, name), {}); res[(kind, name)][o] = res[(kind, name)].get(o, 0) + 1  # tallied
    print(f"  {'kind of input':26s} {'should be':9s} {'naive endpoint':28s} validating endpoint")
    for kind, ok, _ in BAD:                                                           # one line per kind
        f = lambda name: ", ".join(f"{k} {v}" for k, v in sorted(res[(kind, name)].items()))  # its tallies
        print(f"  {kind:26s} {'answered' if ok else 'refused':9s} {f('naive'):28s} {f('validating')}")
    print(f"  unexpected errors inside the validating server: {len(make_handler.last.crashes)} {make_handler.last.crashes[:2]}")
    c = conns["validating"]                                                           # examples of its messages
    for kind, x in (("a field missing", [{k: v for k, v in rows_of(te, [0])[0].items() if k != "age"}]),  # a row without age
                    ("age true", [dict(rows_of(te, [0])[0], age=True)])):              # two reasons, shown in full
        print(f"  {kind}: {call(c, 'POST', '/predict', dict(rows=x))[1]}")
    print(f"  unseen category: {call(c, 'POST', '/predict', dict(rows=[dict(rows_of(te, [0])[0], workclass='Astronaut')]))[1]['warnings']}")
    for m, p in (("GET", "/nothing"), ("PUT", "/predict")):                           # wrong paths and methods
        s, r, _ = call(c, m, p, b"" if m == "PUT" else None); print(f"  {m} {p}: {s} {r}")  # sent and shown
    for c in conns.values():                                                          # tidy up
        c.close()                                                                     # both connections
    naive.shutdown(); naive.server_close()                                            # the naive server
    print("Actual output from this lesson's run.")
    return res                                                                        # for the figure


def demo_latency(model, te):                            # section 4
    head("4. LATENCY: NEW CONNECTIONS, KEPT-ALIVE CONNECTIONS, AND NAGLE'S ALGORITHM")   # section 4
    sets = (("kept alive, Nagle off", True, False), ("new connection each time", True, True),  # the three settings
            ("kept alive, Nagle on", False, False))                                   # (name, nodelay, new connection per request)
    srvs = [serve(make_handler(model, nodelay=nd)) for _, nd, _ in sets]              # one server per setting, all running at once
    conns = [http.client.HTTPConnection("127.0.0.1", s.server_address[1]) for s in srvs]  # one client connection each
    for c in conns:                                                                   # a warm-up request on each
        call(c, "GET", "/health")                                                     # not timed
    t = np.zeros((len(sets), REQUESTS)); m = np.zeros_like(t)                         # round trips; model times
    for i in range(REQUESTS):                                                         # request i goes to every setting, in turn
        for j in np.random.RandomState(i).permutation(len(sets)):                     # in a shuffled order, so none is always first
            if sets[j][2]:                                                            # a new connection for this one
                conns[j].close(); conns[j] = http.client.HTTPConnection("127.0.0.1", srvs[j].server_address[1])  # closed and reopened
            s, r, sec = call(conns[j], "POST", "/predict", dict(rows=rows_of(te, [i])))  # one row
            t[j, i], m[j, i] = sec, r["model_ms"] / 1000                              # recorded
    for c, s in zip(conns, srvs):                                                     # tidy up
        c.close(); s.shutdown(); s.server_close()                                     # connections and servers
    for j, (name, _, _) in enumerate(sets):                                           # one line per setting
        q = np.percentile(t[j] * 1000, [50, 95, 99])                                  # milliseconds
        print(f"  {name:26s} median {q[0]:6.3f} ms   95% {q[1]:6.3f} ms   99% {q[2]:6.3f} ms   in the model {np.median(m[j]) * 1000:.3f} ms "
              f"({100 * np.median(m[j]) / np.median(t[j]):.0f}% of the median)")
    dn = t[2] - t[0]                                                                  # Nagle on minus off, request by request
    print(f"  Nagle on minus off, same request: median {np.median(dn) * 1000:+.3f} ms; on was slower in {int((dn > 0).sum())} of {REQUESTS}")
    print("Actual output from this lesson's run.")
    return {name: t[j] for j, (name, _, _) in enumerate(sets)}                        # for the figure


def demo_slow(model, te):                               # section 5
    head("5. ONE SLOW CLIENT: A SINGLE-THREADED SERVER AGAINST A THREADED ONE")         # section 5
    out = {}                                                                          # for the figure
    for name, threaded in (("single-threaded", False), ("threaded", True)):           # the two kinds of server
        srv = serve(make_handler(model), threaded=threaded); port = srv.server_address[1]  # started
        idle = http.client.HTTPConnection("127.0.0.1", port); call(idle, "GET", "/health")  # a client that sends one request ...
        threading.Timer(1.0, idle.close).start()                                      # ... then keeps the connection open for 1 s
        c = http.client.HTTPConnection("127.0.0.1", port); t = []                     # another client
        for i in range(20):                                                           # twenty requests
            t.append(call(c, "POST", "/predict", dict(rows=rows_of(te, [i])))[2])     # timed
        c.close(); time.sleep(0.1); srv.shutdown(); srv.server_close(); out[name] = np.array(t)  # stopped
        print(f"  {name:16s} the other client's first request waited {t[0] * 1000:7.1f} ms; its other 19: median "
              f"{np.median(t[1:]) * 1000:.2f} ms")
    print("Actual output from this lesson's run.")
    return out                                                                        # for the figure


# =============================================================================
# FIGURES
# =============================================================================
def plot_results(d, res, lat, slow):                    # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(14, 10)); ax = ax.ravel()                   # two rows of two
    ax[0].hist(d[d > 0], bins=30, color="tab:blue") if (d > 0).any() else ax[0].text(0.5, 0.5, "all identical", ha="center")  # the nonzero differences
    ax[0].set_xlabel("|one row per request - same row in a batch|"); ax[0].set_ylabel("rows")  # labels
    ax[0].set_title(f"{int((d == 0).sum())} of {len(d)} single-row answers identical to the batch's")  # title
    kinds = [k for k, _, _ in BAD]; cols = {"200 answered": "tab:green", "4xx refused": "tab:blue",  # kinds; a colour per outcome
                                            "200 with NaN": "tab:orange", "500 server error": "tab:red", "no reply": "black"}
    for j, name in enumerate(("naive", "validating")):                                # two bars per kind
        left = np.zeros(len(kinds))                                                   # stacked bars
        for o, col in cols.items():                                                   # each outcome
            v = np.array([res[(k, name)].get(o, 0) for k in kinds])                   # its counts
            ax[1].barh(np.arange(len(kinds)) + (0.2 if j else -0.2), v, 0.38, left=left, color=col,  # one segment of a bar
                       label=o if j == 0 else None, alpha=1 if j else 0.55)          # naive faded, validating solid
            left += v                                                                 # stacked
    ax[1].set_yticks(np.arange(len(kinds))); ax[1].set_yticklabels(kinds, fontsize=8); ax[1].invert_yaxis()  # kinds top to bottom
    ax[1].set_xlabel(f"requests (faded: naive, solid: validating; {PER_KIND} each)"); ax[1].set_xlim(0, PER_KIND * 1.5); ax[1].legend(fontsize=8, loc="center right")  # labels; the legend in the empty space
    ax[1].set_title("fourteen kinds of input, two endpoints")                         # title
    for name, t in lat.items():                                                       # each latency setting
        ax[2].plot(np.sort(t * 1000), np.arange(1, len(t) + 1) / len(t), label=name)  # cumulative distribution
    ax[2].set_xscale("log"); ax[2].set_xlabel("round trip, ms (log scale)"); ax[2].set_ylabel("share of requests")  # labels
    ax[2].legend(fontsize=8); ax[2].set_title(f"{REQUESTS} single-row requests per setting")  # legend and title
    for name, t in slow.items():                                                      # the two servers
        ax[3].plot(np.arange(1, 21), t * 1000, "o-", label=name)                      # each request's time
    ax[3].set_yscale("log"); ax[3].set_xlabel("request number of the second client"); ax[3].set_ylabel("ms (log scale)")  # axes
    ax[3].legend(); ax[3].set_title("while another client holds a connection open for 1 s")  # legend and title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "rest_endpoint_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved rest_endpoint_results.png")


def draw_diagram():                                     # the request path
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.2); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, x1, y):                               # a left-to-right arrow
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.3))   # drawn between boxes
    box(0.2, 2.6, 2.0, 1.5, "client\nPOST /predict\n{\"rows\": [...]}", "#f2f2f2")    # the client
    box(2.8, 2.6, 2.2, 1.5, "HTTP/1.1\nstatus line, headers,\nContent-Length, body", "#dbe9f6")  # the protocol
    box(5.6, 2.6, 2.2, 1.5, "validate\ntypes, ranges, fields\n4xx with the reason", "#fde9d9")  # validation
    box(8.4, 2.6, 2.4, 1.5, "Model (loaded once)\nsaved preprocessing\nnetwork, checksum", "#e2f0d9")  # the model
    box(11.4, 2.6, 2.4, 1.5, "JSON reply\nprobabilities, labels,\nwarnings, version", "#fff2cc")  # the reply
    for a, b in ((2.2, 2.8), (5.0, 5.6), (7.8, 8.4), (10.8, 11.4)):                   # arrows between them
        arrow(a, b, 3.35)                                                             # drawn
    box(2.8, 0.4, 5.0, 1.4, "http.server: ThreadingHTTPServer runs each connection\nin its own thread; "  # the server box
        "HTTPServer one at a time (section 5)", "#ede7f6")                           # the server below
    box(8.4, 0.4, 5.4, 1.4, "GET /health: up, and which version\nGET /metadata: fields, categories, provenance",  # the other paths
        "#ede7f6")                                                                    # the other paths
    ax.set_title("Day 176: one request through the endpoint", fontsize=12)            # title
    fig.savefig(os.path.join(HERE, "rest_endpoint_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved rest_endpoint_diagram.png")


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    model = Model(BUNDLE)                                                             # loaded once
    _, te = d161.load_adult()                                                         # the raw test file: requests are made from it
    make_handler.last = make_handler(model); srv = serve(make_handler.last)           # the validating server, kept for sections 1 to 3
    demo_exchange(model, srv, te)                                                     # 1
    ref, d = demo_same(model, srv, te)                                                # 2
    res = demo_bad(model, srv, te)                                                    # 3
    srv.shutdown(); srv.server_close()                                                # stopped
    lat = demo_latency(model, te)                                                     # 4
    slow = demo_slow(model, te)                                                       # 5
    plot_results(d, res, lat, slow); draw_diagram()                                   # figures
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                           # the preview
    print("Day 177: a container. A Dockerfile that packs this server and its model into an image,")
    print("built, run and called by GitHub Actions on every push.")


if __name__ == "__main__":                              # run directly, not imported
    rows_check() if sys.argv[1:] == ["--rows-check"] else main()                      # the child's check, or everything
