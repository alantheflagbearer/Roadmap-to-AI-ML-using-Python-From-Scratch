"""
Day 176 Exercise -- A REST Endpoint

The second of Week 26's parts for Day 181's served model.

    BadRequest(message, status)      a refused request and the HTTP status to send
    reject_constant(name)            makes json.loads refuse NaN and Infinity
    validate(obj, state)             a parsed body -> (columns, warnings), or BadRequest
    Model(path)                      Day 175's bundle, loaded once; .predict(columns)
    make_handler(model, ...)         GET /health, GET /metadata, POST /predict, JSON errors
    serve(handler, threaded, port)   a server in a background thread on 127.0.0.1
    call(conn, method, path, body)   one request -> (status, parsed reply, seconds)

Checked by hand on adult_model_v1.safetensors: the version is the bundle's
checksum; validate's answers for a good row, a boolean, too many rows, an
unseen category and an extra field; NaN refused while parsing; then a live
server answering /health, two rows identical to the model in this process,
and 404, 405, 411 and 413 for a wrong path, a wrong method, no length and a
body too large.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import http.client                                     # http.client: the client side of HTTP
import http.server                                     # http.server: the server side
import io                                              # io: StringIO, where imported output goes
import json                                            # json: request and response bodies
import math                                            # math: isfinite
import os                                              # os: paths
import sys                                             # sys: the import path
import threading                                       # threading: the server runs in a background thread
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # the folder this file lives in
for w in (HERE, os.path.join(os.path.dirname(HERE), "week-19-unsupervised-learning-ii")):  # Day 175 and Day 126
    sys.path.insert(0, w)                                                             # on the import path
with contextlib.redirect_stdout(io.StringIO()):         # their exercises print their checks when imported
    import day175_exercise as d175                      # Day 175: load_bundle, net_from, apply_preproc
    import day126_exercise as d126                      # Day 126: forward, sigmoid
d161 = d175.d161                                        # Day 161: NUM, CAT

FIELDS = d161.NUM + d161.CAT                            # the 12 inputs the model needs
MAX_ROWS = 10000                                        # rows per request, at most
MAX_BODY = 4_000_000                                    # bytes per request body, at most
MAX_NUMBER = 1e6                                        # numbers above this are refused (float32 overflows near 3.4e38; see section 3)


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


if __name__ == "__main__":  # the hand checks run only when this file is run directly
    model = Model(os.path.join(HERE, "adult_model_v1.safetensors"))                  # Day 175's bundle
    print(f"version {model.version} (by hand 9083714234a4a755, the checksum Day 175 printed)")
    row = {"age": 39, "education-num": 13, "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,  # five numbers
           "workclass": "State-gov", "marital-status": "Never-married", "occupation": "Adm-clerical",
           "relationship": "Not-in-family", "race": "White", "sex": "Male", "native-country": "United-States"}  # adult.data's first row
    cols, w = validate({"rows": [row]}, model.state)                                  # a good row
    print(f"a good row: {len(cols)} columns, age {cols['age'].tolist()}, warnings {w} (by hand 12, [39.0], [])")

    def refused(obj):                                   # the status and message validate gives, or None
        try:                                                                          # try it
            validate(obj, model.state); return None                                   # accepted
        except BadRequest as e:                                                       # refused
            return e.status, str(e)                                                   # why
    print(f"age true: {refused({'rows': [dict(row, age=True)]})} (by hand 400: true is an int in Python, refused anyway)")
    print(f"10001 rows: {refused({'rows': [row] * 10001})[0]} (by hand 413)")
    _, w = validate({"rows": [dict(row, workclass="Astronaut", fnlwgt=77516)] * 2}, model.state)  # two unusual rows
    print(f"unseen category and an extra field: {w} (by hand one warning naming 2 rows, one naming fnlwgt)")
    try:                                                                              # NaN while parsing
        json.loads('{"rows": [{"age": NaN}]}', parse_constant=reject_constant); print("NaN accepted")  # should not happen
    except BadRequest as e:                                                           # refused
        print(f"NaN while parsing: {e} (by hand refused)")
    srv = serve(make_handler(model)); port = srv.server_address[1]                    # a live server on a free port
    c = http.client.HTTPConnection("127.0.0.1", port)                                 # a client
    print(f"GET /health: {call(c, 'GET', '/health')[:2]} (by hand 200 and the version)")
    two = [row, dict(row, age=52, **{"marital-status": "Married-civ-spouse", "relationship": "Husband"})]  # two rows
    s, r, _ = call(c, "POST", "/predict", {"rows": two})                              # over HTTP
    here = model.predict(validate({"rows": two}, model.state)[0]).tolist()            # in this process, the same two rows together
    print(f"two rows: {s}, {r['probabilities']} {r['labels']}; identical in this process: {r['probabilities'] == here} "
          f"(by hand 200, True; each label is >50K exactly when its probability is above 0.5)")
    print(f"GET /nope: {call(c, 'GET', '/nope')[0]}, PUT /predict: {call(c, 'PUT', '/predict', b'')[0]} (by hand 404, 405)")
    c.putrequest("POST", "/predict"); c.endheaders(); r = c.getresponse()             # a POST with no Content-Length
    print(f"no Content-Length: {r.status} {json.loads(r.read())['error']!r} (by hand 411)"); c.close()
    c = http.client.HTTPConnection("127.0.0.1", port)                                 # a new connection: the last one was closed
    c.putrequest("POST", "/predict"); c.putheader("Content-Length", "5000000"); c.endheaders()  # claims 5 MB, sends nothing
    r = c.getresponse()                                                               # the reply
    print(f"a 5 MB body announced: {r.status} (by hand 413, and the server closes the connection)")
    c.close(); srv.shutdown(); srv.server_close()                                     # tidy up
