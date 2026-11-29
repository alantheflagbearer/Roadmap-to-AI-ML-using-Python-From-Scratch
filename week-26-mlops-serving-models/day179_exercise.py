"""
Day 179 Exercise -- Model Versioning

The fifth of Week 26's parts for Day 181's served model.

    file_version(path)                  a version's name: the hash of every byte of its bundle
    atomic_write(path, text)            a new file renamed over the old, so no reader sees half
    schema_of(state) / evaluate(...)    what clients may send; log loss and accuracy through the serving path
    Registry(root, val)                 bundles by version, index.json, events.jsonl:
                                        register, promote (with a gate), rollback, history
    Live(registry)                      every version's model and the aliases, reloaded and switched in one step
    make_versioned_handler(live)        Day 176's endpoint with "version" per request, /versions, /admin/reload
    serve_registry(root, host, port)    a server process for a registry

    python day179_exercise.py --serve --registry DIR [--port P --host H --backlog N]

Checked by hand in a temporary folder: the same bundle registered twice is
one version; a bundle made worse on purpose is refused by the gate, while a
copy that differs only in a note passes it and rolls back; and a server in
this process answers each request with the version asked for, production
when none is named, and 404 for a version it does not have.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 178 used
import argparse                                        # argparse: --serve and its options
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: a version is the hash of a file's bytes
import http.client                                     # http.client: the hand check's client
import http.server                                     # http.server: ThreadingHTTPServer, BaseHTTPRequestHandler
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the index, the event log, the requests
import shutil                                          # shutil: copying bundles, removing folders
import signal                                          # signal: SIGTERM
import sys                                             # sys: the import path
import tempfile                                        # tempfile: the hand check's folder
import threading                                       # threading: the shutdown thread
import time                                            # time: event times and reload times

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # needed when run with python -I
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercise prints its checks
    import day176_exercise as d176                      # Day 176: Model, validate, BadRequest, serve, call (and Day 175)
d175, d161 = d176.d175, d176.d161                       # Day 175: bundles; Day 161: NUM, CAT, load_adult
BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")  # Day 175's bundle

TOL = 0.002                                             # the gate: a new version may be at most this much worse in validation log loss


def file_version(path):                                 # a version's name: the hash of every byte of its bundle
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]                   # arrays, preprocessing and notes alike


def atomic_write(path, text):                           # write a whole new file, then rename it over the old one
    tmp = path + ".tmp"                                                               # beside it, on the same disk
    with open(tmp, "w", encoding="utf-8", newline="") as f:                           # the new content
        f.write(text); f.flush(); os.fsync(f.fileno())                                # on the disk before the rename
    os.replace(tmp, path)                                                             # a reader sees the old file or the new one, never half


def schema_of(state):                                   # what a client may send: the number fields and each category's values
    return dict(numbers=list(d161.NUM), categories={c: sorted(v) for c, v in state["cat"].items()})  # sorted: the order is internal


def evaluate(model, cols, y):                           # log loss and accuracy through the serving path: raw rows -> bundle -> answers
    p = np.clip(model.predict(cols), 1e-12, 1 - 1e-12)                                # probabilities, kept off 0 and 1
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))), float(np.mean((p > 0.5) == (y > 0.5)))  # both


class RegistryError(Exception):                         # a registry action that was refused, with the reason
    pass                                                                              # nothing more than its message


class Registry:                                         # one folder: bundles by version, index.json, events.jsonl
    def __init__(self, root, val=None):                 # the folder; the validation rows (columns, labels) each version is measured on
        self.root, self.val = root, val                                               # kept
        os.makedirs(os.path.join(root, "bundles"), exist_ok=True)                     # created if missing

    def index(self):                                    # every version's record and the aliases, as stored now
        try:                                                                          # the file may not exist yet
            return json.load(open(os.path.join(self.root, "index.json"), encoding="utf-8"))  # read whole
        except FileNotFoundError:                                                     # a new registry
            return dict(versions={}, aliases={})                                      # empty

    def events(self):                                   # every action ever taken, oldest first
        try:                                                                          # the file may not exist yet
            return [json.loads(x) for x in open(os.path.join(self.root, "events.jsonl"), encoding="utf-8")]  # one per line
        except FileNotFoundError:                                                     # nothing has happened
            return []                                                                 # empty

    def bundle(self, v):                                # where a version's bundle is stored
        return os.path.join(self.root, "bundles", v + ".safetensors")                 # named by its own hash

    def _save(self, I, **event):                        # store the index, then append the event that changed it
        atomic_write(os.path.join(self.root, "index.json"), json.dumps(I, indent=1, sort_keys=True))  # the new index
        with open(os.path.join(self.root, "events.jsonl"), "a", encoding="utf-8") as f:  # appended, never rewritten
            f.write(json.dumps(dict(event, time=round(time.time(), 3)), sort_keys=True) + "\n")  # one line per action

    def register(self, src, parent=None, note=""):      # store a bundle and record it; the same bytes twice -> the same version
        arrays, meta = d175.load_bundle(src)                                          # refuses a bundle whose arrays changed
        v = file_version(src); I = self.index()                                       # its name; the records
        if v in I["versions"]:                                                        # stored already
            return v, False                                                           # nothing new
        shutil.copyfile(src, self.bundle(v))                                          # a copy the registry owns
        if file_version(self.bundle(v)) != v:                                         # the copy must be byte for byte
            raise RegistryError(f"{v}: the stored copy differs from the source")      # refused
        m = d176.Model(self.bundle(v)); ll, acc = evaluate(m, *self.val)              # measured through the serving path
        I["versions"][v] = dict(parent=parent, note=note, weights=meta["weights"], data=meta["data"],  # where it came from
                                run_id=meta["run_id"], code=meta.get("code"), params=json.loads(meta.get("params", "null")),  # how to rebuild it
                                claimed_val_log_loss=float(meta["val_log_loss"]) if "val_log_loss" in meta else None,  # what training said
                                val_log_loss=ll, val_accuracy=acc, schema=schema_of(m.state))  # what the registry measured
        self._save(I, action="register", version=v, parent=parent)                    # stored and logged
        return v, True                                                                # a new version

    def history(self, alias="production"):              # the versions that held an alias, oldest first, from the event log alone
        stack = []                                                                    # a promotion pushes, a rollback pops
        for e in self.events():                                                       # in order
            if e.get("alias") == alias and e["action"] == "promote":                  # a new holder
                stack.append(e["version"])                                            # pushed
            elif e.get("alias") == alias and e["action"] == "rollback":               # back to the one before
                stack.pop()                                                           # popped
        return stack                                                                  # the last is the current holder

    def promote(self, v, alias="production", tol=TOL):  # point an alias at a version, if it passes the gate
        I = self.index(); e = I["versions"].get(v); cur = I["aliases"].get(alias)     # the records; the current holder
        if e is None:                                                                 # never registered
            raise RegistryError(f"unknown version {v}")                               # refused
        if file_version(self.bundle(v)) != v:                                         # the stored file changed since
            raise RegistryError(f"{v}: the stored bundle no longer matches its name")  # refused
        if cur == v:                                                                  # nothing to do
            raise RegistryError(f"{v} is already {alias}")                            # refused
        if cur is not None and e["schema"] != I["versions"][cur]["schema"]:           # clients would have to change
            raise RegistryError(f"{v} accepts different fields or categories from {cur}")  # refused
        if cur is not None and e["val_log_loss"] > I["versions"][cur]["val_log_loss"] + tol:  # worse than what is serving
            raise RegistryError(f"{v}: validation log loss {e['val_log_loss']:.4f} against {cur}'s "  # refused, with the numbers
                                f"{I['versions'][cur]['val_log_loss']:.4f}, more than {tol} worse")  # and the tolerance
        I["aliases"][alias] = v                                                       # the alias moves
        self._save(I, action="promote", alias=alias, version=v, previous=cur)         # stored and logged
        return cur                                                                    # the version it replaced

    def rollback(self, alias="production"):             # back to the version that held the alias before (no gate: it served already)
        h = self.history(alias)                                                       # who held it
        if len(h) < 2:                                                                # nothing before the current holder
            raise RegistryError(f"nothing to roll {alias} back to")                   # refused
        I = self.index(); I["aliases"][alias] = h[-2]                                 # the one before
        self._save(I, action="rollback", alias=alias, version=h[-2], previous=h[-1])  # stored and logged
        return h[-2]                                                                  # the version now serving


class Live:                                             # what a server holds: every version's model, and the aliases
    def __init__(self, reg):                            # a registry
        self.reg, self.snap = reg, ({}, {})                                           # (aliases, models), replaced whole
        self.reload()                                                                 # read it now

    def reload(self):                                   # load any new version first, then switch in one assignment
        I = self.reg.index(); models = dict(self.snap[1])                             # the records; the models held now
        for v in I["versions"]:                                                       # every registered version
            if v not in models:                                                       # not loaded yet
                models[v] = d176.Model(self.reg.bundle(v))                            # loaded while the old pair keeps serving
        self.snap = (dict(I["aliases"]), models)                                      # a request sees the old pair or the new, never half
        return self.snap[0]                                                           # the aliases now


def make_versioned_handler(live, timeout=10):           # Day 176's endpoint, with a version per request
    class Handler(http.server.BaseHTTPRequestHandler):  # one instance per connection
        protocol_version = "HTTP/1.1"                   # connections stay open between requests
        disable_nagle_algorithm = True                  # small replies go out at once (Day 176)

        def setup(self):                                # called when a connection opens
            self.timeout = timeout; super().setup()                                   # an idle connection is closed after this

        def log_message(self, *args):                   # no line per request
            pass                                                                      # quiet

        def reply(self, status, obj):                   # one JSON response with its length
            body = json.dumps(obj, allow_nan=False).encode()                          # strict JSON
            self.send_response(status); self.send_header("Content-Type", "application/json")  # status and type
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)  # length, then body

        def do_GET(self):                               # GET /health and GET /versions
            aliases, models = live.snap                                               # one snapshot
            if self.path == "/health":                                                # up, and serving what?
                self.reply(200, dict(status="ok", production=aliases.get("production")))  # small
            elif self.path == "/versions":                                            # everything it can serve
                self.reply(200, dict(aliases=aliases, versions=sorted(models)))       # aliases and versions
            else:                                                                     # anything else
                self.reply(404, dict(error=f"no such path: {self.path}"))             # 404

        def do_POST(self):                              # POST /predict and POST /admin/reload
            try:                                                                      # every failure becomes a JSON reply
                if self.path == "/admin/reload":                                      # read the registry again
                    t0 = time.perf_counter(); a = live.reload()                       # new versions loaded, then switched
                    return self.reply(200, dict(aliases=a, ms=round((time.perf_counter() - t0) * 1000, 2)))  # how long it took
                if self.path != "/predict":                                           # the only other POST path
                    raise d176.BadRequest(f"no such path: {self.path}", 404)          # 404
                n = int(self.headers.get("Content-Length", -1))                       # the body's length
                if n < 0 or n > d176.MAX_BODY:                                        # absent or too large
                    self.close_connection = True                                      # the unread body would corrupt the next request
                    raise d176.BadRequest(f"a Content-Length up to {d176.MAX_BODY} is required", 411 if n < 0 else 413)  # refused
                try:                                                                  # parsing
                    obj = json.loads(self.rfile.read(n), parse_constant=d176.reject_constant)  # NaN and Infinity refused
                except (ValueError, UnicodeDecodeError) as e:                         # broken JSON
                    raise d176.BadRequest(f"the body is not valid JSON: {e}")         # refused
                aliases, models = live.snap                                           # one snapshot for the whole request
                v = obj.get("version", "production") if isinstance(obj, dict) else "production"  # asked for, or the default
                if not isinstance(v, str):                                            # must be text
                    raise d176.BadRequest('"version" must be text')                   # refused
                v = aliases.get(v, v)                                                 # an alias names a version
                if v not in models:                                                   # not in the registry
                    raise d176.BadRequest(f"no such version: {v}", 404)               # 404
                cols, warnings = d176.validate(obj, models[v].state)                  # Day 176's checks
                p = models[v].predict(cols)                                           # that version's answers
                self.reply(200, dict(version=v, probabilities=p.tolist(), warnings=warnings,  # the answer names its version
                                     labels=[">50K" if x > 0.5 else "<=50K" for x in p.tolist()]))  # a label per row
            except d176.BadRequest as e:                                              # the client's mistake
                self.reply(e.status, dict(error=str(e)))                              # 4xx with the reason
            except Exception:                                                         # the server's mistake
                self.reply(500, dict(error="internal error"))                         # nothing internal leaks
    return Handler                                                                    # the class


def serve_registry(root, host, port, backlog=128):      # a server process for a registry, until SIGTERM
    live = Live(Registry(root))                                                       # every version loaded
    cls = type("Server", (http.server.ThreadingHTTPServer,), {"request_queue_size": backlog})  # Day 178's backlog
    srv = cls((host, port), make_versioned_handler(live))                             # a thread per connection
    signal.signal(signal.SIGTERM, lambda s, f: threading.Thread(target=srv.shutdown).start())  # stops cleanly (Day 177)
    print(f"serving {len(live.snap[1])} versions on {host}:{port}, production {live.snap[0].get('production')}", flush=True)  # one log line
    srv.serve_forever(); srv.server_close()                                           # until SIGTERM


def hand_check():                                       # the three checks
    tr, _ = d161.load_adult(); _, va = d161.split_rows(len(tr["y"])); va = va[:300]   # 300 validation rows are enough here
    val = ({c: (tr[c][va].astype(float) if c in d161.NUM else tr[c][va]) for c in d176.FIELDS}, tr["y"][va].astype(float))  # columns, labels
    tmp = tempfile.mkdtemp(); reg = Registry(os.path.join(tmp, "reg"), val)           # an empty registry
    try:                                                                              # always remove the folder
        v1, new1 = reg.register(BUNDLE); again, new2 = reg.register(BUNDLE)           # the same bytes twice
        print(f"same bundle twice: {v1 == again}, new {new1} then {new2}, stored {len(os.listdir(os.path.join(reg.root, 'bundles')))} "
              f"(by hand True, True then False, 1)")
        arrays, meta = d175.load_bundle(BUNDLE); meta.pop("checksum")                 # Day 175's contents
        worse = os.path.join(tmp, "worse.safetensors")                                # the output bias raised by 2: every probability pushed up
        d175.save_bundle(worse, dict(arrays, **{"net.2.b": arrays["net.2.b"] + np.float32(2)}), meta)  # saved
        note = os.path.join(tmp, "note.safetensors"); d175.save_bundle(note, arrays, dict(meta, trained_by="a copy"))  # only a note differs
        vw, _ = reg.register(worse, parent=v1); vn, _ = reg.register(note, parent=v1)  # both registered
        reg.promote(v1)                                                               # the first production
        try:                                                                          # the worse one
            reg.promote(vw); refused = False                                          # should not pass
        except RegistryError:                                                         # the gate
            refused = True                                                            # refused
        reg.promote(vn); back = reg.rollback()                                        # the copy passes; then back
        print(f"gate: worse refused {refused}; copy (same weights, new note) is a new version {vn != v1}, promoted, "
              f"then rolled back to v1 {back == v1}; history {[x == v1 for x in reg.history()]} (by hand True, True, True, [True])")
        srv = d176.serve(make_versioned_handler(Live(reg))); c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])  # in this process
        body = dict(rows=[{c_: (float(val[0][c_][0]) if c_ in d161.NUM else str(val[0][c_][0])) for c_ in d176.FIELDS}])  # one row
        s0, r0, _ = d176.call(c, "POST", "/predict", body); s1, r1, _ = d176.call(c, "POST", "/predict", dict(body, version=vw))  # production; pinned
        s2, r2, _ = d176.call(c, "POST", "/predict", dict(body, version="nope")); c.close(); srv.shutdown(); srv.server_close()  # unknown
        m1, mw = d176.Model(reg.bundle(v1)), d176.Model(reg.bundle(vw))               # the two models, in this process
        cols = d176.validate(body, m1.state)[0]                                       # the row as the server sees it
        print(f"server: no version -> {r0['version'] == v1} with v1's answer {r0['probabilities'][0] == float(m1.predict(cols)[0])}; "
              f"pinned -> {r1['version'] == vw} with its answer {r1['probabilities'][0] == float(mw.predict(cols)[0])}; "
              f"unknown -> {s2} (by hand True True; True True; 404)")
    finally:                                                                          # tidy up
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed


if __name__ == "__main__":  # with --serve, a server; with no arguments, the hand checks
    ap = argparse.ArgumentParser(description="Day 179: a registry of model versions, and its server")  # the options
    ap.add_argument("--serve", action="store_true"); ap.add_argument("--registry")    # a server, for which registry
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--host", default="127.0.0.1")  # where
    ap.add_argument("--backlog", type=int, default=128)                               # connections that may wait (Day 178)
    a = ap.parse_args()                                                               # read them
    if a.serve:                                                                       # a server process
        serve_registry(a.registry, a.host, a.port, a.backlog)                         # until SIGTERM
    else:                                                                             # by hand
        hand_check()                                                                  # the checks
