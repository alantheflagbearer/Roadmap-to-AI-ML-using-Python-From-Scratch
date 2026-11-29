"""
Day 179: Model Versioning

Day 175 saved one model, Day 176 served it, Day 177 packed it, Day 178 used it
three ways. Real models change: they are retrained on more data, fixed, and
sometimes broken. Today keeps several versions of the model side by side:

  1. three versions: Day 175's file (v1), the same settings retrained on six
     times as many rows (v2), and v2's weights saved with a simulated
     preprocessing bug (v3); what names a version
  2. a registry from the standard library: one folder, every bundle stored
     under the hash of its bytes, an index, and an append-only event log;
     each version measured through the serving path when it is registered
  3. rebuilding a version from its record alone, in a fresh process
  4. a promotion gate, and rollback
  5. switching versions under load: reloading a running server against
     restarting it

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # Day 174's pinned thread count (its results depend on it)
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: a version is the hash of a file's bytes
import http.client                                     # http.client: the reload calls
import http.server                                     # http.server: ThreadingHTTPServer, BaseHTTPRequestHandler
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the index, the event log, the requests
import shutil                                          # shutil: copying bundles, removing folders
import signal                                          # signal: SIGTERM, which stops a server cleanly
import socket                                          # socket: finding a free port
import subprocess                                      # subprocess: the server and the rebuild, each in its own process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: a folder for the registry
import threading                                       # threading: the timed switches during the load test
import time                                            # time: every timing

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
ROOT = os.path.dirname(HERE)                            # the repository
sys.path.insert(0, HERE)                                # Days 175 to 178's exercises live here
sys.path.insert(0, os.path.join(ROOT, "week-25-hyperparameter-tuning-experimentation"))  # Day 174's study
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercises print their checks
    import day178_exercise as d178                      # Day 178: load_test (and through it Days 175 to 177)
    import day174_reproducible_study as d174            # Day 174: load_data, CV_ROWS, STOP_ROWS
d176 = d178.d176                                        # Day 176: Model, validate, BadRequest, call, FIELDS
d175, d161 = d176.d175, d176.d161                       # Day 175: bundles; Day 161: NUM, CAT, load_adult
d171, d173, d126 = d174.d171, d174.d173, d174.d126      # Day 171: train_es; Day 173: fingerprints; Day 126: Adam
BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")  # Day 175's bundle: version 1
TOL = 0.002                                             # the gate: a new version may be at most this much worse in validation log loss


# =============================================================================
# THE PARTS (copied unchanged into day179_exercise.py)
# =============================================================================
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


# =============================================================================
# BUILDING VERSIONS
# =============================================================================
def training_rows(name):                                # the rows a record names
    tr, _ = d161.load_adult(); fi, _ = d161.split_rows(len(tr["y"]))                  # Week 24's data and split
    ref = {k: v[fi] for k, v in tr.items()}                                           # coding learned from the fitting rows (Day 174)
    X = d161.onehot_matrix(tr, ref).astype(np.float32); y = tr["y"].astype(np.float32)  # 87 columns
    p = np.random.RandomState(0).permutation(fi)                                      # Day 171's fixed order
    keep = p[:d174.CV_ROWS] if name == "day174" else p[:-d174.STOP_ROWS]              # 3000 tuning rows, or all but the stop set
    return X[keep], y[keep]                                                           # the rows


def build_version(rec, out, D):                         # train what a record describes and save it as a bundle
    X, y = training_rows(rec["rows"]); t0 = time.perf_counter()                       # its rows; the clock
    es = d171.EarlyStopper(rec["patience"])                                           # Day 171's stopper
    net, acts, curve = d171.train_es(X, y, D["Xs"], D["ys"], d126.Adam, rec["lr"], rec["seed"], es, batch=rec["batch"])  # trained
    secs = time.perf_counter() - t0                                                   # training time
    claimed = float(d171.row_losses(net, acts, D["Xv"], D["yv"]).mean())              # the training script's validation number
    data = d173.fingerprint(X, y); code = d173.file_hash(os.path.abspath(__file__))   # the data and code versions
    arrays, meta = d175.load_bundle(BUNDLE)                                           # Day 175's bundle: preprocessing and trees kept
    arrays = dict(arrays, **d175.net_arrays(net)); meta.pop("checksum")               # the new weights; the checksum is recomputed
    meta.update(net_acts=",".join(acts), weights=d173.fingerprint(*[a for W, b in net for a in (W, b)]), data=data,  # provenance
                run_id=d173.run_id(rec, rec["seed"], data, code), code=code, params=json.dumps(rec, sort_keys=True),  # how to rebuild
                trained_by=f"day179 build_version on {len(y)} rows", val_log_loss=repr(claimed))  # and what training measured
    d175.save_bundle(out, arrays, meta)                                               # written
    return dict(rows=len(y), epochs=len(curve), seconds=secs, claimed=claimed, net=net, acts=acts)  # what happened


def with_skew(src, out):                                # a simulated bug: one category list saved in another order
    arrays, meta = d175.load_bundle(src); meta.pop("checksum")                        # the same weights
    state = json.loads(meta["preproc"]); tr, _ = d161.load_adult(); fi, _ = d161.split_rows(len(tr["y"]))  # its preprocessing; the rows
    vals, counts = np.unique(tr["occupation"][fi], return_counts=True)                # how often each occupation occurs
    state["cat"]["occupation"] = [str(x) for x in vals[np.argsort(-counts, kind="stable")]]  # most common first, not alphabetical
    meta["preproc"] = json.dumps(state); d175.save_bundle(out, arrays, meta)          # saved with the training number unchanged


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def free_port():                                        # a port nothing is using now
    with socket.socket() as s:                                                        # a socket
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]                           # the system picks one


def clean_env():                                        # almost nothing, as in a container (Windows needs the first two)
    keep = ("PATH", "SYSTEMROOT", "USERPROFILE", "HOME")                              # and the home folder, where Day 161 keeps the data
    return dict({k: os.environ[k] for k in keep if k in os.environ}, OPENBLAS_NUM_THREADS="4")  # and the BLAS threads


def val_rows():                                         # the validation rows as the server receives them, and their labels
    tr, _ = d161.load_adult(); _, va = d161.split_rows(len(tr["y"]))                  # Week 24's validation rows
    return {c: (tr[c][va].astype(float) if c in d161.NUM else tr[c][va]) for c in d176.FIELDS}, tr["y"][va].astype(float)  # columns, labels


def body_of(cols, i, **extra):                          # one row as a request body
    return dict(rows=[{c: (float(cols[c][i]) if c in d161.NUM else str(cols[c][i])) for c in d176.FIELDS}], **extra)  # JSON-ready


REC2 = dict(rows="all_but_stop", lr=0.0029745600150452313, patience=20, batch=33, seed=0)  # Day 174's settings, more rows


def demo_versions(tmp, D):                              # section 1
    head("1. THREE VERSIONS OF ONE MODEL, AND WHAT NAMES A VERSION")                  # section 1
    f2, f3 = os.path.join(tmp, "v2.safetensors"), os.path.join(tmp, "v3.safetensors")  # the new files
    b = build_version(REC2, f2, D); with_skew(f2, f3)                                 # v2 trained; v3 from v2 with the bug
    print(f"  v2: Day 174's settings (lr {REC2['lr']:.4e}, patience 20, batch 33, seed 0) on {b['rows']} rows instead of "
          f"{d174.CV_ROWS}: {b['epochs']} epochs, {b['seconds']:.1f} s")
    print("  v3: v2's weights saved with the occupation categories listed most common first instead of alphabetically")
    print("  (a simulated bug: the network was trained with the alphabetical columns)")
    print(f"  {'':4s} {'Day 175 checksum (arrays)':>26s} {'hash of the whole file':>22s} {'weights':>13s} {'validation log loss, as training reported':>43s}")
    for name, f in (("v1", BUNDLE), ("v2", f2), ("v3", f3)):                          # each version
        _, meta = d175.load_bundle(f)                                                 # its metadata
        cl = meta.get("val_log_loss"); cl = f"{float(cl):.4f}" if cl else "not recorded"  # what training said, if anything
        print(f"  {name:4s} {meta['checksum']:>26s} {file_version(f):>22s} {meta['weights']:>13s} {cl:>43s}")
    print("Actual output from this lesson's run.")
    return f2, f3, b                                                                  # the files, and v2's training


def demo_registry(reg, f2, f3, tmp):                    # section 2
    head("2. A REGISTRY: BUNDLES BY HASH, AN INDEX, AND AN EVENT LOG")                 # section 2
    v1, _ = reg.register(BUNDLE, note="Day 175's bundle")                             # v1
    v2, _ = reg.register(f2, parent=v1, note="Day 174's settings on more rows")       # v2
    v3, _ = reg.register(f3, parent=v2, note="v2 with occupation in frequency order")  # v3
    I = reg.index()                                                                   # the records
    print(f"  {'':4s} {'version':>17s} {'parent':>17s} {'validation log loss':>20s} {'(training said)':>16s} {'accuracy':>9s}")
    for name, v in (("v1", v1), ("v2", v2), ("v3", v3)):                              # each
        e = I["versions"][v]; cl = e["claimed_val_log_loss"]                          # its record
        print(f"  {name:4s} {v:>17s} {str(e['parent']):>17s} {e['val_log_loss']:>20.4f} "
              f"{(f'{cl:.4f}' if cl is not None else '-'):>16s} {e['val_accuracy']:>9.4f}")
    again, new = reg.register(BUNDLE)                                                 # the same bytes again
    print(f"  v1 registered again: version {again}, new: {new}; bundles stored: {len(os.listdir(os.path.join(reg.root, 'bundles')))}")
    bad = os.path.join(tmp, "damaged.safetensors"); raw = bytearray(open(f2, "rb").read())  # a copy of v2
    raw[-100] ^= 1; open(bad, "wb").write(bytes(raw))                                 # one bit flipped in its weights
    try:                                                                              # try to register it
        reg.register(bad); print("  damaged bundle: registered (wrong)")  # should not happen
    except ValueError as e:                                                           # Day 175's checksum refuses it
        print(f"  a copy of v2 with one bit of its weights flipped: refused ({e})")
    chain, v = [], v3                                                                 # v3's lineage
    while v is not None:                                                              # back to the first version
        chain.append(v); v = I["versions"][v]["parent"]                               # its parent
    print(f"  lineage of v3: {' <- '.join(chain)}")
    print(f"  index.json {os.path.getsize(os.path.join(reg.root, 'index.json')):,} bytes; events so far: "
          f"{[e['action'] for e in reg.events()]}")
    print(f"  v2's record: rows {I['versions'][v2]['params']['rows']}, seed {I['versions'][v2]['params']['seed']}, data {I['versions'][v2]['data']}, "
          f"code {I['versions'][v2]['code']}, run {I['versions'][v2]['run_id']}")
    print("Actual output from this lesson's run.")
    return v1, v2, v3                                                                 # the version names


def demo_rebuild(reg, v2, tmp, D, val):                 # section 3
    head("3. REBUILDING A VERSION FROM ITS RECORD, IN A FRESH PROCESS")              # section 3
    out = os.path.join(tmp, "rebuilt.safetensors")                                   # where the rebuild goes
    t0 = time.perf_counter()                                                          # the clock
    r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--rebuild", reg.root, v2, out],  # only the registry and a name
                       capture_output=True, text=True, env=clean_env())                # a clean process
    secs = time.perf_counter() - t0                                                   # including Python's start
    print(f"  rebuilt in a new isolated Python from v2's record ({secs:.1f} s): version {file_version(out) if os.path.exists(out) else r.stderr[-300:]}, "
          f"the same as v2: {os.path.exists(out) and file_version(out) == v2}")
    rec = dict(reg.index()["versions"][v2]["params"], seed=1)                         # the record with one change: the seed
    f = os.path.join(tmp, "seed1.safetensors"); b = build_version(rec, f, D)          # trained
    m1, m2 = d176.Model(f), d176.Model(reg.bundle(v2))                                # both through the serving path
    p1, p2 = m1.predict(val[0]), m2.predict(val[0])                                   # validation answers
    ll1, _ = evaluate(m1, *val); ll2, _ = evaluate(m2, *val)                          # and losses
    print(f"  the same record with seed 1 instead of 0: version {file_version(f)}; validation log loss {ll1:.4f} against "
          f"{ll2:.4f}; decisions that differ {int(((p1 > 0.5) != (p2 > 0.5)).sum())} of {len(p1)}; largest change in "
          f"probability {np.abs(p1 - p2).max():.3f}")
    print("Actual output from this lesson's run.")


def demo_gate(reg, v1, v2, v3):                         # section 4
    head("4. A PROMOTION GATE, AND ROLLBACK")                                         # section 4
    for v, name in ((v1, "v1"), (v3, "v3"), (v2, "v2")):                              # in this order
        try:                                                                          # ask the gate
            prev = reg.promote(v); print(f"  promote {name}: done (production was {prev})")  # passed the gate
        except RegistryError as e:                                                    # refused
            print(f"  promote {name}: refused: {e}")
    I = reg.index()["versions"]                                                       # the records
    print(f"  had the gate used training's own number, v3 would pass: {I[v3]['claimed_val_log_loss']:.4f} <= "
          f"{I[v1]['val_log_loss']:.4f} + {TOL}: {I[v3]['claimed_val_log_loss'] <= I[v1]['val_log_loss'] + TOL}")
    print(f"  rollback: production is now {reg.rollback()} (v1); history {reg.history()}")
    try:                                                                              # a second rollback
        reg.rollback(); print("  second rollback: done (wrong)")  # should not happen
    except RegistryError as e:                                                        # refused: v1 was the first
        print(f"  second rollback: refused: {e}")
    print(f"  event log: {[(e['action'], e.get('version', '')[:6]) for e in reg.events()]}")
    print("Actual output from this lesson's run.")


def start_server(root, port):                           # the exercise's server, in its own process
    p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "day179_exercise.py"), "--serve", "--registry", root,  # the registry's server
                          "--port", str(port)], env=clean_env(),                  # almost no environment
                         stdout=subprocess.DEVNULL)                                   # started
    d178.d177.wait_healthy(f"http://127.0.0.1:{port}"); return p                      # once it answers


def reload(port):                                       # ask a running server to read the registry again
    c = http.client.HTTPConnection("127.0.0.1", port); s, r, _ = d176.call(c, "POST", "/admin/reload"); c.close()  # one request
    return r                                                                          # its reply


def run_switch(reg, port, bodies, mode, at, rate, seconds, v1, v2):  # a load test, with two switches at the given seconds
    marks = []                                                                        # (what, start, end) of each switch

    def switcher(t_start):                              # runs beside the load test
        for k, t in enumerate(at):                                                    # each switch time
            time.sleep(max(0.0, t_start + t - time.perf_counter()))                   # wait for it
            s0 = time.perf_counter()                                                  # the switch starts
            if mode == "reload":                                                      # change the registry, then reload
                (reg.promote(v2) if k == 0 else reg.rollback()); reload(port)         # promote, then roll back
            else:                                                                     # stop the server and start a new one
                procs[0].terminate(); procs[0].wait(); (reg.promote(v2) if k == 0 else reg.rollback())  # stopped; registry changed
                procs[0] = start_server(reg.root, port)                               # a new process on the same port
            marks.append((k, s0, time.perf_counter()))                                # the switch's window
    procs = [start_server(reg.root, port)]                                            # the first server
    t_start = time.perf_counter() + 0.1                                               # load_test's schedule starts 0.1 s after the call
    th = threading.Thread(target=switcher, args=(t_start,)); th.start()               # the switches
    out, done = d178.load_test(port, bodies, rate, seconds, seed=7)                   # Day 178's open-loop load
    th.join(); procs[0].terminate(); procs[0].wait()                                  # finished; server stopped
    when = np.cumsum(np.random.RandomState(7).exponential(1 / rate, int(rate * seconds)))  # the same schedule load_test used
    return out, when, [(k, s - t_start, e - t_start) for k, s, e in marks]            # times from the schedule's start


def demo_switch(reg, v1, v2, val):                      # section 5
    head("5. SWITCHING VERSIONS UNDER LOAD: RELOAD AGAINST RESTART")                  # section 5
    cols, _ = val; n = 2000                                                           # the first 2000 validation rows
    bodies = [body_of(cols, i, version=v1) if i % 10 == 0 else body_of(cols, i) for i in range(n)]  # every tenth pinned to v1
    exp = {}                                                                          # each version's answer to each body
    for v in (v1, v2):                                                                # both versions
        m = d176.Model(reg.bundle(v))                                                 # through the serving path
        exp[v] = [float(m.predict(d176.validate(b, m.state)[0])[0]) for b in bodies]  # one row at a time, as the server does
    print(f"  bodies: {n} one-row requests, every tenth pinned to v1; answers by version differ on {sum(a != b for a, b in zip(exp[v1], exp[v2]))} of {n}")
    rate, seconds, at = 500, 6.0, (2.0, 4.0)                                          # the load, and the switch times
    R = {}                                                                            # mode -> results
    for mode in ("reload", "restart"):                                                # each way to switch
        port = free_port()                                                            # a free port
        out, when, marks = run_switch(reg, port, bodies, mode, at, rate, seconds, v1, v2)  # the run
        due = np.array(when); lat = np.array([o[0] for o in out])                    # due times; latency from due
        who = np.array([(v1 if o[3] == exp[v1][i % n] else v2 if o[3] == exp[v2][i % n] else "other") if o[2] == 200 else "error"  # which version answered
                        for i, o in enumerate(out)])                                  # per request
        pinned = np.arange(len(out)) % n % 10 == 0                                    # requests that asked for v1
        sent = due + lat - np.array([o[1] for o in out])                              # when each request really went out
        mid = (sent > marks[0][2]) & (due + lat < marks[1][1])                        # sent after the first switch ended, answered before the second
        R[mode] = dict(due=due, lat=lat, who=who, marks=marks)                        # for the figure
        print(f"  {mode:8s} switches took {', '.join(f'{(e - s) * 1000:.0f} ms' for _, s, e in marks)}; answered "
              f"{int((who != 'error').sum())} of {len(out)}, errors {int((who == 'error').sum())}, answers matching neither version "
              f"{int((who == 'other').sum())}; slowest {lat.max() * 1000:.0f} ms")
        print(f"  {'':8s} unpinned requests between the switches answered by v2: {int(((who == v2) & mid & ~pinned).sum())} of "
              f"{int((mid & ~pinned & (who != 'error')).sum())}; pinned requests answered by v1: {int(((who == v1) & pinned).sum())} of "
              f"{int((pinned & (who != 'error')).sum())}")
        err = who == "error"                                                          # failed requests
        print(f"  {'':8s} errors around each switch {[int((err & (np.abs(due - (s + e) / 2) < 1.0)).sum()) for _, s, e in marks]}; "
              f"requests answered over 100 ms after they were due {int((lat > 0.1).sum())}")
    print("Actual output from this lesson's run.")
    return R                                                                          # for the figure


def demo_test(reg, v1, v2):                             # after every choice: the test file, reported once
    head("6. THE TEST FILE, AFTER EVERY CHOICE WAS MADE")                             # section 6
    _, te = d161.load_adult()                                                         # the official test rows
    cols = {c: (te[c].astype(float) if c in d161.NUM else te[c]) for c in d176.FIELDS}; y = te["y"].astype(float)  # as the server gets them
    for name, v in (("v1", v1), ("v2", v2)):                                          # the two that served
        ll, acc = evaluate(d176.Model(reg.bundle(v)), cols, y)                        # through the serving path
        print(f"  {name}: test log loss {ll:.4f}, accuracy {acc:.4f} on {len(y)} rows")
    print("Actual output from this lesson's run.")


# =============================================================================
# FIGURES
# =============================================================================
def plot(reg, v1, v2, v3, R):                           # three panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig = plt.figure(figsize=(14, 9.5)); g = fig.add_gridspec(2, 2)                   # two rows
    ax0 = fig.add_subplot(g[0, 0]); I = reg.index()["versions"]                       # the gate panel
    names = ["v1", "v2", "v3"]; vs = [v1, v2, v3]; x = np.arange(3)                   # three versions
    ax0.bar(x - 0.2, [I[v]["claimed_val_log_loss"] or np.nan for v in vs], 0.4, color="tab:gray", label="training reported")  # claimed
    ax0.bar(x + 0.2, [I[v]["val_log_loss"] for v in vs], 0.4, color="tab:blue", label="registry measured (serving path)")  # measured
    ax0.axhline(I[v1]["val_log_loss"] + TOL, color="tab:red", ls="--", label=f"gate: v1 + {TOL}")  # the threshold
    ax0.set_xticks(x); ax0.set_xticklabels(names); ax0.set_ylabel("validation log loss"); ax0.legend(fontsize=8)  # labels
    ax0.set_ylim(0, max(I[v]["val_log_loss"] for v in vs) * 1.15); ax0.set_title("4. the promotion gate")  # title
    ax1 = fig.add_subplot(g[0, 1]); ax1.axis("off")                                   # the event log as text
    lines = [f"{e['action']:9s} {e.get('version', '')[:10]:10s} {('from ' + str(e.get('previous'))[:10]) if e['action'] != 'register' else ''}"  # one line per event
             for e in reg.events()]                                                   # one line per event
    ax1.text(0, 1, "events.jsonl (oldest first)\n\n" + "\n".join(lines), family="monospace", fontsize=9, va="top")  # drawn
    ax1.set_title("2 and 4. the event log")                                           # title
    colors = {v1: "tab:blue", v2: "tab:orange", "error": "tab:red", "other": "black"}  # one colour per answer
    for j, mode in enumerate(("reload", "restart")):                                  # the two switch runs
        ax = fig.add_subplot(g[1, j]); r = R[mode]                                    # its panel
        for key, lab in ((v1, "v1"), (v2, "v2"), ("error", "error"), ("other", "neither")):  # each kind of answer
            m = r["who"] == key                                                       # its requests
            if m.any():                                                               # present
                ax.scatter(r["due"][m], r["lat"][m] * 1000, s=4, color=colors[key], label=f"{lab} ({int(m.sum())})")  # time against latency
        for _, s, e in r["marks"]:                                                    # the switches
            ax.axvspan(s, max(e, s + 0.02), color="gray", alpha=0.3)                  # shaded
        ax.set_yscale("log"); ax.set_xlabel("seconds since the load started"); ax.set_ylabel("latency from due time, ms (log)")  # axes
        ax.set_title(f"5. {mode}: v1, then v2, then back (shaded: the switch)"); ax.legend(fontsize=8, markerscale=3)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "versioning_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved versioning_results.png")


def draw_diagram():                                     # the registry and the server
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.6); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1, t=""):                    # an arrow, with an optional label
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
        if t:                                                                         # a label
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.15, t, ha="center", fontsize=8)  # above the middle
    box(0.2, 3.4, 2.4, 1.3, "training run\n(record: rows, settings,\nseed, data, code)", "#dbe8f5")  # training
    box(3.6, 3.4, 2.4, 1.3, "bundle file\nversion = hash\nof its bytes", "#dbe8f5")   # the file
    box(7.0, 3.4, 3.0, 1.3, "registry folder\nbundles/<version>\nindex.json  events.jsonl", "#fff1cc")  # the registry
    box(11.0, 3.4, 2.8, 1.3, "register: measure on\nvalidation rows through\nthe serving path", "#fff1cc")  # register
    box(11.0, 0.5, 2.8, 1.4, "promote (gate: same schema,\nnot worse than production)\nrollback (event log)", "#e3f1dc")  # promote
    box(7.0, 0.5, 3.0, 1.4, "server: reload loads\nnew versions, then\nswitches in one step", "#e3f1dc")  # the server
    box(3.6, 0.5, 2.4, 1.4, "client: no version\n-> production;\n\"version\": pins one", "#e3f1dc")  # the client
    arrow(2.6, 4.05, 3.6, 4.05); arrow(6.0, 4.05, 7.0, 4.05, "register")              # training -> file -> registry
    arrow(10.0, 4.05, 11.0, 4.05); arrow(12.4, 3.4, 12.4, 1.9, "measured loss")       # registry -> evaluation -> gate
    arrow(8.5, 3.4, 8.5, 1.9, "bundles, aliases")                                     # registry -> server
    arrow(11.0, 1.2, 10.0, 1.2, "reload"); arrow(6.0, 1.2, 7.0, 1.2, "request")       # promote -> server; client -> server
    ax.set_title("Day 179: a registry of model versions, and a server that switches between them", fontsize=12)  # title
    fig.savefig(os.path.join(HERE, "versioning_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved versioning_diagram.png")


def main():                                             # every section in order
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix="day179_")                        # total time; a scratch folder
    try:                                                                              # always remove it
        D = d174.load_data(); val = val_rows()                                        # Day 174's arrays; validation rows
        f2, f3, _ = demo_versions(tmp, D)                                             # 1
        reg = Registry(os.path.join(tmp, "registry"), val)                            # the registry
        v1, v2, v3 = demo_registry(reg, f2, f3, tmp)                                  # 2
        demo_rebuild(reg, v2, tmp, D, val)                                            # 3
        demo_gate(reg, v1, v2, v3)                                                    # 4
        R = demo_switch(reg, v1, v2, val)                                             # 5
        demo_test(reg, v1, v2)                                                        # 6
        plot(reg, v1, v2, v3, R); draw_diagram()                                      # figures
    finally:                                                                          # even after an error
        shutil.rmtree(tmp, ignore_errors=True)                                        # the registry was temporary
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                           # the preview
    print("Day 180: A/B testing. Two versions served at once, each user assigned to one, and how many")
    print("users it takes before the difference between them can be told from chance.")


if __name__ == "__main__":                              # run directly, not imported
    if len(sys.argv) > 1 and sys.argv[1] == "--rebuild":                              # section 3's fresh process
        reg = Registry(sys.argv[2]); rec = reg.index()["versions"][sys.argv[3]]["params"]  # only the registry and a name
        build_version(rec, sys.argv[4], d174.load_data())                             # trained and saved
    else:                                                                             # the lesson
        main()                                                                        # everything
