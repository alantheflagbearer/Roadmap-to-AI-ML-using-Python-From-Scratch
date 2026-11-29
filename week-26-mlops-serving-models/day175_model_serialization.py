"""
Day 175: Saving and Loading Models -- a Real Comparison of Formats

Week 26 serves a model. Before a model can be served it has to leave the
Python process that trained it, and come back in another one giving the same
answers. Today saves two real models five ways and measures what each format
keeps, costs and risks:

  the models   Day 174's tuned network for UCI Adult, retrained from the
               settings in Day 174's own log (its weights must match the
               logged fingerprint), and Day 109's boosted trees on the same rows
  the formats  pickle; numpy's .npz; JSON; a safetensors file written from
               scratch (an 8-byte length, a JSON header, raw bytes), checked
               against the safetensors library both ways; and two lossy
               versions (16-bit floats, and JSON rounded to 4 digits)

  1. what is inside each model, and what a pickle saves without being asked
  2. size, save time, load time, and whether every bit comes back
  3. a fresh Python process: load each file and predict the test file
  4. lossy saving: how much 16-bit floats and rounded text change predictions
  5. what else must be saved: the preprocessing, a checksum, and what a
     pickle can do when it is loaded

Files are written to a temporary folder and deleted at the end, except the
bundle Day 176 will serve: adult_model_v1.safetensors, next to this script.
Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # Day 174's pinned thread count (its results depend on it)
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: sha256 fingerprints and checksums
import io                                              # io: StringIO, where that output goes
import json                                            # json: headers, metadata and the JSON format
import pickle                                          # pickle: Python's own format
import shutil                                          # shutil: removing the temporary folder
import struct                                          # struct: the 8-byte header length
import subprocess                                      # subprocess: loading in a fresh Python process
import sys                                             # sys: the import path and this Python's path
import tempfile                                        # tempfile: a folder for the comparison files
import time                                            # time: save and load times

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # the folder this script lives in
ROOT = os.path.dirname(HERE)                            # the repository
W25 = os.path.join(ROOT, "week-25-hyperparameter-tuning-experimentation")             # Day 174's folder
for w in (W25, os.path.join(ROOT, "week-16-classical-ml-trees")):                     # Day 174 and Day 109
    sys.path.insert(0, w)                                                             # on the import path
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercises print their checks
    import day109_exercise as d109                      # Day 109: fit_boost, predict_boost
    import day174_reproducible_study as d174            # Day 174: load_data and, through it, Days 126 to 173
d161, d171, d173, d126 = d174.d161, d174.d171, d174.d173, d174.d126   # Week 24's data, early stopping, tracker, network

BUNDLE = os.path.join(HERE, "adult_model_v1.safetensors")   # the file Day 176 will serve
ROUNDS, RATE, DEPTH, MIN_LEAF = 100, 0.1, 3, 20         # Day 109's boosted trees: 100 trees of depth 3
REPEATS = 9                                             # timings: the median of this many
DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I32": np.int32, "I64": np.int64}  # safetensors' names
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}     # and back


# =============================================================================
# THE PARTS (copied unchanged into day175_exercise.py)
# =============================================================================
def write_st(path, arrays, meta):                       # a safetensors file from scratch: length, JSON header, raw bytes
    head, off = {}, 0                                                                 # the header; where the next array starts
    for k in sorted(arrays):                                                          # arrays in name order
        a = np.ascontiguousarray(arrays[k]); n = a.nbytes                             # one solid block, its size in bytes
        head[k] = dict(dtype=NAMES[a.dtype], shape=list(a.shape), data_offsets=[off, off + n]); off += n  # where it lives
    head["__metadata__"] = {k: str(v) for k, v in meta.items()}                       # metadata: text only, by the format's rule
    h = json.dumps(head, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)   # the header, padded to a multiple of 8
    with open(path, "wb") as f:                                                       # write bytes
        f.write(struct.pack("<Q", len(h))); f.write(h)                                # 8-byte little-endian length, then the header
        for k in sorted(arrays):                                                      # the same order as the offsets
            f.write(np.ascontiguousarray(arrays[k]).astype(arrays[k].dtype.newbyteorder("<")).tobytes())  # little-endian bytes


def read_st(path):                                      # read it back: (arrays, metadata)
    raw = open(path, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]               # the whole file; the header's length
    head = json.loads(raw[8:8 + n]); meta = head.pop("__metadata__", {})              # the header and its metadata
    base = 8 + n                                                                      # where the data starts
    arrays = {k: np.frombuffer(raw[base + v["data_offsets"][0]:base + v["data_offsets"][1]], DTYPES[v["dtype"]]).reshape(v["shape"]).copy()  # read every array named in the header
              for k, v in head.items()}                                               # each array from its byte range
    return arrays, meta                                                               # both


def net_arrays(net):                                    # Day 126's network as named arrays
    return {f"net.{i}.{p}": a for i, (W, b) in enumerate(net) for p, a in (("W", W), ("b", b))}  # net.0.W, net.0.b, ...


def net_from(arrays):                                   # and back
    k = sorted({int(n.split(".")[1]) for n in arrays if n.startswith("net.")})       # layer numbers
    return [(arrays[f"net.{i}.W"], arrays[f"net.{i}.b"]) for i in k]                 # (W, b) per layer


def flatten_trees(trees):                               # Day 109's nested trees as five flat arrays (no training rows kept)
    feat, thr, left, right, val, start = [], [], [], [], [], []                       # one entry per node; each tree's root
    def walk(n):                                        # add a node and its children; return its index
        i = len(feat); feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1); val.append(0.0)  # a leaf by default
        if "feature" in n:                                                            # a split
            feat[i], thr[i] = int(n["feature"]), float(n["threshold"])               # its question
            left[i] = walk(n["left"]); right[i] = walk(n["right"])                   # its children
        else:                                                                         # a leaf
            val[i] = float(n["value"])                                                # its value
        return i                                                                      # its position
    for t in trees:                                                                   # every tree
        start.append(walk(t))                                                         # its root
    return {"trees.feature": np.array(feat, np.int32), "trees.threshold": np.array(thr), "trees.left": np.array(left, np.int32),  # the six flat arrays
            "trees.right": np.array(right, np.int32), "trees.value": np.array(val), "trees.start": np.array(start, np.int32)}


def predict_flat(A, base, lr, X):                       # Day 109's predict_boost, on the flat arrays: the same sums in the same order
    F = np.full(len(X), base); rows = np.arange(len(X))                               # the base score
    for s in A["trees.start"]:                                                        # each tree, in order
        node = np.full(len(X), s)                                                     # every row starts at the root
        while True:                                                                   # walk down, all rows at once
            inner = A["trees.feature"][node] >= 0                                     # rows still at a split
            if not inner.any():                                                       # all at leaves
                break                                                                 # done
            f = A["trees.feature"][node[inner]]                                       # their questions
            go = X[rows[inner], f] <= A["trees.threshold"][node[inner]]               # left if at or below the threshold
            node[inner] = np.where(go, A["trees.left"][node[inner]], A["trees.right"][node[inner]])  # one level down
        F = F + lr * A["trees.value"][node]                                           # the tree's step, as Day 109 adds it
    return F                                                                          # log-odds


def preproc_state(ref):                                 # what Day 161's one-hot coding learns from its reference rows
    num = {}                                                                          # per number: log first?, mean, spread
    for c in d161.NUM:                                                                # each number column
        r = ref[c].astype(float); lg = c.startswith("capital")                        # its values; capital columns are logged
        r = np.log1p(r) if lg else r                                                  # as Day 161 does
        num[c] = [lg, float(r.mean()), float(r.std())]                                # three numbers
    return dict(num=num, cat={c: np.unique(ref[c]).tolist() for c in d161.CAT})       # and each category column's categories


def apply_preproc(state, d):                            # Day 161's onehot_matrix, from the saved state instead of the rows
    cols = []                                                                         # blocks of columns
    for c in d161.NUM:                                                                # each number
        lg, m, s = state["num"][c]; x = d[c].astype(float)                            # saved numbers; this data
        cols.append((((np.log1p(x) if lg else x) - m) / s)[:, None])                  # the same arithmetic
    for c in d161.CAT:                                                                # each category column
        cols.append((d[c][:, None] == np.array(state["cat"][c])[None, :]).astype(float))  # one 0/1 column per saved category
    return np.hstack(cols).astype(np.float32)                                         # 87 columns, as the network was trained


def checksum(arrays):                                   # sha256 over every array's name, type, shape and bytes
    return d173.fingerprint(*[arrays[k] for k in sorted(arrays)]) + hashlib.sha256(" ".join(sorted(arrays)).encode()).hexdigest()[:4]  # fingerprint of the arrays plus their names


def save_bundle(path, arrays, meta):                    # a safetensors file whose metadata carries its own checksum
    write_st(path, arrays, dict(meta, checksum=checksum(arrays)))                     # written once, with the checksum


def load_bundle(path):                                  # read it, and refuse it if any array changed
    arrays, meta = read_st(path)                                                      # read
    if checksum(arrays) != meta.get("checksum"):                                      # recomputed against stored
        raise ValueError(f"checksum mismatch in {os.path.basename(path)}: the arrays changed after saving")  # refuse
    return arrays, meta                                                               # safe to use


# =============================================================================
# THE MODELS
# =============================================================================
def logged_final():                                     # Day 174's chosen settings and results, from its own log
    T = d173.Tracker(os.path.join(W25, "day174_runs", "A.jsonl"))                     # Day 174's reference study
    return next(r for r in T.runs() if r["params"].get("step") == "final")            # its final step


def build_models():                                     # retrain both models; return everything later sections need
    D = d174.load_data()                                                              # Day 174's rows
    F = logged_final(); p = F["params"]                                               # the logged choice
    es = d171.EarlyStopper(p["patience"])                                             # Day 171's stopper
    net, acts, _ = d171.train_es(D["Xc"], D["yc"], D["Xs"], D["ys"], d126.Adam, p["lr"], F["seed"], es, batch=p["batch"])  # train
    fp = d173.fingerprint(*[a for W, b in net for a in (W, b)])                       # its weights' fingerprint
    trees, _ = d109.fit_boost(D["Xc"].astype(float), D["yc"], "logistic", ROUNDS, RATE, DEPTH, min_leaf=MIN_LEAF)  # Day 109
    tr, te = d161.load_adult(); fi, _ = d161.split_rows(len(tr["y"]))                # raw rows, for the preprocessing
    state = preproc_state({k: v[fi] for k, v in tr.items()})                          # what the coding learned
    return dict(D=D, F=F, net=net, acts=acts, fp=fp, trees=trees, te=te, state=state,     # everything later sections need
                data=d173.fingerprint(*[D[k] for k in sorted(D)]))                    # all of it


def net_prob(net, acts, X):                             # the network's probabilities
    return d126.sigmoid(d126.forward(net, X, acts)[-1][:, 0].astype(float))           # sigmoid of the logits, in float64


def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def demo_inside(M):                                     # section 1
    head("1. TWO MODELS, AND WHAT A PICKLE SAVES WITHOUT BEING ASKED")                    # section 1
    print(f"  network retrained from Day 174's log (lr {M['F']['params']['lr']:.4e}, patience {M['F']['params']['patience']}, "
          f"batch {M['F']['params']['batch']}): weights {M['fp']}, logged {M['F']['summary']['weights']}; data {M['data']}, "
          f"logged {M['F']['data']}")
    sizes = [W.size + b.size for W, b in M["net"]]                                    # parameters per layer
    print(f"  network: {len(M['net'])} layers, {sum(sizes)} numbers ({' + '.join(map(str, sizes))}), float32: "
          f"{sum(W.nbytes + b.nbytes for W, b in M['net'])} bytes of weights")
    A = flatten_trees(M["trees"]["trees"])                                            # the trees as arrays
    print(f"  boosted trees: {ROUNDS} trees, {len(A['trees.feature'])} nodes, {int((A['trees.feature'] < 0).sum())} leaves; "
          f"flat arrays {sum(a.nbytes for a in A.values())} bytes")
    full = len(pickle.dumps(M["trees"], protocol=5))                                  # the model dictionary exactly as Day 109 returns it
    no_train = len(pickle.dumps(dict(M["trees"], train=None), protocol=5))            # without its training predictions
    def strip(n):                                       # a copy of a tree without the training rows each node keeps
        return {k: (strip(v) if isinstance(v, dict) else v) for k, v in n.items() if k != "idx"}  # every key but idx
    lean = len(pickle.dumps(dict(M["trees"], train=None, trees=[strip(t) for t in M["trees"]["trees"]]), protocol=5))  # pickle without the training predictions or node rows
    print(f"  pickle of Day 109's model as returned: {full} bytes; without its {len(M['trees']['train'])} training "
          f"predictions {no_train}; also without the row numbers every node keeps {lean}")
    print("Actual output from this lesson's run.")
    return A                                                                          # the flat trees


def arrays_and_meta(M, A):                              # everything both models need, as arrays and text
    arrays = dict(net_arrays(M["net"]), **A)                                          # network weights and flat trees
    meta = dict(format_version="1", model="adult-income", net_acts=",".join(M["acts"]), trees_base=repr(float(M["trees"]["base"])),  # metadata: strings only
                trees_lr=repr(float(M["trees"]["lr"])), preproc=json.dumps(M["state"]), trained_by="day174 study A, final step",  # repr(float) keeps every digit
                weights=M["fp"], data=M["data"], run_id=M["F"]["id"])                 # how to use them, and where they came from
    return arrays, meta                                                               # both


def save_as(fmt, path, M, arrays, meta):                # one format
    if fmt == "pickle":                                                               # the objects themselves
        pickle.dump(dict(net=M["net"], acts=M["acts"], trees=M["trees"], state=M["state"]), open(path, "wb"), protocol=5)  # the whole Python objects
    elif fmt == "npz":                                                                # numpy's zip of arrays; metadata as one string array
        np.savez(path, __meta__=np.array(json.dumps(meta)), **{k.replace(".", "__"): v for k, v in arrays.items()})  # one array per name
    elif fmt == "json":                                                               # text: every number written out
        json.dump(dict(meta=meta, arrays={k: dict(dtype=NAMES[v.dtype], shape=list(v.shape), data=v.ravel().tolist())  # every number as text
                                          for k, v in arrays.items()}), open(path, "w"))  # written in one go
    elif fmt == "safetensors":                                                        # today's from-scratch writer
        write_st(path, arrays, meta)                                                  # see THE PARTS
    elif fmt == "safetensors (library)":                                              # the library's writer
        from safetensors.numpy import save_file                                       # imported only here
        save_file(arrays, path, metadata=meta)                                        # the same arrays and metadata


def load_as(fmt, path):                                 # one format back to (arrays, meta); pickle returns its objects instead
    if fmt == "pickle":                                                               # objects
        return pickle.load(open(path, "rb")), None                                    # whatever was pickled
    if fmt == "npz":                                                                  # arrays, never pickled objects
        z = np.load(path, allow_pickle=False)                                         # refuse anything but plain arrays
        return {k.replace("__", "."): z[k] for k in z.files if k != "__meta__"}, json.loads(str(z["__meta__"]))  # arrays and metadata back
    if fmt == "json":                                                                 # text back to arrays
        j = json.load(open(path))                                                     # parse
        return {k: np.array(v["data"], DTYPES[v["dtype"]]).reshape(v["shape"]) for k, v in j["arrays"].items()}, j["meta"]  # lists back to typed arrays
    if fmt == "safetensors":                                                          # today's reader
        return read_st(path)                                                          # see THE PARTS
    from safetensors import safe_open                                                 # the library's reader
    with safe_open(path, "np") as f:                                                  # open the file
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata()                   # its arrays and metadata


FORMATS = ("pickle", "npz", "json", "safetensors", "safetensors (library)")          # the five lossless ways
EXT = {"pickle": ".pkl", "npz": ".npz", "json": ".json", "safetensors": ".safetensors", "safetensors (library)": ".lib.safetensors"}  # file name endings


def predictions(arrays, meta, te):                      # both models' test probabilities, from arrays and metadata alone
    state = json.loads(meta["preproc"]); X = apply_preproc(state, te)                 # the saved preprocessing
    pn = net_prob(net_from(arrays), meta["net_acts"].split(","), X)                   # the network
    pt = d109.sigmoid(predict_flat(arrays, float(meta["trees_base"]), float(meta["trees_lr"]), X.astype(float)))  # the trees
    return pn, pt                                                                     # two arrays of probabilities


def pred_hash(pn, pt):                                  # one short hash of both models' predictions
    return d173.fingerprint(pn, pt)                                                   # Day 173's fingerprint


def same_arrays(a, b):                                  # every array present, same type, same shape, same bits
    return sorted(a) == sorted(b) and all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and a[k].tobytes() == b[k].tobytes()  # same names, types, shapes and bytes
                                          for k in a)  # bytes compared, not values


def timed(f, *args):                                    # median seconds of REPEATS calls
    t = []                                                                            # each call's time
    for _ in range(REPEATS):                                                          # repeated
        t0 = time.perf_counter(); f(*args); t.append(time.perf_counter() - t0)        # one call
    return float(np.median(t))                                                        # the median


def demo_formats(M, arrays, meta, tmp):                 # section 2
    head("2. FIVE FORMATS: SIZE, SAVE TIME, LOAD TIME, AND WHETHER EVERY BIT COMES BACK")  # section 2
    out = {}                                                                          # for the figure
    for fmt in FORMATS:                                                               # each format
        path = os.path.join(tmp, "model" + EXT[fmt])                                  # its file
        ts = timed(save_as, fmt, path, M, arrays, meta); tl = timed(load_as, fmt, path)  # costs
        a, m = load_as(fmt, path)                                                     # one load to check
        if fmt == "pickle":                                                           # objects: compare the weights and the trees' predictions
            ok = (all(np.array_equal(x, y) for (W, b), (V, c) in zip(a["net"], M["net"]) for x, y in ((W, V), (b, c)))  # same weights
                  and np.array_equal(d109.predict_boost(a["trees"], M["D"]["Xt"].astype(float)),  # loaded trees
                                     d109.predict_boost(M["trees"], M["D"]["Xt"].astype(float))))  # and the same tree predictions
        else:                                                                         # arrays and metadata
            ok = same_arrays(a, arrays) and m == meta                                 # every bit and every string
        out[fmt] = dict(size=os.path.getsize(path), save=ts, load=tl, exact=ok)       # record
        print(f"  {fmt:22s} {os.path.getsize(path):>9d} bytes   save {ts * 1000:7.2f} ms   load {tl * 1000:7.2f} ms   exact: {ok}")
    a, m = read_st(os.path.join(tmp, "model" + EXT["safetensors (library)"]))         # the library's file, read by today's reader
    from safetensors.numpy import load_file                                           # and today's file, read by the library
    b = load_file(os.path.join(tmp, "model" + EXT["safetensors"]))                    # the library's reader
    print(f"  today's reader on the library's file: identical {same_arrays(a, arrays) and m == meta}; the library on today's "
          f"file: identical {same_arrays(b, arrays)}")
    print("Actual output from this lesson's run.")
    return out                                                                        # for the figure


def child(fmt, path):                                   # a fresh process: load one file, predict the test file, print a hash
    tr, te = d161.load_adult()                                                        # the raw test file only (no training rows used)
    a, m = load_as(fmt, path)                                                         # load
    if fmt == "pickle":                                                               # the pickled objects
        X = apply_preproc(a["state"], te)                                             # their preprocessing
        pn = net_prob(a["net"], a["acts"], X); pt = d109.sigmoid(d109.predict_boost(a["trees"], X.astype(float)))  # predict
    else:                                                                             # arrays and metadata
        pn, pt = predictions(a, m, te)                                                # see predictions
    print(pred_hash(pn, pt))                                                          # the only output


def demo_fresh(M, arrays, meta, tmp):                   # section 3
    head("3. A FRESH PYTHON PROCESS: LOAD EACH FILE AND PREDICT THE TEST FILE")           # section 3
    X = M["D"]["Xt"]                                                                  # the test file, coded as during training
    pn = net_prob(M["net"], M["acts"], X); pt = d109.sigmoid(d109.predict_boost(M["trees"], X.astype(float)))  # in this process
    ref = pred_hash(pn, pt)                                                           # the reference hash
    print(f"  in the training process: test predictions {ref}; preprocessing rebuilt from the saved state gives the same "
          f"matrix: {np.array_equal(apply_preproc(M['state'], M['te']), X)}; flat trees match Day 109's: "
          f"{np.array_equal(predict_flat(flatten_trees(M['trees']['trees']), M['trees']['base'], RATE, X.astype(float)), d109.predict_boost(M['trees'], X.astype(float)))}")
    for fmt in FORMATS:                                                               # each file
        p = subprocess.run([sys.executable, __file__, "--child", fmt, os.path.join(tmp, "model" + EXT[fmt])],  # run this file again as a child
                           capture_output=True, text=True)                            # a new Python
        h = p.stdout.strip()                                                          # its hash
        print(f"  {fmt:22s} new process: {h}  same: {h == ref}")
    print(f"  network test log loss {float(np.mean(-(M['D']['yt'] * np.log(pn) + (1 - M['D']['yt']) * np.log(1 - pn)))):.4f} "
          f"(Day 174 logged {M['F']['summary']['test_loss']:.4f}); trees {float(np.mean(-(M['D']['yt'] * np.log(pt) + (1 - M['D']['yt']) * np.log(1 - pt)))):.4f}")
    print("Actual output from this lesson's run.")
    return pn, pt                                                                     # for section 4


def demo_lossy(M, arrays, meta, tmp, pn, pt):           # section 4
    head("4. LOSSY SAVING: 16-BIT FLOATS AND ROUNDED TEXT")                               # section 4
    y = M["D"]["yt"]; out = {}                                                        # test labels; results for the figure
    ll = lambda p: float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))         # log loss
    f16 = {k: (v.astype(np.float16) if v.dtype.kind == "f" else v) for k, v in arrays.items()}  # every float array as 16-bit
    path = os.path.join(tmp, "model16.safetensors"); write_st(path, f16, meta)        # saved
    a, m = read_st(path); a = {k: (v.astype(arrays[k].dtype) if v.dtype == np.float16 else v) for k, v in a.items()}  # back to full width
    q = predictions(a, m, M["te"]); out["16-bit floats"] = q                          # their predictions
    print(f"  16-bit floats: {os.path.getsize(path)} bytes against {os.path.getsize(os.path.join(tmp, 'model.safetensors'))}")
    r4 = {k: (np.array([float(f"{x:.4g}") for x in v.ravel()], v.dtype).reshape(v.shape) if v.dtype.kind == "f" else v)  # round every float
          for k, v in arrays.items()}                                                 # every float rounded to 4 significant digits
    path = os.path.join(tmp, "model4.json"); json.dump(dict(meta=meta, arrays={k: dict(dtype=NAMES[v.dtype], shape=list(v.shape),  # save the rounded copy as JSON
                                                         data=v.ravel().tolist()) for k, v in r4.items()}), open(path, "w"))  # saved
    q4 = predictions(*load_as("json", path), M["te"]); out["4 digits"] = q4           # their predictions
    print(f"  4-digit JSON: {os.path.getsize(path)} bytes against {os.path.getsize(os.path.join(tmp, 'model.json'))}")
    for name, (qn, qt) in out.items():                                                # each lossy version
        for model, p0, p1 in (("network", pn, qn), ("trees", pt, qt)):                # each model
            print(f"  {name:13s} {model:7s}: largest probability change {np.abs(p1 - p0).max():.2e}; decisions changed "
                  f"{int(((p1 > 0.5) != (p0 > 0.5)).sum())} of {len(y)}; test log loss {ll(p0):.6f} -> {ll(p1):.6f}")
    thr = arrays["trees.threshold"]; moved = np.abs(r4["trees.threshold"] - thr) > 0  # thresholds the rounding changed
    print(f"  4 digits changed {int(moved.sum())} of {len(thr)} tree thresholds; 16 bits cannot hold {int((f16['trees.threshold'].astype(float) != thr).sum())} of them exactly")
    print("Actual output from this lesson's run.")
    return out                                                                        # for the figure


def demo_extras(M, arrays, meta, tmp, pn, pt):          # section 5
    head("5. WHAT ELSE MUST BE SAVED: PREPROCESSING, A CHECKSUM, AND WHAT A PICKLE CAN DO")  # section 5
    te, y = M["te"], M["D"]["yt"]                                                     # the raw test file; labels
    own = preproc_state(te)                                                           # a common mistake: scaling learned from the data being predicted
    try:                                                                              # its categories come from the test file too
        apply_preproc(own, te) @ arrays["net.0.W"]                                    # into the first layer
    except ValueError as e:                                                           # the shapes disagree
        print(f"  categories learned from the test file: {sum(len(v) for v in own['cat'].values())} category columns "
              f"against {sum(len(v) for v in M['state']['cat'].values())}; the first layer refuses: {e}")
    else:                                                                             # the shapes happened to agree
        print("  categories learned from the test file: the same number of columns, so nothing failed")
    mixed = dict(num=own["num"], cat=M["state"]["cat"])                               # the right categories, the test file's scaling
    q = net_prob(M["net"], M["acts"], apply_preproc(mixed, te))                       # the network on it
    print(f"  scaling learned from the test file, saved categories: largest probability change {np.abs(q - pn).max():.3f}, "
          f"decisions changed {int(((q > 0.5) != (pn > 0.5)).sum())} of {len(y)}, accuracy {np.mean((q > 0.5) == y):.4f} "
          f"against {np.mean((pn > 0.5) == y):.4f}")
    one = {k: v[:1] for k, v in te.items()}                                           # a single request, as a server receives it
    with np.errstate(all="ignore"):                                                   # dividing by a zero spread
        x1 = apply_preproc(preproc_state(one), one)                                   # scaled by its own mean and spread
    print(f"  one request scaled by its own numbers: {int(np.isnan(x1).sum())} of its {x1.shape[1]} values are not numbers "
          f"(a spread of 0); the saved state gives {pn[0]:.4f}")
    save_bundle(BUNDLE, arrays, meta)                                                 # the bundle Day 176 serves
    a, m = load_bundle(BUNDLE)                                                        # checked on reading
    print(f"  {os.path.basename(BUNDLE)}: {os.path.getsize(BUNDLE)} bytes, checksum {m['checksum']}, loads and checks: "
          f"{same_arrays(a, arrays)}")
    bad = os.path.join(tmp, "flipped.safetensors"); raw = bytearray(open(BUNDLE, "rb").read())  # a copy to damage
    i = 8 + struct.unpack("<Q", raw[:8])[0] + 4 * 200 + 3                             # the top byte of the network's 201st first-layer weight
    raw[i] ^= 0x01; open(bad, "wb").write(raw)                                        # one bit flipped
    a2, m2 = read_st(bad); q2 = predictions(a2, m2, te)[0]                            # read without checking
    print(f"  one bit flipped in the data: read without a check it loads, and the largest probability change is "
          f"{np.abs(q2 - pn).max():.2e}; load_bundle: ", end="")
    try:                                                                              # read with the check
        load_bundle(bad)                                                              # should refuse
        print("accepted")
    except ValueError as e:                                                           # refused
        print(f"refused ({e})")
    evil = os.path.join(tmp, "evil.pkl")                                              # a pickle that runs a command when loaded
    open(evil, "wb").write(pickle.dumps(Harmless()))                                  # see Harmless below
    p = subprocess.run([sys.executable, "-c", f"import pickle; pickle.load(open(r'{evil}', 'rb'))"], capture_output=True, text=True)  # load the class-carrying pickle in a new Python
    print(f"  loading a pickle in a new process printed: {p.stdout.strip()!r}; np.load(allow_pickle=False) and safetensors "
          "read only numbers and text")
    print("Actual output from this lesson's run.")


class Harmless:                                         # pickling calls __reduce__; loading calls whatever it returns
    def __reduce__(self):                               # here: print a sentence (a real attack would run any command)
        return (print, ("this line was printed by pickle.load: loading ran code",))     # a function and its arguments


# =============================================================================
# FIGURES
# =============================================================================
def plot_results(R, lossy, pn, pt):                     # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(14, 10)); ax = ax.ravel()                   # two rows of two
    names = list(R); col = ["tab:red", "tab:blue", "tab:orange", "tab:green", "tab:olive"]  # formats and colours
    ax[0].barh(names, [R[n]["size"] / 1024 for n in names], color=col); ax[0].set_xscale("log")  # sizes
    ax[0].set_xlabel("file size, KB (log scale)"); ax[0].set_title("the same two models, five files")  # labels
    for i, n in enumerate(names):                                                     # the numbers on the bars
        ax[0].text(R[n]["size"] / 1024, i, f" {R[n]['size'] / 1024:.0f} KB", va="center", fontsize=9)  # size label
    x = np.arange(len(names))                                                         # bar positions
    ax[1].bar(x - 0.2, [R[n]["save"] * 1000 for n in names], 0.4, label="save", color="0.6")  # save times
    ax[1].bar(x + 0.2, [R[n]["load"] * 1000 for n in names], 0.4, label="load", color="0.2")  # load times
    ax[1].set_xticks(x, [n.replace(" (library)", "\n(library)") for n in names]); ax[1].set_yscale("log")  # labels
    ax[1].set_ylabel(f"milliseconds (median of {REPEATS}, log scale)"); ax[1].legend(); ax[1].set_title("time to save and load")  # labels for the timing panel
    for j, (name, (qn, qt)) in enumerate(lossy.items()):                              # the lossy versions
        a = ax[2 + j]                                                                 # one panel each
        a.hist(np.abs(qn - pn) + 1e-12, bins=np.logspace(-12, 0, 49), alpha=0.6, label="network")  # change per test row
        a.hist(np.abs(qt - pt) + 1e-12, bins=np.logspace(-12, 0, 49), alpha=0.6, label="trees")    # the same for the trees
        a.set_xscale("log"); a.set_xlabel("|probability change| per test row (+1e-12 so 0 can be drawn)")  # axes
        a.set_ylabel("test rows"); a.legend(); a.set_title(f"lossy: {name}")         # labels
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "serialization_results.png"), dpi=110); plt.close(fig)  # save
    print("saved serialization_results.png")


def draw_diagram():                                     # what a safetensors bundle holds
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6)  # a blank canvas
    box = lambda x, y, w, h, t, c: (ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black")),  # draw a box with centred text
                                    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9))  # a labelled box
    box(0.2, 2.3, 1.4, 1.6, "8 bytes\nheader length\n(little-endian)", "#f2f2f2")    # the length
    box(1.6, 2.3, 4.6, 1.6, "JSON header\nname -> dtype, shape, byte range\n__metadata__: preprocessing, activations,\n"  # header box
        "trees' base and rate, provenance, checksum", "#fde9d9")                      # the header
    box(6.2, 2.3, 5.6, 1.6, "raw bytes, one block per array\nnet.0.W  net.0.b  net.1.W ...  trees.feature\n"  # data box
        "trees.threshold  trees.left  trees.right  trees.value", "#dbe9f6")           # the data
    box(0.2, 0.3, 3.6, 1.4, "pickle: Python objects as they are,\nincluding training rows nobody asked for;\n"  # pickle box
        "loading runs code it names", "#f4cccc")                                      # the contrast
    box(4.2, 0.3, 3.6, 1.4, "npz / JSON: arrays or text;\nno code runs; JSON is large and slow", "#fff2cc")  # the middle ground
    box(8.2, 0.3, 3.6, 1.4, "safetensors: only numbers and text,\nread in place, any language\n+ our checksum in the metadata",  # safetensors box
        "#e2f0d9")                                                                    # the choice
    ax.set_title("Day 175: a model file is bytes plus a description of them")         # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "serialization_diagram.png"), dpi=110); plt.close(fig)  # save
    print("saved serialization_diagram.png")


def main():                                             # every section in order
    t0 = time.time()                                                                  # a clock
    tmp = tempfile.mkdtemp(prefix="day175_")                                          # a folder for the comparison files
    try:                                                                              # always remove it at the end
        M = build_models()                                                            # both models and the preprocessing
        A = demo_inside(M)                                                            # 1
        arrays, meta = arrays_and_meta(M, A)                                          # what every array format saves
        R = demo_formats(M, arrays, meta, tmp)                                        # 2
        pn, pt = demo_fresh(M, arrays, meta, tmp)                                     # 3
        lossy = demo_lossy(M, arrays, meta, tmp, pn, pt)                              # 4
        demo_extras(M, arrays, meta, tmp, pn, pt)                                     # 5
        print()
        plot_results(R, lossy, pn, pt)                                                # the figure
        draw_diagram()                                                                # the diagram
    finally:                                                                          # even after an error
        shutil.rmtree(tmp, ignore_errors=True)                                        # delete the temporary files
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                               # the preview
    print("Day 176: a REST endpoint. A small web server, from Python's standard library, that loads")
    print("adult_model_v1.safetensors once and answers prediction requests sent as JSON over HTTP.")


if __name__ == "__main__":                              # only when run directly, not when imported
    if len(sys.argv) > 1 and sys.argv[1] == "--child":                                # a fresh process for section 3
        child(sys.argv[2], sys.argv[3])                                               # load one file and predict
    else:                                                                             # the parent
        main()                                                                        # run everything
