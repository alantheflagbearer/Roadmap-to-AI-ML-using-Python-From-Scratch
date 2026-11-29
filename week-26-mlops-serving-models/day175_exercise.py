"""
Day 175 Exercise -- Saving and Loading Models

The first of Week 26's parts for Day 181's served model.

    write_st(path, arrays, meta)     a safetensors file from scratch: an 8-byte length,
                                     a JSON header, then every array's raw bytes
    read_st(path)                    read it back: (arrays, metadata)
    net_arrays(net) / net_from(a)    Day 126's network as named arrays, and back
    flatten_trees(trees)             Day 109's nested trees as flat arrays
    predict_flat(A, base, lr, X)     Day 109's predictions from those flat arrays
    preproc_state(ref)               the numbers Day 161's coding learns from its rows
    apply_preproc(state, d)          that coding, from the saved numbers alone
    checksum(arrays)                 a hash of every array's name, type, shape and bytes
    save_bundle / load_bundle        a safetensors file that carries its checksum,
                                     and a loader that refuses a file whose arrays changed

Checked by hand in a temporary folder: a file's exact byte layout and a
round trip of four number types; a two-layer network and two small trees
saved and rebuilt, with predictions worked out by hand; the coding of a
four-row table rebuilt from its saved numbers and compared with Day 161's;
and a bundle refused after one bit of it is flipped.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: the checksum's name hash
import io                                              # io: StringIO, where that output goes
import json                                            # json: the header
import os                                              # os: paths
import struct                                          # struct: the 8-byte header length
import sys                                             # sys: path, to import Days 161 and 173

import numpy as np                                     # numpy: every array operation below is built on this

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository
for w in ("week-24-model-evaluation-statistics", "week-25-hyperparameter-tuning-experimentation"):  # Day 161 and Day 173
    sys.path.insert(0, os.path.join(ROOT, w))                                         # on the import path
with contextlib.redirect_stdout(io.StringIO()):         # their exercises print their checks when imported
    import day161_exercise as d161                      # Day 161: NUM, CAT, onehot_matrix
    import day173_exercise as d173                      # Day 173: fingerprint

DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I32": np.int32, "I64": np.int64}  # safetensors' names
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}     # and back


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


if __name__ == "__main__":  # the hand checks run only when this file is run directly
    import shutil                                                                     # shutil: removing the folder at the end
    import tempfile                                                                   # a throwaway folder
    tmp = tempfile.mkdtemp(); p = os.path.join(tmp, "one.safetensors")               # one small file
    write_st(p, {"x": np.array([1.0], np.float32)}, {"note": "hi"})                   # one float32 number
    raw = open(p, "rb").read(); n = struct.unpack("<Q", raw[:8])[0]                   # the bytes; the header length
    print(f"one float32 1.0: header {n} bytes (a multiple of 8: {n % 8 == 0}), file {len(raw)} bytes = 8 + {n} + 4: "
          f"{len(raw) == 8 + n + 4}; last four bytes {raw[-4:].hex()} (by hand 0000803f: 1.0 in float32, little-endian)")
    A = {"a": np.arange(6, dtype=np.float64).reshape(2, 3), "b": np.array([-1, 2], np.int32),  # float64 and int32
         "c": np.array([0.1], np.float16), "d": np.array([[1.5]], np.float32)}       # four types, three shapes
    write_st(p, A, {"rows": 3}); B, m = read_st(p)                                     # round trip
    same = all(A[k].dtype == B[k].dtype and A[k].shape == B[k].shape and A[k].tobytes() == B[k].tobytes() for k in A)  # bit for bit
    print(f"four types back bit for bit: {same}; metadata {m} (by hand True; 3 comes back as the text '3')")
    net = [(np.ones((2, 3), np.float32), np.zeros(3, np.float32)), (np.full((3, 1), 2, np.float32), np.ones(1, np.float32))]  # two layers
    back = net_from(net_arrays(net))                                                  # names and back
    print(f"network names {sorted(net_arrays(net))}; rebuilt equal: "
          f"{all(np.array_equal(x, y) for (W, b), (V, c) in zip(net, back) for x, y in ((W, V), (b, c)))} (by hand True)")
    trees = [{"feature": 0, "threshold": 0.5, "left": {"value": -1.0}, "right": {"value": 1.0}}, {"value": 2.0}]  # a stump; a leaf
    F = flatten_trees(trees)                                                          # flat
    X = np.array([[0.0], [1.0]])                                                      # one row left of 0.5, one right
    print(f"two trees flat: features {F['trees.feature'].tolist()}, roots {F['trees.start'].tolist()}; predictions "
          f"{predict_flat(F, 0.1, 0.5, X).tolist()} (by hand [0, -1, -1, -1], [0, 3]; 0.1 + 0.5 x (-1 + 2) = 0.6, "
          f"0.1 + 0.5 x (1 + 2) = 1.6)")
    ref = {"age": np.array([20, 30, 40, 50]), "education-num": np.array([9, 10, 13, 16]),  # two number columns
           "capital-gain": np.array([0, 0, 0, 1000]), "capital-loss": np.array([0, 0, 50, 0]),
           "hours-per-week": np.array([40, 40, 50, 60])}                              # four rows of numbers
    ref.update({c: np.array(["a", "b", "a", "c"]) for c in d161.CAT})                 # and three categories in each column
    st = json.loads(json.dumps(preproc_state(ref)))                                   # saved as text and read back
    same = np.array_equal(apply_preproc(st, ref), d161.onehot_matrix(ref, ref).astype(np.float32))  # against Day 161
    new = {k: v[:1].copy() for k, v in ref.items()}; new["sex"] = np.array(["z"])     # one row with a category never seen
    row = apply_preproc(st, new)                                                      # coded from the saved state
    print(f"coding from the saved state: {apply_preproc(st, ref).shape[1]} columns, equal to Day 161's: {same}; age mean "
          f"{st['num']['age'][1]}, spread {st['num']['age'][2]:.4f}; an unseen 'sex' codes as {row[0, -6:-3].tolist()} "
          f"(by hand 5 + 7 x 3 = 26 columns, True, 35.0, 11.1803, [0, 0, 0])")
    save_bundle(p, A, {"model": "toy"}); ok = load_bundle(p)[1]["checksum"]           # saved with a checksum, loaded
    raw = bytearray(open(p, "rb").read()); raw[-1] ^= 1; open(p, "wb").write(bytes(raw))  # one bit flipped in the last array
    try:                                                                              # loading the damaged file
        load_bundle(p); verdict = "loaded"                                            # should not happen
    except ValueError:                                                                # the checksum caught it
        verdict = "refused"                                                           # as it should
    print(f"bundle checksum {ok}; after one flipped bit: {verdict}; read without the check, the last value "
          f"{read_st(p)[0]['d'].tolist()} (by hand refused; 1.5 is 3fc00000, its top byte 3f becomes 3e: 3ec00000 = 0.375)")
    shutil.rmtree(tmp)                                                                # tidy up
