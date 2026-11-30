"""
Day 183: Feature Stores -- a Toy Feature Store, and Why Time Matters

A feature is a number a model reads: a user's average rating so far, a
film's number of ratings. A feature store keeps the code that computes each
feature (a feature view, with a version), and the values it produced, in two
places:

  offline store  every value with the time it became true, for building
                 training sets "as of" any past moment (a point-in-time join)
  online store   only the latest value per entity, for answering a request
                 now, in well under a millisecond

Today's store is about 100 lines on SQLite. The data is MovieLens 100k
(100,000 ratings with timestamps, Week 23): predict whether a user will give
a film 4 or 5 stars, from the user's and the film's ratings before then.

  1. registering and materializing two feature views; the registry refuses
     changed code under an old version
  2. point-in-time joins: what joining "as of" the wrong moment does to the
     offline score and to the score in serving
  3. freshness: the same model served features 1 hour to 30 days old
  4. training/serving skew and latency: the store against features
     recomputed by hand at serving time
  5. Adult's model features in the store, for Day 188's build

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 and 26 used
import collections                                     # collections: defaultdict for running sums
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: a feature view's code hash
import inspect                                         # inspect: the source code of a feature function
import io                                              # io: StringIO, where imported output goes
import json                                            # json: column names and parameters in the registry
import math                                            # math: log1p
import shutil                                          # shutil: removing the temporary folder
import sqlite3                                         # sqlite3: the offline and online stores
import sys                                             # sys: the import path
import tempfile                                        # tempfile: a folder for the stores
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
ROOT = os.path.dirname(HERE)                            # the repository
sys.path.insert(0, HERE)                                # Day 182 lives here
sys.path.insert(0, os.path.join(ROOT, "week-23-recommender-systems"))  # Day 154: the MovieLens loader
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day154_exercise as d154                      # Day 154: load_movielens
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
d161 = d182.d161                                        # Day 161: logistic regression and Adult's columns


# =============================================================================
# THE PARTS (copied unchanged into day183_exercise.py)
# =============================================================================
class FeatureStoreError(Exception):                     # a request the store refuses
    pass                                                                              # nothing more than its message


class FeatureView:                                      # a named, versioned group of features for one kind of entity
    def __init__(self, name, version, columns, fn, params, default):  # fn(*source, **params) yields (entity, time, values)
        self.name, self.version, self.columns = name, version, list(columns)          # what it is called; its outputs
        self.fn, self.params, self.default = fn, dict(params), np.asarray(default, float)  # how it is computed; the cold-start value
        self.key = f"{name}:v{version}"                                               # how the store names it
        text = inspect.getsource(fn) + json.dumps(self.params, sort_keys=True)        # the function's source and its settings
        self.code = hashlib.sha256(text.encode()).hexdigest()[:12]                    # their hash: changes when either changes


class FeatureStore:                                     # an offline store (history) and an online store (latest), in one SQLite file
    def __init__(self, db):                             # db: a file path
        self.db = db; con = sqlite3.connect(db)                                       # opened (created if new)
        with con:                                                                     # one transaction
            con.execute("CREATE TABLE IF NOT EXISTS views (key TEXT PRIMARY KEY, name TEXT, version INTEGER, "  # the registry:
                        "columns TEXT, code TEXT)")                                   # one row per view and version
            con.execute("CREATE TABLE IF NOT EXISTS offline (view TEXT, entity INTEGER, t REAL, vec BLOB)")  # every value, timed
            con.execute("CREATE INDEX IF NOT EXISTS by_time ON offline (view, entity, t)")  # for "latest before t"
            con.execute("CREATE TABLE IF NOT EXISTS online (view TEXT, entity INTEGER, t REAL, vec BLOB, "  # the latest value
                        "PRIMARY KEY (view, entity))")                                # per entity: one row each
        con.close()                                                                   # closed

    def register(self, view):                           # record a view; refuse changed code under an existing version
        con = sqlite3.connect(self.db)                                                # opened
        try:                                                                          # always close
            old = con.execute("SELECT code FROM views WHERE key = ?", (view.key,)).fetchone()  # this version, if known
            if old and old[0] != view.code:                                           # same name and version, different code
                raise FeatureStoreError(f"{view.key}: code changed ({old[0]} -> {view.code}); "  # values on disk came
                                        f"register it as version {view.version + 1}")  # from the old code
            with con:                                                                 # one transaction
                con.execute("INSERT OR IGNORE INTO views VALUES (?, ?, ?, ?, ?)",     # new: recorded; known: unchanged
                            (view.key, view.name, view.version, json.dumps(view.columns), view.code))  # its row
        finally:                                                                      # in every case
            con.close()                                                               # closed

    def materialize(self, view, *source):               # compute a registered view over its source; write both stores
        con = sqlite3.connect(self.db)                                                # opened
        try:                                                                          # always close
            known = con.execute("SELECT 1 FROM views WHERE key = ? AND code = ?", (view.key, view.code)).fetchone()  # registered?
            if not known:                                                             # this code is not in the registry
                raise FeatureStoreError(f"{view.key}: not registered with this code")  # only known code writes values
            rows = [(view.key, e, t, np.asarray(v, float).tobytes())                 # each value as raw float64 bytes
                    for e, t, v in view.fn(*source, **view.params)]                   # from the view's own code
            with con:                                                                 # one transaction: all or nothing
                con.executemany("INSERT INTO offline VALUES (?, ?, ?, ?)", rows)      # the history
                con.executemany("INSERT INTO online VALUES (?, ?, ?, ?) ON CONFLICT (view, entity) DO UPDATE SET "  # an upsert
                                "t = excluded.t, vec = excluded.vec WHERE excluded.t >= online.t", rows)  # keeps the latest
            return len(rows)                                                          # values written
        finally:                                                                      # in every case
            con.close()                                                               # closed

    def historical(self, view, entities, times, strict=True):  # point-in-time join: each entity's values as of each time
        op = "<" if strict else "<="                                                  # strictly before, or at the same moment too
        con = sqlite3.connect(self.db)                                                # opened
        try:                                                                          # always close
            con.execute("CREATE TEMP TABLE req (i INTEGER, e INTEGER, t REAL)")       # the requests, as a table
            con.executemany("INSERT INTO req VALUES (?, ?, ?)",                      # every request,
                            zip(range(len(times)), map(int, entities), map(float, times)))  # numbered
            q = (f"SELECT (SELECT vec FROM offline o WHERE o.view = ? AND o.entity = r.e AND o.t {op} r.t "  # for each request,
                 "ORDER BY o.t DESC, o.rowid DESC LIMIT 1) FROM req r ORDER BY r.i")  # the last value written before its time
            out = [v for (v,) in con.execute(q, (view.key,))]                         # one blob (or None) per request
        finally:                                                                      # in every case
            con.close()                                                               # closed (the temp table goes with it)
        return np.array([np.frombuffer(v) if v is not None else view.default for v in out])  # none yet: the cold-start value

    def online(self, view, entities):                   # the latest values, for serving now
        con = sqlite3.connect(self.db)                                                # opened
        try:                                                                          # always close
            q = "SELECT vec FROM online WHERE view = ? AND entity = ?"                 # a primary-key lookup
            got = [con.execute(q, (view.key, int(e))).fetchone() for e in entities]   # one per entity
        finally:                                                                      # in every case
            con.close()                                                               # closed
        return np.array([np.frombuffer(g[0]) if g else view.default for g in got])    # unknown entity: the cold-start value


def running_mean(keys, stars, times, prior, k):         # after each rating: the entity's smoothed mean rating and log(1 + count)
    s, n = collections.defaultdict(float), collections.defaultdict(int)               # running sums and counts
    for j in np.argsort(times, kind="stable"):                                        # ratings in time order (file order on ties)
        e = int(keys[j]); s[e] += stars[j]; n[e] += 1                                 # this entity's totals, this rating included
        yield e, float(times[j]), [(s[e] + k * prior) / (n[e] + k), math.log1p(n[e])]  # its values from this moment on


# =============================================================================
# THE LESSON
# =============================================================================
PRIOR, K = 3.5, 5                                       # smoothing: a mean of 3.5 stars counted as 5 ratings; fixed before any run


def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def views(k=K, version=1):                              # the two feature views: the user's ratings and the film's
    pr = dict(prior=PRIOR, k=k)                                                       # the smoothing settings
    u = FeatureView("user_stars", version, ["user_mean", "user_log_count"], running_mean, pr, [PRIOR, 0.0])  # per user
    f = FeatureView("film_stars", version, ["film_mean", "film_log_count"], running_mean, pr, [PRIOR, 0.0])  # per film
    return u, f                                                                       # same code, different source


def auc(y, p):                                          # area under the ROC curve, from ranks (ties averaged)
    o = np.argsort(p, kind="stable"); r = np.empty(len(p))                           # the order of the scores
    _, first, cnt = np.unique(p[o], return_index=True, return_counts=True)            # groups of equal scores, in order
    r[o] = np.repeat(first + (cnt + 1) / 2, cnt)                                      # each group's average rank (from 1)
    n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))  # Mann-Whitney


def fit_eval(Xtr, ytr, tests):                          # logistic regression on 4 features; scores on one or more test sets
    mu, sd = Xtr.mean(0), Xtr.std(0); w, _ = d161.fit_logistic((Xtr - mu) / sd, ytr)  # standardised with training statistics
    out = []                                                                          # (accuracy, log loss, AUC) per test set
    for X, y in tests:                                                                # each test set
        p = np.clip(d161.predict_logistic(w, (X - mu) / sd), 1e-12, 1 - 1e-12)        # probabilities
        ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))                       # log loss
        out.append((((p > 0.5) == y).mean(), ll, auc(y, p)))                         # accuracy, log loss, AUC
    return w, (mu, sd), out                                                           # the model and its scores


def setup(tmp):                                         # MovieLens, the store, both views materialized
    u, f, r, t = d154.load_movielens()                                                # 100,000 ratings
    y = (r >= 4).astype(float)                                                        # the label: 4 or 5 stars
    cut = np.quantile(t, 0.8); tr = t < cut                                           # the first 80% of time trains; the rest tests
    st = FeatureStore(os.path.join(tmp, "features.db")); uv, fv = views()             # an empty store; two views
    return dict(u=u, f=f, r=r, t=t, y=y, tr=tr, te=~tr, cut=cut, st=st, uv=uv, fv=fv)  # everything the sections use


def join(D, strict=True, lag=0.0, latest=False):        # the 4 features of every rating, joined one way
    st, uv, fv = D["st"], D["uv"], D["fv"]                                            # the store and its views
    if latest:                                                                        # the online store's values: the end of the data
        return np.hstack([st.online(uv, D["u"]), st.online(fv, D["f"])])              # same for every rating of an entity
    at = D["t"] - lag                                                                 # the moment each rating's features are read
    return np.hstack([st.historical(uv, D["u"], at, strict), st.historical(fv, D["f"], at, strict)])  # user's, then film's


def demo_materialize(D, tmp):                           # section 1
    head("1. REGISTERING AND MATERIALIZING TWO FEATURE VIEWS")                        # banner
    st, uv, fv = D["st"], D["uv"], D["fv"]                                            # the store and its views
    for v, keys in ((uv, D["u"]), (fv, D["f"])):                                      # each view and its entity column
        st.register(v); t0 = time.perf_counter()                                      # recorded in the registry
        n = st.materialize(v, keys, D["r"], D["t"])                                   # computed and written
        print(f"{v.key}: code {v.code}, {n:,} values for {len(np.unique(keys)):,} entities in {time.perf_counter() - t0:.2f} s")
    same = np.array_equal(st.online(uv, D["u"][:500]), st.historical(uv, D["u"][:500], np.full(500, np.inf)))  # latest = last before infinity
    con = sqlite3.connect(st.db); n_on = con.execute("SELECT COUNT(*) FROM online").fetchone()[0]; con.close()  # online rows
    print(f"online rows {n_on:,} (one per user and per film); online equals the last offline value: {same}; "
          f"database {os.path.getsize(st.db) / 2 ** 20:.1f} MB")
    try:                                                                              # the smoothing changed, version not bumped
        st.register(views(k=20)[0])                                                   # same name and version, new code
    except FeatureStoreError as e:                                                    # refused
        print(f"register user_stars v1 with k=20: refused: {e}")
    st.register(views(k=20, version=2)[0])                                            # as a new version it is accepted
    con = sqlite3.connect(st.db); reg = con.execute("SELECT key, code FROM views ORDER BY key").fetchall(); con.close()  # the registry
    print(f"registry now: {reg}")
    ties = sum(c - 1 for c in collections.Counter(zip(D["u"].tolist(), D["t"].tolist())).values())  # same user, same second
    print(f"ratings that share their second with an earlier rating by the same user: {ties:,} of {len(D['t']):,}")


def demo_leakage(D):                                    # section 2
    head("2. POINT-IN-TIME JOINS: WHICH VALUES MAY A TRAINING ROW SEE?")              # banner
    tr, te, y = D["tr"], D["te"], D["y"]                                              # the split by time; labels
    print(f"train: ratings before {time.strftime('%Y-%m-%d', time.gmtime(D['cut']))} ({tr.sum():,}); test: after ({te.sum():,}); "
          f"share with 4+ stars: train {y[tr].mean():.4f}, test {y[te].mean():.4f}")
    honest = join(D)                                                                  # strictly before each rating: what serving knows
    out = {}                                                                          # join -> scores
    for name, X in (("strictly before (t' < t)", honest), ("same second too (t' <= t)", join(D, strict=False)),  # three
                    ("latest values (end of data)", join(D, latest=True))):          # three ways to join
        _, _, sc = fit_eval(X[tr], y[tr], [(X[te], y[te]), (honest[te], y[te])])      # trained on that join; scored two ways
        out[name] = sc                                                                # kept
        print(f"{name:<29} offline test: acc {sc[0][0]:.4f}, log loss {sc[0][1]:.4f}, AUC {sc[0][2]:.4f}  |  "
              f"served honest features: acc {sc[1][0]:.4f}, log loss {sc[1][1]:.4f}, AUC {sc[1][2]:.4f}")
    base = -(y[te].mean() * np.log(y[tr].mean()) + (1 - y[te].mean()) * np.log(1 - y[tr].mean()))  # always the training share
    print(f"no features (training share {y[tr].mean():.4f} for everyone): test log loss {base:.4f}, accuracy {(y[te] == 1).mean():.4f}")
    return honest, out                                                                # for later sections and the figure


def demo_freshness(D, honest):                          # section 3
    head("3. FRESHNESS: THE SAME MODEL, SERVED OLDER FEATURES")                       # banner
    tr, te, y = D["tr"], D["te"], D["y"]                                              # split; labels
    w, (mu, sd), _ = fit_eval(honest[tr], y[tr], [])                                  # trained on fresh, honest features
    out = []                                                                          # (lag, scores)
    lags = ((0, "fresh"), (3600, "1 hour old"), (86400, "1 day old"), (7 * 86400, "7 days old"), (30 * 86400, "30 days old"))  # ages
    for lag, name in lags:                                                            # each age of the features, in seconds
        X = honest if lag == 0 else join(D, lag=lag)                                  # each rating's features as of lag seconds earlier
        p = np.clip(d161.predict_logistic(w, (X[te] - mu) / sd), 1e-12, 1 - 1e-12)    # served
        ll = -np.mean(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p)); acc = ((p > 0.5) == y[te]).mean()  # scored
        cold = (X[te][:, 1] == 0).mean()                                              # share of test ratings with no user history yet
        out.append((name, acc, ll, auc(y[te], p), cold))                              # kept
        print(f"{name:<12} acc {acc:.4f}  log loss {ll:.4f}  AUC {out[-1][3]:.4f}  users with no history yet {cold:.3f}")
    return out                                                                        # for the figure


def by_hand(u, f, t, D):                                # features recomputed at serving time from raw ratings: a second implementation
    mu = D["u"] == u; mf = D["f"] == f                                                # this user's and this film's ratings
    pu = mu & (D["t"] < t); pf = mf & (D["t"] < t)                                    # the ones before now
    um = D["r"][pu].mean() if pu.any() else PRIOR                                     # plain mean: the smoothing was not copied over
    fm = D["r"][pf].mean() if pf.any() else PRIOR                                     # the same for the film
    return [um, math.log1p(pu.sum()), fm, math.log1p(pf.sum())]                       # in the store's order


def demo_skew(D, honest):                               # section 4
    head("4. TRAINING/SERVING SKEW AND LATENCY")                                      # banner
    tr, te, y, st = D["tr"], D["te"], D["y"], D["st"]                                 # split; labels; store
    w, (mu, sd), _ = fit_eval(honest[tr], y[tr], [])                                  # the model trained from the store
    idx = np.flatnonzero(te)[np.random.RandomState(0).permutation(te.sum())[:2000]]   # 2,000 test ratings, drawn once
    hand = np.array([by_hand(D["u"][i], D["f"][i], D["t"][i], D) for i in idx])       # recomputed by hand
    store = honest[idx]                                                               # what the store gives for the same moments
    diff = np.abs(hand - store).max(1)                                                # largest difference per request
    ph, ps = (d161.predict_logistic(w, (X - mu) / sd) for X in (hand, store))         # the model's answers both ways
    print(f"2,000 test requests: feature vectors differing {(diff > 1e-9).mean():.3f}, largest difference {diff.max():.3f} stars; "
          f"decisions changed {((ph > 0.5) != (ps > 0.5)).mean():.3f}")
    print(f"accuracy on these requests: features from the store {((ps > 0.5) == y[idx]).mean():.4f}, "
          f"recomputed by hand {((ph > 0.5) == y[idx]).mean():.4f}")
    lat = {}                                                                          # way -> per-request seconds
    con = sqlite3.connect(st.db)                                                      # one open connection, as a server would keep
    q = "SELECT vec FROM online WHERE view = ? AND entity = ?"                        # a primary-key lookup
    look = lambda i: [con.execute(q, (v.key, int(D[c][i]))).fetchone() for v, c in ((D["uv"], "u"), (D["fv"], "f"))]  # store
    redo = lambda i: by_hand(D["u"][i], D["f"][i], D["t"][i], D)                      # by hand
    for name, fn in (("online store (2 lookups)", look), ("recompute from raw ratings", redo)):  # two ways
        ts = []                                                                       # timings
        for i in idx[:500]:                                                           # 500 requests
            t0 = time.perf_counter(); fn(i); ts.append(time.perf_counter() - t0)      # one request
        lat[name] = np.median(ts)                                                     # the median
        print(f"{name:<27} median {lat[name] * 1e6:8.1f} microseconds per request")
    con.close()                                                                       # closed
    t0 = time.perf_counter(); join(D); dt = time.perf_counter() - t0                  # a whole training set, point in time
    print(f"point-in-time join of all {len(D['t']):,} ratings (2 views): {dt:.2f} s, {len(D['t']) / dt:,.0f} rows a second")
    return (hand, store), lat                                                         # for the figure


def adult_view_fn(cols, ref):                           # Day 161's 87 model columns for each Adult row, scaled with the fitting rows
    X = d161.onehot_matrix(cols, ref)                                                 # numbers standardised, categories one-hot
    for e in range(len(X)):                                                           # each row
        yield e, 0.0, X[e]                                                            # entity = row number; time 0 (no timestamps)


def demo_adult(tmp):                                    # section 5
    head("5. ADULT'S MODEL FEATURES IN THE STORE (FOR DAY 188)")                      # banner
    db = os.path.join(tmp, "adult.db"); d182.Pipeline(db).run(os.path.join(d161.DATA, "adult.data"))  # Day 182's pipeline
    cols = d182.read_table(db)                                                        # the 30,162 training rows, from its table
    fit, val = d161.split_rows(len(cols["y"]))                                        # Week 24's split
    ref = {c: cols[c][fit] for c in cols}                                             # scaling statistics from the fitting rows only
    st = FeatureStore(os.path.join(tmp, "adult_features.db"))                         # a store
    v = FeatureView("adult_onehot", 1, [f"x{j}" for j in range(87)], adult_view_fn, {}, np.zeros(87))  # the view
    st.register(v); t0 = time.perf_counter(); n = st.materialize(v, cols, ref); dt = time.perf_counter() - t0  # written
    direct = d161.onehot_matrix(cols, ref)                                            # the same columns computed directly
    got = st.online(v, np.arange(len(cols["y"])))                                     # read back from the online store
    w, _ = d161.fit_logistic(got[fit], cols["y"][fit])                                # Day 161's model, trained from the store
    p = d161.predict_logistic(w, got[val]); acc = ((p > 0.5) == cols["y"][val]).mean()  # validation accuracy
    print(f"{v.key}: {n:,} rows x {got.shape[1]} columns in {dt:.2f} s; store equals direct computation: "
          f"{np.array_equal(got, direct)}; validation accuracy {acc:.4f}")
    return acc                                                                        # for the summary


def plot_results(leak, fresh, skew, lat):               # four panels; skew = (by hand, store) features
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]; names = list(leak); x = np.arange(len(names))                       # panel 1: leakage
    a.bar(x - 0.2, [leak[n][0][2] for n in names], 0.4, label="offline test (same join)", color="#dd8452")  # what offline shows
    a.bar(x + 0.2, [leak[n][1][2] for n in names], 0.4, label="served honest features", color="#4a7bb7")  # what serving gets
    for j, n in enumerate(names):                                                     # each join
        for dx, s in ((-0.2, leak[n][0][2]), (0.2, leak[n][1][2])):                   # both bars
            a.text(j + dx, s + 0.005, f"{s:.3f}", ha="center", fontsize=8.5)          # the value
    a.set_xticks(x); a.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8.5); a.set_ylim(0.5, 1.0)  # labels
    a.set_ylabel("test AUC"); a.legend(fontsize=8.5, loc="upper left")              # labels
    a.set_title("2. Training rows joined three ways", fontsize=10)                    # title
    a = ax[0, 1]                                                                      # panel 2: freshness
    a.plot(range(len(fresh)), [r[2] for r in fresh], "o-", color="#4a7bb7")           # log loss by age of features
    for j, r in enumerate(fresh):                                                     # each point
        a.text(j, r[2] + 0.0008, f"{r[2]:.4f}", ha="center", fontsize=8.5)            # its value
    a.set_xticks(range(len(fresh))); a.set_xticklabels([r[0] for r in fresh], fontsize=8.5)  # lags
    a.set_ylabel("test log loss"); a.set_title("3. The same model served older features", fontsize=10)  # labels
    a = ax[1, 0]; lab = list(lat)                                                     # panel 3: latency
    a.bar(range(len(lab)), [lat[k] * 1e6 for k in lab], color=["#4a7bb7", "#c44e52"])  # microseconds
    for j, k in enumerate(lab):                                                       # each bar
        a.text(j, lat[k] * 1e6 * 1.1, f"{lat[k] * 1e6:.1f} us", ha="center", fontsize=9)  # its value
    a.set_yscale("log"); a.set_xticks(range(len(lab))); a.set_xticklabels(lab, fontsize=9)  # a log scale
    a.set_ylim(min(lat.values()) * 1e6 / 2, max(lat.values()) * 1e6 * 3)               # room for the labels
    a.set_ylabel("median per request (microseconds)"); a.set_title("4. Serving latency", fontsize=10)  # labels
    a = ax[1, 1]; hand, store = skew                                                  # panel 4: skew
    a.scatter(store[:, 0], hand[:, 0], s=6, alpha=0.4, color="#c44e52")              # the user's mean rating, both ways
    a.plot([1, 5], [1, 5], color="#555555", lw=1, label="the same value")             # where they would agree
    a.set_xlabel("user mean from the store (as in training)"); a.set_ylabel("user mean recomputed by hand")  # axes
    a.legend(fontsize=8.5); a.set_title("4. Training/serving skew on 2,000 test requests", fontsize=10)  # title
    fig.suptitle("Day 183: a toy feature store on MovieLens 100k", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "feature_store_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # the store's parts
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.4); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.0, 2.2, 1.4, "raw events\n(ratings with\ntimestamps)", "#dbe8f5")      # source
    box(3.0, 2.0, 2.4, 1.4, "feature view\nname, version,\ncode hash, params", "#fff1cc")  # definition
    box(3.0, 4.0, 2.4, 1.0, "registry: refuses\nchanged code", "#fff1cc")             # registry
    box(6.0, 3.4, 2.6, 1.4, "offline store\nevery value with the\ntime it became true", "#e3f1dc")  # offline
    box(6.0, 0.6, 2.6, 1.4, "online store\nlatest value per\nentity", "#e3f1dc")      # online
    box(9.2, 3.4, 2.4, 1.4, "point-in-time join\nlast value strictly\nbefore each row", "#f5dbdb")  # join
    box(9.2, 0.6, 2.4, 1.4, "lookup by key\nat request time", "#f5dbdb")              # lookup
    box(12.0, 3.4, 1.8, 1.4, "training\nset", "#dbe8f5")                              # training
    box(12.0, 0.6, 1.8, 1.4, "model\nserving", "#dbe8f5")                             # serving
    arrow(2.4, 2.7, 3.0, 2.7); arrow(4.2, 3.4, 4.2, 4.0); arrow(5.4, 2.9, 6.0, 3.8); arrow(5.4, 2.5, 6.0, 1.6)  # into the stores
    arrow(8.6, 4.1, 9.2, 4.1); arrow(8.6, 1.3, 9.2, 1.3); arrow(11.6, 4.1, 12.0, 4.1); arrow(11.6, 1.3, 12.0, 1.3)  # out of them
    ax.set_title("Day 183: one definition, two stores -- history for training, latest for serving", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "feature_store_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # the whole run's clock
    tmp = tempfile.mkdtemp()                                                          # the stores, removed at the end
    try:                                                                              # always tidy up
        D = setup(tmp)                                                                # data, store, views
        demo_materialize(D, tmp)                                                      # section 1
        honest, leak = demo_leakage(D)                                                # section 2
        fresh = demo_freshness(D, honest)                                             # section 3
        skew, lat = demo_skew(D, honest)                                              # section 4
        demo_adult(tmp)                                                               # section 5
    finally:                                                                          # in every case
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed
    plot_results(leak, fresh, skew, lat); draw_diagram()                              # the figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # the whole run


if __name__ == "__main__":  # run every section
    main()                  # in order
