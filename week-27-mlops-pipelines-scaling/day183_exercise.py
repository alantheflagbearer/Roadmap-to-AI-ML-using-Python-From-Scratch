"""
Day 183 Exercise -- Feature Stores

The second of Week 27's parts for Day 188's build: a toy feature store on
SQLite, with a registry of versioned feature views, an offline store (every
value with its time) and an online store (the latest value per entity).

    FeatureStoreError                       a request the store refuses
    FeatureView(name, version, columns,     a named, versioned group of features; fn(*source, **params)
                fn, params, default)        yields (entity, time, values); default is the cold-start value
    FeatureStore(db)                        .register(view)       refuses changed code under an old version
                                            .materialize(view, *source)   writes both stores in one transaction
                                            .historical(view, entities, times, strict)   point-in-time join
                                            .online(view, entities)       the latest values, for serving
    running_mean(keys, stars, times,        after each rating: an entity's smoothed mean and log(1 + count)
                 prior, k)

Checked by hand: one user with three ratings (4 stars at time 10; 2 and 5
stars at time 20), read as of times 5, 20 and 30, strictly and inclusively,
and from the online store; a view registered twice with different settings;
a view materialized without being registered.
"""
import os                                              # os: paths
import collections                                     # collections: defaultdict for running sums
import hashlib                                         # hashlib: a feature view's code hash
import inspect                                         # inspect: the source code of a feature function
import json                                            # json: column names and parameters in the registry
import math                                            # math: log1p
import shutil                                          # shutil: removing the temporary folder
import sqlite3                                         # sqlite3: the offline and online stores
import tempfile                                        # tempfile: a folder for the hand checks

import numpy as np                                     # numpy: feature vectors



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


def hand_check():                                       # small cases worked out on paper
    tmp = tempfile.mkdtemp()                                                          # a folder for the store
    try:                                                                              # always tidy up
        st = FeatureStore(os.path.join(tmp, "f.db"))                                  # an empty store
        v = FeatureView("user_stars", 1, ["mean", "log_count"], running_mean, dict(prior=3.5, k=5), [3.5, 0.0])  # the view
        try:                                                                          # not registered yet
            st.materialize(v, [7], [4.0], [10.0])                                     # refused
        except FeatureStoreError as e:                                                # as it should be
            print(f"materialize before register: refused ({e})")
        st.register(v); n = st.materialize(v, [7, 7, 7], [4.0, 2.0, 5.0], [10.0, 20.0, 20.0])  # user 7: 4 stars, then 2 and 5
        h = st.historical(v, [7, 7, 7], [5.0, 20.0, 30.0])                            # strictly before 5, 20 and 30
        i = st.historical(v, [7], [20.0], strict=False)                               # at 20, the same moment included
        print(f"values written {n}; as of 5: {h[0].round(4).tolist()} (by hand the default [3.5, 0.0])")
        print(f"strictly before 20: {h[1].round(4).tolist()} (by hand (4 + 5 * 3.5) / 6 = 3.5833, log 2 = 0.6931)")
        print(f"at 20 inclusive: {i[0].round(4).tolist()} and before 30: {h[2].round(4).tolist()} "
              f"(by hand (11 + 17.5) / 8 = 3.5625, log 4 = 1.3863, both)")
        print(f"online: {st.online(v, [7, 8]).round(4).tolist()} (by hand user 7's latest, and the default for unknown user 8)")
        try:                                                                          # the smoothing changed, version not
            v20 = FeatureView("user_stars", 1, ["mean", "log_count"], running_mean, dict(prior=3.5, k=20), [3.5, 0.0])  # k = 20
            st.register(v20)                                                          # under version 1 again
        except FeatureStoreError as e:                                                # refused
            print(f"same version, k=20: refused ({str(e).split(';')[0]})")
    finally:                                                                          # in every case
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
