"""
Day 223: Knowledge Graphs, and Week 32's Build

A KNOWLEDGE GRAPH stores facts as TRIPLES (subject, relation, object), such
as (film/50, genre, Sci-Fi): a graph whose links have names. Today builds a
small triple store on MovieLens, asks it questions with several steps, lets
rules add facts, and then lets the whole week work on its real weakness:
facts that are missing.

  1. facts as triples, and three sorted indexes
  2. questions with several steps, checked against SQLite
  3. rules: always true, and usually true
  4. TransE: relations as arrows between vectors
  5. the week's build: filling in 410 hidden genres
  6. what the store can answer afterwards

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep imported scripts quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sqlite3                                         # sqlite3: a real database, only to check our answers
import sys                                             # sys: the import path
import time                                            # time: timings
from concurrent.futures import ProcessPoolExecutor     # several trainings side by side

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one BLAS thread per process (set before NumPy loads)
import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, "..", "week-23-recommender-systems"))  # this week's parts, and Week 23's
with contextlib.redirect_stdout(io.StringIO()):         # these print their checks when imported
    import day154_exercise as d154                      # Day 154: MovieLens
import day217_exercise as d217                          # Day 217: film_graph, GENRES
import day219_exercise as d219                          # Day 219: walks, skipgram_pairs, sgns, fit_softmax
import day220_exercise as d220                          # Day 220: norm_graph, film_features, train_gcn, forward
import day222_exercise as d222                          # Day 222: half_graph

SPLITS, FOLDS, GOAL = 5, 4, 0.90                        # hidden sets; parts of the known films for choosing; how reliable an added fact must be
RELATIONS = ("watched", "genre", "decade", "similar_to")  # what TransE learns from
MODELS = ("most common genre", "neighbour vote", "DeepWalk", "GCN", "mean of these three", "TransE")  # who fills in genres


# =============================================================================
# THE PARTS
# =============================================================================
class Triples:                                          # facts (subject, relation, object), found quickly from any side
    ORDERS, N = ((0, 1, 2), (1, 2, 0), (2, 0, 1)), 1 << 20                            # sorted by s-r-o, by r-o-s, by o-s-r; room for a million names

    def __init__(self, rows=()):                                                      # rows: triples of strings
        self.names, self.code, self.keys = [], {}, [np.zeros(0, np.int64)] * 3; self.add(rows)  # number -> name; name -> number; three indexes

    def num(self, name):                                                              # the number of a name, a new one if needed
        if name not in self.code:                                                     # first time seen
            self.code[name] = len(self.names); self.names.append(name)                # next number
        return self.code[name]                                                        # a small int

    def add(self, rows):                                                              # new facts (known ones are ignored); returns how many were new
        old = len(self); T = np.array([[self.num(x) for x in r] for r in rows], np.int64).reshape(-1, 3)  # names to numbers
        for k, (a, b, c) in enumerate(self.ORDERS):                                   # every index
            self.keys[k] = np.union1d(self.keys[k], (T[:, a] * self.N + T[:, b]) * self.N + T[:, c])  # one number per fact, sorted, no repeats
        return len(self) - old                                                        # growth

    def __len__(self):                                                                # how many facts
        return len(self.keys[0])                                                      # every index holds all of them

    def find(self, pattern, B, n):                                                    # for n partial answers B: where each one's matches lie in an index
        val = [B.get(x) if x[0] == "?" else np.full(n, self.code.get(x, self.N - 1)) for x in pattern]; know = {k for k in range(3) if val[k] is not None}  # what is fixed
        k = next(k for k, o in enumerate(self.ORDERS) if set(o[:len(know)]) == know); o = self.ORDERS[k]; p = np.zeros(n, np.int64)  # the index that starts with it
        for c in o[:len(know)]:                                                       # build the beginning of the key
            p = p * self.N + val[c]                                                   # like the first letters of a word
        w = self.N ** (3 - len(know)); return k, np.searchsorted(self.keys[k], p * w), np.searchsorted(self.keys[k], (p + 1) * w)  # first match, one past the last

    def ask(self, *patterns):                                                         # all ways to fill the ?variables so that every pattern is a fact
        B, n, left = {}, 1, list(patterns)                                            # one empty answer; what remains to be matched
        while left:                                                                   # one pattern at a time
            F = [self.find(q, B, n) for q in left]; j = min(range(len(left)), key=lambda j: (F[j][2] - F[j][1]).sum())  # the one that leaves the fewest answers
            q, (k, lo, hi) = left.pop(j), F[j]; row = np.repeat(np.arange(n), hi - lo); first = np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo)  # one new answer per match
            K = self.keys[k][lo[row] + np.arange(len(row)) - first]; o = self.ORDERS[k]; col = {o[0]: K // self.N ** 2, o[1]: K // self.N % self.N, o[2]: K % self.N}  # matching facts, taken apart
            B = {v: x[row] for v, x in B.items()}; ok = np.ones(len(row), bool)       # carry the earlier answers along
            for c, x in enumerate(q):                                                 # the pattern's three places
                if x[0] == "?":                                                       # a variable
                    ok &= B.setdefault(x, col[c]) == col[c]                           # new: remember; seen before: must agree
            B = {v: x[ok] for v, x in B.items()}; n = int(ok.sum())                   # surviving answers
        return {v: x for v, x in B.items()} if B else n                               # numbers per variable (or just how many)

    def text(self, x):                                                                # numbers back to names
        return [self.names[i] for i in x]                                             # a list of strings

    def infer(self, rules):                                                           # rules (patterns, new fact) until nothing new appears
        rounds = []                                                                   # new facts per round
        while not rounds or rounds[-1]:                                               # forward chaining
            new = []                                                                  # this round's facts
            for body, head in rules:                                                  # every rule
                B = self.ask(*body); n = len(next(iter(B.values()))); new += list(zip(*[self.text(B[x]) if x[0] == "?" else [x] * n for x in head]))  # filled in
            rounds.append(self.add(new))                                              # known facts do not count
        return rounds                                                                 # ends with 0


def transe_grads(E, R, h, r, t, h2, t2, margin):        # TransE: subject + relation should land nearer its object than a wrong triple (h2, r, t2) does
    p, q = E[h] + R[r] - E[t], E[h2] + R[r] - E[t2]; gap = margin + (p ** 2).sum(1) - (q ** 2).sum(1); on = gap > 0  # misses; how far from fine
    p, q, h, r, t, h2, t2 = 2 * p[on], 2 * q[on], h[on], r[on], t[on], h2[on], t2[on]; d = E.shape[1]  # only violated ones count
    add = lambda k, v, n: np.bincount((k[:, None] * d + np.arange(d)).ravel(), v.ravel(), n * d).reshape(n, d).astype(E.dtype)  # sums the rows of v per number in k
    return gap[on].sum(), add(np.r_[h, t, h2, t2], np.r_[p, -p, -q, q], len(E)), add(r, p - q, len(R))  # loss; who is pushed where


def transe(T, subj, obj, n, wrong_subjects=0.0, d=50, epochs=60, lr=0.05, margin=2.0, seed=0):  # T: facts as numbers; subj[r], obj[r]: possible subjects and objects of relation r
    rng, F = np.random.RandomState(seed), np.float32; E, R = [(rng.randn(k, d) / d ** 0.5).astype(F) for k in (n, len(obj))]; sE, sR = E * 0 + 1e-8, R * 0 + 1e-8  # vectors; AdaGrad's sums
    def pick(P, r):                                                                   # one random member of P[r] for every fact
        size = np.array([len(p) for p in P]); return np.concatenate(P)[(np.cumsum(size) - size)[r] + (rng.rand(len(r)) * size[r]).astype(int)]  # all lists joined, then a position
    for _ in range(epochs):                                                           # passes over the facts
        for b in np.array_split(rng.permutation(len(T)), max(1, len(T) // 2048)):     # batches
            h, r, t = T[b].T; h2, t2 = h, pick(obj, r)                                # a wrong object of the right kind (sometimes it is the right one: no push)
            if wrong_subjects:                                                        # for some facts...
                s = rng.rand(len(b)) < wrong_subjects; h2, t2 = np.where(s, pick(subj, r), h), np.where(s, t, t2)  # ...a wrong subject instead
            _, gE, gR = transe_grads(E, R, h, r, t, h2, t2, margin); sE += gE ** 2; sR += gR ** 2; E -= lr * gE / np.sqrt(sE); R -= lr * gR / np.sqrt(sR)  # AdaGrad
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1)                  # no vector longer than 1
    return E, R                                                                       # names; relations


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def movielens():                                        # MovieLens 100K as triples
    u, i, r, _ = d154.load_movielens(); titles, G, names = d154.load_items(); g, _, _, ids = d217.film_graph()  # ratings; films; Day 217's graph
    job = [x.split("|")[3] for x in open(os.path.join(d154.DATA, "ml-100k", "u.user")).read().split()]  # occupations
    U, F = [f"user/{k + 1}" for k in range(len(job))], [f"film/{k + 1}" for k in range(len(titles))]; a, b = g.rows(), g.idx  # names of users and films; links between films
    rows = [(U[x], "watched", F[y]) for x, y in zip(u, i)] + [(U[x], "liked", F[y]) for x, y, s in zip(u, i, r) if s >= 4]  # every rating; four or five stars
    rows += [(F[x], "genre", names[y]) for x, y in zip(*np.nonzero(G))] + [(x, "job", y) for x, y in zip(U, job)] + [(F[k], "title", t) for k, t in enumerate(titles)]  # about films and users
    rows += [(F[k], "decade", f"{t[-5:-2]}0s") for k, t in enumerate(titles) if t[-5:-1].isdigit()]  # from "(1977)" to "1970s"
    return rows + [(F[ids[x]], "similar_to", F[ids[y]]) for x, y in zip(a, b)]        # both directions of every link


def demo_store():                                       # section 1
    head("1. Facts as triples")                                                       # the heading
    rows = movielens(); t0 = time.time(); S = Triples(rows); print(f"{len(S):,} facts about {len(S.names):,} names, 3 sorted indexes ({sum(k.nbytes for k in S.keys) / 1e6:.1f} MB), built in {time.time() - t0:.1f} s")  # size
    count = lambda B: len(next(iter(B.values())))                                     # number of answers
    print("facts per relation: " + ", ".join(f"{r} {count(S.ask(('?s', r, '?o'))):,}" for r in ("watched", "liked", "similar_to", "genre", "title", "decade", "job")))  # by relation
    A = np.array([[S.code[x] for x in r] for r in rows]); worst = 0                   # the plain list, for comparison
    print("one pattern: answers, microseconds with an index, and reading the whole list (medians of 50)")
    for q in (("user/1", "liked", "?o"), ("?s", "genre", "Horror"), ("user/1", "?r", "film/50"), ("?s", "?r", "film/50")):  # four kinds of question
        ti, tl = [], []                                                               # times
        for _ in range(50):                                                           # repeat
            t = time.perf_counter(); B = S.ask(q); ti.append(time.perf_counter() - t)  # index
            t = time.perf_counter(); m = np.ones(len(A), bool)                        # list
            for c, x in enumerate(q):                                                 # compare every fixed place
                if x[0] != "?":                                                       # a name
                    m &= A[:, c] == S.code[x]                                         # with every fact
            tl.append(time.perf_counter() - t)                                        # done
        worst = max(worst, abs(count(B) - m.sum())); print(f"   {str(q):38s} {count(B):6,}   {np.median(ti) * 1e6:6.0f}   {np.median(tl) * 1e6:6.0f}")  # both
    print(f"largest difference between the two answers: {worst}"); return S           # for the next sections


def demo_questions(S):                                  # section 2
    head("2. Questions with several steps")                                           # the heading
    db = sqlite3.connect(":memory:"); db.execute("create table t (s, r, o)"); K = S.keys[0]; n = S.N  # a real database
    db.executemany("insert into t values (?, ?, ?)", zip(S.text(K // n ** 2), S.text(K // n % n), S.text(K % n)))  # the same facts
    for c in ("s, r, o", "r, o, s", "o, s, r"):                                       # the same three indexes
        db.execute(f"create index by_{c[0]} on t ({c})")                                # built by SQLite
    Q = [("horror films of the 1930s", [("?f", "genre", "Horror"), ("?f", "decade", "1930s"), ("?f", "title", "?t")], "?t"),  # three facts about one film
         ("jobs of people who liked 'Psycho (1960)'", [("?f", "title", "Psycho (1960)"), ("?u", "liked", "?f"), ("?u", "job", "?j")], "?j"),  # film, then people, then jobs
         ("horror of the 1990s similar to what user/1 liked", [("user/1", "liked", "?a"), ("?a", "similar_to", "?f"), ("?f", "genre", "Horror"), ("?f", "decade", "1990s"), ("?f", "title", "?t")], "?t"),  # five patterns
         ("two films, one title", [("?a", "title", "?t"), ("?b", "title", "?t")], "?t")]  # four questions
    for name, pats, out in Q:                                                         # each
        t = time.perf_counter(); B = S.ask(*pats); ms = (time.perf_counter() - t) * 1000; mine = sorted(zip(*[S.text(B[v]) for v in sorted(B)]))  # ours
        where, seen = [], {}                                                          # the same in SQL
        for k, q in enumerate(pats):                                                  # one copy of the table per pattern
            for c, x in zip("sro", q):                                                # three places
                if x[0] == "?" and x not in seen:                                     # a new variable
                    seen[x] = f"t{k}.{c}"                                             # where it lives
                else:                                                                 # a name, or a variable seen before
                    where.append(f"t{k}.{c} = " + (seen[x] if x[0] == "?" else "'" + x.replace("'", "''") + "'"))  # must be equal
        sql = f"select {', '.join(seen[v] for v in sorted(seen))} from {', '.join(f't t{k}' for k in range(len(pats)))} where {' and '.join(where)}"  # joined by hand
        same = mine == sorted(db.execute(sql).fetchall()); v, c = np.unique(S.text(B[out]), return_counts=True); o = np.argsort(-c, kind="stable")  # compare; tally
        if name.startswith("two"):                                                    # every film pairs with itself
            v, c = v[c > 1], c[c > 1]; o = np.arange(len(v)); print(f"   {name}: {len(v)} titles are listed twice, e.g. {v[0]}; same as SQLite: {same}")  # duplicates
        else:                                                                         # an ordinary question
            print(f"   {name}: {len(mine)} match{'es' * (len(mine) != 1)} in {ms:.1f} ms, same as SQLite: {same}\n      " + "; ".join(f"{v[k]}" + (f" x{c[k]}" if c[k] > 1 else "") for k in o[:4]) + (" ..." if len(o) > 4 else ""))  # the first few


def demo_rules(S):                                      # section 3
    head("3. Rules")                                                                  # the heading
    D = sorted(set(S.text(S.ask(("?f", "decade", "?d"))["?d"]))); S.add(list(zip(D, ["before"] * len(D), D[1:]))); n = len(D)  # neighbours only
    r = S.infer([([("?a", "before", "?b"), ("?b", "before", "?c")], ("?a", "before", "?c"))])  # if a before b and b before c, then a before c
    print(f"{n} decades, {n - 1} facts 'x before y'; the rule a<b, b<c => a<c adds {r} facts per round: {n - 1 + sum(r)} in all (every pair: {n * (n - 1) // 2})")  # exact
    G = sorted(set(S.text(S.ask(("?f", "genre", "?g"))["?g"]))); out = []             # genres
    for a in G:                                                                       # "a film with genre a also has genre b"
        n = len(S.ask(("?f", "genre", a))["?f"])                                      # how often it could apply
        out += [(len(S.ask(("?f", "genre", a), ("?f", "genre", b))["?f"]) / n, n, a, b) for b in G if b != a and n >= 20]  # how often it is true
    out.sort(reverse=True); print("rules of the kind 'genre a => genre b', most reliable first (a on at least 20 films):")  # mined
    for p, n, a, b in out[:3]:                                                        # the best three
        print(f"   {a} => {b}: true for {p:.0%} of {n} films; as a rule it would add {round((1 - p) * n)} facts the data does not have")  # its price
    return out[:3]                                                                    # for the guide


def kg_numbers(known, g, y, ids, similar=False):        # the build's facts as numbers for TransE: watched, genre (known films only), decade
    u, i, _, _ = d154.load_movielens(); titles = d154.load_items()[0]; nu, ni = u.max() + 1, len(titles)  # ratings; sizes
    dec = np.unique([t[-5:-2] if t[-5:-1].isdigit() else "?" for t in titles], return_inverse=True)[1]; k = ids[known]  # decade numbers; films with a known genre
    H = [np.arange(nu), k + nu, np.arange(ni) + nu]                                   # possible subjects
    P = [np.arange(ni) + nu, np.arange(4) + nu + ni, np.arange(dec.max() + 1) + nu + ni + 4]; part = [np.c_[u, 0 * u, i + nu], np.repeat(np.c_[k + nu, 0 * k + 1, y[known] + nu + ni], 40, 0), np.c_[P[0], 0 * P[0] + 2, dec + nu + ni + 4]]  # genre facts are few: shown 40 times
    if similar:                                                                       # Day 217's links as a fourth relation
        a, b = g.rows(), g.idx; part.append(np.c_[ids[a] + nu, 0 * a + 3, ids[b] + nu]); P.append(ids + nu); H.append(ids + nu)  # both directions
    return np.concatenate(part), H, P, nu + ni + 4 + dec.max() + 1, nu                # facts; possible subjects and objects; number of names; where films start


def softmax(Z):                                         # scores to shares that add up to 1
    Z = np.exp(Z - Z.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)       # per row


def embed(seed):                                        # Day 219's vectors (no labels needed; runs in its own process)
    g = d217.film_graph()[0]; rng = np.random.RandomState([2, seed]); W = d219.walks(g, 10, 40, rng)  # walks
    return d219.sgns(d219.skipgram_pairs(W, 5), np.bincount(W.ravel(), minlength=g.n).astype(float), 32, rng)[0]  # films x 32


def guess(job):                                         # genre shares for every film, from the known ones (runs in its own process)
    kind, known, vecs = job; g, y, _, ids = d217.film_graph(); Y = np.eye(4)[y] * known[:, None]; prior = Y.sum(0) / known.sum()  # labels, known films only
    if kind == "TransE":                                                              # film + genre lands near which genre?
        T, H, P, n, nu = kg_numbers(known, g, y, ids); E, R = transe(T, H, P, n); return softmax(-((E[ids + nu][:, None] + R[1] - E[P[1]]) ** 2).sum(2))  # shares from distances
    V = g.matmul(Y) + 0.001 * prior                                                   # neighbours' genres (the most common one if there are none)
    if kind == "neighbour vote":                                                      # done
        return V / V.sum(1, keepdims=True)                                            # shares
    if kind == "DeepWalk":                                                            # Day 219
        return np.mean([softmax(d219.fit_softmax(e, y, known, 0.1)) for e in vecs], 0)  # three sets of vectors, averaged
    X = d220.film_features(ids); X = (X - X.mean(0)) / X.std(0); A = d220.norm_graph(g)  # Day 220
    return np.mean([softmax(d220.forward(d220.train_gcn(A, X, y, known, 16, 0.005, 0.5, 200, seed=s)[0], A, X)[0]) for s in range(3)], 0)  # three trainings, averaged


def demo_transe():                                      # section 4
    head("4. TransE")                                                                 # the heading
    rng = np.random.RandomState(0); E, R = rng.randn(6, 3), rng.randn(2, 3); X = [np.array(x) for x in ([0, 1, 2, 0], [0, 1, 0, 1], [3, 4, 5, 5], [0, 1, 1, 0], [4, 3, 5, 1])]  # a tiny case: h, r, t, h2, t2
    _, *G = transe_grads(E, R, *X, 2.0); worst = 0.0                        # gradients
    for M, g in zip((E, R), G):                                                       # names, relations
        for k in np.ndindex(M.shape):                                                 # every number
            old = M[k]; M[k] = old + 1e-6; up = transe_grads(E, R, *X, 2.0)[0]; M[k] = old - 1e-6; dn = transe_grads(E, R, *X, 2.0)[0]; M[k] = old  # nudge it
            worst = max(worst, abs((up - dn) / 2e-6 - g[k]) / max(abs(g[k]), 1e-3))   # relative error
    print(f"central differences: largest relative error {worst:.1e}")


def arrows(wrong_subjects):                             # how long is each relation's arrow? (runs in its own process)
    g, y, _, ids = d217.film_graph(); T, H, P, n, _ = kg_numbers(np.ones(len(y), bool), g, y, ids, True); R = transe(T, H, P, n, wrong_subjects)[1]  # all facts, with similar_to
    return np.linalg.norm(R, axis=1)                                                  # four lengths


def hide(y, seed):                                      # half of every genre's films, a different half for every seed
    rng, out = np.random.RandomState(seed), np.zeros(len(y), bool)                    # dice; nobody hidden yet
    for c in range(4):                                                                # each genre
        k = rng.permutation(np.flatnonzero(y == c)); out[k[:len(k) // 2]] = True      # its first half after shuffling
    return out                                                                        # a mask


def choose(P, y, known):                                # the lowest confidence at which GOAL of the known films' guesses are right
    c, ok = P[known].max(1), (P.argmax(1) == y)[known]; o = np.argsort(-c); c = c[o]; share = np.cumsum(ok[o]) / np.arange(1, len(o) + 1)  # most confident first
    good = np.flatnonzero((share >= GOAL) & (np.r_[c[1:], -1] < c)); return (c[good[-1]], (good[-1] + 1) / len(c)) if len(good) else (2.0, 0.0)  # equal confidences stand or fall together; (threshold, share covered)


def demo_build(ex):                                     # section 5
    head("5. The week's build: filling in hidden genres")                             # the heading
    g, y, _, ids = d217.film_graph(); hid = [hide(y, s) for s in range(SPLITS)]; vecs = list(ex.map(embed, range(3)))  # 821 films; which are hidden; vectors
    part = [np.random.RandomState(s).permutation(g.n) % FOLDS for s in range(SPLITS)]; kinds = ("TransE", "GCN", "DeepWalk", "neighbour vote")  # folds; what must be trained
    jobs = [(k, s, f) for k in kinds for s in range(SPLITS) for f in range(FOLDS + 1)]; masks = [~hid[s] & (part[s] != f) for _, s, f in jobs]  # f = FOLDS: nothing extra left out
    out = dict(zip(jobs, ex.map(guess, [(k, m, vecs) for (k, _, _), m in zip(jobs, masks)]))); rep = {m: [] for m in MODELS}; keep = {}  # every guess
    for s in range(SPLITS):                                                           # every hidden set
        known, C, H = ~hid[s], {}, {}                                                 # guesses for known films (each made without that film), and for hidden ones
        for k in kinds:                                                               # trained models
            C[k] = np.sum([out[k, s, f] * (part[s] == f)[:, None] for f in range(FOLDS)], 0); H[k] = out[k, s, FOLDS]  # put the folds together
        C[MODELS[0]] = H[MODELS[0]] = np.tile(np.bincount(y[known], minlength=4) / known.sum(), (g.n, 1))  # always the same guess
        for D in (C, H):                                                              # a team
            D[MODELS[4]] = np.mean([D[k] for k in MODELS[1:4]], 0)                    # vote, DeepWalk, GCN
        for k in MODELS:                                                              # judge
            th, cov = choose(C[k], y, known); right = (H[k].argmax(1) == y)[hid[s]]; add = H[k][hid[s]].max(1) >= th; keep[k, s] = (th, H[k])  # chosen on known films, used on hidden ones
            rep[k].append((cov, right.mean(), add.mean(), right[add].mean() if add.any() else np.nan))  # four numbers
    print(f"{g.n} films with one of four genres; the genre of {hid[0].sum()} is hidden, {SPLITS} different hidden sets; means")
    print(f"a guess becomes a fact only above a confidence chosen on the known films, so that {GOAL:.0%} of guesses there are right")
    print("                       known films: share   hidden films:   share     of added facts\n                       above the threshold  all guessed    added     are right")  # columns
    for k in MODELS:                                                                  # each
        a = np.array(rep[k]); print(f"   {k:20s} {a[:, 0].mean():14.1%} {a[:, 1].mean():17.1%} {a[:, 2].mean():11.1%} " + (f"{np.nanmean(a[:, 3]):12.1%}" if a[:, 2].any() else "           -"))  # means over sets
    best = [max(MODELS, key=lambda k: rep[k][s][0]) for s in range(SPLITS)]; use = [rep[k][s] for s, k in enumerate(best)]  # for every hidden set: the model that covers most known films
    print("chosen for each hidden set on its own known films: " + ", ".join(best))    # names
    print(f"with that choice: {np.mean([a[2] for a in use]):.1%} of hidden genres added (" + ", ".join(f"{a[2]:.0%}" for a in use) + f"), {np.mean([a[3] for a in use]):.1%} of them right (" + ", ".join(f"{a[3]:.0%}" for a in use) + ")")  # the honest result
    return g, y, ids, hid, keep, rep, best                                            # for the last section


def demo_answers(g, y, ids, hid, keep, best):           # section 6
    head("6. What the store can answer afterwards")                                   # the heading
    titles = d154.load_items()[0]; F = [f"film/{k + 1}" for k in ids]; base = [(F[k], "decade", f"{titles[i][-5:-2]}0s") for k, i in enumerate(ids) if titles[i][-5:-1].isdigit()]  # decades are known
    res = {k: [] for k in ("genres missing", "confident guesses added", "every guess added")}  # three stores
    for s in range(SPLITS):                                                           # every hidden set
        th, P = keep[best[s], s]; sure = P.max(1) >= th; g4 = P.argmax(1); fact = [(F[k], "genre", d217.GENRES[y[k]]) for k in np.flatnonzero(~hid[s])]  # what is known
        for name, who in zip(res, (hid[s] & False, hid[s] & sure, hid[s])):           # nothing, the confident ones, all
            S = Triples(base + fact + [(F[k], "guessed_genre", d217.GENRES[g4[k]]) for k in np.flatnonzero(who)])  # guesses have their own relation...
            if who.any():                                                             # ...and one rule lets questions use them
                S.infer([([("?f", "guessed_genre", "?g")], ("?f", "genre", "?g"))])   # easy to take back
            B = S.ask(("?f", "decade", "?d"), ("?f", "genre", "?g")); got = set(zip(S.text(B["?f"]), S.text(B["?g"])))  # all questions "genre g, decade d" at once
            true = {(F[k], d217.GENRES[y[k]]) for k in range(g.n) if titles[ids[k]][-5:-1].isdigit()}; res[name].append((len(got & true) / len(true), len(got & true) / len(got)))  # found; right
    print("all questions of the kind 'films of genre g from decade d', 5 hidden sets, means")
    for k, a in res.items():                                                          # each store
        a = np.mean(a, 0); print(f"   {k:26s} finds {a[0]:.1%} of the true answers; {a[1]:.1%} of its answers are right")  # recall, precision
    th, P = keep[best[0], 0]; S = Triples(movielens()); show = [k for k in np.argsort(-P.max(1)) if hid[0][k]]  # the first hidden set
    print("most confident guesses: " + "; ".join(f"{titles[ids[k]]} = {d217.GENRES[P[k].argmax()]} ({P[k].max():.0%}, {'right' if P[k].argmax() == y[k] else 'wrong'})" for k in show[:3]))  # examples
    w = [k for k in show if P[k].argmax() != y[k]][0]; print(f"most confident mistake: {titles[ids[w]]}, guessed {d217.GENRES[P[w].argmax()]} ({P[w].max():.0%}), listed as {d217.GENRES[y[w]]}")  # and a failure
    u, i, _, _ = d154.load_movielens(); M = np.zeros((943, 1682), bool); M[u, i] = True; R = d222.half_graph(M); sc = R[0] @ R.T @ R  # Day 222: paths of three steps from user/1
    f = S.ask(("?f", "genre", "Horror"), ("?f", "decade", "1990s"))["?f"]; f = np.array([int(x.split("/")[1]) - 1 for x in S.text(f)]); f = f[~M[0, f]]; top = f[np.argsort(-sc[f])][:3]  # the store picks candidates, the graph ranks them
    print("for user/1, who asks for horror of the 1990s not yet watched (the store filters, Day 222's paths rank and explain):")
    liked = S.ask(("user/1", "liked", "?a"))["?a"]; liked = np.array([int(x.split("/")[1]) - 1 for x in S.text(liked)])  # films they gave four or five stars
    for k in top:                                                                     # three films
        path = R[0, liked] * (R[:, liked].T @ R[:, k]); a = liked[path.argmax()]; print(f"   {titles[k]}: mostly because they liked {titles[a]}")  # the liked film that carries most weight to it
    return {k: np.mean(a, 0) for k, a in res.items()}                                 # for the figure


def plot_results(keep, hid, y, rep, res, ar):     # the figure
    fig, axs = plt.subplots(2, 2, figsize=(13, 9)); ax = axs[0, 0]; x = np.arange(len(MODELS))  # four panels
    ax.bar(x, [np.mean([a[1] for a in rep[k]]) for k in MODELS], color=["0.7"] + ["C0"] * 3 + ["C2", "C1"], yerr=[np.std([a[1] for a in rep[k]], ddof=1) for k in MODELS]); ax.set_xticks(x); ax.set_xticklabels([k.replace(" ", "\n", 1) for k in MODELS], fontsize=8)  # 1: accuracy
    ax.set_ylabel("hidden films guessed right"); ax.set_title("1. Guessing every hidden genre (bars: spread over 5 hidden sets)", fontsize=10)  # labels
    ax = axs[0, 1]                                                                    # 2: precision against coverage
    for k, c in zip(MODELS[1:], ("C0", "C3", "C4", "C2", "C1")):                      # five models
        L = []                                                                        # one curve per hidden set
        for s in range(SPLITS):                                                       # each
            P = keep[k, s][1][hid[s]]; ok = (P.argmax(1) == y[hid[s]])[np.argsort(-P.max(1))]; L.append(np.cumsum(ok) / np.arange(1, len(ok) + 1))  # most confident first
        m = min(map(len, L)); ax.plot(np.arange(20, m) / m, np.mean([a[20:m] for a in L], 0), color=c, label=k)  # their mean
    ax.axhline(GOAL, color="0.6", ls=":"); ax.set_xlabel("share of hidden films added, most confident first"); ax.set_ylabel("share right"); ax.legend(fontsize=8); ax.set_title("2. Fewer facts, more reliable", fontsize=10)  # labels
    ax = axs[1, 0]; k = list(res); x = np.arange(3); ax.bar(x - 0.2, [res[a][0] for a in k], 0.4, label="true answers found"); ax.bar(x + 0.2, [res[a][1] for a in k], 0.4, label="answers that are right", color="C2")  # 3: questions
    for j, a in enumerate(k):                                                         # values
        ax.text(j - 0.2, res[a][0] + 0.01, f"{res[a][0]:.0%}", ha="center", fontsize=9); ax.text(j + 0.2, res[a][1] + 0.01, f"{res[a][1]:.0%}", ha="center", fontsize=9)  # above the bars
    ax.set_xticks(x); ax.set_xticklabels(k); ax.set_ylim(0, 1.18); ax.legend(fontsize=8, loc="upper left", ncol=2); ax.set_title("3. 'Films of genre g from decade d', before and after", fontsize=10)  # labels
    ax = axs[1, 1]; x = np.arange(4); ax.bar(x - 0.2, ar[0], 0.4, color="0.7", label="wrong objects only"); ax.bar(x + 0.2, ar[1], 0.4, color="C1", label="wrong objects and wrong subjects"); ax.legend(fontsize=8)  # 4: arrows
    ax.set_xticks(x); ax.set_xticklabels(RELATIONS); ax.set_ylabel("length of the relation's arrow"); ax.set_title("4. TransE: the two-way relation's arrow vanishes only with both", fontsize=10)  # labels
    fig.suptitle("Day 223: a knowledge graph, completed by the week's models", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, "knowledge_graph_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # a few triples, one missing
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas
    P = {"user/1": (1.0, 2.4, "#1F6F99"), "film A": (3.9, 3.5, "#3B7A57"), "film B": (3.9, 1.3, "#3B7A57"), "Horror": (7.0, 3.5, "#8A4B8F"), "1990s": (7.0, 1.3, "#8A4B8F")}  # five names
    for a, b, t, hot in (("user/1", "film A", "liked", 0), ("film A", "film B", "similar_to", 0), ("film A", "Horror", "genre", 0), ("film A", "1990s", "decade", 0), ("film B", "1990s", "decade", 0), ("film B", "Horror", "genre?", 1)):  # links
        (x0, y0, _), (x1, y1, _) = P[a], P[b]; ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.2 if hot else 1.4, ls="--" if hot else "-", color="#C0392B" if hot else "0.45", shrinkA=24, shrinkB=24))  # arrow
        f = 0.3 if a != "user/1" and x0 != x1 and y0 != y1 else 0.5; ax.text(x0 + f * (x1 - x0), y0 + f * (y1 - y0), t, ha="center", va="center", fontsize=9, color="#C0392B" if hot else "0.2", bbox=dict(fc="w", ec="none", pad=1.5))  # its name
    for a, (x, y0, c) in P.items():                                                   # nodes
        ax.scatter([x], [y0], s=1500, color=c, zorder=3); ax.text(x, y0, a, color="w", ha="center", va="center", fontsize=9, zorder=4)  # dot and name
    for y0, t in ((3.9, "Every arrow is one fact:"), (3.5, "(film A, genre, Horror)"), (2.8, "A question is a pattern with gaps:"), (2.4, "(user/1, liked, ?a), (?a, similar_to, ?f)"), (1.7, "The dashed fact is missing. The week's"), (1.3, "models guess it from the graph.")):  # the text
        ax.text(8.1, y0, t, fontsize=10.5, family="monospace" if t[0] == "(" else None)  # a line
    fig.savefig(os.path.join(HERE, "knowledge_graph_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); S = demo_store(); demo_questions(S); demo_rules(S); demo_transe()  # timing; sections 1 to 4
    with ProcessPoolExecutor(10) as ex:                                               # ten processes
        a = [ex.submit(arrows, w) for w in (0.0, 0.5)]; g, y, ids, hid, keep, rep, best = demo_build(ex); ar = [x.result() for x in a]  # section 5, and section 4's last question
    print("section 4's arrows, trained on all facts with similar_to; lengths:")       # a known limit of TransE
    for name, v in zip(("wrong objects only", "wrong objects and subjects"), ar):     # two ways of training
        print(f"   {name:27s} " + ", ".join(f"{n} {x:.2f}" for n, x in zip(RELATIONS, v)))  # four relations
    res = demo_answers(g, y, ids, hid, keep, best); plot_results(keep, hid, y, rep, res, ar); draw_diagram()  # section 6; figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
