"""
Day 217: Graph Representations -- Who Is Connected to Whom, Stored Four Ways

A GRAPH is a set of things (NODES) and links between pairs of them (EDGES).
Friends, roads, molecules, web pages and films watched by the same people are
all graphs. Before any algorithm can run, the links must be stored, and the
choice decides what is quick, what is slow and what fits in memory:

    edge list          one pair (u, v) per link
    adjacency matrix   an n x n table with a 1 where a link exists
    adjacency lists    for every node, the list of its neighbours
    CSR                the adjacency lists laid end to end in one array, with
                       a second array saying where each node's part starts

  1. five nodes, every representation written out in full
  2. Zachary's Karate Club (34 people, 78 friendships): degrees, and what
     powers of the adjacency matrix count, checked against networkx
  3. a real graph built from data: 821 MovieLens films, linked by who rated
     them, and whether linked films share a genre more often than chance
  4. what each representation costs: bytes counted exactly, times measured,
     and the density at which the matrix becomes the smaller one
  5. two kinds of node: users and films as one graph, and what a two-step
     walk on it counts

Days 218-223 all run on this file's Graph class and film graph.
Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep an imported script quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-23-recommender-systems"))  # Week 23's parts
with contextlib.redirect_stdout(io.StringIO()):         # Day 154's exercise prints its hand checks when imported
    import day154_exercise as d154                      # Day 154: load_movielens, load_items (MovieLens 100K on disk)


# =============================================================================
# THE PARTS (copied unchanged into day217_exercise.py)
# =============================================================================
class Graph:                                            # an undirected (or directed) graph in CSR form
    def __init__(self, n, src, dst, w=None):            # n nodes and directed arcs src -> dst (use from_edges for undirected)
        src, dst = np.asarray(src, int), np.asarray(dst, int)                        # as integer arrays
        order = np.lexsort((dst, src))                                                # sort by source, then by destination
        self.n, self.idx = n, dst[order]                                              # node count; every neighbour list, end to end
        self.ptr = np.concatenate([[0], np.cumsum(np.bincount(src, minlength=n))])    # node u's list is idx[ptr[u]:ptr[u + 1]]
        self.w = np.ones(len(src)) if w is None else np.asarray(w, float)[order]      # one weight per arc

    @classmethod                                        # called on the class itself: Graph.from_edges(...)
    def from_edges(cls, n, edges, w=None):              # undirected: each pair is stored in both directions
        e = np.asarray(edges, int).reshape(-1, 2)                                     # one row per edge
        return cls(n, np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]], None if w is None else np.r_[w, w])  # both arcs

    def neighbors(self, u):                             # node u's neighbours, in increasing order
        return self.idx[self.ptr[u]:self.ptr[u + 1]]                                  # a slice: no copying, no searching

    def degree(self):                                   # how many neighbours every node has
        return np.diff(self.ptr)                                                      # the length of each list

    def has_edge(self, u, v):                           # is there a link u -> v?
        nb = self.neighbors(u); k = np.searchsorted(nb, v)                            # binary search in u's sorted list
        return bool(k < len(nb) and nb[k] == v)                                       # found, or not

    def rows(self):                                     # the source node of every arc (idx holds the destinations)
        return np.repeat(np.arange(self.n), self.degree())                            # node u, repeated once per neighbour

    def edges(self):                                    # each undirected edge once, as (u, v) with u < v
        r = self.rows(); keep = r < self.idx                                          # one of the two directions
        return np.stack([r[keep], self.idx[keep]], 1)                                 # one row per edge

    def dense(self):                                    # the adjacency matrix
        A = np.zeros((self.n, self.n)); A[self.rows(), self.idx] = self.w             # a weight where a link exists
        return A                                                                      # n x n

    def matmul(self, X):                                # A @ X without building A: for every node, sum its neighbours' rows of X
        w = self.w if X.ndim == 1 else self.w[:, None]                                # weights shaped to multiply rows
        out = np.zeros((self.n,) + X.shape[1:]); some = self.degree() > 0             # nodes with no neighbours stay 0
        if some.any():                                                                # reduceat cannot take empty lists
            out[some] = np.add.reduceat(w * X[self.idx], self.ptr[:-1][some], axis=0)  # one sum per non-empty list
        return out                                                                    # same shape as X


# Zachary (1977): who met whom outside the club, 78 pairs
KARATE = """0-1 0-2 0-3 0-4 0-5 0-6 0-7 0-8 0-10 0-11 0-12 0-13 0-17 0-19 0-21 0-31 1-2 1-3 1-7 1-13 1-17 1-19 1-21
1-30 2-3 2-7 2-8 2-9 2-13 2-27 2-28 2-32 3-7 3-12 3-13 4-6 4-10 5-6 5-10 5-16 6-16 8-30 8-32 8-33 9-33 13-33 14-32
14-33 15-32 15-33 18-32 18-33 19-33 20-32 20-33 22-32 22-33 23-25 23-27 23-29 23-32 23-33 24-25 24-27 24-31 25-31
26-29 26-33 27-33 28-31 28-33 29-32 29-33 30-32 30-33 31-32 31-33 32-33"""
INSTRUCTOR = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]  # the members who left with the instructor (node 0)


def karate():                                           # the Karate Club graph, and which half each member joined
    g = Graph.from_edges(34, [tuple(map(int, e.split("-"))) for e in KARATE.split()])  # 78 friendships
    y = np.ones(34, int); y[INSTRUCTOR] = 0                                           # 0: the instructor's side, 1: the officer's
    return g, y                                                                       # the graph; the split that really happened


GENRES = ("Drama", "Comedy", "Action", "Horror")        # the four classes


def film_graph(k=10, min_ratings=10):                   # films linked to the k films rated by the most similar set of people
    u, i, r, _ = d154.load_movielens(); titles, flags, names = d154.load_items()      # 100,000 ratings; each film's genre flags
    F = flags[:, [list(names).index(g) for g in GENRES]].astype(int)                  # the four flags we use
    ids = np.flatnonzero((F.sum(1) == 1) & (np.bincount(i, minlength=len(F)) >= min_ratings))  # exactly one of them, enough ratings
    B = np.zeros((u.max() + 1, len(F))); B[u, i] = 1; B = B[:, ids]                   # who rated what (not how many stars)
    S = B.T @ B; d = np.sqrt(np.diag(S)); S = S / d / d[:, None]                      # cosine: shared raters / sqrt(raters x raters)
    np.fill_diagonal(S, -1)                                                           # a film is not its own neighbour
    top = np.argsort(-S, axis=1, kind="stable")[:, :k]                                # each film's k most similar films
    E = np.zeros(S.shape, bool); E[np.arange(len(ids))[:, None], top] = True; E |= E.T  # linked if either film chose the other
    g = Graph.from_edges(len(ids), np.argwhere(np.triu(E)))                           # genres were used to pick films, never to link them
    return g, F[ids].argmax(1), [titles[j] for j in ids], ids                         # graph; class 0-3; titles; MovieLens film ids


def homophily(g, y):                                    # the share of edges whose two ends have the same class
    e = g.edges(); return float((y[e[:, 0]] == y[e[:, 1]]).mean())                    # 1: only like with like


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def demo_five():                                        # five nodes, every representation in full
    head("1. One graph of five nodes, four ways")                                     # the heading
    E = [(0, 1), (0, 2), (1, 2), (2, 3)]; g = Graph.from_edges(5, E)                  # a triangle, a tail, and a loner (node 4)
    print(f"edge list (4 pairs): {E}")
    print("adjacency matrix (5 x 5 = 25 entries, 8 of them 1):")
    for row in g.dense().astype(int):                                                 # one row per node
        print("   " + " ".join(map(str, row)))
    print("adjacency lists: " + "; ".join(f"{u}: {g.neighbors(u).tolist()}" for u in range(5)))
    print(f"CSR: idx = {g.idx.tolist()}; ptr = {g.ptr.tolist()}")
    print(f"   node 2's neighbours are idx[ptr[2]:ptr[3]] = idx[{g.ptr[2]}:{g.ptr[3]}] = {g.neighbors(2).tolist()}; "
          f"node 4's are idx[{g.ptr[4]}:{g.ptr[5]}] = {g.neighbors(4).tolist()}")
    x = np.array([1.0, 10.0, 100.0, 1000.0, 10000.0])                                 # one number per node
    print(f"A @ [1, 10, 100, 1000, 10000]: by matrix {(g.dense() @ x).astype(int).tolist()}, from CSR {g.matmul(x).astype(int).tolist()} "
          f"(each node adds up its neighbours' numbers)")


def demo_karate():                                      # a real social network, checked against networkx
    head("2. Zachary's Karate Club: 34 people, 78 friendships")                       # the heading
    import networkx as nx                                                             # used only as a check
    g, y = karate(); A = g.dense(); ref = nx.karate_club_graph()                      # ours; the library's copy
    same = {tuple(sorted(e)) for e in ref.edges()} == {tuple(map(int, e)) for e in g.edges()}  # the same friendships?
    side = all((ref.nodes[k]["club"] == "Mr. Hi") == (y[k] == 0) for k in range(34))  # the same split?
    print(f"{g.n} nodes, {len(g.edges())} edges; the same edges as networkx's copy: {same}; the same split: {side}")
    deg = g.degree(); top = np.argsort(-deg, kind="stable")[:4]                       # the best connected
    print(f"matrix equal to its transpose (friendship goes both ways): {bool((A == A.T).all())}; mean degree {deg.mean():.2f} "
          f"(2 x 78 / 34); highest: " + ", ".join(f"node {t} has {deg[t]}" for t in top))
    A2, A3 = A @ A, A @ A @ A                                                         # walks of 2 and 3 steps
    c = len(set(g.neighbors(0)) & set(g.neighbors(33)))                               # friends the two leaders share
    print(f"A^2 counts walks of 2 steps: entry (0, 33) is {A2[0, 33]:.0f}; common friends of 0 and 33 counted directly: {c}; "
          f"0 and 33 are friends themselves: {g.has_edge(0, 33)}")
    print(f"   its diagonal is the degrees: {bool((np.diag(A2) == deg).all())} (out to a friend and back)")
    tri = sum(g.has_edge(a, b) and g.has_edge(b, c) and g.has_edge(a, c) for a in range(34) for b in range(a) for c in range(b))  # every triple
    print(f"trace(A^3) / 6 = {np.trace(A3) / 6:.0f} triangles; checking all 5,984 triples: {tri}; networkx: {sum(nx.triangles(ref).values()) // 3}")
    e = g.edges(); cross = int((y[e[:, 0]] != y[e[:, 1]]).sum())                      # friendships across the split
    print(f"friendships inside a side: {78 - cross} of 78; across the split: {cross} (homophily {homophily(g, y):.3f})")
    return g, y                                                                       # for the figure


def rewire(g, rng, swaps=10):                           # shuffle the links but keep every node's degree (double edge swaps)
    e = g.edges().tolist(); have = {tuple(x) for x in e}; m = len(e)                  # the edges, and a set to look them up in
    for _ in range(swaps * m):                                                        # many swaps
        a, b = rng.randint(m), rng.randint(m); (p, q), (s, t) = e[a], e[b]            # two edges p-q and s-t
        if rng.rand() < 0.5:                                                          # either way round
            s, t = t, s                                                               # turn the second edge over
        n1, n2 = tuple(sorted((p, t))), tuple(sorted((s, q)))                         # the swapped pairs p-t and s-q
        if p == t or s == q or n1 in have or n2 in have or n1 == n2:                  # no self-links and no doubles
            continue                                                                  # skip this swap
        have -= {tuple(e[a]), tuple(e[b])}; have |= {n1, n2}; e[a], e[b] = list(n1), list(n2)  # swap them
    return Graph.from_edges(g.n, e)                                                   # same degrees, random partners


def demo_films():                                       # a graph built from data
    head("3. A graph from data: films linked by who rated them")                      # the heading
    g, y, titles, _ = film_graph(); e = g.edges(); deg = g.degree()                   # the week's film graph
    print(f"films with at least 10 ratings and exactly one of {', '.join(GENRES)}: {g.n} "
          f"({', '.join(f'{n} {c}' for n, c in zip(GENRES, np.bincount(y).tolist()))})")
    print(f"each film linked to its 10 most similar films (cosine between the sets of people who rated them): {len(e):,} edges; "
          f"degree {deg.min()} to {deg.max()}, median {np.median(deg):.0f}, mean {deg.mean():.1f}")
    print(f"density: {len(e):,} of {g.n * (g.n - 1) // 2:,} possible pairs, {2 * len(e) / (g.n * (g.n - 1)):.2%}")
    for name in ("Star Trek: The Wrath of Khan", "Scream (1996)"):                    # two films to look at
        k = next(j for j, t in enumerate(titles) if t.startswith(name))               # the film's node
        print(f"   {titles[k]} [{GENRES[y[k]]}], {deg[k]} neighbours, the first five: "
              + "; ".join(f"{titles[j]} [{GENRES[y[j]]}]" for j in g.neighbors(k)[:5]))
    h = homophily(g, y); p = np.bincount(y) / len(y)                                  # like with like
    null = [homophily(rewire(g, np.random.RandomState(s)), y) for s in range(20)]     # the same degrees, random partners
    print(f"edges joining two films of the same genre: {h:.3f}; two films drawn at random: {(p ** 2).sum():.3f}; "
          f"links shuffled with every degree kept (20 times): mean {np.mean(null):.3f}, highest {max(null):.3f}")
    vote = np.array([np.bincount(y[g.neighbors(k)], minlength=4).argmax() for k in range(g.n)])  # the neighbours' commonest genre
    print(f"guessing a film's genre as its neighbours' commonest one: {(vote == y).mean():.1%} right; "
          f"always guessing {GENRES[p.argmax()]}: {p.max():.1%}")
    miss = [(vote[y == c] == c).mean() for c in range(4)]                             # by true genre
    print("   by true genre: " + ", ".join(f"{n} {m:.1%}" for n, m in zip(GENRES, miss)))
    return g, y, h, null                                                              # for the figure


def best_time(f, reps=25, inner=1):                      # seconds per call: the fastest of several repeats
    ts = []                                                                           # one per repeat
    for _ in range(reps):                                                             # repeat
        t = time.perf_counter()                                                       # start
        for _ in range(inner):                                                        # short calls are looped
            f()                                                                       # the work
        ts.append((time.perf_counter() - t) / inner)                                  # per call
    return min(ts)                                                                    # the repeat least disturbed by other programs


def random_graph(n, deg, rng):                          # n nodes, about n x deg / 2 random edges
    e = rng.randint(0, n, (int(n * deg / 2 * 1.05) + 10, 2)); e = np.sort(e[e[:, 0] != e[:, 1]], 1)  # pairs, no self-links
    return Graph.from_edges(n, np.unique(e, axis=0))                                  # each pair once


def demo_cost():                                        # what each representation costs
    head("4. Bytes and time, on random graphs with about 10 neighbours per node")     # the heading
    out = []; rng = np.random.RandomState(0)                                          # rows for the figure; dice
    print("                    bytes                                  microseconds (fastest of 25), matrix / CSR")
    print("nodes   edges   matrix (1 each)  CSR (4 each)  ratio    list neighbours    test an edge       A @ x")
    for n in (1000, 2000, 4000, 8000):                                                # twice as many nodes each time
        g = random_graph(n, 10, rng); D = g.dense().astype(np.float32); Db = D != 0   # CSR; matrix for sums; matrix of flags
        bm, bc = n * n, 4 * (n + 1 + len(g.idx)); x = rng.rand(n).astype(np.float32)  # bytes; a vector
        us = rng.randint(0, n, 200); vs = rng.randint(0, n, 200)                      # nodes and pairs to ask about
        jobs = [(lambda: [np.flatnonzero(Db[u]) for u in us], 200, 1), (lambda: [g.neighbors(u) for u in us], 200, 1),  # list neighbours
                (lambda: [Db[u, v] for u, v in zip(us, vs)], 200, 1), (lambda: [g.has_edge(u, v) for u, v in zip(us, vs)], 200, 1),  # test an edge
                (lambda: D @ x, 1, 5), (lambda: g.matmul(x), 1, 5)]                   # A @ x; each job: (work, questions in it, repeats)
        t = [best_time(f, inner=k) / q * 1e6 for f, q, k in jobs]                   # microseconds per question
        out.append((n, bm, bc, t))                                                    # for the figure
        print(f"{n:5d}  {len(g.idx) // 2:6d}  {bm:15,d}  {bc:12,d}  {bm / bc:4.0f}x    {t[0]:6.2f} / {t[1]:.2f}      "
              f"{t[2]:6.2f} / {t[3]:.2f}    {t[4]:7.0f} / {t[5]:.0f}")
        assert np.allclose(D @ x, g.matmul(x), rtol=1e-4)                             # the two must agree
    print("(CSR counted at 4 bytes per number, enough for 2 billion nodes; this file's NumPy arrays use 8, so twice that)")
    f, y, _, _ = film_graph(); kg, _ = karate()                                       # this week's own graphs
    for name, g in (("Karate Club", kg), ("film graph", f)):                          # their bytes
        print(f"{name}: matrix {g.n ** 2:,} bytes, CSR {4 * (g.n + 1 + len(g.idx)):,} bytes; {len(g.idx) / g.n ** 2:.1%} of the matrix is 1s")
    n = 1000; cut = (n * n / 4 - n - 1) / n ** 2                                      # 4(n + 1 + nnz) = n^2, solved for nnz / n^2
    print(f"at 1 byte per matrix entry and 4 per CSR number, the matrix is smaller once more than {cut:.1%} of a 1,000-node matrix is filled "
          f"(1 bit per entry would move that to {(n * n / 32 - n - 1) / n ** 2:.1%})")
    print(f"a million people with 100 friends each: matrix {1e12 / 1e12:.0f} TB, CSR {4 * (1e6 + 1 + 1e8) / 1e6:.0f} MB")
    return out                                                                        # for the figure


def demo_bipartite():                                   # two kinds of node in one graph
    head("5. Users and films in one graph (bipartite), and what two steps count")     # the heading
    u, i, r, _ = d154.load_movielens(); nu, ni = u.max() + 1, i.max() + 1              # 943 users, 1,682 films
    g = Graph.from_edges(nu + ni, np.stack([u, nu + i], 1))                           # users first, then films: every rating is a link
    print(f"{nu} users + {ni:,} films = {g.n:,} nodes; {len(g.edges()):,} edges; users linked to users: "
          f"{int(((g.rows() < nu) & (g.idx < nu)).sum())}; films linked to films: {int(((g.rows() >= nu) & (g.idx >= nu)).sum())}")
    B = np.zeros((nu, ni)); B[u, i] = 1; a, b = 49, 180                               # the rating table; two films (Star Wars, Return of the Jedi)
    x = np.zeros(g.n); x[nu + a] = 1; two = g.matmul(g.matmul(x))                     # start at film a; take two steps
    print(f"from Star Wars, two steps back to a film: {two[nu + b]:.0f} walks reach Return of the Jedi; "
          f"people who rated both, counted in the table: {int((B[:, a] * B[:, b]).sum())}")
    print(f"   all films at once: equal to column {a} of B^T B: {bool((two[nu:] == B.T @ B[:, a]).all())}")
    print("so the film graph of section 3 is a two-step summary of this one: its links come from shared raters")


def plot_results(kg, ky, films, costs):                 # the figures' data panels
    import networkx as nx                                                             # used only to place the dots
    g, y, h, null = films; fig = plt.figure(figsize=(15, 9))                          # canvas
    ax = fig.add_subplot(2, 3, 1); pos = nx.spring_layout(nx.Graph(kg.edges().tolist()), seed=7)  # friends near each other
    P = np.array([pos[k] for k in range(34)])                                         # one point per person
    for a, b in kg.edges():                                                           # every friendship
        ax.plot(P[[a, b], 0], P[[a, b], 1], "-", color="0.75", lw=0.8, zorder=1)      # a line
    ax.scatter(P[:, 0], P[:, 1], c=np.where(ky == 0, "#1F6F99", "#C97A16"), s=30 + 22 * kg.degree(), zorder=2)  # size: degree
    for k in range(34):                                                               # every person
        ax.text(P[k, 0], P[k, 1], str(k), ha="center", va="center", fontsize=7, color="w", zorder=3)  # their number
    ax.axis("off"); ax.set_title("1. The Karate Club (colour: side joined; size: degree)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 2); o = np.lexsort((np.arange(34), ky)); ax.imshow(kg.dense()[np.ix_(o, o)], cmap="Greys")  # sorted by side
    ax.axhline(16.5, color="C3", lw=1); ax.axvline(16.5, color="C3", lw=1)            # where the sides meet
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title("2. Its matrix, members sorted by side", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 3); o = np.argsort(y, kind="stable"); e = np.argsort(o)[g.edges()]  # films sorted by genre
    ax.plot(np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]], ".", ms=1, color="k"); ax.set_xlim(0, g.n); ax.set_ylim(g.n, 0)  # a dot per link
    cuts = np.cumsum(np.bincount(y))                                                  # where each genre ends
    for c in cuts[:-1]:                                                               # the borders
        ax.axhline(c, color="C3", lw=0.8); ax.axvline(c, color="C3", lw=0.8)          # lines between genres
    ax.set_yticks(cuts - np.bincount(y) / 2); ax.set_yticklabels(GENRES, fontsize=8); ax.set_xticks([]); ax.set_aspect("equal")  # names
    ax.set_title("3. The film graph's matrix, films sorted by genre", fontsize=10)   # title
    ax = fig.add_subplot(2, 3, 4); ax.hist(null, bins=8, color="0.6", label="links shuffled, degrees kept (20)")  # the null
    ax.axvline(h, color="C3", label="the real film graph"); ax.set_xlabel("share of links joining the same genre"); ax.legend(fontsize=8)  # labels
    ax.set_ylabel("shuffled graphs"); ax.set_title("4. Linked films share a genre far more than chance", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 5); n = [c[0] for c in costs]                          # memory by size
    ax.loglog(n, [c[1] / 1e6 for c in costs], "o-", label="matrix, 1 byte per entry"); ax.loglog(n, [c[2] / 1e6 for c in costs], "s-", label="CSR")  # two curves
    ax.set_xticks(n); ax.set_xticklabels(n); ax.minorticks_off(); ax.set_xlabel("nodes (about 10 neighbours each)"); ax.set_ylabel("megabytes")  # labels
    ax.legend(fontsize=8); ax.set_title("5. Memory", fontsize=10)                     # title
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: times
    for k, (name, m) in enumerate((("list neighbours", "o"), ("test an edge", "s"), ("A @ x", "^"))):  # three jobs
        ax.loglog(n, [c[3][2 * k] for c in costs], m + "-", color=f"C{k}", label=f"{name}: matrix")  # solid: matrix
        ax.loglog(n, [c[3][2 * k + 1] for c in costs], m + "--", color=f"C{k}", label=f"{name}: CSR")  # dashed: CSR
    ax.set_xticks(n); ax.set_xticklabels(n); ax.minorticks_off(); ax.set_xlabel("nodes"); ax.set_ylabel("microseconds (fastest of 25)")  # labels
    ax.legend(fontsize=7, ncol=2, handlelength=4); ax.set_ylim(top=3e5); ax.set_title("6. Time for three jobs", fontsize=10)  # title
    fig.suptitle("Day 217: storing who is connected to whom", fontsize=12)            # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "graph_representations_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one graph, four ways of storing it
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas
    P = {0: (0.6, 3.3), 1: (0.6, 1.7), 2: (1.7, 2.5), 3: (2.7, 2.5), 4: (2.3, 1.2)}  # where the five nodes sit
    for a, b in ((0, 1), (0, 2), (1, 2), (2, 3)):                                     # the four edges
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], "k-", lw=1.5, zorder=1)       # a line
    for k, (x, y) in P.items():                                                       # the nodes
        ax.scatter([x], [y], s=520, c="#1F6F99", zorder=2); ax.text(x, y, str(k), color="w", ha="center", va="center", fontsize=12, zorder=3)  # dot and number
    ax.text(1.65, 4.2, "the graph", ha="center", fontsize=11, weight="bold")          # its name

    def box(x, w, title, body, c, foot):                # one representation
        ax.add_patch(FancyBboxPatch((x, 0.95), w, 2.85, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x + w / 2, 4.2, title, ha="center", fontsize=11, weight="bold")       # its name
        ax.text(x + w / 2, 2.4, body, ha="center", va="center", fontsize=10, family="monospace", linespacing=1.5)  # what is stored
        ax.text(x + w / 2, 0.45, foot, ha="center", va="center", fontsize=9)          # its cost

    box(3.5, 1.5, "edge list", "0 1\n0 2\n1 2\n2 3", "#FFF3D6", "2m numbers\nto find anything: scan it")  # pairs
    box(5.4, 1.9, "matrix", "0 1 1 0 0\n1 0 1 0 0\n1 1 0 1 0\n0 0 1 0 0\n0 0 0 0 0", "#E6F1FB", "n x n entries\nany pair: one look")  # table
    box(7.7, 1.7, "lists", "0: 1 2\n1: 0 2\n2: 0 1 3\n3: 2\n4: -", "#E1F5EE", "n lists, 2m numbers\nneighbours: ready")  # lists
    box(9.8, 2.1, "CSR", "idx: 1 2 0 2\n     0 1 3 2\nptr: 0 2 4 7\n     8 8", "#F4EEFC", "n + 1 + 2m numbers\nneighbours: a slice")  # two arrays
    fig.savefig(os.path.join(HERE, "graph_representations_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); demo_five()                                                     # timing; section 1
    kg, ky = demo_karate(); films = demo_films()                                      # sections 2 and 3
    costs = demo_cost(); demo_bipartite()                                             # sections 4 and 5
    plot_results(kg, ky, films, costs); draw_diagram()                                # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
