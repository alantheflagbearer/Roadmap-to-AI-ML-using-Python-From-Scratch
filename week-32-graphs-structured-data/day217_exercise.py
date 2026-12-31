"""
Day 217 Exercise -- Storing a Graph

Week 32's first part: one Graph class in CSR form (every neighbour list laid
end to end), the Karate Club, and the film graph the whole week works on.

    Graph(n, src, dst, w)            directed arcs; Graph.from_edges(n, pairs) for undirected graphs
        .neighbors(u) .degree() .has_edge(u, v) .rows() .edges() .dense() .matmul(X)
    karate()                         Zachary's 34 people and 78 friendships; the side each one joined
    film_graph(k, min_ratings)       821 MovieLens films linked by who rated them; each film's genre
    homophily(g, y)                  the share of edges joining two nodes of the same class

NumPy only, on Day 154's MovieLens loader (the data on disk, as in Week 23).
Checked by hand on four nodes.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep an imported script quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-23-recommender-systems"))  # Week 23's parts
with contextlib.redirect_stdout(io.StringIO()):         # Day 154's exercise prints its hand checks when imported
    import day154_exercise as d154                      # Day 154: load_movielens, load_items (MovieLens 100K on disk)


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


def hand_check():                                       # small cases worked out by hand
    g = Graph.from_edges(4, [(0, 1), (1, 2), (2, 0)])                                 # a triangle and a loner, node 3
    print(f"triangle 0-1-2 and a loner 3: ptr {g.ptr.tolist()}, idx {g.idx.tolist()} (lists [1, 2], [0, 2], [0, 1], []: ptr 0 2 4 6 6)")
    print(f"degrees {g.degree().tolist()} (2, 2, 2, 0); edge 0-2: {g.has_edge(0, 2)}; edge 0-3: {g.has_edge(0, 3)} (one, not the other)")
    x = np.array([[1.0, 0], [2, 5], [3, 0], [4, 9]])                                  # two numbers per node
    print(f"A X: {g.matmul(x).astype(int).tolist()} (sums of neighbours' rows: [2+3, 5+0], [1+3, 0], [1+2, 0+5], and [0, 0] for the loner)")
    print(f"equal to the matrix product: {bool((g.dense() @ x == g.matmul(x)).all())}; edges once each: {g.edges().tolist()}")
    d = Graph(3, [0, 0, 2], [2, 1, 0], [0.5, 2.0, 1.0])                               # directed and weighted
    print(f"directed, weighted: node 0 points to {d.neighbors(0).tolist()} with weights {d.w[:2].tolist()} (sorted by node: 1 has 2.0, 2 has 0.5); "
          f"1 -> 0: {d.has_edge(1, 0)}")
    print(f"homophily with classes 0, 0, 1, 1: {homophily(g, np.array([0, 0, 1, 1])):.4f} (only 0-1 of three edges agrees: 1/3)")
    k, y = karate()                                                                   # the club
    print(f"Karate Club: {k.n} people, {len(k.edges())} friendships, sides {np.bincount(y).tolist()}")
    f, c, t, _ = film_graph()                                                         # the week's graph
    print(f"film graph: {f.n} films, {len(f.edges()):,} links, {np.bincount(c).tolist()} per genre ({', '.join(GENRES)}); "
          f"every film has at least 10 neighbours: {bool(f.degree().min() >= 10)}")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
