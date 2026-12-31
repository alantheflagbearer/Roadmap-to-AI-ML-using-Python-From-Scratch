"""
Day 218 Exercise -- Walking a Graph

Week 32's second part: breadth-first and depth-first search on Day 217's
Graph, and what they are used for in the rest of the week.

    bfs(g, sources, value)        distance to the nearest start; numbers carried along shortest paths
    dfs(g, start)                 nodes in depth-first order
    components(g)                 a number per node: the same if some path joins them
    sample_neighbors(g, u, s, rng)   up to s random neighbours
    label_split(y, per, seed)     which labels a method may see: train, validation, test
    topo_order(out, inputs)       every node of a calculation after its inputs

NumPy only. Checked by hand on six nodes.
"""
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph


def arcs_from(g, nodes):                                # every link leaving `nodes`: (from, to), without a Python loop
    start, cnt = g.ptr[nodes], g.degree()[nodes]; total = int(cnt.sum())              # where each list starts, and its length
    pos = np.repeat(start - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(total) if total else np.zeros(0, int)  # positions in g.idx
    return np.repeat(nodes, cnt), g.idx[pos]                                          # one entry per link


def bfs(g, sources, value=None):                        # breadth-first search from one or many starts at once
    dist = np.full(g.n, -1); front = np.unique(sources); dist[front] = 0; d = 0       # -1: not reached yet; ring 0 is the starts
    val = np.zeros((g.n, 1)) if value is None else value.astype(float).copy()         # numbers to carry outwards along shortest paths
    if value is None:                                                                 # by default each start carries a 1,
        val[front] = 1                                                                # so val counts shortest paths
    while len(front):                                                                 # one ring at a time
        a, b = arcs_from(g, front); new = dist[b] < 0; a, b = a[new], b[new]; d += 1  # links from this ring to nodes not seen before
        dist[b] = d; np.add.at(val, b, val[a]); front = np.unique(b)                  # they form the next ring, and add up what reaches them
    return dist, val                                                                  # distance to the nearest start; the sums carried


def dfs(g, start):                                      # depth-first search: the nodes in the order first visited
    seen, order, stack = set(), [], [start]                                           # visited; the answer; what is still to do
    while stack:                                                                      # until nothing is left
        u = stack.pop()                                                               # the most recently added
        if u in seen:                                                                 # reached meanwhile by another path
            continue                                                                  # skip it
        seen.add(u); order.append(int(u)); stack.extend(int(v) for v in g.neighbors(u)[::-1] if v not in seen)  # visit; smallest neighbour on top
    return order                                                                      # every node reachable from start


def components(g):                                      # a component number per node: same number = connected by some path
    comp = np.full(g.n, -1); k = 0                                                    # none yet
    for u in range(g.n):                                                              # every node
        if comp[u] < 0:                                                               # not in a component yet
            comp[bfs(g, [u])[0] >= 0] = k; k += 1                                     # everything reachable from it is
    return comp                                                                       # 0, 1, 2, ...


def sample_neighbors(g, u, s, rng):                     # up to s of u's neighbours, drawn without replacement
    nb = g.neighbors(u); return nb if len(nb) <= s else rng.choice(nb, s, replace=False)  # all of them if there are few


def label_split(y, per, seed):                          # which labels a method may see: train, validation and test masks
    fixed = np.random.RandomState(217); r = np.random.RandomState(seed)               # the test half never changes; the training draw does
    test, train = np.zeros(len(y), bool), np.zeros(len(y), bool)                      # masks
    for c in np.unique(y):                                                            # every class
        k = np.flatnonzero(y == c); test[fixed.permutation(k)[:len(k) // 2]] = True   # half of it is for testing, in every split
        train[r.permutation(np.flatnonzero((y == c) & ~test))[:per]] = True           # `per` labelled nodes from the other half
    return train, ~train & ~test, test                                                # what is left of that half is for choosing settings


def topo_order(out, inputs):                            # depth-first topological order: every node after all of its inputs
    seen, order = set(), []                                                           # visited; the answer

    def visit(v):                                       # one node
        if v not in seen:                                                             # only once
            seen.add(v)                                                               # mark it
            for u in inputs(v):                                                       # everything it was computed from
                visit(u)                                                              # comes first
            order.append(v)                                                           # then the node itself
    visit(out); return order                                                          # reversed, this is the order backpropagation needs


def hand_check():                                       # small cases worked out by hand
    g = d217.Graph.from_edges(6, [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)])            # a square 0-1-3-2, and a separate pair 4-5
    dist, paths = bfs(g, [0])                                                         # from node 0
    print(f"distances from 0: {dist.tolist()} (0, 1, 1, 2; 4 and 5 are never reached: -1)")
    print(f"shortest paths from 0: {paths[:, 0].astype(int).tolist()} (two ways to node 3: by 1 or by 2)")
    d2, v = bfs(g, [1, 5], np.array([[0, 0], [1, 0], [0, 0], [0, 0], [0, 0], [0, 1.0]]))  # two starts, each with its own vote
    print(f"from 1 and 5 together: distances {d2.tolist()} (1, 0, 2, 1, 1, 0); node 2's votes {v[2].astype(int).tolist()} "
          f"(two shortest paths from node 1: by 0 and by 3), node 4's {v[4].astype(int).tolist()}")
    print(f"depth first from 0: {dfs(g, 0)} (0, then 1, then 1's other neighbour 3, then 2)")
    print(f"components: {components(g).tolist()} (the square, then the pair)")
    s = sample_neighbors(g, 0, 1, np.random.RandomState(0)); t = sample_neighbors(g, 0, 5, np.random.RandomState(0))  # 1 of 2; up to 5 of 2
    print(f"one of node 0's neighbours: {s.tolist()}; at most five of them: {t.tolist()} (it has only two)")
    y = np.array([0] * 10 + [1] * 6); tr, va, te = label_split(y, 2, 0)               # ten of one class, six of the other
    print(f"label_split, 2 per class: train {[int((tr & (y == c)).sum()) for c in (0, 1)]}, validation "
          f"{[int((va & (y == c)).sum()) for c in (0, 1)]}, test {[int((te & (y == c)).sum()) for c in (0, 1)]} (halves 5 and 3 for testing; 2 each; the rest)")
    print(f"   another seed: the same test nodes {bool((label_split(y, 2, 1)[2] == te).all())}, "
          f"the same training nodes {bool((label_split(y, 2, 1)[0] == tr).all())}")
    made = {"out": ["h", "sum"], "sum": ["h", "x"], "h": ["x"], "x": []}              # out = h (h + x), h = x^2
    print(f"topological order of out = h (h + x): {topo_order('out', made.get)} (x, then h, then the sum, then out)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
