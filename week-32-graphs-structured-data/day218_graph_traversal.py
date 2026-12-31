"""
Day 218: Graph Traversal -- Walking a Graph, and Four Jobs It Does in Machine Learning

TRAVERSAL means visiting a graph's nodes by following its links.
BREADTH-FIRST SEARCH (BFS) goes ring by ring: first the neighbours, then
their neighbours. The ring a node is in is its distance from the start.
DEPTH-FIRST SEARCH (DFS) follows one path to its end, then backs up.

  1. both on the Karate Club, checked against networkx
  2. few labels: name a film's genre after the nearest films whose genre
     is known (BFS from many starts at once)
  3. how many nodes a graph network must read: rings grow fast, and a
     small random sample of each ring gives an unbiased estimate
  4. near-duplicate images: CONNECTED COMPONENTS find whole families of
     copies, and splitting train and test by family stops a leak that
     makes a classifier look better than it is
  5. the order backpropagation needs: a depth-first TOPOLOGICAL ORDER, and
     the wrong gradient that a breadth-first order gives

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph, karate, film_graph, GENRES


# =============================================================================
# THE PARTS (copied unchanged into day218_exercise.py)
# =============================================================================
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


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def demo_walks():                                       # both searches, checked
    head("1. Breadth first and depth first on the Karate Club, from node 0")          # the heading
    import networkx as nx                                                             # used only as a check
    g, y = d217.karate(); G = nx.Graph(g.edges().tolist()); dist, paths = bfs(g, [0])  # our graph; the library's; our search
    for d in range(dist.max() + 1):                                                   # ring by ring
        print(f"   ring {d}: {np.flatnonzero(dist == d).tolist()}")
    ref = nx.single_source_shortest_path_length(G, 0)                                 # the library's distances
    cnt = [len(list(nx.all_shortest_paths(G, 0, v))) for v in range(34)]              # the library's number of shortest paths
    print(f"distances equal networkx's: {all(ref[v] == dist[v] for v in range(34))}; numbers of shortest paths too: "
          f"{bool((np.array(cnt) == paths[:, 0]).all())} (from 0 to 33: {paths[33, 0]:.0f}, all of length {dist[33]})")
    order = dfs(g, 0); ring = dist[order]                                             # depth first
    print(f"depth first visits the same {len(order)} people in another order: {order[:12]} ...")
    print(f"   the rings of those twelve: {ring[:12].tolist()} (breadth first would give 0, then 1 sixteen times)")
    ok = order == list(nx.dfs_preorder_nodes(G, 0, sort_neighbors=sorted))            # the library's depth-first order
    print(f"   the same order as networkx's depth-first search: {ok}")
    d2, votes = bfs(g, [0, 33], np.eye(2)[[0 if v == 0 else 1 for v in range(34)]] * np.isin(np.arange(34), [0, 33])[:, None])  # both leaders at once
    pick = np.where(votes[:, 0] == votes[:, 1], -1, votes.argmax(1))                  # the nearer leader; more shortest paths breaks ties
    print(f"naming each member after the nearer leader (0 or 33): {int((pick == y).sum())} of 34 right, {int((pick < 0).sum())} tied, "
          f"{int(((pick >= 0) & (pick != y)).sum())} wrong")
    return g, y, dist                                                                 # for the figure


def nearest_label(g, y, train, k=4):                    # name each node after the nearest labelled nodes
    F = np.eye(k)[y] * train[:, None]; dist, votes = bfs(g, np.flatnonzero(train), F)  # each label starts as one vote for its class
    votes = votes / F.sum(0)                                                          # classes with more labels do not start ahead
    return votes.argmax(1), dist                                                      # the class with most shortest paths; how far it was


def demo_labels(per=(1, 3, 5, 10, 20), runs=20):        # few labels, spread by distance
    head("2. Naming films after the nearest films with a known genre")                # the heading
    g, y, _, _ = d217.film_graph(); test = label_split(y, 1, 0)[2]                    # the film graph; the fixed test half
    p = np.bincount(y[test]) / test.sum()                                             # the test half's genres
    print(f"test films: {test.sum()} (the same in every split); always {d217.GENRES[p.argmax()]}: {p.max():.1%}; mean over the four genres 25.0%")
    print(f"{runs} draws of the labelled films each; 'per genre' = the mean of the four genres' accuracies")
    print("labels per genre   films with a labelled neighbour   mean distance   accuracy (standard error)   per genre")
    out = []                                                                          # for the figure
    for k in per:                                                                     # more labels each time
        R = []                                                                        # one row per draw
        for s in range(runs):                                                         # every draw
            tr, _, te = label_split(y, k, s); pred, dist = nearest_label(g, y, tr)    # who is labelled; the guesses
            R.append(((dist[te] == 1).mean(), dist[te].mean(), (pred[te] == y[te]).mean(),  # reach, distance, accuracy
                      np.mean([(pred[te & (y == c)] == c).mean() for c in range(4)])))  # and the mean of the four genres
        R = np.array(R); m = R.mean(0); se = R[:, 2].std(ddof=1) / np.sqrt(runs); out.append((k, m[2], se, m[3]))  # averages
        print(f"{k:16d}   {m[0]:30.1%}   {m[1]:13.2f}   {m[2]:17.1%} ({se:.1%})   {m[3]:9.1%}")
    return g, y, p.max(), out                                                         # for the figure


def demo_rings(g, draws=20_000):                        # how much a k-layer graph network must read
    head("3. Rings grow fast: what a graph network must read")                        # the heading
    D = np.stack([bfs(g, [u])[0] for u in range(g.n)])                                # every distance on the film graph
    reach = np.array([[(D[u] <= k).sum() for k in range(1, D.max() + 1)] for u in range(g.n)])  # films within k steps
    for k in range(reach.shape[1]):                                                   # every radius
        print(f"   within {k + 1} step{'s' if k else ' '}: median {np.median(reach[:, k]):4.0f} films, largest {reach[:, k].max():4d} "
              f"({np.median(reach[:, k]) / g.n:.0%} of the graph at the median)")
    rng = np.random.RandomState(0); u = int(g.degree().argmax()); x = rng.randn(g.n)  # the best-connected film; a number per film
    nb = g.neighbors(u); true = x[nb].mean(); dg = len(nb)                            # the mean over all its neighbours
    print(f"estimating the mean of one number over a film's {dg} neighbours from a random sample (true mean {true:+.4f}), {draws:,} draws each:")
    S = []                                                                            # for the figure
    for s in (2, 5, 10, 25):                                                          # sample sizes
        e = np.array([x[sample_neighbors(g, u, s, rng)].mean() for _ in range(draws)])  # many samples of s neighbours
        th = np.sqrt(x[nb].var(ddof=1) * (1 / s - 1 / dg))                            # the textbook spread, sampling without replacement
        S.append((s, e.std(), th))                                                    # for the figure
        print(f"   {s:2d} neighbours: mean of the estimates {e.mean():+.4f} (standard error {e.std() / np.sqrt(draws):.4f}); "
              f"spread {e.std():.4f}, formula {th:.4f}")
    size = np.array([len(two_rings(g, v, 5, rng)) for v in range(g.n)])               # a 5-by-5 sample around every film
    print(f"two rings with at most 5 sampled neighbours per film: median {np.median(size):.0f} films to read, at most {size.max()} "
          f"(1 + 5 + 25 = 31), against a median of {np.median(reach[:, 1]):.0f} for the full two rings")
    return reach, S, size                                                             # for the figure


def two_rings(g, u, s, rng):                            # the films read when each step samples at most s neighbours
    one = sample_neighbors(g, u, s, rng); two = [sample_neighbors(g, v, s, rng) for v in one]  # the first ring, then the second
    return np.unique(np.concatenate([[u], one] + two))                                # each film once


def load_digits(n, seed):                               # n MNIST training images (cached on disk since Week 18), as numbers 0-255
    z = np.load(os.path.join(os.path.expanduser("~"), "scikit_learn_data", "mnist_784_uint8.npz"))  # 70,000 images
    k = np.random.RandomState(seed).permutation(60_000)[:n]                           # a random choice from the first 60,000
    X, y = (z[f] for f in z.files[:2]); return X[k].reshape(-1, 28, 28).astype(float), y[k].astype(int)  # images; digits


def shift(im, dx, dy):                                  # move an image by whole pixels (the edge wraps; digits have blank borders)
    return np.roll(im, (dy, dx), (-2, -1))                                            # down by dy, right by dx


def make_copies(X, y, rng, share=0.4):                  # some images are re-saved several times, each copy made from the previous one
    Z, lab, fam, first = list(X), list(y), list(range(len(X))), [True] * len(X)       # the originals: each its own family
    for k in np.flatnonzero(rng.rand(len(X)) < share):                                # 4 images in 10
        im = X[k]                                                                     # start from the original
        for _ in range(rng.randint(1, 5)):                                            # 1 to 4 copies, in a chain
            dx, dy = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.randint(4)]               # moved one pixel
            im = np.clip(shift(im, dx, dy) + rng.randn(28, 28) * 8, 0, 255)           # with a little noise
            Z.append(im); lab.append(y[k]); fam.append(k); first.append(False)        # keep it, with its true family
    o = rng.permutation(len(Z)); return tuple(np.array(a)[o] for a in (Z, lab, fam, first))  # shuffled: images, digits, families, original or copy


def pair_distance(Z):                                   # for every two images: their distance after the best shift of at most one pixel
    F = Z.reshape(len(Z), -1).astype(np.float32); sq = (F ** 2).sum(1); best = np.full((len(Z), len(Z)), np.inf, np.float32)  # flat; squared lengths
    for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:                         # stay, or one pixel in four directions
        S = shift(Z, dx, dy).reshape(len(Z), -1).astype(np.float32)                   # every image moved
        best = np.minimum(best, sq[:, None] + sq - 2 * (S @ F.T))                     # |a|^2 + |b|^2 - 2 a.b (a shift keeps |a|)
    np.fill_diagonal(best, np.inf); return np.sqrt(np.maximum(best, 0))               # not to itself


def nn_accuracy(Ztr, ytr, Zte, yte):                    # one-nearest-neighbour classifier
    A, B = Ztr.reshape(len(Ztr), -1).astype(np.float32), Zte.reshape(len(Zte), -1).astype(np.float32)  # flat images
    D = (A ** 2).sum(1) - 2 * B @ A.T                                                 # squared distances, up to a constant per test image
    return float((ytr[D.argmin(1)] == yte).mean())                                    # share given the right digit


def demo_leak(base=1000, sets=10, splits=4):            # near-duplicates that straddle the split
    head("4. Near-duplicate images: connected components against a leak")             # the heading
    X, y0 = load_digits(sets * base + 5000, 0); fresh, yf = X[-5000:], y0[-5000:]     # images; the last 5,000 are kept apart
    res, tot = {"rows": [], "families": []}, np.zeros(6, int)                         # accuracies; counts over all collections
    print(f"{sets} collections of {base:,} different MNIST digits; in each, 40% re-saved 1 to 4 times (each copy: the previous one moved a pixel, plus noise)")
    for c in range(sets):                                                             # every collection
        rng = np.random.RandomState([0, c]); k = slice(c * base, (c + 1) * base)      # dice; its digits
        Z, y, fam, orig = make_copies(X[k], y0[k], rng); D = pair_distance(Z); near = D.min(1)  # the messy rows; distances; to the nearest other row
        s = np.sort(near); w = np.argmax(s[1:] / s[:-1]); cut = np.sqrt(s[w] * s[w + 1])  # cut where they jump by the largest factor
        e = np.argwhere(np.triu(D < cut)); comp = components(d217.Graph.from_edges(len(Z), e))  # link near-duplicates; find the families
        a, b = np.triu_indices(len(Z), 1); same, found = fam[a] == fam[b], comp[a] == comp[b]  # every pair: truly related? put together?
        tot += [len(Z), comp.max() + 1, same.sum(), (D[a, b][same] < cut).sum(), found[same].sum(), (found & ~same).sum()]  # add up
        if c == 0:                                                                    # keep the first collection for the figure
            keep = (near, cut, Z, fam)                                                # distances, the cut, the rows and their families
            print(f"the first: {len(Z):,} rows; distances to the nearest other row jump by their largest factor from "
                  f"{s[w]:.0f} to {s[w + 1]:.0f}; closer than {cut:.0f} = near-duplicate")
        one = {"rows": [], "families": []}                                            # this collection's splits
        for q in range(splits):                                                       # several splits
            q = np.random.RandomState([1, c, q]); order = q.permutation(comp.max() + 1)  # dice; the families in random order
            test_f = order[np.cumsum(np.bincount(comp)[order]) <= 0.2 * len(Z)]       # families for about 20% of the rows
            for name, te in (("rows", q.rand(len(Z)) < 0.2), ("families", np.isin(comp, test_f))):  # split by row; split by family
                one[name].append([nn_accuracy(Z[~te], y[~te], *t) for t in ((Z[te], y[te]), (fresh, yf), (Z[te & orig], y[te & orig]))])  # test rows; new images; originals only
        for name in res:                                                              # one average per collection
            res[name].append(np.mean(one[name], 0))                                   # collections are independent; splits of one are not
    print(f"all {sets}: {tot[0]:,} rows; {tot[1]:,} connected components for {sets * base:,} true families")
    print(f"   {tot[2]:,} pairs from one family: {tot[3] / tot[2]:.1%} joined by a direct link, {tot[4] / tot[2]:.1%} in one component; "
          f"unrelated pairs in one component: {tot[5]}")
    for name, R in res.items():                                                       # both ways
        R = np.array(R); d = R[:, 0] - R[:, 1]                                        # how far the test score is from the truth
        print(f"split by {name:8s}: test accuracy {R[:, 0].mean():.1%}; the same models on 5,000 new digits {R[:, 1].mean():.1%}; "
              f"test minus truth {100 * d.mean():+.1f} points (standard error over collections {100 * d.std(ddof=1) / np.sqrt(sets):.1f})")
        o = R[:, 2] - R[:, 1]                                                         # copies drift off centre; originals and new digits do not
        print(f"   counting only the original, centred images of the test part: {R[:, 2].mean():.1%}; minus truth "
              f"{100 * o.mean():+.1f} points ({100 * o.std(ddof=1) / np.sqrt(sets):.1f})")
    return keep[0], keep[1], res, keep[2:]                                            # for the figure


class Value:                                            # one number in a calculation, which remembers what it was made from
    def __init__(self, data, inputs=(), slopes=()):     # its value; its inputs; d(this) / d(each input)
        self.data, self.inputs, self.slopes, self.grad = data, inputs, slopes, 0.0    # grad: d(output) / d(this), filled in later


def add(a, b): return Value(a.data + b.data, (a, b), (1.0, 1.0))      # a + b: both slopes are 1
def mul(a, b): return Value(a.data * b.data, (a, b), (b.data, a.data))  # a b: each slope is the other factor


def calculation(x):                                     # h = x^2, out = h (h + x): h is used twice, at different depths
    X = Value(x); h = mul(X, X); return X, h, mul(h, add(h, X))                       # the input; the shared part; the output


def backward(out, order):                               # push gradients back through the nodes in the given order
    out.grad = 1.0                                                                    # d(out) / d(out)
    for v in order:                                                                   # one node at a time
        for u, s in zip(v.inputs, v.slopes):                                          # everything it was made from
            u.grad += s * v.grad                                                      # the chain rule, using v's gradient AS IT IS NOW


def demo_topo():                                        # why backpropagation needs a depth-first order
    head("5. The order backpropagation needs")                                        # the heading
    f = lambda x: x ** 2 * (x ** 2 + x); x = 3.0; true = (f(x + 1e-5) - f(x - 1e-5)) / 2e-5  # x^4 + x^3; its slope, measured
    X, _, out = calculation(x); backward(out, topo_order(out, lambda v: v.inputs)[::-1])  # outputs first, by depth-first search
    print(f"out = h (h + x) with h = x^2, at x = 3: out = {out.data:.0f}; slope by central differences {true:.4f} (by hand 4x^3 + 3x^2 = 135)")
    print(f"   reversed topological order: {X.grad:.4f}")
    X2, _, out2 = calculation(x); order, k = [out2], 0                                # the same calculation again
    while k < len(order):                                                             # breadth first from the output
        order += [u for u in order[k].inputs if all(u is not w for w in order)]; k += 1  # each node once, in the order first seen
    backward(out2, order)                                                             # too early for h
    print(f"   breadth-first order from the output: {X2.grad:.4f} (h passes its gradient on before h + x has added its share)")
    return X.grad, X2.grad, true                                                      # for the guide


def plot_results(club, lab, rings, leak):               # the figures' data panels
    import networkx as nx                                                             # used only to place the dots
    g, y, dist = club; fig = plt.figure(figsize=(15, 9))                              # canvas
    ax = fig.add_subplot(2, 3, 1); pos = nx.spring_layout(nx.Graph(g.edges().tolist()), seed=15); P = np.array([pos[k] for k in range(34)])  # where to put them
    for a, b in g.edges():                                                            # every friendship
        ax.plot(P[[a, b], 0], P[[a, b], 1], "-", color="0.8", lw=0.8, zorder=1)       # a line
    sc = ax.scatter(P[:, 0], P[:, 1], c=dist, cmap="viridis_r", s=190, zorder=2)      # colour: ring
    for k in range(34):                                                               # every person
        ax.text(P[k, 0], P[k, 1], str(k), ha="center", va="center", fontsize=7, color="w" if dist[k] > 1 else "k", zorder=3)  # their number
    fig.colorbar(sc, ax=ax, ticks=range(dist.max() + 1), fraction=0.046); ax.axis("off"); ax.set_title("1. Rings around node 0", fontsize=10)  # legend and title
    ax = fig.add_subplot(2, 3, 2); _, _, maj, out = lab; k = [o[0] for o in out]      # 2: accuracy by labels
    ax.errorbar(k, [100 * o[1] for o in out], [200 * o[2] for o in out], fmt="o-", capsize=3, label="accuracy (bars: 2 standard errors)")  # accuracy
    ax.plot(k, [100 * o[3] for o in out], "s--", label="mean of the four genres"); ax.axhline(100 * maj, color="0.4", ls=":", label="accuracy of always Drama")  # per genre; baseline
    ax.set_xticks(k); ax.set_xlabel("labelled films per genre"); ax.set_ylabel("test films right (%)"); ax.legend(fontsize=8)  # labels
    ax.set_title("2. A film named after the nearest labelled films", fontsize=10)     # title
    reach, S, size = rings; ax = fig.add_subplot(2, 3, 3)                             # 3: ring sizes
    ax.boxplot([reach[:, j] for j in range(5)] + [size], tick_labels=[f"{j + 1}" for j in range(5)] + ["2, sampled\n5 per film"])  # sizes
    ax.set_xlabel("steps from a film"); ax.set_ylabel("films reached"); ax.set_title("3. How many films a graph network reads", fontsize=10)  # labels
    near, cut, res, (Z, fam) = leak; ax = fig.add_subplot(2, 3, 4); ax.hist(near, bins=60, color="0.5")  # 4: nearest distances
    ax.axvline(cut, color="C3", label=f"cut at {cut:.0f}"); ax.set_xlabel("distance to the nearest other row (best one-pixel shift)"); ax.set_ylabel("rows")  # the cut
    ax.legend(fontsize=8); ax.set_title("4. Near-duplicates stand apart", fontsize=10)  # title
    big = np.bincount(fam).argmax(); k = np.flatnonzero(fam == big)[:5]; ax = fig.add_subplot(2, 3, 5)  # 5: one family
    ax.imshow(np.hstack([Z[j] for j in k]), cmap="gray"); ax.axis("off"); ax.set_title(f"5. One family of {np.bincount(fam).max()} near-duplicates", fontsize=10)  # side by side
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: measured against true
    for j, (name, R) in enumerate(res.items()):                                       # both ways of splitting
        R = 100 * np.array(R); jit = np.linspace(-0.08, 0.08, len(R))                 # one dot per collection, spread sideways
        ax.plot(j - 0.25 + jit, R[:, 0], "o", ms=4, color="C0", label="on its test part" if j == 0 else None)  # measured
        ax.plot(j + jit, R[:, 2], "^", ms=4, color="C2", label="on its test part, originals only" if j == 0 else None)  # centred images
        ax.plot(j + 0.25 + jit, R[:, 1], "s", ms=4, color="C1", label="on 5,000 new digits" if j == 0 else None)  # true
    ax.set_xticks([0, 1]); ax.set_xticklabels(["split by row", "split by family"]); ax.set_ylabel("1-nearest-neighbour accuracy (%)"); ax.legend(fontsize=7.5)  # labels
    ax.set_title("6. Splitting by row flatters the classifier", fontsize=10)          # title
    fig.suptitle("Day 218: walking a graph, and what machine learning uses it for", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "graph_traversal_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the two orders on one small tree, and the four jobs
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas
    T = {0: (0, 0), 1: (-1, 1), 2: (1, 1), 3: (-1.45, 2), 4: (-0.55, 2), 5: (0.55, 2), 6: (1.45, 2)}  # a tree: (sideways, depth)
    for x0, title, num in ((1.8, "breadth first: ring by ring", [1, 2, 3, 4, 5, 6, 7]), (5.4, "depth first: one path, then back", [1, 2, 5, 3, 4, 6, 7])):  # both orders
        at = {k: (x0 + 0.95 * a, 3.3 - 1.05 * b) for k, (a, b) in T.items()}          # positions on the canvas
        for a, b in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):                 # the links
            ax.plot([at[a][0], at[b][0]], [at[a][1], at[b][1]], "k-", lw=1.2, zorder=1)  # a line
        for k in T:                                                                   # the nodes
            ax.scatter(*at[k], s=480, color="#1F6F99" if x0 < 3 else "#C97A16", zorder=2)  # a dot
            ax.text(*at[k], str(num[k]), color="w", ha="center", va="center", fontsize=11, zorder=3)  # when it is visited
        ax.text(x0, 4.2, title, ha="center", fontsize=11, weight="bold")              # its name
        ax.text(x0, 0.45, "queue: first in, first out" if x0 < 3 else "stack: last in, first out", ha="center", fontsize=9.5)  # what drives it
    jobs = (("nearest labels", "name a node after its nearest known ones"), ("rings", "what a graph network must read"),  # today's uses...
            ("components", "keep near-duplicates on one side of a split"), ("topological order", "the order backpropagation needs"))  # ...four of them
    for k, (a, b) in enumerate(jobs):                                                 # one box each
        yb = 3.75 - 1.0 * k; ax.add_patch(FancyBboxPatch((7.6, yb - 0.36), 4.2, 0.72, boxstyle="round,pad=0.05", fc="#E1F5EE" if k < 3 else "#FFF3D6", ec="k"))  # box
        ax.text(9.7, yb + 0.13, a, ha="center", va="center", fontsize=10.5, weight="bold"); ax.text(9.7, yb - 0.17, b, ha="center", va="center", fontsize=9)  # job; why
    fig.savefig(os.path.join(HERE, "graph_traversal_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); club = demo_walks()                                             # timing; section 1
    lab = demo_labels(); rings = demo_rings(lab[0])                                   # sections 2 and 3
    leak = demo_leak(); demo_topo()                                                   # sections 4 and 5
    plot_results(club, lab, rings, leak); draw_diagram()                              # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
