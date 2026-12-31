"""
Day 220 Exercise -- Graph Convolutional Networks

Week 32's fourth part: a two-layer graph network with its own backward pass
and Adam, trained on a few labelled nodes.

    norm_graph(g)                 links divided by the square roots of both degrees, plus a link to itself
    film_features(ids)            28 numbers per film (raters and release year; no genre)
    forward(W, S, X)              scores for every node; X = None: the inputs are the nodes' identities
    loss_grads(W, S, X, Y, train, wd)   loss on the labelled nodes and every gradient
    train_gcn(S, X, y, train, ...)      Adam; also the guesses made along the way

NumPy only. Checked on graphs small enough to follow by hand.
"""
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph, film_graph


def norm_graph(g):                                      # GCN's weights: add a link to itself, then divide by the square roots of both degrees
    me = np.arange(g.n); src, dst = np.r_[g.rows(), me], np.r_[g.idx, me]; d = np.sqrt(g.degree() + 1.0)  # all arcs; root of degree + 1
    return d217.Graph(g.n, src, dst, 1 / (d[src] * d[dst]))                           # S, stored like any other graph


def film_features(ids):                                 # 28 numbers per film from its ratings and raters; the genre is not among them
    d154 = d217.d154; u, i, r, _ = d154.load_movielens(); folder = os.path.join(d154.DATA, "ml-100k")  # ratings; where the tables are
    table = lambda f: [a.split("|") for a in open(os.path.join(folder, f), encoding="latin-1").read().strip().split("\n")]  # one list per line
    who = table("u.user"); age = np.array([int(a[1]) for a in who]); male = np.array([a[2] == "M" for a in who]); job = np.array([a[3] for a in who])  # raters
    year = np.array([float(a[2][-4:]) if a[2] else np.nan for a in table("u.item")]); year[np.isnan(year)] = np.nanmedian(year)  # release years
    X, jobs = [], sorted(set(job))                                                    # one row per film; 21 occupations
    for f in ids:                                                                     # every film
        k = i == f; a = u[k]                                                          # its ratings; who gave them
        X.append([np.log(k.sum()), r[k].mean(), r[k].std(), male[a].mean(), age[a].mean(), age[a].std(), year[f]] + [(job[a] == j).mean() for j in jobs])  # numbers
    return np.array(X)                                                                # films x 28


def spread(S, H):                                       # average over neighbours; with no graph, leave everything as it is
    return H if S is None else S.matmul(H) if isinstance(S, d217.Graph) else S @ H    # S None: an ordinary network; a graph; or its matrix


def forward(W, S, X, drop=0.0, rng=None):               # two layers; X None: every node's input is its own identity (one-hot)
    n = len(W[0]) if X is None else len(X); keep = lambda shape: 1.0 if not drop else (rng.rand(*shape) >= drop).astype(np.float32) / (1 - drop)  # dropout masks
    M0 = keep((n, 1) if X is None else X.shape); X0 = M0 if X is None else X * M0     # input after dropout
    Z = spread(S, X0 * W[0] if X is None else X0 @ W[0]) + W[1]; H = np.maximum(Z, 0)  # layer 1: weights, average, bias, ReLU
    M1 = keep(H.shape); H1 = H * M1                                                   # dropout again
    return spread(S, H1 @ W[2]) + W[3], (X0, Z, M1, H1)                               # layer 2: scores; what the way back needs


def loss_grads(W, S, X, Y, train, wd, drop=0.0, rng=None):  # cross-entropy on the labelled nodes + weight decay, and every gradient
    O, (X0, Z, M1, H1) = forward(W, S, X, drop, rng); m = int(train.sum())            # scores for ALL nodes; how many are labelled
    L = O - O.max(1, keepdims=True); L -= np.log(np.exp(L).sum(1, keepdims=True))     # log-probabilities
    loss = -(Y * L)[train].sum() / m + wd / 2 * sum((w ** 2).sum() for w in (W[0], W[2]))  # only labelled nodes count
    dO = (np.exp(L) - Y) * train[:, None] / m; B = spread(S, dO)                      # error at the scores; sent back to the neighbours (S is symmetric)
    dZ = B @ W[2].T * M1 * (Z > 0); A = spread(S, dZ)                                 # through weights, dropout and ReLU; to the neighbours again
    return loss, [(X0 * A if X is None else X0.T @ A) + wd * W[0], dZ.sum(0), H1.T @ B + wd * W[2], dO.sum(0)]  # W1, b1, W2, b2


def train_gcn(S, X, y, train, h=16, wd=5e-4, drop=0.5, epochs=200, lr=0.01, seed=0, every=0):  # Adam on all nodes at once
    k, rng, F = y.max() + 1, np.random.RandomState(seed), np.float32; f = S.n if X is None else X.shape[1]; Y = np.eye(k, dtype=F)[y]  # classes; dice; inputs
    S, X = S if S is None else S.dense().astype(F), X if X is None else X.astype(F)   # below about 1,000 nodes the full matrix in single precision is faster
    glorot = lambda a, b: rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b)); W = [w.astype(F) for w in (glorot(f, h), np.zeros(h), glorot(h, k), np.zeros(k))]  # start
    m, v, seen = [0 * w for w in W], [0 * w for w in W], []                           # Adam's averages; guesses along the way
    for t in range(1, epochs + 1):                                                    # full-batch steps
        for j, g in enumerate(loss_grads(W, S, X, Y, train, wd, drop, rng)[1]):       # every weight array
            m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g          # averages of gradient and square
            W[j] = W[j] - lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)  # Adam's step
        if every and t % every == 0:                                                  # look, without dropout
            seen.append(forward(W, S, X)[0].argmax(1))                                # a guess for every node
    return W, np.array(seen)                                                          # weights; looks x nodes


def hand_check():                                       # small cases worked out by hand
    g = d217.Graph.from_edges(3, [(0, 1), (1, 2)]); S = norm_graph(g)                 # a path 0 - 1 - 2; degrees + 1: 2, 3, 2
    print(f"norm_graph on a path 0-1-2: {np.round(S.dense(), 4).tolist()} (1/2, 1/3, 1/2 on the diagonal; 1/sqrt(6) = 0.4082 for links)")
    W = [np.array([[2.0]]), np.array([-0.5]), np.array([[1.0, -1.0]]), np.zeros(2)]; X = np.array([[1.0], [0.0], [0.0]])  # one input, one hidden unit
    O, (_, Z, _, _) = forward(W, S, X)                                                # by hand: Z = (1 - 0.5, 0.8165 - 0.5, -0.5); ReLU; average again
    print(f"hidden values before ReLU: {np.round(Z[:, 0], 4).tolist()} (0.5, 0.3165, -0.5); first score per node: {np.round(O[:, 0], 4).tolist()}")
    print("   by hand: 0.5 / 2 + 0.3165 x 0.4082 = 0.3792; 0.5 x 0.4082 + 0.3165 / 3 = 0.3096; 0.3165 x 0.4082 = 0.1292")
    Y = np.eye(2)[[0, 1, 1]]; train = np.array([True, False, False]); loss = loss_grads(W, S, X, Y, train, 0.0)[0]  # only node 0 is labelled
    print(f"loss: {loss:.4f} (log(1 + exp(-2 x 0.3792)) = {np.log(1 + np.exp(-2 * 0.3792)):.4f})")
    same = forward([np.eye(3)[:, :2], W[1], np.ones((2, 2)), W[3]], S, None)[0], forward([np.eye(3)[:, :2], W[1], np.ones((2, 2)), W[3]], S, np.eye(3))[0]  # two ways
    print(f"X = None equals a one-hot input: {bool(np.allclose(*same))}")
    two = d217.Graph.from_edges(8, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)]); y = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # two triangles, joined by a path
    tr = np.zeros(8, bool); tr[[0, 7]] = True; seen = train_gcn(norm_graph(two), None, y, tr, every=100)[1]  # one label at each end
    print(f"two triangles joined by a path, labels at 0 and 7: after 200 passes {seen[-1].tolist()} (0, 0, 0, 0, 1, 1, 1, 1)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
